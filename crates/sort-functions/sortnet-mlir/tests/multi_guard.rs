//! The multi form of design decision D17 sorts the storage of its caller, so no
//! multi method may read a byte outside it. A listing loads an array in whole
//! 64-byte blocks, so an array that ends in the middle of a block is loaded past
//! its last value. Inside an `Aligned` object those bytes belong to the object;
//! in a caller's slice they belong to whoever comes next, and a slice that ends
//! at a page boundary has nobody there at all.
//!
//! Each test takes two pages from the OS, commits the first, and leaves the
//! second reserved and never committed. The multi is placed so that the last byte
//! of its last array is the last committed byte. A method that reads beside that
//! array reaches the second page, and the run stops there with an access fault:
//! the check is that this file finishes, which an assert cannot say for a read
//! that should never have happened. The same inputs are compared with the
//! reference sort of `sortnet-testkit`, so a method that keeps its reads inside
//! the multi still has to answer rightly.
//!
//! The three methods of a multi function differ only in the layout they are
//! handed (design decision D17), so each gets its own test. The aligned form takes
//! one `Aligned` object per array, whose padding holds the bytes a block load
//! reaches beside the array, and stands here as the form that needs no copy of
//! its last array.

/// `edge_of_the_last_array` calls the multi methods of the CPU feature sets whose
/// listings its target assembles: the three x86 ones on x86-64, and `Neon` and `Sve2` on
/// AArch64 Linux (design decision D23). The guard of `sortnet_testkit::guard` lays its two
/// pages at the size the kernel gives a page, on either target. The top-k forms of design
/// decisions D21, D24 and D17 stand under the x86-64 `cfg`: only the AVX-512 feature set
/// builds a listing of those shapes, so no Arm token offers their methods.
#[cfg(any(sortnet_asm_x86, sortnet_asm_arm))]
mod edge_of_the_last_array {
    #![allow(unsafe_code, reason = "a page guard is an OS call, not a listing")]

    use sortnet_mlir::Aligned;
    #[cfg(sortnet_asm_x86)]
    use sortnet_mlir::Avx512;
    use sortnet_testkit::guard::Pages;
    use sortnet_testkit::timing::SEED;
    use sortnet_testkit::{Element, Order, Rng, drawn, expected};

    /// The back-to-back method of one multi function at one feature set, kept as
    /// a value so that the three tests below can walk the feature sets of the
    /// processor in one loop.
    type BackToBack<T, const N: usize> = Box<dyn Fn(&mut [[T; N]])>;

    /// The aligned method of one multi function at one feature set.
    type AlignedMulti<T, const N: usize> = Box<dyn Fn(&mut [Aligned<[T; N]>])>;

    /// The strided method of one multi function at one feature set, which takes
    /// the values of the multi and the distance between two arrays in values.
    type StridedMulti<T> = Box<dyn Fn(&mut [T], usize)>;

    /// `multi_at_the_page_edge` sorts `count` arrays of `N` values that sit back to
    /// back and end at the last committed byte of the guard with the method
    /// `back_to_back`, and compares every one of them with the reference sort.
    fn multi_at_the_page_edge<T, const N: usize>(
        name: &str,
        count: usize,
        back_to_back: &BackToBack<T, N>,
    ) where
        T: Element,
    {
        let bytes = count * N * std::mem::size_of::<T>();
        let mut rng = Rng::new(SEED);
        let drawn = drawn::<[T; N]>(&mut rng, count, an_array::<T, N>);
        let pages = Pages::reserve();
        assert!(
            bytes <= pages.room_bytes(),
            "{name}: the multi is past one page"
        );
        let start = pages.writable_end() - bytes;
        // SAFETY: the multi of `bytes` bytes starts far enough inside the
        // committed page to end at its last byte, so the slice covers committed
        // memory alone, and nothing else holds this storage while it runs.
        let multi = unsafe { std::slice::from_raw_parts_mut(start as *mut [T; N], count) };
        for (slot, array) in multi.iter_mut().zip(&drawn) {
            *slot = *array;
        }
        (back_to_back)(multi);
        for (index, (got, drawn)) in multi.iter().zip(&drawn).enumerate() {
            let want = expected(drawn, Order::Ascending);
            let same = got
                .iter()
                .zip(&want)
                .all(|(&got, &want)| T::same(got, want));
            assert!(
                same,
                "{name}: array {index} of a multi that ends the committed page\ndrew   \
                 {drawn:?}\nresult {got:?}\nwant   {want:?}",
            );
        }
        eprintln!("{name} came back from the guard");
    }

    /// `aligned_multi_at_the_page_edge` sorts `count` aligned arrays that end at
    /// the last committed byte, with the method `aligned`. Each array
    /// brings the padding a block load reads, which is why this form hands every
    /// array of its slice to the listing.
    fn aligned_multi_at_the_page_edge<T, const N: usize>(
        name: &str,
        count: usize,
        aligned: &AlignedMulti<T, N>,
    ) where
        T: Element,
    {
        let bytes = count * std::mem::size_of::<Aligned<[T; N]>>();
        let mut rng = Rng::new(SEED);
        let drawn = drawn::<[T; N]>(&mut rng, count, an_array::<T, N>);
        let pages = Pages::reserve();
        assert!(
            bytes <= pages.room_bytes(),
            "{name}: the multi is past one page"
        );
        let start = pages.writable_end() - bytes;
        assert_eq!(
            start % 64,
            0,
            "{name}: an aligned multi has to start on a 64-byte boundary"
        );
        // SAFETY: the objects start far enough inside the committed page that the
        // last of them ends at its last byte, so they cover committed memory alone.
        let multi = unsafe { std::slice::from_raw_parts_mut(start as *mut Aligned<[T; N]>, count) };
        for (slot, array) in multi.iter_mut().zip(&drawn) {
            slot.0 = *array;
        }
        (aligned)(multi);
        for (index, (got, drawn)) in multi.iter().zip(&drawn).enumerate() {
            let want = expected(drawn, Order::Ascending);
            let same = got
                .0
                .iter()
                .zip(&want)
                .all(|(&got, &want)| T::same(got, want));
            assert!(
                same,
                "{name}: array {index} of an aligned multi that ends the committed \
                 page\ndrew   {drawn:?}\nresult {:?}\nwant   {want:?}",
                got.0,
            );
        }
        eprintln!("{name} came back from the guard");
    }

    /// `strided_multi_at_the_page_edge` sorts `count` arrays of `N` values that
    /// stand `stride` values apart in one slice with the method `strided`, which
    /// ends at the last committed
    /// byte. The slice holds room for exactly `count` arrays, which is the count
    /// the method works out for itself from the length and the stride.
    fn strided_multi_at_the_page_edge<T, const N: usize>(
        name: &str,
        count: usize,
        stride: usize,
        strided: &StridedMulti<T>,
    ) where
        T: Element,
    {
        let values = (count - 1) * stride + N;
        let bytes = values * std::mem::size_of::<T>();
        let mut rng = Rng::new(SEED);
        let drawn = drawn::<[T; N]>(&mut rng, count, an_array::<T, N>);
        let pages = Pages::reserve();
        assert!(
            bytes <= pages.room_bytes(),
            "{name}: the multi is past one page"
        );
        let start = pages.writable_end() - bytes;
        // SAFETY: the slice of `values` values ends at the last committed byte, so
        // it covers committed memory alone, and the `count` arrays at `stride`
        // inside it are the ones drawn below.
        let multi = unsafe { std::slice::from_raw_parts_mut(start as *mut T, values) };
        for (index, array) in drawn.iter().enumerate() {
            multi[index * stride..index * stride + N].copy_from_slice(array);
        }
        (strided)(multi, stride);
        for (index, array) in drawn.iter().enumerate() {
            let got = &multi[index * stride..index * stride + N];
            let want = expected(array, Order::Ascending);
            let same = got
                .iter()
                .zip(&want)
                .all(|(&got, &want)| T::same(got, want));
            assert!(
                same,
                "{name}: array {index} of a strided multi that ends the committed \
                 page\ndrew   {array:?}\nresult {got:?}\nwant   {want:?}",
            );
        }
        eprintln!("{name} came back from the guard");
    }

    /// The shape of the two forms of the top-k family that the three tests below take
    /// to the edge of the last array: a `u16` array of the family table that hands back
    /// 8 of its values, both ends of the order of that shape. An array of 256 `u16` is
    /// 512 bytes, a whole number of blocks, which is why neither form of the family has
    /// to keep an array out of the reach of its listing.
    #[cfg(sortnet_asm_x86)]
    const TOP_K_N: usize = 256;
    #[cfg(sortnet_asm_x86)]
    const TOP_K_K: usize = 8;

    /// The byte the answer page is filled with before a multi form runs, so that the
    /// check can tell a byte the listing wrote from a byte it left alone.
    #[cfg(sortnet_asm_x86)]
    const FILL: u8 = 0xa5;

    /// `top_k_answer_is_wanted` fails when `answer` holds another 8 values of `array`
    /// than the reference of the family of design decision D24 hands back from one end of
    /// the order. The family promises the values and not their order, so both sides go
    /// through the reference sort before the comparison, as the execution checks of the
    /// aligned form do (`crates/sort-functions/sortnet-mlir/tests/topk.rs`).
    #[cfg(sortnet_asm_x86)]
    fn top_k_answer_is_wanted(
        name: &str,
        array: &[u16],
        answer: &[u16; TOP_K_K],
        largest: bool,
        seed: u64,
    ) {
        let wanted = expected(array, Order::Ascending);
        let start = if largest { TOP_K_N - TOP_K_K } else { 0 };
        let want = wanted
            .get(start..start + TOP_K_K)
            .expect("the family keeps 8 values of a 256-value array");
        let mut kept = *answer;
        u16::reference(&mut kept);
        for (index, (&got, &want)) in kept.iter().zip(want).enumerate() {
            assert!(
                u16::same(got, want),
                "{name} at the edge of the last array handed back {got} as its value \
                 {index} of an answer, where the reference of the family names {want}\n\
                 drew   {array:?}\n(seed {seed})",
            );
        }
    }

    /// The pointer form of the top-k family of design decision D21 reads its whole count
    /// of values with a masked move, and the bytes beside that count belong to nobody:
    /// here the last value of the array is the last committed byte of the process, and a
    /// listing that read one value further dies on the guard page beside it. A move of
    /// the whole vector instead of one of the count is the mistake the masked listing
    /// exists to avoid. The answers sit in memory of their own, and the values
    /// are only read, which the second check below the call holds too (design decisions
    /// D4 and D21).
    #[cfg(sortnet_asm_x86)]
    #[test]
    fn top_k_pointer_form_reads_to_its_last_value_and_no_further() {
        sortnet_testkit::with_token!(
            Avx512 as "AVX-512",
            report "the pointer form of the top-k family stands untested on this processor",
            otherwise {},
            |token| {
                let seed = SEED;
                let mut rng = Rng::new(seed);
                let drawn: Vec<u16> = (0..TOP_K_N).map(|_| u16::random(&mut rng)).collect();
                let pages = Pages::reserve();
                let start = pages.writable_end() - TOP_K_N * std::mem::size_of::<u16>();
                // SAFETY: the 256 values from `start` end at the last committed byte of the
                // guard, so the slice covers committed memory alone, and nothing else holds
                // this storage while it runs.
                let values =
                    unsafe { std::slice::from_raw_parts_mut(start as *mut u16, TOP_K_N) };
                values.copy_from_slice(&drawn);
                let mut answer: [u16; TOP_K_K] = [0; TOP_K_K];
                token.topk_u16_256_k8_ptr(values, &mut answer);
                top_k_answer_is_wanted(
                    "sortnet_topk_u16_256_k8_ptr",
                    values,
                    &answer,
                    true,
                    seed,
                );
                assert_eq!(
                    values,
                    &drawn[..],
                    "sortnet_topk_u16_256_k8_ptr wrote into the values it only reads (seed {seed})",
                );
            }
        );
    }

    /// The smallest form of the same shape keeps the lanes of its masked move that
    /// stand past the count of values at the largest value of the type, which no answer
    /// of the form may ever pick, and its last value is again the last committed byte.
    #[cfg(sortnet_asm_x86)]
    #[test]
    fn top_k_smallest_pointer_form_reads_to_its_last_value_and_no_further() {
        sortnet_testkit::with_token!(
            Avx512 as "AVX-512",
            report "the pointer form of the top-k family stands untested on this processor",
            otherwise {},
            |token| {
                let seed = SEED;
                let mut rng = Rng::new(seed);
                let drawn: Vec<u16> = (0..TOP_K_N).map(|_| u16::random(&mut rng)).collect();
                let pages = Pages::reserve();
                let start = pages.writable_end() - TOP_K_N * std::mem::size_of::<u16>();
                // SAFETY: the 256 values from `start` end at the last committed byte of the
                // guard, so the slice covers committed memory alone.
                let values =
                    unsafe { std::slice::from_raw_parts_mut(start as *mut u16, TOP_K_N) };
                values.copy_from_slice(&drawn);
                let mut answer: [u16; TOP_K_K] = [0; TOP_K_K];
                token.topk_u16_256_k8_desc_ptr(values, &mut answer);
                top_k_answer_is_wanted(
                    "sortnet_topk_u16_256_k8_desc_ptr",
                    values,
                    &answer,
                    false,
                    seed,
                );
                assert_eq!(
                    values,
                    &drawn[..],
                    "sortnet_topk_u16_256_k8_desc_ptr wrote into the values it only reads (seed {seed})",
                );
            }
        );
    }

    /// The multi form of the top-k family of design decision D17 walks `count` arrays at
    /// a stride behind one another and hands `count` answers to a second buffer at an
    /// output stride, both of them the last committed bytes of the process here: the
    /// last value of the last array is the last byte of the run of inputs, and the last
    /// value of the last answer is the last byte of the run of answers. A stride of 256
    /// values reads exactly the array the listing is pointed at, and an output stride of
    /// 8 values writes exactly the answer the listing owes the caller. The one store of
    /// the whole block instead of the answer alone trips the guard page beside the
    /// answers (design decisions D17, D26 and D4).
    #[cfg(sortnet_asm_x86)]
    #[test]
    fn top_k_multi_form_reads_and_writes_only_its_own_arrays_and_answers() {
        sortnet_testkit::with_token!(
            Avx512 as "AVX-512",
            report "the multi form of the top-k family stands untested on this processor",
            otherwise {},
            |token| {
        for count in COUNTS {
            let seed = SEED;
            let mut rng = Rng::new(seed);
            let drawn = drawn::<[u16; TOP_K_N]>(&mut rng, count, an_array::<u16, TOP_K_N>);
            let input_bytes = count * TOP_K_N * std::mem::size_of::<u16>();
            let answer_bytes = count * TOP_K_K * std::mem::size_of::<u16>();
            let inputs = Pages::reserve();
            let answers = Pages::reserve();
            assert!(
                input_bytes <= inputs.room_bytes() && answer_bytes <= answers.room_bytes(),
                "the {count} arrays of the top-k multi form do not fit one page"
            );
            let input_start = inputs.writable_end() - input_bytes;
            let answer_start = answers.writable_end() - answer_bytes;
            // SAFETY: the objects from `input_start` end at the last committed byte of
            // their guard, so they cover committed memory alone, and the stride the
            // checks below pass is the distance between two of them.
            let multi = unsafe {
                std::slice::from_raw_parts_mut(input_start as *mut [u16; TOP_K_N], count)
            };
            for (slot, array) in multi.iter_mut().zip(&drawn) {
                *slot = *array;
            }
            answers.fill(FILL);
            // SAFETY: the `count` answers from `answer_start` end at the last committed
            // byte of their guard, and each holds the 8 values the form hands back.
            let answered = unsafe {
                std::slice::from_raw_parts_mut(answer_start as *mut [u16; TOP_K_K], count)
            };
            token.topk_u16_256_k8_multi(multi, answered);
            for (index, (answer, array)) in answered.iter().zip(&drawn).enumerate() {
                let name = format!(
                    "sortnet_topk_u16_256_k8_multi, array {index} of a multi of {count} \
                     that ends the committed page"
                );
                top_k_answer_is_wanted(&name, array, answer, true, seed);
            }
            // Every byte of the answer page beside the answers still holds the fill,
            // which is the write side of design decision D4: the form writes its 8 values
            // and nothing else of the buffer.
            let written = answer_start..answer_start + answer_bytes;
            if let Some(offset) = answers.untouched_outside(std::slice::from_ref(&written), FILL) {
                panic!(
                    "sortnet_topk_u16_256_k8_multi wrote byte {offset} of the page that \
                     holds its answers, beside the {count} of them it was asked for \
                     (seed {seed})",
                );
            }
            for (array, drawn) in multi.iter().zip(&drawn) {
                assert_eq!(
                    array, drawn,
                    "sortnet_topk_u16_256_k8_multi wrote into the arrays it only reads \
                     (seed {seed})",
                );
            }
        }
            }
        );
    }

    /// `an_array` returns one array of `N` values drawn from the generator of rule 12. A
    /// check hands it to `drawn`, which repeats it once per array of the multi.
    fn an_array<T: Element, const N: usize>(rng: &mut Rng) -> [T; N] {
        std::array::from_fn(|_| T::random(rng))
    }

    /// `methods_of!` returns the `$method` method of one multi function at every CPU
    /// feature set that this processor runs, each beside the name of that set, which is
    /// how a test here runs one function at each listing it has. The words after `as`
    /// give the type of that method, so the call says which of the three multi forms it
    /// is about; a word after the type, `stride`, names the argument that the strided
    /// form takes beside its slice. These shapes stand at the five feature sets that
    /// build a multi sort of any type, and a feature set this processor does not run is
    /// reported to standard error, because its listing then goes untested here. The table
    /// of `sortnet_testkit::offer_at` names the token of each word, and an instruction
    /// set offers its methods on its own target alone
    /// (`docs/design-rules.md` rule 10). The argument travels to `@call` in one group of
    /// brackets, because a macro cannot repeat it inside the walk over the feature sets.
    macro_rules! methods_of {
        ($method:ident as $form:ty $(, $argument:ident)?) => {{
            let mut methods: Vec<(&str, $form)> = Vec::new();
            methods_of!(@offer methods, $method, [$($argument)?], avx512, avx2, sse42, neon, sve2);
            assert!(
                !methods.is_empty(),
                concat!(
                    "this processor has no feature set of ",
                    stringify!($method),
                    ", so its multi form stands untested"
                ),
            );
            methods
        }};
        (@offer $methods:ident, $method:ident, $arguments:tt, $($feature_set:ident),*) => {
            $(
                sortnet_testkit::offer_at!(
                    $feature_set, into $methods, report stringify!($method),
                    |token, name| (name, methods_of!(@call token.$method $arguments))
                );
            )*
        };
        (@call $token:ident.$method:ident [$($argument:ident)?]) => {
            Box::new(move |values $(, $argument)?| $token.$method(values $(, $argument)?))
        };
    }

    /// The counts of arrays each test runs. One array is the sharpest case: the
    /// listing then gets no array whose bytes it may be read beside, so the whole
    /// multi hangs on the copy of the last array. Three arrays is the case where
    /// the arrays before the last one are still sorted by the listing itself.
    const COUNTS: [usize; 2] = [1, 3];

    /// The three multi shapes the fix has to keep honest: an array of 52 `f32`
    /// values is 208 bytes and ends in the middle of a block, as does one of 52
    /// `u16`, and one of 6 `f32` values is 24 bytes, well inside its block.
    #[test]
    fn a_multi_sort_reads_no_byte_past_the_last_array_of_its_slice() {
        for count in COUNTS {
            let methods = methods_of!(sort_f32_52_asc_multi as BackToBack<f32, 52>);
            for (feature_set, method) in methods {
                let name = format!("{feature_set} f32 x 52, {count} arrays");
                multi_at_the_page_edge(&name, count, &method);
            }
            let methods = methods_of!(sort_u16_52_asc_multi as BackToBack<u16, 52>);
            for (feature_set, method) in methods {
                let name = format!("{feature_set} u16 x 52, {count} arrays");
                multi_at_the_page_edge(&name, count, &method);
            }
            let methods = methods_of!(sort_f32_6_asc_multi as BackToBack<f32, 6>);
            for (feature_set, method) in methods {
                let name = format!("{feature_set} f32 x 6, {count} arrays");
                multi_at_the_page_edge(&name, count, &method);
            }
        }
    }

    /// The strided method counts its arrays from the length of the slice and the
    /// stride, so the slice it is handed ends at the last committed byte here, and
    /// the last array ends with it.
    #[test]
    fn a_strided_multi_sort_reads_no_byte_past_the_last_array_of_its_slice() {
        for count in COUNTS {
            let methods = methods_of!(sort_f32_52_asc_multi_strided as StridedMulti<f32>, stride);
            for (feature_set, method) in methods {
                for stride in [52, 64] {
                    let name =
                        format!("{feature_set} f32 x 52, {count} arrays at a stride of {stride}");
                    strided_multi_at_the_page_edge::<f32, 52>(&name, count, stride, &method);
                }
            }
            let methods = methods_of!(sort_f32_6_asc_multi_strided as StridedMulti<f32>, stride);
            for (feature_set, method) in methods {
                let name = format!("{feature_set} f32 x 6, {count} arrays at a stride of 6");
                strided_multi_at_the_page_edge::<f32, 6>(&name, count, 6, &method);
            }
        }
    }

    /// The aligned method is handed one `Aligned` object per array, and the
    /// padding of the last object holds the bytes a block load reaches beside it,
    /// so the multi ends at the last committed byte and stays readable.
    #[test]
    fn an_aligned_multi_sort_reads_no_byte_past_the_last_object_of_its_slice() {
        for count in COUNTS {
            let methods = methods_of!(sort_f32_52_asc_multi_aligned as AlignedMulti<f32, 52>);
            for (feature_set, method) in methods {
                let name = format!("{feature_set} f32 x 52, {count} aligned arrays");
                aligned_multi_at_the_page_edge(&name, count, &method);
            }
        }
    }
}
