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
    use sortnet_mlir::Aligned;
    #[cfg(sortnet_asm_x86)]
    use sortnet_mlir::Avx512;
    use sortnet_testkit::guard::{Edge, Pages};
    use sortnet_testkit::timing::SEED;
    use sortnet_testkit::{Element, Order, Rng, agree, drawn, expected};
    #[cfg(sortnet_asm_x86)]
    use sortnet_testkit::{End, keeps, kept};

    /// The multi method of one feature set in its back-to-back form.
    type BackToBack<T, const N: usize> = Box<dyn Fn(&mut [[T; N]])>;

    /// The multi method of one feature set in its aligned form.
    type AlignedMulti<T, const N: usize> = Box<dyn Fn(&mut [Aligned<[T; N]>])>;

    /// The multi method of one feature set in its strided form.
    type StridedMulti<T> = Box<dyn Fn(&mut [T], usize)>;

    /// `multi_at_the_page_edge` lays `count` arrays against the guard page, `stride` values
    /// apart, runs `sort` on the values, and compares every array with the reference sort. The
    /// back-to-back form is the stride of `N`.
    fn multi_at_the_page_edge<T: Element, const N: usize>(
        name: &str,
        count: usize,
        stride: usize,
        sort: impl Fn(&mut [T]),
    ) {
        let arrays = drawn::<[T; N]>(&mut Rng::new(SEED), count, an_array::<T, N>);
        let values = (count - 1) * stride + N;
        let mut pages = Pages::reserve_beside::<T>(values, Edge::End);
        let multi = pages.slice_at::<T>(values, Edge::End);
        for (slot, array) in multi.chunks_mut(stride).zip(&arrays) {
            slot[..N].copy_from_slice(array);
        }
        sort(multi);
        for (got, array) in multi.chunks(stride).zip(&arrays) {
            assert_sorted(name, array, &got[..N]);
        }
    }

    /// `aligned_multi_at_the_page_edge` is [`multi_at_the_page_edge`] of the aligned form, whose
    /// arrays are objects of the caller.
    fn aligned_multi_at_the_page_edge<T: Element, const N: usize>(
        name: &str,
        count: usize,
        sort: &AlignedMulti<T, N>,
    ) {
        let arrays = drawn::<[T; N]>(&mut Rng::new(SEED), count, an_array::<T, N>);
        let mut pages = Pages::reserve_beside::<Aligned<[T; N]>>(count, Edge::End);
        let multi = pages.slice_at::<Aligned<[T; N]>>(count, Edge::End);
        for (slot, array) in multi.iter_mut().zip(&arrays) {
            slot.0 = *array;
        }
        sort(multi);
        for (got, array) in multi.iter().zip(&arrays) {
            assert_sorted(name, array, &got.0);
        }
    }

    /// `assert_sorted` fails unless `got` is what the reference sort leaves of `array`.
    fn assert_sorted<T: Element>(name: &str, array: &[T], got: &[T]) {
        let want = expected(array, Order::Ascending);
        assert!(
            agree(got, &want),
            "{name}: an array of a multi that ends the committed page (seed {SEED:#X})\n\
             drew   {array:?}\nresult {got:?}\nwant   {want:?}",
        );
    }

    /// The array length of the top-k shape of the checks below, and the count of values that
    /// an answer holds.
    #[cfg(sortnet_asm_x86)]
    const TOP_K_N: usize = 256;
    #[cfg(sortnet_asm_x86)]
    const TOP_K_K: usize = 8;

    /// The byte that fills the page of the answers before a call. A byte that a method wrote
    /// beside its answers stands out from the fill.
    #[cfg(sortnet_asm_x86)]
    const FILL: u8 = 0xa5;

    /// `assert_kept` fails unless `answer` holds the values that the reference of `end` keeps.
    #[cfg(sortnet_asm_x86)]
    fn assert_kept(name: &str, array: &[u16], answer: &[u16; TOP_K_K], end: End) {
        let want = kept::<u16, TOP_K_K>(array, end);
        assert!(
            keeps(answer, &want),
            "{name} answers {answer:?} at the edge of the last array, and the reference keeps \
             {want:?} of {array:?} (seed {SEED:#X})",
        );
    }

    /// The two pointer forms of the top-k family read the values of the caller and no value
    /// past the last one, write no value of the caller, and answer from the right end.
    #[cfg(sortnet_asm_x86)]
    #[test]
    fn a_top_k_pointer_form_reads_to_its_last_value_and_no_further() {
        sortnet_testkit::with_token!(
            Avx512 as "AVX-512",
            report "the pointer form of the top-k family stands untested on this processor",
            otherwise {},
            |token| {
                let mut rng = Rng::new(SEED);
                let drawn: Vec<u16> = (0..TOP_K_N).map(|_| u16::random(&mut rng)).collect();
                let mut pages = Pages::reserve_beside::<u16>(TOP_K_N, Edge::End);
                let values = pages.slice_at::<u16>(TOP_K_N, Edge::End);
                values.copy_from_slice(&drawn);
                let mut answer = [0; TOP_K_K];
                token.topk_u16_256_k8_ptr(values, &mut answer);
                assert_kept("topk_u16_256_k8_ptr", &drawn, &answer, End::Largest);
                token.topk_u16_256_k8_desc_ptr(values, &mut answer);
                assert_kept("topk_u16_256_k8_desc_ptr", &drawn, &answer, End::Smallest);
                assert_eq!(values, &drawn[..], "a method wrote into the values (seed {SEED:#X})");
            }
        );
    }

    /// The multi form of the top-k family reads no byte past the last array, writes no byte
    /// beside its answers, and writes into no array.
    #[cfg(sortnet_asm_x86)]
    #[test]
    fn top_k_multi_form_reads_and_writes_only_its_own_arrays_and_answers() {
        sortnet_testkit::with_token!(
            Avx512 as "AVX-512",
            report "the multi form of the top-k family stands untested on this processor",
            otherwise {},
            |token| {
                for count in COUNTS {
                    let mut rng = Rng::new(SEED);
                    let drawn = drawn::<[u16; TOP_K_N]>(&mut rng, count, an_array::<u16, TOP_K_N>);
                    let mut inputs = Pages::reserve_beside::<[u16; TOP_K_N]>(count, Edge::End);
                    let multi = inputs.slice_at::<[u16; TOP_K_N]>(count, Edge::End);
                    multi.copy_from_slice(&drawn);
                    let mut answers = Pages::reserve_beside::<[u16; TOP_K_K]>(count, Edge::End);
                    answers.fill(FILL);
                    let answered = answers.slice_at::<[u16; TOP_K_K]>(count, Edge::End);
                    token.topk_u16_256_k8_multi(multi, answered);
                    for (answer, array) in answered.iter().zip(&drawn) {
                        assert_kept("topk_u16_256_k8_multi", array, answer, End::Largest);
                    }
                    assert_eq!(multi, &drawn[..], "the method wrote into an array");
                    let start = answered.as_ptr().addr();
                    let written = start..start + std::mem::size_of_val(answered);
                    let outside =
                        answers.untouched_outside::<u8>(std::slice::from_ref(&written), FILL);
                    assert_eq!(outside, None, "the method wrote beside its {count} answers");
                }
            }
        );
    }

    /// `an_array` returns one array of random values.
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
                multi_at_the_page_edge::<f32, 52>(&name, count, 52, |values| {
                    method(values.as_chunks_mut().0);
                });
            }
            let methods = methods_of!(sort_u16_52_asc_multi as BackToBack<u16, 52>);
            for (feature_set, method) in methods {
                let name = format!("{feature_set} u16 x 52, {count} arrays");
                multi_at_the_page_edge::<u16, 52>(&name, count, 52, |values| {
                    method(values.as_chunks_mut().0);
                });
            }
            let methods = methods_of!(sort_f32_6_asc_multi as BackToBack<f32, 6>);
            for (feature_set, method) in methods {
                let name = format!("{feature_set} f32 x 6, {count} arrays");
                multi_at_the_page_edge::<f32, 6>(&name, count, 6, |values| {
                    method(values.as_chunks_mut().0);
                });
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
                    multi_at_the_page_edge::<f32, 52>(&name, count, stride, |values| {
                        method(values, stride);
                    });
                }
            }
            let methods = methods_of!(sort_f32_6_asc_multi_strided as StridedMulti<f32>, stride);
            for (feature_set, method) in methods {
                let name = format!("{feature_set} f32 x 6, {count} arrays at a stride of 6");
                multi_at_the_page_edge::<f32, 6>(&name, count, 6, |values| method(values, 6));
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
