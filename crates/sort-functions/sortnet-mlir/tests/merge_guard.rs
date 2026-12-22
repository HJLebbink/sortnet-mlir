//! The merge family reads two arrays that the caller owns and writes the merged values to a
//! third array that belongs to that caller too. Neither of the two listings may touch a
//! byte outside what the contract names: all three arrays start at a 64-byte boundary,
//! each of the two input arrays holds the count of values the function names and the
//! answer array twice that count, and the two arrays that the function reads keep the
//! values that the caller left there (design decision D6). The table of the family hands
//! the file one function and the end of the order per line, and one test stands under
//! each line, so the guard covers every listing of the family.
//!
//! Each test takes two pages from the operating system for each of the three arrays of
//! the test, commits the first, and leaves the second reserved and never committed. The
//! array that the test is about stands so that the whole aligned block of the array ends
//! at the last committed byte, which is where a caller of the aligned form has to hand
//! the array over. A listing that reaches a byte beside that block goes to the second
//! page, and the run stops there with an access fault: the check is that the file
//! finishes, which an assert cannot say for an access that should never have happened.
//! Both runs take one input, and the second run compares the answer with the reference
//! sort of `sortnet_testkit`, so a listing that keeps the accesses inside the contract
//! still has to answer rightly.
//!
//! The shapes differ across the family on purpose, and the smallest ones need the guard
//! as much as the largest. An array of the 4-and-4 shape of `u32` holds fewer values than
//! one block, and the 64-byte start obliges the caller to hand over whole blocks: the
//! answer of 8 values fills a quarter of the block that holds the answer, which is where
//! a store that kept the answer in two whole registers would reach the page beside the
//! block. The widest answer of the family, the 512 `u64` of the 256-and-256 shape, fills
//! one committed page exactly, so every array of every function still ends at the last
//! committed byte of one guard.
//!
//! The last test is the control that shows the guard bites: the control does what a
//! listing wider than the contract of the listing would do, and the test is
//! `#[ignore]`d because the control is meant to die. Run the control with
//! `cargo test --test merge_guard -- --ignored` to watch the process stop.

/// `at_the_edge` calls the CPU feature sets whose listings the target assembles: the
/// three x86 ones on x86-64, and `Neon` and `Sve2` on AArch64 Linux (design decision D23).
/// The guard of `sortnet_testkit::guard` lays the two pages of the guard at the size the
/// kernel gives a page, on either target.
#[cfg(any(sortnet_asm_x86, sortnet_asm_arm))]
mod at_the_edge {
    #![allow(unsafe_code, reason = "a page guard is an OS call, not a listing")]

    use sortnet_mlir::Aligned;
    use sortnet_testkit::guard::Pages;
    use sortnet_testkit::timing::SEED;
    use sortnet_testkit::{Element, Order, Rng, expected, sorted};

    /// The count of values of each of the three arrays of the control test's shape.
    const SMALL: usize = 4;
    /// The byte every guard of the file holds before a call. The checks read the byte back
    /// to tell a byte that the listing left alone from a byte that the listing wrote. A
    /// byte fill serves every element type: a typed fill of a float type cannot be
    /// compared with `T::same`, which is false for a NaN against a copy of the NaN.
    /// `crates/sort-functions/sortnet-mlir/tests/merge.rs` fills that byte too.
    const FILL: u8 = 0xa5;

    /// The merge function of one CPU feature set: the function reads the `HALF` values of
    /// each of
    /// the two arrays and writes the `LENGTH` merged values into `out`, `LENGTH` being
    /// twice `HALF`, which the line of the generated list states for both. All three
    /// arrays stand at a 64-byte boundary, as the method's type asks for.
    type Merge<T, const HALF: usize, const LENGTH: usize> =
        Box<dyn Fn(&Aligned<[T; HALF]>, &Aligned<[T; HALF]>, &mut Aligned<[T; LENGTH]>)>;

    /// `run` calls one merge function of every CPU feature set that the processor of the
    /// machine runs,
    /// on two sorted arrays drawn from one seeded generator, the generator of rule 12.
    /// Each of the
    /// three arrays stands at the end of one guard, so a listing that reaches a
    /// byte beside the block of the array dies on the page beyond. The answer has to hold
    /// the reference sort of the values laid end to end, neither of the two arrays that
    /// the function reads may change, and the bytes of the page before the answer block
    /// have to hold still the value that the guard filled the bytes with. A function of no
    /// feature set that the processor of the machine has is reported and passes: the
    /// listing of the function needs a CPU that only another machine has.
    fn run<T: Element, const HALF: usize, const LENGTH: usize>(
        name: &str,
        order: Order,
        merges: &[(&str, Merge<T, HALF, LENGTH>)],
    ) {
        if merges.is_empty() {
            eprintln!(
                "{name}: this processor runs none of its feature sets, so the check is skipped"
            );
            return;
        }
        assert_eq!(
            LENGTH,
            HALF * 2,
            "{name} reads two arrays of {HALF} values and answers with {LENGTH} of them",
        );
        let seed = SEED;
        let mut rng = Rng::new(seed);
        let (first, second) = (
            sorted::<T, HALF>(&mut rng, order, T::random),
            sorted::<T, HALF>(&mut rng, order, T::random),
        );
        let want = expected(&[first, second].concat(), order);
        for (feature_set, merge) in merges {
            let mut inputs_first = Pages::reserve();
            let mut inputs_second = Pages::reserve();
            let mut answers = Pages::reserve();
            inputs_first.fill(FILL);
            inputs_second.fill(FILL);
            answers.fill(FILL);
            let read_first = inputs_first.at_the_end::<Aligned<[T; HALF]>>();
            let read_second = inputs_second.at_the_end::<Aligned<[T; HALF]>>();
            let begin = answers.block_start::<Aligned<[T; LENGTH]>>();
            let answer = answers.at_the_end::<Aligned<[T; LENGTH]>>();
            read_first.0 = first;
            read_second.0 = second;
            merge(read_first, read_second, answer);
            let (out, kept_first, kept_second) = (answer.0, read_first.0, read_second.0);
            let right = out
                .iter()
                .zip(&want)
                .all(|(&got, &want)| T::same(got, want));
            assert!(
                right,
                "{name} at {feature_set}: an answer whose block ends the committed page \
                 is wrong (seed {seed:#X}):\nfirst   {first:?}\nsecond  {second:?}\n\
                 result  {out:?}\nwant    {want:?}",
            );
            for (side, kept, drawn) in [
                ("first", kept_first, first),
                ("second", kept_second, second),
            ] {
                let moved = kept
                    .iter()
                    .zip(drawn.iter())
                    .any(|(&got, &drew)| !T::same(got, drew));
                assert!(
                    !moved,
                    "{name} at {feature_set} wrote into the {side} array it only reads \
                     (seed {seed:#X}):\ncaller  {drawn:?}",
                );
            }
            assert!(
                answers
                    .untouched_outside(
                        std::slice::from_ref(&(begin..answers.writable_end())),
                        FILL,
                    )
                    .is_none(),
                "{name} at {feature_set} wrote a value of the page that holds its answer \
                 before the block of the {LENGTH} values it was asked for \
                 (seed {seed:#X})",
            );
            eprintln!("{name} at {feature_set} came back from the guard");
        }
    }

    /// `push_merge_feature_sets!` adds one entry of `merges` per CPU feature set of the
    /// function that the processor of the machine runs, each holding the `$method` merge.
    /// The generated list names the feature sets of the function, so an unknown name is a
    /// compile error, and a test of
    /// `xtask` checks that list against the catalog. The table of
    /// `sortnet_testkit::offer_at` names the token of each word, and an instruction set
    /// offers the methods of the instruction set on the target of that instruction set
    /// alone (`docs/design-rules.md` rule 10).
    macro_rules! push_merge_feature_sets {
        ($merges:ident, $method:ident, [$($feature_set:ident),* $(,)?]) => {
            $(sortnet_testkit::offer_at!(
                $feature_set, into $merges, report stringify!($method),
                |token, name| (name, Box::new(move |first, second, out| {
                    token.$method(first, second, out)
                }))
            );)*
        };
    }

    /// `merge_functions!` makes one test per function of the merge family, over the CPU
    /// feature sets of that function, which the line names. A line names the method, the
    /// element type, the count of values of each of the two arrays the function reads,
    /// the count of values of the answer array of the caller, the end of the order of all
    /// three, and the feature sets that build the function.
    macro_rules! merge_functions {
        ($($method:ident, $ty:ty, $half:literal, $length:literal, $order:ident, [$($feature_set:ident),* $(,)?];)*) => {$(
            #[test]
            fn $method() {
                let mut merges: Vec<(&str, Merge<$ty, $half, $length>)> = Vec::new();
                push_merge_feature_sets!(merges, $method, [$($feature_set),*]);
                run::<$ty, $half, $length>(stringify!($method), Order::$order, &merges);
            }
        )*};
    }

    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../generated/rust/merge_functions.rs"
    ));

    /// The control that shows the guard of the file bites: what a listing wider than the
    /// contract of the listing would do, a store of a whole block at the byte after the
    /// block of the answer, is done here by hand, and the run dies on the page nobody
    /// committed. The test is `#[ignore]`d because the control is meant to die;
    /// `cargo test --test merge_guard -- --ignored` shows the access fault that the tests
    /// above are built to avoid.
    #[test]
    #[ignore = "writes past the last committed byte on purpose, which stops the process"]
    fn a_store_wider_than_the_answer_reaches_the_guard_page() {
        let mut answers = Pages::reserve();
        answers.fill(FILL);
        answers.at_the_end::<Aligned<[u32; SMALL * 2]>>().0.fill(0);
        let end = answers.writable_end();
        // The wider store of a listing that kept the answer in a register that the
        // listing did not need: a whole block at the first byte beside the block of the
        // answer.
        let block = [0_u32; 16];
        // SAFETY: the point of the test is the access beyond the answer, which is the
        // guard page; the check is that the process does not come back from the page.
        unsafe {
            std::ptr::copy_nonoverlapping(block.as_ptr(), end as *mut u32, block.len());
        }
        unreachable!("a store beside the block of an answer came back from the guard page");
    }
}
