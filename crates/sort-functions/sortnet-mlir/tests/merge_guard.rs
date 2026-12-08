//! The merge family reads two arrays their caller owns and writes the merged values to a
//! third array that belongs to that caller too. Neither of the two listings may touch a
//! byte outside what the contract names: all three arrays start at a 64-byte boundary,
//! each of the two input arrays holds the count of values the function names and the
//! answer array twice that count, and the two it reads keep the values their caller left
//! there (design decision D6). The table of the family hands this file one function and its
//! end of the order per line, and one test stands under each of them, so the guard covers
//! every listing of the family.
//!
//! Each test takes two pages from the OS for each of its three arrays, commits the first,
//! and leaves the second reserved and never committed. The array the test is about is
//! placed so that its whole aligned block ends at the last committed byte, which is where
//! a caller of the aligned form has to hand it over. A listing that reaches a byte beside
//! that block goes to the second page, and the run stops there with an access fault: the
//! check is that this file finishes, which an assert cannot say for an access that should
//! never have happened. The same inputs are compared with the reference sort of
//! `sortnet_testkit`, so a listing that keeps its accesses inside the contract still has
//! to answer rightly.
//!
//! The shapes differ across the family on purpose, and the smallest ones need the guard
//! as much as the largest. An array of the 4-and-4 shape of `u32` holds fewer values than
//! one block, and the 64-byte start obliges its caller to hand over whole blocks: the
//! answer of 8 values fills a quarter of its block, which is where a store that kept the
//! answer in two whole registers would reach the page beside it. The widest answer of the
//! family, the 512 `u64` of the 256-and-256 shape, fills one committed page exactly, so
//! every array of every function still stands at the end of a guard of its own.
//!
//! The last test is the control that shows the guard bites: it does what a listing wider
//! than its contract would do, and it is `#[ignore]`d because it is meant to die. Run it
//! with `cargo test --test merge_guard -- --ignored` to watch the process stop.

/// `at_the_edge` calls the CPU feature sets whose listings its target assembles: the
/// three x86 ones on x86-64, and `Neon` and `Sve2` on AArch64 Linux (design decision D23).
/// The guard of `sortnet_testkit::guard` lays its two pages at the size the kernel gives
/// a page, on either target.
#[cfg(any(sortnet_asm_x86, sortnet_asm_arm))]
mod at_the_edge {
    #![allow(unsafe_code, reason = "a page guard is an OS call, not a listing")]

    use sortnet_mlir::Aligned;
    use sortnet_testkit::guard::Pages;
    use sortnet_testkit::timing::SEED;
    use sortnet_testkit::{Element, Order, Rng, expected, sorted};

    /// The count of values of each of the three arrays of the control test's shape.
    const SMALL: usize = 4;
    /// The byte every guard of this file holds before a call. The checks read it back to
    /// tell a byte the listing left alone from a byte it wrote. A byte fill serves every
    /// element type: a typed fill of a float type cannot be compared with `T::same`, which
    /// is false for a NaN against itself. `crates/sort-functions/sortnet-mlir/tests/merge.rs` keeps the same
    /// canary.
    const FILL: u8 = 0xa5;

    /// The merge function of one CPU feature set: it reads the `HALF` values of each of
    /// the two arrays and writes the `LENGTH` merged values into `out`, `LENGTH` being
    /// twice `HALF`, which the line of the generated list states for both. All three
    /// arrays stand at a 64-byte boundary, as the method's type asks for.
    type Merge<T, const HALF: usize, const LENGTH: usize> =
        Box<dyn Fn(&Aligned<[T; HALF]>, &Aligned<[T; HALF]>, &mut Aligned<[T; LENGTH]>)>;

    /// `run` calls one merge function of every CPU feature set that this processor runs,
    /// on two sorted arrays drawn from the one seeded generator of rule 12. Each of the
    /// three arrays stands at the end of a guard of its own, so a listing that reaches a
    /// byte beside its block dies on the page beyond. The answer has to hold the reference
    /// sort of the values laid end to end, neither of the two arrays the function reads
    /// may change, and the bytes of the page before the answer block have to hold still
    /// the value the guard filled them with. A function of no feature set this processor
    /// has is reported and passes: its listing needs a CPU that only another machine has.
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
    /// function that this processor runs, each holding the `$method` merge. The generated
    /// list names those feature sets, so an unknown one is a compile error, and a test of
    /// `xtask` checks that list against the catalog. The table of
    /// `sortnet_testkit::offer_at` names the token of each word, and an instruction set
    /// offers its methods on its own target alone (`docs/design-rules.md` rule 10).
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

    /// The control that shows the guard of this file bites: what a listing wider than its
    /// contract would do, a store of a whole block at the byte after the block of its
    /// answer, is done here by hand, and the run dies on the page nobody committed. It is
    /// `#[ignore]`d because it is meant to die; `cargo test --test merge_guard --
    /// --ignored` shows the access fault that the tests above are built to avoid.
    #[test]
    #[ignore = "writes past the last committed byte on purpose, which stops the process"]
    fn a_store_wider_than_the_answer_reaches_the_guard_page() {
        let mut answers = Pages::reserve();
        answers.fill(FILL);
        answers.at_the_end::<Aligned<[u32; SMALL * 2]>>().0.fill(0);
        let end = answers.writable_end();
        // The wider store of a listing that kept its answer in a register it did not
        // need: a whole block at the first byte beside the block of its answer.
        let block = [0_u32; 16];
        // SAFETY: the point of this test is the access beyond the answer, which is the
        // guard page; the check is that the process does not come back from it.
        unsafe {
            std::ptr::copy_nonoverlapping(block.as_ptr(), end as *mut u32, block.len());
        }
        unreachable!("a store beside the block of an answer came back from the guard page");
    }
}
