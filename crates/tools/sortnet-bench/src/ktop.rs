//! Which code finds the 8 largest of 10,000 values fastest, in any order.
//!
//! Two schemes of `docs/research-ktop.md` are timed here, against three
//! baselines that are the fastest known code for the job:
//!
//! - `network-stream` applies the selection network of
//!   `cargo xtask network select --registers R --lanes L --top 8` round after round.
//!   That network moves the 8 largest of its 512 inputs onto channels 504 to
//!   511. A round keeps those 8 channels and fills the other 504 with the next
//!   504 values, so the 8 largest of every value read so far stay on the kept
//!   channels. The 8 largest of all values are always among the kept 8 and the
//!   values not yet read, which is why the last round answers. The last round
//!   fills the channels it has no values for with the smallest value of the
//!   type, so a round is 20 in all: `1 + ceil((10000 - 512) / 504)`.
//! - `network-stream-tail` is that stream with a listing that stores the 8 kept
//!   channels alone. The other 504 positions hold what the caller wrote there, so
//!   a round no longer writes them back, and the pass leaves the smaller half of
//!   a join round where it is (design decision D26).
//! - `survivors-per-lane` keeps, in 8 registers, the 8 largest values of each
//!   lane of the input, in ascending order. Every new register of values is
//!   inserted into those 8 with minimums and maximums, 15 of them: 15 per 16
//!   values of `u32` and 15 per 8 values of `u64`. At the end the answer is
//!   selected from the 8 x L survivors with the generated sort of that many
//!   values.
//!
//! The `<n>-set` rows share the input between that many independent groups of
//! survivor registers, merged at the end. One group makes every insert wait for
//! the one before it, because all eight registers carry a value from one insert
//! into the next; more groups give the processor independent work to overlap.
//!
//! The `survivors-blocked` rows take the input 8 registers at a time instead of
//! one. The block is ordered lane by lane by the 19 compare-exchanges of
//! `data/sort-008.txt`, and one merge of two sorted lists then joins it with
//! the survivors: 70 instructions per 8 registers, where the plain scheme needs
//! 120 for the same 8. It is the same merge the selection network is built
//! from, so the block sort is the only part the scheme adds.
//!
//! The rows whose implementation is not named above answer with positions
//! instead of values, which is the argselect of the question: the answer is 8
//! positions in the input, and the 8 values follow from them. Three schemes
//! carry the positions.
//!
//! - `carried-indices` runs the blocked survivor scheme with one position
//!   register beside every value register. A compare of two value registers
//!   becomes a compare into a mask register and masked blends of the two values
//!   and the two positions, so a value and its position always move together.
//!   At the end the generated sort orders the survivors, and the positions of
//!   the 8 largest are gathered out of them.
//! - `packed-u64-key` turns every `u32` value into the `u64` that holds the
//!   value in its high half and the position in its low half, and runs the
//!   blocked scheme of `u64` on those. The position breaks every tie between
//!   equal values, so the 8 survivors name 8 distinct positions.
//! - `two-pass` runs the blocked scheme for values alone, and then makes one
//!   more pass over the input. That pass compares every register of values with
//!   the smallest of the 8 and compresses the positions that pass into the
//!   answer, so one register costs two compares and two storing compresses.
//!   `two-pass-scalar` is the same second pass written as a loop over values.
//!
//! The `xss-argselect` row is Intel's argselect, reached through the two
//! wrappers appended to `cpp/xss.cpp`, and `rust-argselect` is Rust's
//! `select_nth_unstable_by_key` over the positions `0..10000` keyed by value.
//! Both permute an array of positions they first have to build, so that build
//! is timed with them.
//!
//! Every row is checked on two inputs before it is timed: values drawn from
//! the whole range, and values drawn modulo 16. The second has many equal
//! values, so ties decide which positions answer. The answer must be the 8
//! largest of a sorted copy as a multiset, and a row that answers with
//! positions must also give 8 distinct positions below 10,000 whose values are
//! those 8. Every row is then timed on the random input, with the method of
//! design decision D9: a call takes all 10,000 values, one repetition times many
//! independent calls one after the other, and the row keeps the fastest of its
//! repetitions.
//!
//! Arguments:
//!
//! - `--filter REGEX` times only the rows whose implementation name matches
//!   `REGEX`, a case-insensitive regular expression.
//! - `--repetitions N` times each row N independent times. The repetitions are
//!   the samples of the row.
//! - `--seed N` draws the random input of the checks from the seed `N`, a decimal number
//!   or a hexadecimal one that starts with `0x`. A run without the option draws from
//!   `SEED`, so two runs of one command check the same input. The arrays a row times
//!   always start at `SEED`, so two builds of one row time the same input.
//!
//! Every kernel here is code for x86-64 with AVX-512: the two listings of the
//! selection network, the intrinsics kernels, and the AVX-512 build of
//! x86-simd-sort. On another architecture none of it compiles, so the gate in
//! `bin/ktop.rs` compiles this module only where the x86-64 listings of Windows
//! assemble, and the fallback `main` there is what `cargo build --package
//! sortnet-bench` builds elsewhere.

use std::process::ExitCode;

use sortnet_mlir::{Aligned, Avx512};
use sortnet_testkit::timing::{self, REPETITIONS};
use sortnet_testkit::{Element, End, Rng, keeps, kept};
use std::hint::black_box;

/// The `--filter` and `--repetitions` loop, the pattern that reads a row name, and
/// the words of a run whose line does not parse, which every program of this crate
/// includes beside its own. The rows of this program are AVX-512 code, so elsewhere
/// there is no run to parse a line for.
#[path = "args.rs"]
mod args;

/// The values one call takes.
const VALUES: usize = 10_000;
/// The values one call answers with.
const TOP: usize = 8;
/// The positions of one round of the selection network: 32 registers of 16
/// lanes for `u32`, 64 registers of 8 lanes for `u64`.
const ROUND: usize = 512;
/// The positions one round takes fresh from the input. The kept channels stay
/// where the round before left them.
const FRESH: usize = ROUND - TOP;

/// The columns this program prints.
const HEADER: &str = "element,implementation,min_ns,median_ns";

/// The input a row is checked on.
#[derive(Clone, Copy)]
enum Input {
    /// Values drawn from the whole range of the type.
    Random,
    /// Values drawn modulo 16, so that equal values are common.
    Tied,
}

impl Input {
    /// `name` is the words the check line prints for this input.
    fn name(self) -> &'static str {
        match self {
            Self::Random => "random values",
            Self::Tied => "values modulo 16",
        }
    }
}

/// An element type that can draw the check input of many equal values, where
/// the ties decide which positions answer. Only the two types this program
/// times need it.
trait Ties: Element {
    /// `tied` draws one of the values `0..16`.
    fn tied(rng: &mut Rng) -> Self;
}

impl Ties for u32 {
    fn tied(rng: &mut Rng) -> Self {
        <u32 as Element>::random(rng) % 16
    }
}

impl Ties for u64 {
    fn tied(rng: &mut Rng) -> Self {
        <u64 as Element>::random(rng) % 16
    }
}

/// The rows of the `u32` table, in the order they are timed.
const U32_ROWS: &[(&str, kernels::Kernel<u32>)] = &[
    ("network-stream", kernels::stream_u32),
    ("network-stream-tail", kernels::stream_tail_u32),
    ("survivors-per-lane-1-set", kernels::survivors_u32_1),
    ("survivors-per-lane-2-sets", kernels::survivors_u32_2),
    ("survivors-per-lane-4-sets", kernels::survivors_u32_4),
    ("survivors-blocked-1-set", kernels::blocked_u32_1),
    ("survivors-blocked-4-sets", kernels::blocked_u32_4),
    ("rust-select_nth_unstable", kernels::rust_select_u32),
    ("xss-qselect", kernels::qselect_u32),
    ("xss-partial_qsort", kernels::partial_qsort_u32),
];

/// The rows of the `u64` table, in the order they are timed.
const U64_ROWS: &[(&str, kernels::Kernel<u64>)] = &[
    ("network-stream", kernels::stream_u64),
    ("network-stream-tail", kernels::stream_tail_u64),
    ("survivors-per-lane-1-set", kernels::survivors_u64_1),
    ("survivors-per-lane-2-sets", kernels::survivors_u64_2),
    ("survivors-per-lane-4-sets", kernels::survivors_u64_4),
    ("survivors-blocked-1-set", kernels::blocked_u64_1),
    ("survivors-blocked-4-sets", kernels::blocked_u64_4),
    ("rust-select_nth_unstable", kernels::rust_select_u64),
    ("xss-qselect", kernels::qselect_u64),
    ("xss-partial_qsort", kernels::partial_qsort_u64),
];

/// The rows of the `u32` table that answer with positions, in the order they
/// are timed.
const U32_POSITION_ROWS: &[(&str, kernels::PositionKernel<u32>)] = &[
    ("carried-indices-1-set", kernels::carried_u32_1),
    ("carried-indices-4-sets", kernels::carried_u32_4),
    ("packed-u64-key-1-set", kernels::packed_u32_1),
    ("packed-u64-key-4-sets", kernels::packed_u32_4),
    ("two-pass-1-set", kernels::two_pass_u32_1),
    ("two-pass-4-sets", kernels::two_pass_u32_4),
    ("two-pass-scalar", kernels::two_pass_scalar_u32),
    ("rust-argselect", kernels::rust_argselect_u32),
    ("xss-argselect", kernels::argselect_u32),
];

/// The rows of the `u64` table that answer with positions. A `u64` value has
/// no half left for a position, so there is no packed row.
const U64_POSITION_ROWS: &[(&str, kernels::PositionKernel<u64>)] = &[
    ("carried-indices-1-set", kernels::carried_u64_1),
    ("carried-indices-4-sets", kernels::carried_u64_4),
    ("two-pass-1-set", kernels::two_pass_u64_1),
    ("two-pass-4-sets", kernels::two_pass_u64_4),
    ("two-pass-scalar", kernels::two_pass_scalar_u64),
    ("rust-argselect", kernels::rust_argselect_u64),
    ("xss-argselect", kernels::argselect_u64),
];

/// One element type's rows, in the order they are timed: the element name each
/// row prints, the rows whose kernel answers with the 8 largest values, and the
/// rows whose kernel answers with the positions of them.
struct Table<'a, T: Ties> {
    element: &'static str,
    values: &'a [(&'static str, kernels::Kernel<T>)],
    positions: &'a [(&'static str, kernels::PositionKernel<T>)],
}

/// The settings of a run and its random generator.
struct Ktop {
    /// The `--filter` pattern and the `--repetitions` count, read from the command
    /// line by the module every program of this crate shares.
    args: args::Args,
    rng: Rng,
}

impl Ktop {
    /// `input` draws the values of one call for the check of a row.
    fn input<T: Ties>(&mut self, kind: Input) -> Box<[T; VALUES]> {
        let rng = &mut self.rng;
        Box::new(std::array::from_fn(|_| match kind {
            Input::Random => T::ordinary(rng),
            Input::Tied => T::tied(rng),
        }))
    }

    /// `row` checks that `kernel` answers with the 8 largest of a sorted copy,
    /// as a multiset, and then times it. The time of a wrong answer means
    /// nothing, so a kernel that fails the check stops the run.
    fn row<T: Ties>(
        &mut self,
        token: Avx512,
        element: &str,
        implementation: &str,
        kernel: kernels::Kernel<T>,
    ) {
        for kind in [Input::Random, Input::Tied] {
            let input = self.input::<T>(kind);
            let wanted = kept::<T, TOP>(&input[..], End::Largest);
            let mut copy = Box::new(*input);
            drop(input);
            let found = kernels::call(token, kernel, &mut copy);
            drop(copy);
            if !keeps(&found, &wanted) {
                panic!(
                    "{implementation} does not find the {TOP} largest {element} values on {}: \
                     {found:?} against {wanted:?}",
                    kind.name()
                );
            }
            eprintln!("check {element} {implementation} {}: ok", kind.name());
        }
        let kernel = |values: &mut Aligned<[T; VALUES]>| {
            let answer = kernels::call(token, kernel, &mut values.0);
            black_box(answer);
        };
        self.timed(element, implementation, kernel);
    }

    /// `position_row` checks that `kernel` answers with the positions of the 8
    /// largest values, and then times it. The positions must be distinct and
    /// below the length of the input, and their values must be the 8 largest as
    /// a multiset. A kernel that fails the check stops the run.
    fn position_row<T: Ties>(
        &mut self,
        token: Avx512,
        element: &str,
        implementation: &str,
        kernel: kernels::PositionKernel<T>,
    ) {
        let mut scratch = kernels::Scratch::default();
        for kind in [Input::Random, Input::Tied] {
            let mut input = self.input::<T>(kind);
            let wanted = kept::<T, TOP>(&input[..], End::Largest);
            let found = kernels::call_positions(token, kernel, &mut input, &mut scratch);
            for (seen, &position) in found.iter().enumerate() {
                if position >= VALUES || found[..seen].contains(&position) {
                    panic!(
                        "{implementation} does not answer with {TOP} distinct positions below \
                         {VALUES} on {}: {found:?}",
                        kind.name()
                    );
                }
            }
            let got: [T; TOP] = std::array::from_fn(|slot| input[found[slot]]);
            if !keeps(&got, &wanted) {
                panic!(
                    "{implementation} does not find the {TOP} largest {element} values on {}: \
                     {found:?} against {wanted:?}",
                    kind.name()
                );
            }
            eprintln!("check {element} {implementation} {}: ok", kind.name());
        }
        let kernel = |values: &mut Aligned<[T; VALUES]>| {
            let answer = kernels::call_positions(token, kernel, &mut values.0, &mut scratch);
            black_box(answer);
        };
        self.timed(element, implementation, kernel);
    }

    /// `walk` times every row of `table` that the filter keeps, in the order of
    /// the table, so that the rows keep their order in the output. A table holds
    /// both kinds of answer, because the two tables of an element type are walked
    /// one after the other.
    fn walk<T: Ties>(&mut self, token: Avx512, table: &Table<T>) {
        for (name, kernel) in table.values {
            if self.args.selects(name) {
                self.row(token, table.element, name, *kernel);
            }
        }
        for (name, kernel) in table.positions {
            if self.args.selects(name) {
                self.position_row(token, table.element, name, *kernel);
            }
        }
    }

    /// `timed` times the code of one row over the 10,000 values of one call
    /// and prints the row: its fastest repetition and its middle one, with the
    /// method of design decision D9. `call` runs one call and keeps its answer. It
    /// may hold the scratch array of the row, which is built once and handed to
    /// every call, so the zeroing of that array is not part of what is timed.
    fn timed<T: Ties>(
        &mut self,
        element: &str,
        implementation: &str,
        mut call: impl FnMut(&mut Aligned<[T; VALUES]>),
    ) {
        let empty = Aligned([T::zero_one(false); VALUES]);
        let repetitions = self.args.repetitions;
        let mut fill = |values: &mut Aligned<[T; VALUES]>, rng: &mut Rng| {
            values.0 = std::array::from_fn(|_| T::random(rng));
        };
        let mut times = timing::throughput(repetitions, empty, &mut fill, &mut call);
        let report = timing::report(&mut times, &format!("{element} {implementation}"), "");
        println!(
            "{element},{implementation},{:.3},{:.3}",
            report.fastest, report.middle
        );
    }
}

/// The run of the program: the rows of the two element types.
pub(super) fn start() -> ExitCode {
    let parsed = match args::Args::parse(std::env::args().skip(1), REPETITIONS) {
        Ok(settings) => settings,
        Err(problem) => return usage(&problem),
    };
    let seed = parsed.seed;
    let mut ktop = Ktop {
        args: parsed,
        rng: Rng::new(seed),
    };
    // Every kernel is AVX-512 code, the network listings as much as the
    // intrinsics kernels, so the run needs the token of rule 10 once here.
    let Some(token) = Avx512::detect() else {
        return usage("this program needs a processor with AVX-512");
    };
    println!("{HEADER}");
    // The two element types give the rows two different kernel types, so the two
    // tables cannot stand in one array; `walk` holds the one step they share.
    ktop.walk(
        token,
        &Table {
            element: "u32",
            values: U32_ROWS,
            positions: U32_POSITION_ROWS,
        },
    );
    ktop.walk(
        token,
        &Table {
            element: "u64",
            values: U64_ROWS,
            positions: U64_POSITION_ROWS,
        },
    );
    ExitCode::SUCCESS
}

fn usage(problem: &str) -> ExitCode {
    args::usage(
        problem,
        "sortnet-bench ktop",
        "ktop [--filter REGEX] [--repetitions N] [--seed N]",
    )
}

/// `sort_008!` writes the 19 compare-exchanges of `data/sort-008.txt`, the
/// optimal network of 8 inputs, in the order of the file: 19 exchanges in 6
/// layers, the minimum to the lower slot. `$exchange(block, lower, higher)` puts
/// the smaller of the two slots below the larger, and the optional
/// `$positions` is there for the kernel whose exchange moves the positions with
/// their values. The two block kernels of `mod kernels` call it, and the test at
/// the end of the file hands it a collector and pins the list against the file,
/// so a kernel cannot drift from the network its comment claims.
macro_rules! sort_008 {
    ($exchange:expr, $block:expr $(, $positions:expr)? ) => {
        $exchange($block, $($positions,)? 0, 2);
        $exchange($block, $($positions,)? 1, 3);
        $exchange($block, $($positions,)? 4, 6);
        $exchange($block, $($positions,)? 5, 7);
        $exchange($block, $($positions,)? 0, 4);
        $exchange($block, $($positions,)? 1, 5);
        $exchange($block, $($positions,)? 2, 6);
        $exchange($block, $($positions,)? 3, 7);
        $exchange($block, $($positions,)? 0, 1);
        $exchange($block, $($positions,)? 2, 3);
        $exchange($block, $($positions,)? 4, 5);
        $exchange($block, $($positions,)? 6, 7);
        $exchange($block, $($positions,)? 2, 4);
        $exchange($block, $($positions,)? 3, 5);
        $exchange($block, $($positions,)? 1, 4);
        $exchange($block, $($positions,)? 3, 6);
        $exchange($block, $($positions,)? 1, 2);
        $exchange($block, $($positions,)? 3, 4);
        $exchange($block, $($positions,)? 5, 6);
    };
}

/// The code this program times: the lowered selection network, the AVX-512
/// kernels of the two schemes, the wrappers of x86-simd-sort and Rust's select.
/// It is the one module of this program that uses unsafe code, and the only
/// place its `extern` declarations sit (`docs/design-rules.md` rule 10).
///
/// The four listings of the selection network come from `cargo xtask gen`,
/// which writes them into `generated/ktop/`. Their symbols carry the version
/// of the workspace, as every generated listing does.
#[allow(unsafe_code)]
mod kernels {
    use std::arch::x86_64::{
        __m512i, _mm512_add_epi32, _mm512_add_epi64, _mm512_cmpeq_epu32_mask,
        _mm512_cmpeq_epu64_mask, _mm512_cmpgt_epu32_mask, _mm512_cmpgt_epu64_mask,
        _mm512_loadu_si512, _mm512_mask_blend_epi32, _mm512_mask_blend_epi64,
        _mm512_mask_compressstoreu_epi32, _mm512_mask_compressstoreu_epi64, _mm512_max_epu32,
        _mm512_max_epu64, _mm512_min_epu32, _mm512_min_epu64, _mm512_or_si512, _mm512_set1_epi32,
        _mm512_set1_epi64, _mm512_setr_epi32, _mm512_setr_epi64, _mm512_setzero_si512,
        _mm512_storeu_si512, _mm512_unpackhi_epi32, _mm512_unpacklo_epi32,
    };

    use sortnet_mlir::{Aligned, Avx512};
    use sortnet_testkit::Element;

    use super::{FRESH, ROUND, TOP, VALUES};

    /// One timed kernel: it takes the 10,000 values of one call and answers
    /// with its 8 largest. `token` proves that the processor runs the code.
    pub(super) type Kernel<T> = unsafe fn(Avx512, &mut [T; VALUES]) -> [T; TOP];

    /// One timed kernel that answers with positions: it takes the 10,000 values
    /// of one call and answers with the positions of its 8 largest, in any
    /// order. `token` proves that the processor runs the code. `scratch` holds
    /// the array a kernel builds before it selects, which the row of the table
    /// built once so that its zeroing is not part of the timed call.
    pub(super) type PositionKernel<T> =
        unsafe fn(Avx512, &mut [T; VALUES], &mut Scratch) -> [usize; TOP];

    /// The array a kernel of the table writes before it selects, which one row
    /// of the table builds once and hands to every timed call. A kernel that
    /// needs no array leaves it alone.
    pub(super) struct Scratch {
        /// The `u32` values with their positions packed into `u64`.
        pub(super) packed: Box<Aligned<[u64; VALUES]>>,
        /// The positions `0..VALUES` that Intel's argselect permutes.
        pub(super) positions: Box<[usize; VALUES]>,
    }

    impl Default for Scratch {
        fn default() -> Self {
            Self {
                packed: Box::new(Aligned([0_u64; VALUES])),
                positions: Box::new([0_usize; VALUES]),
            }
        }
    }

    // The listings of the study and the symbols inside them, written by
    // `cargo xtask gen` beside the listings themselves, in `generated/ktop/`. The
    // run names each listing and the version tag of its symbol, so this program
    // names neither: the next release renames the symbols and this file stands.
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../generated/ktop/bindings.rs"
    ));

    unsafe extern "C" {
        /// Intel's quickselect, which leaves the value that belongs at index
        /// `k` there, with the smaller values before it.
        fn xss_qselect_u32(values: *mut u32, size: usize, k: usize);
        /// Intel's quickselect of `u64`.
        fn xss_qselect_u64(values: *mut u64, size: usize, k: usize);
        /// Intel's partial sort, which puts the `k` largest values in front.
        fn xss_partial_qsort_u32(values: *mut u32, size: usize, k: usize);
        /// Intel's partial sort of `u64`.
        fn xss_partial_qsort_u64(values: *mut u64, size: usize, k: usize);
        /// Intel's argselect, which writes the positions of the values that
        /// belong at or after index `k` of `values` into `arg`, having filled
        /// `arg` with the positions `0..size` first.
        fn xss_argselect_u32(values: *const u32, arg: *mut usize, size: usize, k: usize);
        /// Intel's argselect of `u64`.
        fn xss_argselect_u64(values: *const u64, arg: *mut usize, size: usize, k: usize);
    }

    /// `call` runs one kernel over the values of one call. It is the only place
    /// of this program that calls a kernel.
    pub(super) fn call<T: Element>(
        token: Avx512,
        kernel: Kernel<T>,
        values: &mut [T; VALUES],
    ) -> [T; TOP] {
        // SAFETY: every kernel of the table is AVX-512 code, and the token
        // proves that the processor has the feature set the listings and the
        // intrinsics were built for. The length of the array is part of its
        // type, so a kernel reads and writes exactly the values of one call.
        unsafe { kernel(token, values) }
    }

    /// `call_positions` runs one kernel that answers with positions over the
    /// values of one call. It is the only place of this program that calls such
    /// a kernel.
    pub(super) fn call_positions<T: Element>(
        token: Avx512,
        kernel: PositionKernel<T>,
        values: &mut [T; VALUES],
        scratch: &mut Scratch,
    ) -> [usize; TOP] {
        // SAFETY: as for `call`, the kernel is AVX-512 code that the token
        // proves, and it reads exactly the values of one call.
        unsafe { kernel(token, values, scratch) }
    }

    /// `stream` answers with the 8 largest values of `values`. It applies
    /// `network`, which runs the selection network over the 512 positions of
    /// `buffer`, round after round. Only the first [`FRESH`] positions of the
    /// buffer are written between rounds, so the kept channels keep their
    /// values from one round to the next. `least` is the smallest value of the
    /// type, which fills the channels the last round has no input for.
    fn stream<T: Copy>(
        values: &[T],
        network: unsafe extern "win64" fn(*mut T),
        least: T,
    ) -> [T; TOP] {
        let mut buffer = Aligned([least; ROUND]);
        buffer.0[..ROUND].copy_from_slice(&values[..ROUND]);
        // SAFETY: the buffer holds 512 values at a 64-byte boundary, which is
        // what the listing reads and writes with aligned moves.
        unsafe { network(buffer.0.as_mut_ptr()) };
        let mut read = ROUND;
        while read < values.len() {
            let fresh = (values.len() - read).min(FRESH);
            buffer.0[..fresh].copy_from_slice(&values[read..read + fresh]);
            buffer.0[fresh..FRESH].fill(least);
            // SAFETY: as in the first round, the buffer holds 512 values at a
            // 64-byte boundary.
            unsafe { network(buffer.0.as_mut_ptr()) };
            read += fresh;
        }
        let mut kept = [least; TOP];
        kept.copy_from_slice(&buffer.0[ROUND - TOP..]);
        kept
    }

    /// `stream_u32` answers with the 8 largest `u32` of `values`.
    pub(super) unsafe fn stream_u32(_: Avx512, values: &mut [u32; VALUES]) -> [u32; TOP] {
        stream(values, SELECT_512_K8_U32, u32::MIN)
    }

    /// `stream_u64` answers with the 8 largest `u64` of `values`.
    pub(super) unsafe fn stream_u64(_: Avx512, values: &mut [u64; VALUES]) -> [u64; TOP] {
        stream(values, SELECT_512_K8_U64, u64::MIN)
    }

    /// `stream_tail_u32` answers with the 8 largest `u32` of `values`, with the
    /// listing that writes the kept channels alone (design decision D26).
    pub(super) unsafe fn stream_tail_u32(_: Avx512, values: &mut [u32; VALUES]) -> [u32; TOP] {
        stream(values, SELECT_512_K8_TAIL_U32, u32::MIN)
    }

    /// `stream_tail_u64` answers with the 8 largest `u64` of `values`, with the
    /// listing that writes the kept channels alone (design decision D26).
    pub(super) unsafe fn stream_tail_u64(_: Avx512, values: &mut [u64; VALUES]) -> [u64; TOP] {
        stream(values, SELECT_512_K8_TAIL_U64, u64::MIN)
    }

    /// `rust_select_u32` answers with the 8 largest `u32` of `values`, which
    /// Rust's quickselect leaves behind the 9992nd value it placed.
    pub(super) unsafe fn rust_select_u32(_: Avx512, values: &mut [u32; VALUES]) -> [u32; TOP] {
        values.select_nth_unstable(VALUES - TOP);
        let mut answer = [0; TOP];
        answer.copy_from_slice(&values[VALUES - TOP..]);
        answer
    }

    /// `rust_select_u64` answers with the 8 largest `u64` of `values`.
    pub(super) unsafe fn rust_select_u64(_: Avx512, values: &mut [u64; VALUES]) -> [u64; TOP] {
        values.select_nth_unstable(VALUES - TOP);
        let mut answer = [0; TOP];
        answer.copy_from_slice(&values[VALUES - TOP..]);
        answer
    }

    /// `qselect_u32` answers with the 8 largest `u32` of `values` with Intel's
    /// AVX-512 quickselect, whose last 8 values they are. The token is unused:
    /// `build.rs` compiles `cpp/xss.cpp` for the AVX-512 feature set the token proves,
    /// and only the 16-bit types of that build need VBMI2, which these do not.
    pub(super) unsafe fn qselect_u32(_: Avx512, values: &mut [u32; VALUES]) -> [u32; TOP] {
        // SAFETY: the pointer and the length describe one live array, and the
        // token above proves the feature set the wrapper was compiled for.
        unsafe { xss_qselect_u32(values.as_mut_ptr(), VALUES, VALUES - TOP) };
        let mut answer = [0; TOP];
        answer.copy_from_slice(&values[VALUES - TOP..]);
        answer
    }

    /// `qselect_u64` answers with the 8 largest `u64` of `values`.
    pub(super) unsafe fn qselect_u64(_: Avx512, values: &mut [u64; VALUES]) -> [u64; TOP] {
        // SAFETY: the pointer and the length describe one live array, and the
        // token above proves the feature set the wrapper was compiled for.
        unsafe { xss_qselect_u64(values.as_mut_ptr(), VALUES, VALUES - TOP) };
        let mut answer = [0; TOP];
        answer.copy_from_slice(&values[VALUES - TOP..]);
        answer
    }

    /// `partial_qsort_u32` answers with the 8 largest `u32` of `values` with
    /// Intel's AVX-512 partial sort, which puts them in front of the array.
    pub(super) unsafe fn partial_qsort_u32(_: Avx512, values: &mut [u32; VALUES]) -> [u32; TOP] {
        // SAFETY: the pointer and the length describe one live array, and the
        // count it sorts into place is below the length.
        unsafe { xss_partial_qsort_u32(values.as_mut_ptr(), VALUES, TOP) };
        let mut answer = [0; TOP];
        answer.copy_from_slice(&values[..TOP]);
        answer
    }

    /// `partial_qsort_u64` answers with the 8 largest `u64` of `values`.
    pub(super) unsafe fn partial_qsort_u64(_: Avx512, values: &mut [u64; VALUES]) -> [u64; TOP] {
        // SAFETY: the pointer and the length describe one live array, and the
        // count it sorts into place is below the length.
        unsafe { xss_partial_qsort_u64(values.as_mut_ptr(), VALUES, TOP) };
        let mut answer = [0; TOP];
        answer.copy_from_slice(&values[..TOP]);
        answer
    }

    /// `survivor_kernel` writes the per-lane scheme for one element type at one
    /// group count.
    ///
    /// - `$name` is the kernel, `$ty` its element type and `$lanes` the lanes of
    ///   a register of that type.
    /// - `$sets` is how many independent groups of 8 survivor registers the
    ///   input is shared between.
    /// - `$min` and `$max` are the unsigned minimum and maximum of the type,
    ///   `$sort` the generated sort of `$survivors` values, which picks the
    ///   answer out of the survivors.
    /// - `$insert` and `$merge` name the two steps the kernel is made of.
    /// - `$blocked` is `true` to take the input in blocks of 8 registers, which
    ///   `$sort_block` names and orders before `$merge` joins it: 19 compares
    ///   and one merge, 70 instructions per 8 registers, against the 120 that
    ///   8 single inserts cost.
    /// - `$exchange` names the compare-exchange of one pair of the block sort.
    macro_rules! survivor_kernel {
        (
            $name:ident, $insert:ident, $merge:ident, $sort_block:ident, $exchange:ident,
            $ty:ident, $sets:expr, $lanes:expr, $blocked:expr,
            $min:ident, $max:ident, $sort:ident, $survivors:expr
        ) => {
            /// Keeps the 8 largest values of every lane of the input in `SETS`
            /// independent groups of 8 ascending registers, and selects the
            /// answer from the survivors of the merged groups.
            #[target_feature(enable = "avx512f")]
            pub(super) unsafe fn $name(token: Avx512, values: &mut [$ty; VALUES]) -> [$ty; TOP] {
                const SETS: usize = $sets;
                const LANES: usize = $lanes;
                const BLOCKED: bool = $blocked;
                const REGISTERS: usize = VALUES / LANES;
                // SAFETY: the token proves that the processor has AVX-512F,
                // which the intrinsics of this kernel and the generated sort it
                // ends with need, and `values` holds one whole call of values.
                unsafe {
                    let input = &*values;
                    // `lists[group * TOP + slot]`, the slot counting upwards
                    // from the smallest survivor of its group.
                    let mut lists = [_mm512_setzero_si512(); SETS * TOP];
                    let mut done = 0;
                    if BLOCKED {
                        while done + TOP * SETS <= REGISTERS {
                            for group in 0..SETS {
                                let mut block = [_mm512_setzero_si512(); TOP];
                                for slot in 0..TOP {
                                    let first = (done + group * TOP + slot) * LANES;
                                    block[slot] = _mm512_loadu_si512(
                                        input.as_ptr().add(first).cast::<__m512i>(),
                                    );
                                }
                                $sort_block(&mut block);
                                let held = &lists[group * TOP..group * TOP + TOP];
                                let joined = $merge(
                                    held.try_into().expect("a group holds TOP registers"),
                                    &block,
                                );
                                lists[group * TOP..group * TOP + TOP].copy_from_slice(&joined);
                            }
                            done += TOP * SETS;
                        }
                    }
                    while done + SETS <= REGISTERS {
                        for group in 0..SETS {
                            let first = (done + group) * LANES;
                            let loaded =
                                _mm512_loadu_si512(input.as_ptr().add(first).cast::<__m512i>());
                            let slot = &mut lists[group * TOP..group * TOP + TOP];
                            let slot = slot.try_into().expect("a group holds TOP registers");
                            $insert(slot, loaded);
                        }
                        done += SETS;
                    }
                    while done < REGISTERS {
                        let first = done * LANES;
                        let loaded =
                            _mm512_loadu_si512(input.as_ptr().add(first).cast::<__m512i>());
                        let group = done & (SETS - 1);
                        let slot = &mut lists[group * TOP..group * TOP + TOP];
                        let slot = slot.try_into().expect("a group holds TOP registers");
                        $insert(slot, loaded);
                        done += 1;
                    }

                    // The groups hold disjoint parts of the input, so joining
                    // two of them is one merge of the selection network.
                    let mut groups = SETS;
                    while groups > 1 {
                        for left in 0..groups / 2 {
                            let mut a = [_mm512_setzero_si512(); TOP];
                            let mut b = [_mm512_setzero_si512(); TOP];
                            let lower = left * 2 * TOP;
                            let higher = (left * 2 + 1) * TOP;
                            a.copy_from_slice(&lists[lower..lower + TOP]);
                            b.copy_from_slice(&lists[higher..higher + TOP]);
                            let joined = $merge(&a, &b);
                            lists[left * TOP..left * TOP + TOP].copy_from_slice(&joined);
                        }
                        groups /= 2;
                    }

                    // The survivors are 8 registers of one group: 8 x LANES
                    // values, whose 8 largest the generated sort of that many
                    // values picks out by ordering them all.
                    let mut survivors = Aligned([$ty::MIN; $survivors]);
                    for (lane, register) in survivors.0.chunks_mut(LANES).zip(lists) {
                        _mm512_storeu_si512(lane.as_mut_ptr().cast::<__m512i>(), register);
                    }
                    token.$sort(&mut survivors);
                    let mut kept = [$ty::MIN; TOP];
                    kept.copy_from_slice(&survivors.0[$survivors - TOP..]);
                    kept
                }
            }

            /// `insert` puts one register of values into the ascending list of
            /// a group. The cascade runs from the largest register down: each
            /// step takes the maximum into its register and passes the minimum
            /// down, and the minimum the last step would pass down is the 9th
            /// largest value, which is dropped. That is 8 maximums and 7
            /// minimums, 15 instructions per register of values.
            #[target_feature(enable = "avx512f")]
            unsafe fn $insert(list: &mut [__m512i; TOP], value: __m512i) {
                let mut carry = value;
                for slot in (0..TOP).rev() {
                    let held = list[slot];
                    let kept = $max(carry, held);
                    list[slot] = kept;
                    if slot > 0 {
                        carry = $min(carry, held);
                    }
                }
            }

            /// `merge` returns the `TOP` largest values of two ascending lists
            /// of `TOP`, ascending again, lane by lane: channel `i` of a list
            /// holds the `i`-th largest value of its lane.
            ///
            /// Channel `i` of the lower list and channel `TOP - 1 - i` of the
            /// higher one are compared, so the maxima are the larger half of
            /// the two lists. They form a bitonic sequence, which the three
            /// layers of stride 4, 2 and 1 sort, the minimum to the lower slot.
            #[target_feature(enable = "avx512f")]
            unsafe fn $merge(a: &[__m512i; TOP], b: &[__m512i; TOP]) -> [__m512i; TOP] {
                let mut joined = [_mm512_setzero_si512(); TOP];
                for slot in 0..TOP {
                    joined[slot] = $max(a[slot], b[TOP - 1 - slot]);
                }
                for stride in [TOP / 2, TOP / 4, 1] {
                    for slot in 0..TOP - stride {
                        if slot & stride != 0 {
                            continue;
                        }
                        let lower = joined[slot];
                        let higher = joined[slot + stride];
                        joined[slot] = $min(lower, higher);
                        joined[slot + stride] = $max(lower, higher);
                    }
                }
                joined
            }

            /// Orders one block of 8 registers of the input, lane by lane, so
            /// that the merge of the survivors can treat it as a second sorted
            /// list. The layers are those of `data/sort-008.txt`, the optimal
            /// network of 8 inputs: 19 compare-exchanges in 6 layers, the
            /// minimum to the lower slot.
            #[target_feature(enable = "avx512f")]
            unsafe fn $sort_block(block: &mut [__m512i; TOP]) {
                // SAFETY: the kernel that reaches this point runs with the
                // token that proves the processor, and `block` holds TOP
                // registers.
                unsafe {
                    sort_008!($exchange, block);
                }
            }

            /// Puts the smaller of the two slots of `block` below the larger,
            /// lane by lane.
            #[inline]
            #[target_feature(enable = "avx512f")]
            unsafe fn $exchange(block: &mut [__m512i; TOP], lower: usize, higher: usize) {
                let a = block[lower];
                let b = block[higher];
                block[lower] = $min(a, b);
                block[higher] = $max(a, b);
            }
        };
    }

    survivor_kernel!(
        survivors_u32_1,
        insert_u32_1,
        merge_u32_1,
        sort_block_u32_1,
        exchange_u32_1,
        u32,
        1,
        16,
        false,
        _mm512_min_epu32,
        _mm512_max_epu32,
        sort_u32_128_asc,
        128
    );
    survivor_kernel!(
        survivors_u32_2,
        insert_u32_2,
        merge_u32_2,
        sort_block_u32_2,
        exchange_u32_2,
        u32,
        2,
        16,
        false,
        _mm512_min_epu32,
        _mm512_max_epu32,
        sort_u32_128_asc,
        128
    );
    survivor_kernel!(
        survivors_u32_4,
        insert_u32_4,
        merge_u32_4,
        sort_block_u32_4,
        exchange_u32_4,
        u32,
        4,
        16,
        false,
        _mm512_min_epu32,
        _mm512_max_epu32,
        sort_u32_128_asc,
        128
    );
    survivor_kernel!(
        blocked_u32_1,
        insert_blocked_u32_1,
        merge_blocked_u32_1,
        sort_block_u32_b1,
        exchange_u32_b1,
        u32,
        1,
        16,
        true,
        _mm512_min_epu32,
        _mm512_max_epu32,
        sort_u32_128_asc,
        128
    );
    survivor_kernel!(
        blocked_u32_4,
        insert_blocked_u32_4,
        merge_blocked_u32_4,
        sort_block_u32_b4,
        exchange_u32_b4,
        u32,
        4,
        16,
        true,
        _mm512_min_epu32,
        _mm512_max_epu32,
        sort_u32_128_asc,
        128
    );
    survivor_kernel!(
        survivors_u64_1,
        insert_u64_1,
        merge_u64_1,
        sort_block_u64_1,
        exchange_u64_1,
        u64,
        1,
        8,
        false,
        _mm512_min_epu64,
        _mm512_max_epu64,
        sort_u64_64_asc,
        64
    );
    survivor_kernel!(
        survivors_u64_2,
        insert_u64_2,
        merge_u64_2,
        sort_block_u64_2,
        exchange_u64_2,
        u64,
        2,
        8,
        false,
        _mm512_min_epu64,
        _mm512_max_epu64,
        sort_u64_64_asc,
        64
    );
    survivor_kernel!(
        survivors_u64_4,
        insert_u64_4,
        merge_u64_4,
        sort_block_u64_4,
        exchange_u64_4,
        u64,
        4,
        8,
        false,
        _mm512_min_epu64,
        _mm512_max_epu64,
        sort_u64_64_asc,
        64
    );
    survivor_kernel!(
        blocked_u64_1,
        insert_blocked_u64_1,
        merge_blocked_u64_1,
        sort_block_u64_b1,
        exchange_u64_b1,
        u64,
        1,
        8,
        true,
        _mm512_min_epu64,
        _mm512_max_epu64,
        sort_u64_64_asc,
        64
    );
    survivor_kernel!(
        blocked_u64_4,
        insert_blocked_u64_4,
        merge_blocked_u64_4,
        sort_block_u64_b4,
        exchange_u64_b4,
        u64,
        4,
        8,
        true,
        _mm512_min_epu64,
        _mm512_max_epu64,
        sort_u64_64_asc,
        64
    );

    /// The lanes of one register of `u32`, so that adding the position of a
    /// register's first value gives the 16 positions of that register.
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn lanes_u32() -> __m512i {
        _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
    }

    /// The lanes of one register of `u64`, so that adding the position of a
    /// register's first value gives the 8 positions of that register.
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn lanes_u64() -> __m512i {
        _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7)
    }

    /// `collector` writes the position collector of one width, together with
    /// the two passes that use it.
    ///
    /// - `$name` is the collector and `$tag` the type of one of its positions,
    ///   which is as wide as the key. `$lanes` is the lanes of one register of
    ///   that width, and `$pointer` the element type the compressing store of
    ///   that width takes.
    /// - `$positions` and `$pairs` are the two passes: one over the values of a
    ///   call, and one over the survivors of the blocked scheme.
    /// - `$cmpgt`, `$cmpeq`, `$compress`, `$set1` and `$add` are the
    ///   instructions of that width, and `$lanesreg` gives the lanes of one
    ///   register as positions.
    macro_rules! collector {
        (
            $name:ident, $positions:ident, $pairs:ident, $ty:ident, $tag:ident,
            $lanes:expr, $pointer:ty, $cmpgt:path, $cmpeq:path, $compress:path,
            $set1:path, $add:path, $lanesreg:path
        ) => {
            /// `Collector` keeps the positions that a threshold of the 8 largest
            /// values selects: every position above it, and positions equal to
            /// it that fill what the ones above leave free.
            struct $name {
                /// The positions above the threshold. No call puts more than
                /// [`TOP`] of them here, because every value above the threshold
                /// is one of the 8 largest.
                above: [$tag; TOP + $lanes],
                /// The positions equal to the threshold. One register of lanes
                /// can land wholly in the room that is still free, so the buffer
                /// holds [`TOP`] of them plus the lanes of one register.
                equal: [$tag; TOP + $lanes],
                /// How many positions each of the two buffers holds.
                count_above: usize,
                count_equal: usize,
            }

            impl $name {
                /// `new` returns a collector that has collected nothing.
                fn new() -> Self {
                    Self {
                        above: [0; TOP + $lanes],
                        equal: [0; TOP + $lanes],
                        count_above: 0,
                        count_equal: 0,
                    }
                }

                /// `take` adds the positions of `tag` whose value passes the
                /// threshold: the ones `value` puts above it, and, while there is
                /// room left, the ones it puts equal to it.
                ///
                /// Each store sits at the count of its own buffer and is skipped
                /// once that buffer holds [`TOP`] positions, so a register of
                /// lanes can never be written past the end of a buffer.
                #[inline]
                #[target_feature(enable = "avx512f")]
                unsafe fn take(&mut self, value: __m512i, tag: __m512i, threshold: __m512i) {
                    if self.count_above < TOP {
                        let mask = $cmpgt(value, threshold);
                        // SAFETY: the store writes one position of `tag` per lane
                        // the mask selects. The count it sits at is below TOP and
                        // a register has `LANES` lanes, so the store stays within
                        // the buffer of TOP + LANES. The token of the kernel that
                        // reaches this point proves the processor.
                        unsafe {
                            $compress(
                                self.above
                                    .as_mut_ptr()
                                    .add(self.count_above)
                                    .cast::<$pointer>(),
                                mask,
                                tag,
                            );
                        }
                        self.count_above += mask.count_ones() as usize;
                    }
                    if self.count_equal < TOP {
                        let mask = $cmpeq(value, threshold);
                        // SAFETY: as for the positions above the threshold.
                        unsafe {
                            $compress(
                                self.equal
                                    .as_mut_ptr()
                                    .add(self.count_equal)
                                    .cast::<$pointer>(),
                                mask,
                                tag,
                            );
                        }
                        self.count_equal += mask.count_ones() as usize;
                    }
                }

                /// `answer` returns the [`TOP`] positions collected: the ones
                /// above the threshold, and enough of the ones equal to it.
                fn answer(&self) -> [usize; TOP] {
                    let above = self.count_above.min(TOP);
                    let mut answer = [0; TOP];
                    for (slot, &position) in answer[..above].iter_mut().zip(&self.above) {
                        *slot = position as usize;
                    }
                    for (slot, &position) in answer[above..].iter_mut().zip(&self.equal) {
                        *slot = position as usize;
                    }
                    answer
                }
            }

            /// One pass over the values of a call collects the positions of the
            /// 8 largest of `values`, where `least` is the smallest of those 8.
            #[target_feature(enable = "avx512f")]
            unsafe fn $positions(values: &[$ty; VALUES], least: $ty) -> [usize; TOP] {
                // SAFETY: the kernel that reaches this point runs with the token
                // that proves the processor, and `values` holds one whole call.
                unsafe {
                    let threshold = $set1(least as _);
                    let offsets = $lanesreg();
                    let mut collected = $name::new();
                    for register in 0..VALUES / $lanes {
                        let first = register * $lanes;
                        let value =
                            _mm512_loadu_si512(values.as_ptr().add(first).cast::<__m512i>());
                        let tag = $add(offsets, $set1(first as _));
                        collected.take(value, tag, threshold);
                    }
                    collected.answer()
                }
            }

            /// One pass over the survivors of the blocked scheme collects the
            /// positions of their 8 largest. `values` and `tags` hold the
            /// survivors register by register, and `least` is the smallest of the
            /// 8 largest values.
            #[target_feature(enable = "avx512f")]
            unsafe fn $pairs(
                values: &[__m512i; TOP],
                tags: &[__m512i; TOP],
                least: $ty,
            ) -> [usize; TOP] {
                // SAFETY: the kernel that reaches this point runs with the token
                // that proves the processor.
                unsafe {
                    let threshold = $set1(least as _);
                    let mut collected = $name::new();
                    for register in 0..TOP {
                        collected.take(values[register], tags[register], threshold);
                    }
                    collected.answer()
                }
            }
        };
    }

    collector!(
        Collector32,
        collect_positions_u32,
        collect_pairs_u32,
        u32,
        u32,
        16,
        i32,
        _mm512_cmpgt_epu32_mask,
        _mm512_cmpeq_epu32_mask,
        _mm512_mask_compressstoreu_epi32,
        _mm512_set1_epi32,
        _mm512_add_epi32,
        lanes_u32
    );
    collector!(
        Collector64,
        collect_positions_u64,
        collect_pairs_u64,
        u64,
        u64,
        8,
        i64,
        _mm512_cmpgt_epu64_mask,
        _mm512_cmpeq_epu64_mask,
        _mm512_mask_compressstoreu_epi64,
        _mm512_set1_epi64,
        _mm512_add_epi64,
        lanes_u64
    );

    /// `carried_kernel` writes the blocked survivor scheme with one position
    /// register beside every value register.
    ///
    /// - `$name` is the kernel, `$ty` its element type, and `$lanes` the lanes of
    ///   a register of that type. `$sets` is how many independent groups of 8
    ///   survivor registers the input is shared between, and `$survivors` how
    ///   many values those registers hold.
    /// - `$min`, `$max`, `$cmpgt`, `$blend`, `$add` and `$set1` are the
    ///   instructions of that width, `$lanesreg` gives the lanes of one register
    ///   as positions, and `$sort` is the generated sort that orders the
    ///   survivors.
    /// - `$insert`, `$merge`, `$sort_block` and `$exchange` name the steps the
    ///   kernel is made of, and `$collect` the pass that gathers the positions of
    ///   the 8 largest out of the survivors.
    macro_rules! carried_kernel {
        (
            $name:ident, $insert:ident, $merge:ident, $sort_block:ident, $exchange:ident,
            $collect:ident, $ty:ident, $sets:expr, $lanes:expr, $survivors:expr,
            $min:ident, $max:ident, $cmpgt:ident, $blend:ident, $add:ident, $set1:ident,
            $lanesreg:ident, $sort:ident
        ) => {
            /// Keeps the 8 largest values of every lane of the input, each with
            /// its position, in `SETS` independent groups of 8 ascending
            /// registers, and answers with the positions of the 8 largest of the
            /// survivors those groups leave.
            #[target_feature(enable = "avx512f")]
            pub(super) unsafe fn $name(
                token: Avx512,
                values: &mut [$ty; VALUES],
                _scratch: &mut Scratch,
            ) -> [usize; TOP] {
                const SETS: usize = $sets;
                const LANES: usize = $lanes;
                const REGISTERS: usize = VALUES / LANES;
                // SAFETY: the token proves that the processor has AVX-512F, which
                // the intrinsics of this kernel and the generated sort it ends
                // with need, and `values` holds one whole call of values.
                unsafe {
                    let input = &*values;
                    // `lists[group * TOP + slot]` holds one slot of one group,
                    // and `positions` the positions of exactly those values.
                    let mut lists = [_mm512_setzero_si512(); SETS * TOP];
                    let mut positions = [_mm512_setzero_si512(); SETS * TOP];
                    let offsets = $lanesreg();
                    let mut done = 0;
                    while done + TOP * SETS <= REGISTERS {
                        for group in 0..SETS {
                            let mut block = [_mm512_setzero_si512(); TOP];
                            let mut block_positions = [_mm512_setzero_si512(); TOP];
                            for slot in 0..TOP {
                                let first = (done + group * TOP + slot) * LANES;
                                block[slot] =
                                    _mm512_loadu_si512(input.as_ptr().add(first).cast::<__m512i>());
                                block_positions[slot] = $add(offsets, $set1(first as _));
                            }
                            $sort_block(&mut block, &mut block_positions);
                            let held = &lists[group * TOP..group * TOP + TOP];
                            let held_positions = &positions[group * TOP..group * TOP + TOP];
                            let (joined, joined_positions) = $merge(
                                held.try_into().expect("a group holds TOP registers"),
                                held_positions
                                    .try_into()
                                    .expect("a group holds TOP registers"),
                                &block,
                                &block_positions,
                            );
                            lists[group * TOP..group * TOP + TOP].copy_from_slice(&joined);
                            positions[group * TOP..group * TOP + TOP]
                                .copy_from_slice(&joined_positions);
                        }
                        done += TOP * SETS;
                    }
                    while done + SETS <= REGISTERS {
                        for group in 0..SETS {
                            let first = (done + group) * LANES;
                            let loaded =
                                _mm512_loadu_si512(input.as_ptr().add(first).cast::<__m512i>());
                            let tag = $add(offsets, $set1(first as _));
                            let slot = &mut lists[group * TOP..group * TOP + TOP];
                            let slot = slot.try_into().expect("a group holds TOP registers");
                            let held = &mut positions[group * TOP..group * TOP + TOP];
                            let held = held.try_into().expect("a group holds TOP registers");
                            $insert(slot, held, loaded, tag);
                        }
                        done += SETS;
                    }
                    while done < REGISTERS {
                        let first = done * LANES;
                        let loaded =
                            _mm512_loadu_si512(input.as_ptr().add(first).cast::<__m512i>());
                        let tag = $add(offsets, $set1(first as _));
                        let group = done & (SETS - 1);
                        let slot = &mut lists[group * TOP..group * TOP + TOP];
                        let slot = slot.try_into().expect("a group holds TOP registers");
                        let held = &mut positions[group * TOP..group * TOP + TOP];
                        let held = held.try_into().expect("a group holds TOP registers");
                        $insert(slot, held, loaded, tag);
                        done += 1;
                    }

                    // The groups hold disjoint parts of the input, so joining two
                    // of them is one merge.
                    let mut groups = SETS;
                    while groups > 1 {
                        for left in 0..groups / 2 {
                            let mut a = [_mm512_setzero_si512(); TOP];
                            let mut a_positions = [_mm512_setzero_si512(); TOP];
                            let mut b = [_mm512_setzero_si512(); TOP];
                            let mut b_positions = [_mm512_setzero_si512(); TOP];
                            let lower = left * 2 * TOP;
                            let higher = (left * 2 + 1) * TOP;
                            a.copy_from_slice(&lists[lower..lower + TOP]);
                            a_positions.copy_from_slice(&positions[lower..lower + TOP]);
                            b.copy_from_slice(&lists[higher..higher + TOP]);
                            b_positions.copy_from_slice(&positions[higher..higher + TOP]);
                            let (joined, joined_positions) =
                                $merge(&a, &a_positions, &b, &b_positions);
                            lists[left * TOP..left * TOP + TOP].copy_from_slice(&joined);
                            positions[left * TOP..left * TOP + TOP]
                                .copy_from_slice(&joined_positions);
                        }
                        groups /= 2;
                    }

                    // The survivors of the one group that is left are 8 registers
                    // of every lane. The generated sort orders them to find the 8
                    // largest values, and the positions of those are gathered out
                    // of the survivors as they were before the sort, so a value
                    // and its position stay together.
                    let mut survivors = Aligned([$ty::MIN; $survivors]);
                    for slot in 0..TOP {
                        _mm512_storeu_si512(
                            survivors.0[slot * LANES..].as_mut_ptr().cast::<__m512i>(),
                            lists[slot],
                        );
                    }
                    token.$sort(&mut survivors);
                    let least = survivors.0[$survivors - TOP];
                    $collect(
                        lists[..TOP]
                            .try_into()
                            .expect("a group holds TOP registers"),
                        positions[..TOP]
                            .try_into()
                            .expect("a group holds TOP registers"),
                        least,
                    )
                }
            }

            /// `insert` puts one register of values, and the positions of those
            /// values, into the ascending list of a group. The cascade runs from
            /// the largest register down: each step takes the maximum into its
            /// register and passes the minimum and its position down, and the
            /// minimum the last step would pass down is the 9th largest value,
            /// which is dropped with its position.
            #[target_feature(enable = "avx512f")]
            unsafe fn $insert(
                list: &mut [__m512i; TOP],
                positions: &mut [__m512i; TOP],
                value: __m512i,
                position: __m512i,
            ) {
                let mut carry = value;
                let mut carry_position = position;
                for slot in (0..TOP).rev() {
                    let held = list[slot];
                    let held_position = positions[slot];
                    let mask = $cmpgt(carry, held);
                    list[slot] = $max(carry, held);
                    positions[slot] = $blend(mask, held_position, carry_position);
                    if slot > 0 {
                        carry = $min(carry, held);
                        carry_position = $blend(mask, carry_position, held_position);
                    }
                }
            }

            /// `merge` returns the `TOP` largest values of two ascending lists of
            /// `TOP`, ascending again, and the positions of those values.
            ///
            /// Channel `i` of the lower list and channel `TOP - 1 - i` of the
            /// higher one are compared, so the maxima of the two form a bitonic
            /// sequence, which the three layers of stride 4, 2 and 1 sort, the
            /// minimum to the lower slot.
            #[target_feature(enable = "avx512f")]
            unsafe fn $merge(
                a: &[__m512i; TOP],
                a_positions: &[__m512i; TOP],
                b: &[__m512i; TOP],
                b_positions: &[__m512i; TOP],
            ) -> ([__m512i; TOP], [__m512i; TOP]) {
                let mut joined = [_mm512_setzero_si512(); TOP];
                let mut joined_positions = [_mm512_setzero_si512(); TOP];
                for slot in 0..TOP {
                    let other = TOP - 1 - slot;
                    let mask = $cmpgt(a[slot], b[other]);
                    joined[slot] = $max(a[slot], b[other]);
                    joined_positions[slot] = $blend(mask, b_positions[other], a_positions[slot]);
                }
                for stride in [TOP / 2, TOP / 4, 1] {
                    for slot in 0..TOP - stride {
                        if slot & stride != 0 {
                            continue;
                        }
                        // SAFETY: the kernel that reaches this point runs with
                        // the token that proves the processor, and both arrays
                        // hold TOP registers.
                        unsafe {
                            $exchange(&mut joined, &mut joined_positions, slot, slot + stride);
                        }
                    }
                }
                (joined, joined_positions)
            }

            /// Orders one block of 8 registers of the input, lane by lane, and
            /// moves the positions of the block with their values, so that the
            /// merge of the survivors can treat the block as a second sorted
            /// list. The layers are those of `data/sort-008.txt`, the optimal
            /// network of 8 inputs: 19 compare-exchanges in 6 layers, the
            /// minimum to the lower slot.
            #[target_feature(enable = "avx512f")]
            unsafe fn $sort_block(block: &mut [__m512i; TOP], positions: &mut [__m512i; TOP]) {
                // SAFETY: the kernel that reaches this point runs with the token
                // that proves the processor, and both arrays hold TOP registers.
                unsafe {
                    sort_008!($exchange, block, positions);
                }
            }

            /// Puts the smaller of the two slots of `block` below the larger,
            /// lane by lane, and moves the two positions with their values.
            #[inline]
            #[target_feature(enable = "avx512f")]
            unsafe fn $exchange(
                block: &mut [__m512i; TOP],
                positions: &mut [__m512i; TOP],
                lower: usize,
                higher: usize,
            ) {
                let a = block[lower];
                let b = block[higher];
                let lower_position = positions[lower];
                let higher_position = positions[higher];
                // Where `a` holds the larger value, that value and its position
                // belong to the upper slot, and `b` and its position to the lower
                // one. Equal values keep the positions they already have, which is
                // why one mask moves keys and indices the same way.
                let mask = $cmpgt(a, b);
                block[lower] = $min(a, b);
                block[higher] = $max(a, b);
                positions[lower] = $blend(mask, lower_position, higher_position);
                positions[higher] = $blend(mask, higher_position, lower_position);
            }
        };
    }

    carried_kernel!(
        carried_u32_1,
        insert_carried_u32_1,
        merge_carried_u32_1,
        sort_block_carried_u32_1,
        exchange_carried_u32_1,
        collect_pairs_u32,
        u32,
        1,
        16,
        128,
        _mm512_min_epu32,
        _mm512_max_epu32,
        _mm512_cmpgt_epu32_mask,
        _mm512_mask_blend_epi32,
        _mm512_add_epi32,
        _mm512_set1_epi32,
        lanes_u32,
        sort_u32_128_asc
    );
    carried_kernel!(
        carried_u32_4,
        insert_carried_u32_4,
        merge_carried_u32_4,
        sort_block_carried_u32_4,
        exchange_carried_u32_4,
        collect_pairs_u32,
        u32,
        4,
        16,
        128,
        _mm512_min_epu32,
        _mm512_max_epu32,
        _mm512_cmpgt_epu32_mask,
        _mm512_mask_blend_epi32,
        _mm512_add_epi32,
        _mm512_set1_epi32,
        lanes_u32,
        sort_u32_128_asc
    );
    carried_kernel!(
        carried_u64_1,
        insert_carried_u64_1,
        merge_carried_u64_1,
        sort_block_carried_u64_1,
        exchange_carried_u64_1,
        collect_pairs_u64,
        u64,
        1,
        8,
        64,
        _mm512_min_epu64,
        _mm512_max_epu64,
        _mm512_cmpgt_epu64_mask,
        _mm512_mask_blend_epi64,
        _mm512_add_epi64,
        _mm512_set1_epi64,
        lanes_u64,
        sort_u64_64_asc
    );
    carried_kernel!(
        carried_u64_4,
        insert_carried_u64_4,
        merge_carried_u64_4,
        sort_block_carried_u64_4,
        exchange_carried_u64_4,
        collect_pairs_u64,
        u64,
        4,
        8,
        64,
        _mm512_min_epu64,
        _mm512_max_epu64,
        _mm512_cmpgt_epu64_mask,
        _mm512_mask_blend_epi64,
        _mm512_add_epi64,
        _mm512_set1_epi64,
        lanes_u64,
        sort_u64_64_asc
    );

    /// `two_pass_u32_1` answers with the positions of the 8 largest `u32` of
    /// `values` in two passes. The blocked scheme finds the 8 largest values,
    /// and one more pass over the input collects their positions: every position
    /// whose value is larger than the smallest of the 8, then positions equal to
    /// it until there are 8.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn two_pass_u32_1(
        token: Avx512,
        values: &mut [u32; VALUES],
        _scratch: &mut Scratch,
    ) -> [usize; TOP] {
        // SAFETY: the token proves AVX-512F, which the blocked scheme and the
        // collect pass are built for, and `values` holds one whole call.
        unsafe {
            let kept = blocked_u32_1(token, values);
            // The 8 values the scheme returns are ascending, so the first is the
            // smallest of them.
            collect_positions_u32(&*values, kept[0])
        }
    }

    /// `two_pass_u32_4` is `two_pass_u32_1` with the four groups of survivor
    /// registers that make the fastest blocked row of the value schemes.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn two_pass_u32_4(
        token: Avx512,
        values: &mut [u32; VALUES],
        _scratch: &mut Scratch,
    ) -> [usize; TOP] {
        // SAFETY: as in `two_pass_u32_1`.
        unsafe {
            let kept = blocked_u32_4(token, values);
            collect_positions_u32(&*values, kept[0])
        }
    }

    /// `two_pass_u64_1` answers with the positions of the 8 largest `u64` of
    /// `values` in two passes.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn two_pass_u64_1(
        token: Avx512,
        values: &mut [u64; VALUES],
        _scratch: &mut Scratch,
    ) -> [usize; TOP] {
        // SAFETY: as in `two_pass_u32_1`.
        unsafe {
            let kept = blocked_u64_1(token, values);
            collect_positions_u64(&*values, kept[0])
        }
    }

    /// `two_pass_u64_4` is `two_pass_u64_1` with four groups of survivor
    /// registers.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn two_pass_u64_4(
        token: Avx512,
        values: &mut [u64; VALUES],
        _scratch: &mut Scratch,
    ) -> [usize; TOP] {
        // SAFETY: as in `two_pass_u32_1`.
        unsafe {
            let kept = blocked_u64_4(token, values);
            collect_positions_u64(&*values, kept[0])
        }
    }

    /// `two_pass_scalar_u32` is `two_pass_u32_1` with its second pass written as
    /// a loop over the values instead of a compressing store.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn two_pass_scalar_u32(
        token: Avx512,
        values: &mut [u32; VALUES],
        _scratch: &mut Scratch,
    ) -> [usize; TOP] {
        // SAFETY: as in `two_pass_u32_1`.
        unsafe {
            let kept = blocked_u32_1(token, values);
            collect_positions_scalar(&*values, kept[0])
        }
    }

    /// `two_pass_scalar_u64` is `two_pass_u64_1` with its second pass written as
    /// a loop over the values.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn two_pass_scalar_u64(
        token: Avx512,
        values: &mut [u64; VALUES],
        _scratch: &mut Scratch,
    ) -> [usize; TOP] {
        // SAFETY: as in `two_pass_u32_1`.
        unsafe {
            let kept = blocked_u64_1(token, values);
            collect_positions_scalar(&*values, kept[0])
        }
    }

    /// `collect_positions_scalar` is the collect pass as a loop over the values:
    /// it keeps the position of every value above `least`, and positions equal to
    /// `least` until there are [`TOP`] of both. It is the form a vector register
    /// of lanes compares against.
    fn collect_positions_scalar<T: Copy + PartialOrd>(
        values: &[T; VALUES],
        least: T,
    ) -> [usize; TOP] {
        let mut above = [0; TOP];
        let mut equal = [0; TOP];
        let mut count_above = 0;
        let mut count_equal = 0;
        for (position, &value) in values.iter().enumerate() {
            if count_above < TOP && value > least {
                above[count_above] = position;
                count_above += 1;
            } else if count_equal < TOP && value == least {
                equal[count_equal] = position;
                count_equal += 1;
            }
        }
        let kept = count_above.min(TOP);
        let mut answer = [0; TOP];
        answer[..kept].copy_from_slice(&above[..kept]);
        answer[kept..].copy_from_slice(&equal[..TOP - kept]);
        answer
    }

    /// `packed_u32_1` answers with the positions of the 8 largest `u32` of
    /// `values`. Every value becomes the `u64` that holds the value in its high
    /// half and the position of the value in its low half, and the blocked
    /// survivor scheme of `u64` runs on those. The low half breaks every tie
    /// between equal values, so the 8 values it keeps name 8 distinct positions.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn packed_u32_1(
        token: Avx512,
        values: &mut [u32; VALUES],
        scratch: &mut Scratch,
    ) -> [usize; TOP] {
        // SAFETY: the token proves AVX-512F, which the pack and the blocked
        // scheme are built for, and `values` holds one whole call of values. The
        // row's scratch is safe to reuse because `pack_u32` writes every entry of
        // it before the scheme reads one.
        unsafe {
            pack_u32(&*values, &mut scratch.packed.0);
            let kept = blocked_u64_1(token, &mut scratch.packed.0);
            let mut answer = [0; TOP];
            for (slot, &value) in kept.iter().enumerate() {
                answer[slot] = (value as u32) as usize;
            }
            answer
        }
    }

    /// `packed_u32_4` is `packed_u32_1` with the four groups of survivor
    /// registers.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn packed_u32_4(
        token: Avx512,
        values: &mut [u32; VALUES],
        scratch: &mut Scratch,
    ) -> [usize; TOP] {
        // SAFETY: as in `packed_u32_1`.
        unsafe {
            pack_u32(&*values, &mut scratch.packed.0);
            let kept = blocked_u64_4(token, &mut scratch.packed.0);
            let mut answer = [0; TOP];
            for (slot, &value) in kept.iter().enumerate() {
                answer[slot] = (value as u32) as usize;
            }
            answer
        }
    }

    /// `pack_u32` writes the `u64` that holds each value of `values` in its high
    /// half and its position in its low half. A register of `u32` becomes two
    /// registers of `u64`: the two that `unpacklo` and `unpackhi` take out of it,
    /// whose lanes are the values these two lists of positions name.
    #[target_feature(enable = "avx512f")]
    unsafe fn pack_u32(values: &[u32; VALUES], packed: &mut [u64; VALUES]) {
        let low = _mm512_setr_epi64(0, 1, 4, 5, 8, 9, 12, 13);
        let high = _mm512_setr_epi64(2, 3, 6, 7, 10, 11, 14, 15);
        let none = _mm512_setzero_si512();
        // SAFETY: the kernel that reaches this point runs with the token that
        // proves the processor, and every store stays inside `packed`, which
        // holds one whole call of packed values.
        unsafe {
            for register in 0..VALUES / 16 {
                let first = register * 16;
                let value = _mm512_loadu_si512(values.as_ptr().add(first).cast::<__m512i>());
                let base = _mm512_set1_epi64(first as i64);
                let lower = _mm512_unpacklo_epi32(none, value);
                let higher = _mm512_unpackhi_epi32(none, value);
                let lower = _mm512_or_si512(lower, _mm512_add_epi64(base, low));
                let higher = _mm512_or_si512(higher, _mm512_add_epi64(base, high));
                _mm512_storeu_si512(packed.as_mut_ptr().add(first).cast::<__m512i>(), lower);
                _mm512_storeu_si512(packed.as_mut_ptr().add(first + 8).cast::<__m512i>(), higher);
            }
        }
    }

    /// `rust_argselect_u32` answers with the positions of the 8 largest `u32` of
    /// `values` with Rust's quickselect over the positions `0..10000` keyed by
    /// value, whose tail then holds the 8.
    pub(super) unsafe fn rust_argselect_u32(
        _: Avx512,
        values: &mut [u32; VALUES],
        _scratch: &mut Scratch,
    ) -> [usize; TOP] {
        let mut positions: [usize; VALUES] = std::array::from_fn(|position| position);
        positions.select_nth_unstable_by_key(VALUES - TOP, |&position| values[position]);
        let mut answer = [0; TOP];
        answer.copy_from_slice(&positions[VALUES - TOP..]);
        answer
    }

    /// `rust_argselect_u64` answers with the positions of the 8 largest `u64` of
    /// `values`.
    pub(super) unsafe fn rust_argselect_u64(
        _: Avx512,
        values: &mut [u64; VALUES],
        _scratch: &mut Scratch,
    ) -> [usize; TOP] {
        let mut positions: [usize; VALUES] = std::array::from_fn(|position| position);
        positions.select_nth_unstable_by_key(VALUES - TOP, |&position| values[position]);
        let mut answer = [0; TOP];
        answer.copy_from_slice(&positions[VALUES - TOP..]);
        answer
    }

    /// `argselect_u32` answers with the positions of the 8 largest `u32` of
    /// `values` with Intel's AVX-512 argselect, whose array of positions holds
    /// them behind the 9992nd it places. The token is unused: `build.rs` compiles
    /// `cpp/xss.cpp` for the AVX-512 feature set the token proves.
    pub(super) unsafe fn argselect_u32(
        _: Avx512,
        values: &mut [u32; VALUES],
        scratch: &mut Scratch,
    ) -> [usize; TOP] {
        // SAFETY: the two pointers and the length describe one live array of
        // values and one live array of positions, and the token above proves the
        // feature set the wrapper was compiled for. The row's scratch needs no clearing
        // because the wrapper writes `arg[i] = i` over all of it first, which
        // `cpp/xss.cpp` says is part of what this row times.
        unsafe {
            xss_argselect_u32(
                values.as_ptr(),
                scratch.positions.as_mut_ptr(),
                VALUES,
                VALUES - TOP,
            )
        };
        let mut answer = [0; TOP];
        answer.copy_from_slice(&scratch.positions[VALUES - TOP..]);
        answer
    }

    /// `argselect_u64` answers with the positions of the 8 largest `u64` of
    /// `values`.
    pub(super) unsafe fn argselect_u64(
        _: Avx512,
        values: &mut [u64; VALUES],
        scratch: &mut Scratch,
    ) -> [usize; TOP] {
        // SAFETY: as in `argselect_u32`.
        unsafe {
            xss_argselect_u64(
                values.as_ptr(),
                scratch.positions.as_mut_ptr(),
                VALUES,
                VALUES - TOP,
            )
        };
        let mut answer = [0; TOP];
        answer.copy_from_slice(&scratch.positions[VALUES - TOP..]);
        answer
    }
}

/// The tests of this binary.
#[cfg(test)]
mod tests {
    use sortnet_testkit::data;

    use super::{U32_POSITION_ROWS, U32_ROWS, U64_POSITION_ROWS, U64_ROWS};

    /// The 19 compare-exchanges both block kernels run are those of
    /// `data/sort-008.txt`, in the order the file lists them. Both kernels say in
    /// their comment that they sort the optimal network of 8 inputs; the file is
    /// what says so, and `crates/tools/sortnet-network` is the only code that reads it.
    #[test]
    fn the_block_of_eight_is_the_network_of_sort_008() {
        let mut pairs = Vec::new();
        {
            let mut record = |_block: &mut (), lower: usize, higher: usize| {
                pairs.push((lower, higher));
            };
            let mut block = ();
            sort_008!(record, &mut block);
        }
        let wanted: Vec<(usize, usize)> = data::compares("sort-008.txt")
            .iter()
            .map(|pair| (usize::from(pair.lo()), usize::from(pair.hi())))
            .collect();
        assert_eq!(
            pairs.len(),
            wanted.len(),
            "one compare per line of the file"
        );
        assert_eq!(pairs, wanted, "the block is not data/sort-008.txt");
    }

    /// Every row of the four tables can be timed on its own by typing its own name
    /// into `--filter`, which the run reads as a regular expression. A name that
    /// holds a regular expression character need not match itself.
    #[test]
    fn every_row_name_selects_itself() {
        let mut names: Vec<&str> = Vec::new();
        names.extend(U32_ROWS.iter().map(|(name, _)| *name));
        names.extend(U64_ROWS.iter().map(|(name, _)| *name));
        names.extend(U32_POSITION_ROWS.iter().map(|(name, _)| *name));
        names.extend(U64_POSITION_ROWS.iter().map(|(name, _)| *name));
        assert_eq!(
            super::args::names_that_do_not_select_themselves(&names),
            Vec::<String>::new()
        );
    }
}
