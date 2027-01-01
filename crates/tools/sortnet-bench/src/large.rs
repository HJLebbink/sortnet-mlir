//! Times the block-and-merge sort of a large array: sort blocks with the
//! generated sorts, then merge the sorted runs. The question is how fast
//! networks sort 1,000 to 10,000 values against Rust's `sort_unstable` and
//! Intel's x86-simd-sort.
//!
//! Every scheme sorts blocks of 128, 256 or 512 values with the generated
//! AVX-512 sort of that size, then merges the sorted runs pairwise from the
//! bottom up until one run is left. Two merges are measured:
//!
//! - `branchless-merge`: the scalar merge of two runs, where each value is
//!   chosen by a compare and a conditional move, and each cursor moves by the
//!   compare, so the loop holds no data-dependent branch.
//! - `network-merge`: `window` values at a time, taken as the smallest
//!   `window` of the `2 * window` values that the two runs hold ahead of their
//!   cursors. The generated sort of `2 * window` values finds the values: a full
//!   sort takes the place of a merge network over the two sorted parts.
//!
//! A third row, `blocks-only`, times the block sort alone. The row is not a sort: the row
//! says what the blocks cost before any merge.
//!
//! The method is that of the benchmark program (design decision D9, see
//! `bench/README.md`), and the program checks every row against the reference sort before
//! the timing. `--help` lists the options, and `--filter` reads the name of a scheme.
//!
//! Every row here is code for x86-64 with AVX-512: the generated sorts of the
//! blocks and the candidates, and the AVX-512 build of x86-simd-sort. Another
//! architecture compiles none of that code, so `bin/large.rs` holds the one gate
//! naming the module, beside the fallback `main` for such an architecture.

use std::any::type_name;
use std::process::ExitCode;

use clap::Parser;

use sortnet_bench::args::Args;
use sortnet_bench::xss::{Xss, XssElement};
use sortnet_mlir::{Aligned, Avx512};
use sortnet_testkit::key::PaddingKey;
use sortnet_testkit::{Element, Order, Rng, agree, timing};

/// The default number of timed blocks of a row.
const REPETITIONS: usize = 31;

/// `Large` is the element type of the experiment, with the generated sorts the type needs.
trait Large:
    Element
    + Ord
    + PaddingKey
    + XssElement
    + BlockSort<32>
    + BlockSort<64>
    + BlockSort<128>
    + BlockSort<256>
    + BlockSort<512>
{
}
impl Large for u32 {}
impl Large for u64 {}

/// The generated ascending AVX-512 sort of `N` values of the implementing type. A row sorts
/// the blocks with one size and the candidates of a network merge, twice the window, with
/// another size.
trait BlockSort<const N: usize>: Sized {
    /// `sort_block` sorts the `N` values.
    fn sort_block(cpu: Avx512, values: &mut Aligned<[Self; N]>);
}

macro_rules! block_sorts {
    ($($ty:ty, $n:literal, $method:ident;)*) => {$(
        impl BlockSort<$n> for $ty {
            fn sort_block(cpu: Avx512, values: &mut Aligned<[Self; $n]>) {
                cpu.$method(values);
            }
        }
    )*};
}

block_sorts! {
    u32, 32, sort_u32_32_asc;
    u32, 64, sort_u32_64_asc;
    u32, 128, sort_u32_128_asc;
    u32, 256, sort_u32_256_asc;
    u32, 512, sort_u32_512_asc;
    u64, 32, sort_u64_32_asc;
    u64, 64, sort_u64_64_asc;
    u64, 128, sort_u64_128_asc;
    u64, 256, sort_u64_256_asc;
    u64, 512, sort_u64_512_asc;
}

/// `block` returns the `B` values as the aligned block the generated sort asks for.
/// `block` is the only function of the program that uses `unsafe` (`docs/design-rules.md`
/// rule 10).
#[allow(
    unsafe_code,
    reason = "the alignment of a part of an array is a fact that no type checks"
)]
fn block<T, const B: usize>(values: &mut [T; B]) -> &mut Aligned<[T; B]> {
    const {
        assert!(
            (B * size_of::<T>()).is_multiple_of(64),
            "a block fills whole 64-byte lines"
        );
    }
    assert!(
        values.as_ptr().addr().is_multiple_of(64),
        "a block does not start at a 64-byte boundary"
    );
    // SAFETY: `Aligned` is a `repr(C, align(64))` newtype of the array, so the two types have
    // the same layout, and the values start at a 64-byte boundary (`docs/design-rules.md` rule 3:
    // the alignment is part of the type that the generated sort receives).
    unsafe { &mut *values.as_mut_ptr().cast() }
}

/// The settings of a run and the tokens of the two vector codes.
struct Table {
    args: Args,
    cpu: Avx512,
    xss: Xss,
}

impl Table {
    /// `row` checks `sort` on one array of `SIZE` values, times `sort` and prints the row.
    /// `sort` takes an array of `CAP` places, of which the first `SIZE` hold the values, and a
    /// second array of that length to work in, and leaves runs of `run` sorted values. `row` is
    /// never inlined, so that the timing loop of each scheme compiles as a small function.
    #[inline(never)]
    fn row<T: Large, const SIZE: usize, const CAP: usize>(
        &self,
        (scheme, block, window): (&str, &str, &str),
        run: usize,
        sort: impl Fn(&mut [T], &mut [T]),
    ) {
        if !self.args.selects(scheme) {
            return;
        }
        let columns = format!("{},{SIZE},{scheme},{block},{window}", type_name::<T>());
        let mut scratch = Aligned([T::zero_one(false); CAP]);
        let mut sort = |values: &mut Aligned<[T; CAP]>| sort(&mut values.0, &mut scratch.0);
        let mut rng = Rng::new(self.args.seed);
        let mut draw = |values: &mut Aligned<[T; CAP]>, _: &mut Rng| {
            values.0[..SIZE].fill_with(|| T::random(&mut rng));
        };

        let mut values = Aligned([T::zero_one(false); CAP]);
        draw(&mut values, &mut Rng::new(0));
        let mut expected = values.0[..SIZE].to_vec();
        expected.chunks_mut(run).for_each(T::reference);
        sort(&mut values);
        assert!(
            agree(&values.0[..SIZE], &expected),
            "{columns} is not sorted (seed {:#X})",
            self.args.seed
        );

        let repetitions = self.args.repetitions;
        let mut times = timing::throughput(repetitions, values, &mut draw, &mut sort);
        let report = timing::report(&mut times, &columns, "");
        println!(
            "{columns},{:.3},{:.3},{:.4}",
            report.fastest,
            report.middle,
            report.fastest / SIZE as f64
        );
    }

    /// `rows` times the two baselines and every block size of both merges, for one element
    /// type at one array size. `CAP` is `SIZE` rounded up to whole blocks of 512 values.
    fn rows<T: Large, const SIZE: usize, const CAP: usize>(&self) {
        let whole = |scheme| (scheme, "-", "-");
        self.row::<T, SIZE, CAP>(whole("rust-sort_unstable"), SIZE, |values, _| {
            T::reference(&mut values[..SIZE]);
        });
        self.row::<T, SIZE, CAP>(whole("x86-simd-sort"), SIZE, |values, _| {
            T::sort(self.xss, &mut values[..SIZE]);
        });
        self.block_rows::<T, 128, SIZE, CAP>("128");
        self.block_rows::<T, 256, SIZE, CAP>("256");
        self.block_rows::<T, 512, SIZE, CAP>("512");
    }

    /// `block_rows` times the sort of blocks of `B` values alone and with each merge.
    fn block_rows<T: Large + BlockSort<B>, const B: usize, const SIZE: usize, const CAP: usize>(
        &self,
        block: &str,
    ) {
        let cpu = self.cpu;
        self.row::<T, SIZE, CAP>(("blocks-only", block, "-"), B, |values, _| {
            sort_blocks::<T, B>(values, SIZE, cpu);
        });
        self.row::<T, SIZE, CAP>(("branchless-merge", block, "-"), SIZE, |values, scratch| {
            sort_and_merge::<T, B>(values, scratch, SIZE, cpu, merge_branchless);
        });
        self.row::<T, SIZE, CAP>(("network-merge", block, "16"), SIZE, |values, scratch| {
            sort_and_merge::<T, B>(values, scratch, SIZE, cpu, merge_network::<T, 16, 32>(cpu));
        });
        self.row::<T, SIZE, CAP>(("network-merge", block, "32"), SIZE, |values, scratch| {
            sort_and_merge::<T, B>(values, scratch, SIZE, cpu, merge_network::<T, 32, 64>(cpu));
        });
        self.row::<T, SIZE, CAP>(("network-merge", block, "64"), SIZE, |values, scratch| {
            sort_and_merge::<T, B>(values, scratch, SIZE, cpu, merge_network::<T, 64, 128>(cpu));
        });
    }
}

/// `sort_blocks` sorts every block of `B` values within the first `size` values
/// with the generated sort. The places behind `size` take the value that sorts
/// last, so a partial block brings the values of the block to the front.
fn sort_blocks<T: Large + BlockSort<B>, const B: usize>(
    values: &mut [T],
    size: usize,
    cpu: Avx512,
) {
    let end = size.next_multiple_of(B);
    values[size..end].fill(T::behind(Order::Ascending));
    for part in values[..end].as_chunks_mut::<B>().0 {
        <T as BlockSort<B>>::sort_block(cpu, block(part));
    }
}

/// `sort_and_merge` sorts the first `size` values: each block of `B` goes to
/// the generated sort, then `merge` merges the sorted runs pairwise from the bottom up. The
/// runs double every level, and the last run of a level can be shorter or have no partner.
/// Every level moves the values to the other array, so an odd count of levels ends with a copy
/// back.
fn sort_and_merge<T: Large + BlockSort<B>, const B: usize>(
    values: &mut [T],
    scratch: &mut [T],
    size: usize,
    cpu: Avx512,
    merge: impl Fn(&[T], &[T], &mut [T]),
) {
    sort_blocks::<T, B>(values, size, cpu);
    let (mut from, mut to) = (&mut values[..size], &mut scratch[..size]);
    let mut width = B;
    let mut moved = false;
    while width < size {
        for (pair, out) in from.chunks(2 * width).zip(to.chunks_mut(2 * width)) {
            let (left, right) = pair.split_at(width.min(pair.len()));
            merge(left, right, out);
        }
        std::mem::swap(&mut from, &mut to);
        width *= 2;
        moved = !moved;
    }
    if moved {
        to.copy_from_slice(from);
    }
}

/// `merge_branchless` merges the two sorted runs into `out`, which holds their
/// total. Each value is chosen by a compare and a conditional move, and each
/// cursor moves by the compare, so the loop holds no data-dependent branch.
fn merge_branchless<T: Copy + Ord>(left: &[T], right: &[T], out: &mut [T]) {
    let (mut i, mut j) = (0, 0);
    while i < left.len() && j < right.len() {
        let take_left = left[i] <= right[j];
        out[i + j] = if take_left { left[i] } else { right[j] };
        i += usize::from(take_left);
        j += usize::from(!take_left);
    }
    let (rest_left, rest_right) = out[i + j..].split_at_mut(left.len() - i);
    rest_left.copy_from_slice(&left[i..]);
    rest_right.copy_from_slice(&right[j..]);
}

/// `merge_network` returns the merge of two sorted runs into `out`, which holds their
/// total. The merge produces `W` values at a time from the `C` values that the two
/// runs hold ahead of their cursors, which are the next `W` of the merge: the
/// two windows go into `out` as the windows are read, the generated sort of `C` values
/// sorts the values in place, and the front becomes the output. Behind the
/// cursors the branchless merge takes over, because the step needs two whole
/// windows.
///
/// The step may take all `W` values from one run, and each cursor moves by how
/// many the step took from the run. No value behind a window can be among the
/// `W` smallest: the `W` smallest of the candidates are at or below the last
/// value of each window, and the values behind a window rise from the last value of the
/// window.
///
/// The two windows and the `W` places the step fills make `out[k..k + C]`, so
/// `C` values of the element type must fill a whole number of 64-byte lines and
/// `out` must start at one: the generated sort sorts the values in place.
fn merge_network<T: Large + BlockSort<C>, const W: usize, const C: usize>(
    cpu: Avx512,
) -> impl Fn(&[T], &[T], &mut [T]) {
    const { assert!(C == 2 * W, "a window reads twice as many candidates") };
    move |left, right, out| {
        let (mut i, mut j) = (0, 0);
        while i + W <= left.len() && j + W <= right.len() {
            let (lefts, rights) = (&left[i..i + W], &right[j..j + W]);
            let step = out[i + j..].first_chunk_mut().expect("two windows fit");
            step[..W].copy_from_slice(lefts);
            step[W..].copy_from_slice(rights);
            <T as BlockSort<C>>::sort_block(cpu, block(step));
            // The left window rises and the reversed right window falls, so the
            // candidates are bitonic: the pairs (left[i + x], right[j + W - 1 - x])
            // decide the W smallest, and each pair whose left value wins hands one
            // value to the output from the left run.
            let pairs = lefts.iter().zip(rights.iter().rev());
            let from_left = pairs.filter(|(l, r)| l <= r).count();
            i += from_left;
            j += W - from_left;
        }
        merge_branchless(&left[i..], &right[j..], &mut out[i + j..]);
    }
}

/// The run of the program: the rows of the two element types at every size.
pub(super) fn start() -> ExitCode {
    let args = Args::parse().repeat(REPETITIONS);
    let (Some(cpu), Some(xss)) = (Avx512::detect(), Xss::detect()) else {
        eprintln!("sortnet-large: this processor has no AVX-512, so the sorts cannot run");
        return ExitCode::FAILURE;
    };
    let table = Table { args, cpu, xss };
    println!("element,size,scheme,block,window,min_ns,median_ns,ns_per_value");
    table.rows::<u32, 1_000, 1_024>();
    table.rows::<u64, 1_000, 1_024>();
    table.rows::<u32, 2_000, 2_048>();
    table.rows::<u64, 2_000, 2_048>();
    table.rows::<u32, 5_000, 5_120>();
    table.rows::<u64, 5_000, 5_120>();
    table.rows::<u32, 10_000, 10_240>();
    table.rows::<u64, 10_000, 10_240>();
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `token` returns the AVX-512 token, which every generated sort needs, and says so on a
    /// processor without AVX-512.
    fn token() -> Option<Avx512> {
        let token = Avx512::detect();
        if token.is_none() {
            eprintln!("no AVX-512: the block sort and the merges are not run");
        }
        token
    }

    /// Both merges return the sorted union of two sorted runs, whatever the cursors of the
    /// runs do: the runs mix, one run stands below the other, a run is shorter than a window or
    /// empty, a window gives every value to the output, and equal values stand in both runs.
    #[test]
    fn a_merge_of_two_sorted_runs_holds_the_sorted_union() {
        let Some(cpu) = token() else { return };
        let step = |from: u32, by: usize, count| (from..).step_by(by).take(count).collect();
        let mut cases: Vec<[Vec<u32>; 2]> = vec![
            [step(0, 2, 40), step(1, 2, 33)],
            [step(0, 1, 20), step(1_000, 1, 20)],
            [step(1_000, 1, 40), step(0, 1, 16)],
            [step(0, 1, 7), step(3, 1, 37)],
            [step(0, 1, 40), Vec::new()],
        ];
        cases.extend((0..64).map(|skip| [step(skip, 1, 64 - skip as usize), step(0, 1, 64)]));
        let network = merge_network::<u32, 16, 32>(cpu);
        for [left, right] in &cases {
            let mut wanted = [&left[..], right].concat();
            wanted.sort_unstable();
            let mut out = Aligned([0; 128]);
            let out = &mut out.0[..wanted.len()];
            merge_branchless(left, right, out);
            assert_eq!(out, wanted, "branchless: {left:?} {right:?}");
            out.fill(0);
            network(left, right, out);
            assert_eq!(out, wanted, "network: {left:?} {right:?}");
        }
    }

    /// Both merges sort every size of the report from every block size and every window, and
    /// sizes that end in a run without a partner, a run shorter than a block, or one block. A
    /// value drawn from a few values stands in many runs.
    #[test]
    fn both_merges_sort_every_size_from_every_block() {
        fn sorts<const B: usize>(values: &[u32], cpu: Avx512)
        where
            u32: BlockSort<B>,
        {
            let size = values.len();
            let mut wanted = values.to_vec();
            wanted.sort_unstable();
            type Merge<'a> = &'a dyn Fn(&[u32], &[u32], &mut [u32]);
            let check = |name: &str, merge: Merge| {
                let mut array = Aligned([0; 10_240]);
                array.0[..size].copy_from_slice(values);
                let mut scratch = Aligned([0; 10_240]);
                sort_and_merge::<u32, B>(&mut array.0, &mut scratch.0, size, cpu, merge);
                assert!(
                    array.0[..size] == wanted,
                    "{name}, {size} values in blocks of {B}"
                );
            };
            check("branchless", &merge_branchless);
            check("window 16", &merge_network::<u32, 16, 32>(cpu));
            check("window 32", &merge_network::<u32, 32, 64>(cpu));
            check("window 64", &merge_network::<u32, 64, 128>(cpu));
        }
        let Some(cpu) = token() else { return };
        let mut rng = Rng::new(timing::SEED);
        for size in [1, 128, 129, 704, 1_000, 2_000, 5_000, 10_000] {
            for draw in [u32::random, u32::small] {
                let values: Vec<u32> = (0..size).map(|_| draw(&mut rng)).collect();
                sorts::<128>(&values, cpu);
                sorts::<256>(&values, cpu);
                sorts::<512>(&values, cpu);
            }
        }
    }

    /// The block sort sorts each block alone, and the last block holds the padding
    /// behind the values.
    #[test]
    fn the_block_sort_sorts_each_block_and_leaves_the_padding_behind_the_values() {
        let Some(cpu) = token() else { return };
        let mut rng = Rng::new(timing::SEED);
        let mut array: Aligned<[u64; 1_024]> =
            Aligned(std::array::from_fn(|_| u64::random(&mut rng)));
        let mut wanted = array.0;
        wanted[1_000..].fill(u64::MAX);
        wanted.chunks_mut(256).for_each(u64::reference);
        sort_blocks::<u64, 256>(&mut array.0, 1_000, cpu);
        assert_eq!(array.0, wanted);
    }
}
