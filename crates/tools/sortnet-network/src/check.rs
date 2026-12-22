//! Checks that a network sorts or merges, based on the zero-one principle: a
//! network sorts every input if it sorts every input of 0s and 1s.
//!
//! The 0/1 checks run 64 inputs at once. Each position holds one `u64` word,
//! and bit `k` of every word belongs to input `k`. A compare-exchange of two
//! 0/1 values is then an AND (the smaller value) and an OR (the larger one).

use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use crate::error::CheckError;
use crate::network::Network;
use crate::rng::Rng;

/// The largest input count that a proof accepts. A proof tests all `2^n`
/// inputs of 0s and 1s, which takes about a second for 32 inputs.
pub const MAX_PROOF_INPUTS: u16 = 32;

/// Bit `k` of `BIT_PATTERNS[p]` is bit `p` of `k`. Position `p < 6` takes this
/// word, so the 64 bits of a word cover the 64 values of the six lowest
/// positions.
const BIT_PATTERNS: [u64; 6] = [
    0xAAAA_AAAA_AAAA_AAAA,
    0xCCCC_CCCC_CCCC_CCCC,
    0xF0F0_F0F0_F0F0_F0F0,
    0xFF00_FF00_FF00_FF00,
    0xFFFF_0000_FFFF_0000,
    0xFFFF_FFFF_0000_0000,
];

/// How many words a thread checks between two looks at the stop flag.
const STOP_CHECK_INTERVAL: u64 = 4096;

/// How many inputs of 0s and 1s one word holds: bit `k` of every word belongs to
/// input `k`, so one pass over the compares tests this many inputs.
const INPUTS_PER_WORD: usize = 64;

/// `proof_width` rejects a network whose every input of 0s and 1s cannot be
/// tested. Every proof of this module starts with it, so the limit is stated
/// once.
pub(crate) fn proof_width(inputs: u16) -> Result<(), CheckError> {
    if inputs > MAX_PROOF_INPUTS {
        return Err(CheckError::TooWideToProve { inputs });
    }
    Ok(())
}

pub(crate) fn every_zero_one(network: &Network) -> Result<(), CheckError> {
    let inputs = network.inputs();
    proof_width(inputs)?;
    let positions = usize::from(inputs);
    let compares = flat_compares(network);
    // Input x lives in word x / 64, at bit x % 64. Below 6 positions, one word
    // repeats every input, which a check may test more than once.
    let words: u64 = 1 << positions.saturating_sub(6);
    let threads = thread::available_parallelism()
        .map_or(1, usize::from)
        .min(usize::try_from(words).unwrap_or(usize::MAX)) as u64;
    let stop = AtomicBool::new(false);
    let found = thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let (compares, stop) = (&compares, &stop);
                let range = (words * t / threads)..(words * (t + 1) / threads);
                scope.spawn(move || search_words(positions, compares, range, stop))
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("a proof thread does not panic"))
            .find_map(|found| found)
    });
    match found {
        Some(input) => Err(unsorted(&compares, input)),
        None => Ok(()),
    }
}

/// `search_words` checks the inputs of the words in `range` and returns the
/// first unsorted input, or `None`. It returns early when another thread has
/// found one.
fn search_words(
    positions: usize,
    compares: &[(usize, usize)],
    range: std::ops::Range<u64>,
    stop: &AtomicBool,
) -> Option<Vec<bool>> {
    let mut values = [0_u64; MAX_PROOF_INPUTS as usize];
    let values = &mut values[..positions];
    for word in range {
        if word % STOP_CHECK_INTERVAL == 0 && stop.load(Ordering::Relaxed) {
            return None;
        }
        for (position, value) in values.iter_mut().enumerate() {
            *value = match BIT_PATTERNS.get(position) {
                Some(&pattern) => pattern,
                None if (word >> (position - 6)) & 1 == 1 => u64::MAX,
                None => 0,
            };
        }
        run_words(compares, values);
        let unsorted = unsorted_bits(values);
        if unsorted != 0 {
            stop.store(true, Ordering::Relaxed);
            let input = (word << 6) | u64::from(unsorted.trailing_zeros());
            return Some((0..positions).map(|p| (input >> p) & 1 == 1).collect());
        }
    }
    None
}

pub(crate) fn every_merge_input(network: &Network, left: u16) -> Result<(), CheckError> {
    let inputs = network.inputs();
    if left == 0 || left >= inputs {
        return Err(CheckError::Split { left, inputs });
    }
    let low: Vec<u16> = (0..left).collect();
    let high: Vec<u16> = (left..inputs).collect();
    let compares: Vec<(u16, u16)> = network
        .compares()
        .map(|pair| (pair.lo(), pair.hi()))
        .collect();
    match first_unsorted_pair(&compares, &low, &high) {
        Some((low_ones, high_ones)) => Err(unsorted(
            &compares,
            crate::groups::sorted_run_input(usize::from(inputs), &low, &high, low_ones, high_ones),
        )),
        None => Ok(()),
    }
}

/// `first_unsorted_pair` runs `compares` over every pair of ascending 0/1 runs and
/// answers with the pair of counts of the first input that leaves the runs unsorted.
/// A sorted run of 0s and 1s is some 0s followed by some 1s, so the count of 1s
/// alone describes one run, and runs of `low` and `high` positions need
/// `(low.len() + 1) * (high.len() + 1)` pairs of counts.
///
/// The words of one block hold [`INPUTS_PER_WORD`] inputs, bit `lane` of a word being
/// the value of one position in input `lane`, so one pass over `compares` tests 64
/// pairs of counts. The words of a block are filled again for every pass, because
/// the compares write to the positions the compares read. The pairs run with the
/// count of the lower run outside and the count of the upper run inside, and the
/// lowest set bit names the first failing pair of the block, so the answer is the
/// failing pair that this order names first.
///
/// Every position of every compare of `compares` lies inside the two runs, which is
/// what makes the two runs independent of the rest of the network.
pub(crate) fn first_unsorted_pair(
    compares: &[(u16, u16)],
    low: &[u16],
    high: &[u16],
) -> Option<(usize, usize)> {
    // The proof reads the two runs in ascending order of position, and that order can
    // interleave the two runs. Rank `r` is the `r`-th position of that order, so one
    // word stands per rank, and the neighbours that `unsorted_bits` compares are the
    // neighbours of the order.
    let mut order: Vec<usize> = low
        .iter()
        .chain(high)
        .map(|&position| usize::from(position))
        .collect();
    order.sort_unstable();
    let mut rank = vec![0_usize; order.last().copied().unwrap_or(0) + 1];
    for (position_of_order, &position) in order.iter().enumerate() {
        rank[position] = position_of_order;
    }
    let ranks_of_low: Vec<usize> = low
        .iter()
        .map(|&position| rank[usize::from(position)])
        .collect();
    let ranks_of_high: Vec<usize> = high
        .iter()
        .map(|&position| rank[usize::from(position)])
        .collect();
    let inside: Vec<(usize, usize)> = compares
        .iter()
        .map(|&(lo, hi)| (rank[usize::from(lo)], rank[usize::from(hi)]))
        .collect();

    let upper_counts = high.len() + 1;
    let pairs = (low.len() + 1) * upper_counts;
    let mut values = vec![0_u64; order.len()];
    for first in (0..pairs).step_by(INPUTS_PER_WORD) {
        let width = (pairs - first).min(INPUTS_PER_WORD);
        values.fill(0);
        for (offset, &rank_of_position) in ranks_of_low.iter().enumerate() {
            values[rank_of_position] = run_bits(offset, low.len(), first, width, |index| {
                index / upper_counts
            });
        }
        for (offset, &rank_of_position) in ranks_of_high.iter().enumerate() {
            values[rank_of_position] = run_bits(offset, high.len(), first, width, |index| {
                index % upper_counts
            });
        }
        run_words(&inside, &mut values);
        let unsorted = unsorted_bits(&values);
        if unsorted != 0 {
            let index = first + unsorted.trailing_zeros() as usize;
            return Some((index / upper_counts, index % upper_counts));
        }
    }
    None
}

/// `run_bits` returns the word of the position at `offset` of a run of `size`
/// positions, over the `width` pairs of counts that start at linear index `first`. A
/// bit is set where the count of 1s that `ones` answers for that pair reaches past
/// the position, which is the place a 1 stands in an ascending run.
fn run_bits(
    offset: usize,
    size: usize,
    first: usize,
    width: usize,
    ones: impl Fn(usize) -> usize,
) -> u64 {
    let mut bits = 0;
    for lane in 0..width {
        bits |= u64::from(offset + ones(first + lane) >= size) << lane;
    }
    bits
}

/// `random_zero_one` tests `64 * words` random inputs of 0s and 1s. Unlike a
/// proof, it works for any input count, but it cannot show that no unsorted
/// input exists. It fails with the first unsorted input it finds.
///
/// Each word of 64 inputs draws its bits at one of 13 densities of 1s, from
/// 1/128 to 127/128. Bits drawn at density 1/2 alone would give almost every
/// input about as many 1s as 0s, and a fault that shows only with few 1s, or
/// with few 0s, would never be found.
pub fn random_zero_one(network: &Network, rng: &mut Rng, words: u64) -> Result<(), CheckError> {
    let compares = flat_compares(network);
    let positions = usize::from(network.inputs());
    let mut input = vec![0_u64; positions];
    let mut values = vec![0_u64; positions];
    for _ in 0..words {
        let choice = rng.next_u64();
        // The AND of k random words has density 1/2^k; the OR has 1 - 1/2^k.
        let draws = 1 + choice % 7;
        let sparse = (choice >> 8) & 1 == 1;
        input.fill_with(|| {
            (1..draws).fold(rng.next_u64(), |bits, _| {
                if sparse {
                    bits & rng.next_u64()
                } else {
                    bits | rng.next_u64()
                }
            })
        });
        values.copy_from_slice(&input);
        run_words(&compares, &mut values);
        let wrong = unsorted_bits(&values);
        if wrong != 0 {
            let bit = wrong.trailing_zeros();
            let input = input.iter().map(|word| (word >> bit) & 1 == 1).collect();
            return Err(unsorted(&compares, input));
        }
    }
    Ok(())
}

/// `random_integers` tests `count` inputs of random `i32` values. It fails
/// with the first input that the network leaves unsorted.
pub fn random_integers(network: &Network, rng: &mut Rng, count: u64) -> Result<(), CheckError> {
    let positions = usize::from(network.inputs());
    let mut input = vec![0_i32; positions];
    let mut values = vec![0_i32; positions];
    for _ in 0..count {
        // The low 32 bits of each draw, read as a signed value.
        input.fill_with(|| rng.next_u64() as u32 as i32);
        values.copy_from_slice(&input);
        network.apply(&mut values);
        if !is_sorted(&values) {
            return Err(CheckError::UnsortedIntegers { input });
        }
    }
    Ok(())
}

fn flat_compares(network: &Network) -> Vec<(usize, usize)> {
    network
        .compares()
        .map(|pair| (usize::from(pair.lo()), usize::from(pair.hi())))
        .collect()
}

/// `exchange_zero_one` applies one compare-exchange to two values of 0 or 1:
/// afterwards `lo` holds the smaller of the two and `hi` the larger.
/// [`run_words`] is the same rule applied to 64 inputs at once.
pub(crate) fn exchange_zero_one(values: &mut [bool], lo: usize, hi: usize) {
    let (lower, higher) = (values[lo], values[hi]);
    values[lo] = lower && higher;
    values[hi] = lower || higher;
}

/// `unsorted` returns the error of an `input` that `compares` leave unsorted. The error holds
/// the output the compares give, so the message shows the positions the network gets wrong.
pub(crate) fn unsorted<T: Copy + Into<usize>>(compares: &[(T, T)], input: Vec<bool>) -> CheckError {
    let mut output = input.clone();
    for &(lo, hi) in compares {
        exchange_zero_one(&mut output, lo.into(), hi.into());
    }
    CheckError::UnsortedZeroOne { input, output }
}

/// `run_words` runs every compare on 64 inputs of 0s and 1s at once.
fn run_words(compares: &[(usize, usize)], values: &mut [u64]) {
    for &(lo, hi) in compares {
        let (a, b) = (values[lo], values[hi]);
        values[lo] = a & b;
        values[hi] = a | b;
    }
}

/// `unsorted_bits` returns a word with bit `k` set when input `k` is not
/// sorted: some position holds a 1 and the next position a 0.
fn unsorted_bits(values: &[u64]) -> u64 {
    values
        .windows(2)
        .fold(0, |unsorted, pair| unsorted | (pair[0] & !pair[1]))
}

fn is_sorted<T: Ord>(values: &[T]) -> bool {
    values.windows(2).all(|pair| pair[0] <= pair[1])
}
