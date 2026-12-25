//! Checks that a network sorts or merges, based on the zero-one principle: a
//! network sorts every input if the network sorts every input of 0s and 1s.
//!
//! The 0/1 checks run 64 inputs at once. Each position holds one `u64` word,
//! and bit `k` of every word belongs to input `k`. A compare-exchange of two
//! 0/1 values is then an AND (the smaller value) and an OR (the larger one).

use std::ops::{BitAnd, BitOr};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use crate::error::CheckError;
use crate::groups::sorted_run_input;
use crate::network::{Network, Pair};
use crate::rng::Rng;

/// The largest input count that a proof accepts. A proof tests all `2^n`
/// inputs of 0s and 1s, which takes about a second for 32 inputs.
pub const MAX_PROOF_INPUTS: u16 = 32;

/// How many words a thread checks between two looks at the stop flag.
const STOP_CHECK_INTERVAL: u64 = 4096;

/// `INPUTS_PER_WORD` is how many inputs of 0s and 1s one word holds: bit `k` of every word
/// belongs to input `k`, so one pass over the compares tests the inputs.
const INPUTS_PER_WORD: usize = 64;

/// `ones` returns which of the 64 inputs of word `word` hold a 1 at `position`, where input
/// `x` stands in word `x / 64`, at bit `x % 64`. The six lowest positions repeat inside every
/// word, and every higher position has one value in a whole word.
pub fn ones(position: usize, word: u64) -> u64 {
    const INSIDE: [u64; 6] = [
        0xAAAA_AAAA_AAAA_AAAA,
        0xCCCC_CCCC_CCCC_CCCC,
        0xF0F0_F0F0_F0F0_F0F0,
        0xFF00_FF00_FF00_FF00,
        0xFFFF_0000_FFFF_0000,
        0xFFFF_FFFF_0000_0000,
    ];
    match INSIDE.get(position) {
        Some(&pattern) => pattern,
        None if word >> (position - INSIDE.len()) & 1 == 1 => u64::MAX,
        None => 0,
    }
}

/// `proof_width` rejects a network whose every input of 0s and 1s cannot be
/// tested. Every proof of the module starts with the check, so the limit is stated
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
    let compares: Vec<Pair> = network.compares().collect();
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
/// first unsorted input, or `None`. The search returns early when another thread has
/// found one.
fn search_words(
    positions: usize,
    compares: &[Pair],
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
            *value = ones(position, word);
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
    let compares: Vec<Pair> = network.compares().collect();
    sorts_two_runs(&compares, usize::from(inputs), &low, &high)
}

/// `sorts_two_runs` runs `compares` over every pair of ascending 0/1 runs on the positions
/// `low` and `high`, and fails with the first input that the compares leave unsorted. The input
/// holds 0 at each of the `inputs` positions outside the runs. A sorted run of 0s and 1s is some
/// 0s followed by some 1s, so the count of 1s alone describes one run, and the two runs need
/// `(low.len() + 1) * (high.len() + 1)` pairs of counts.
///
/// One pass over the compares tests [`INPUTS_PER_WORD`] pairs of counts: bit `lane` of a word
/// is the value of one position in input `lane`. The pairs run with the count of the lower run
/// outside and the count of the upper run inside, and the lowest set bit names the first
/// failing pair of a pass, so the answer is the failing pair that the order names first.
///
/// Every position of every compare of `compares` lies inside the two runs, which is
/// what makes the two runs independent of the rest of the network.
pub(crate) fn sorts_two_runs(
    compares: &[Pair],
    inputs: usize,
    low: &[u16],
    high: &[u16],
) -> Result<(), CheckError> {
    // The proof reads the two runs in ascending order of position, and that order can
    // interleave the two runs. One word stands per rank in that order, so the neighbours that
    // `unsorted_bits` compares are the neighbours of the order.
    let mut order = [low, high].concat();
    order.sort_unstable();
    let rank = |position: u16| {
        let rank = order.binary_search(&position);
        rank.expect("a compare stays inside the two runs")
    };
    let inside: Vec<Pair> = compares
        .iter()
        .map(|pair| pair.placed(|position| rank(position) as u16))
        .collect();
    let [low_ranks, high_ranks] =
        [low, high].map(|run| run.iter().map(|&at| rank(at)).collect::<Vec<usize>>());

    let upper_counts = high.len() + 1;
    let pairs = (low.len() + 1) * upper_counts;
    let counts = |index: usize| (index / upper_counts, index % upper_counts);
    let mut values = vec![0_u64; order.len()];
    for first in (0..pairs).step_by(INPUTS_PER_WORD) {
        // The compares write to the words that the compares read.
        values.fill(0);
        for lane in 0..(pairs - first).min(INPUTS_PER_WORD) {
            let (low_ones, high_ones) = counts(first + lane);
            for &rank in low_ranks.iter().rev().take(low_ones) {
                values[rank] |= 1 << lane;
            }
            for &rank in high_ranks.iter().rev().take(high_ones) {
                values[rank] |= 1 << lane;
            }
        }
        run_words(&inside, &mut values);
        let wrong = unsorted_bits(&values);
        if wrong != 0 {
            let (low_ones, high_ones) = counts(first + wrong.trailing_zeros() as usize);
            let input = sorted_run_input(inputs, low, high, low_ones, high_ones);
            return Err(unsorted(compares, input));
        }
    }
    Ok(())
}

/// `random_zero_one` tests `64 * words` random inputs of 0s and 1s. Unlike a
/// proof, the test works for any input count, but the test cannot show that no unsorted
/// input exists. The test fails with the first unsorted input the test finds.
///
/// Each word of 64 inputs draws the bits at one of 13 densities of 1s, from
/// 1/128 to 127/128. Bits drawn at density 1/2 alone would give almost every
/// input about as many 1s as 0s, and a fault that shows only with few 1s, or
/// with few 0s, would never be found.
pub fn random_zero_one(network: &Network, rng: &mut Rng, words: u64) -> Result<(), CheckError> {
    let compares: Vec<Pair> = network.compares().collect();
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

/// `random_integers` tests `count` inputs of random `i32` values. The test fails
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
        if !values.is_sorted() {
            return Err(CheckError::UnsortedIntegers { input });
        }
    }
    Ok(())
}

/// `exchange` applies one compare-exchange to two values of 0 or 1, or to two words of 64
/// such values: afterwards the lower position holds the smaller of the two and the higher
/// position the larger.
pub(crate) fn exchange<T>(values: &mut [T], compare: Pair)
where
    T: Copy + BitAnd<Output = T> + BitOr<Output = T>,
{
    let (lo, hi) = (usize::from(compare.lo()), usize::from(compare.hi()));
    let (lower, higher) = (values[lo], values[hi]);
    values[lo] = lower & higher;
    values[hi] = lower | higher;
}

/// `unsorted` returns the error of an `input` that `compares` leave unsorted. The error holds
/// the output the compares give, so the message shows the positions the network gets wrong.
pub(crate) fn unsorted(compares: &[Pair], input: Vec<bool>) -> CheckError {
    let mut output = input.clone();
    for &compare in compares {
        exchange(&mut output, compare);
    }
    CheckError::UnsortedZeroOne { input, output }
}

/// `run_words` runs every compare on 64 inputs of 0s and 1s at once.
fn run_words(compares: &[Pair], values: &mut [u64]) {
    for &compare in compares {
        exchange(values, compare);
    }
}

/// `unsorted_bits` returns a word with bit `k` set when input `k` is not
/// sorted: some position holds a 1 and the next position a 0.
fn unsorted_bits(values: &[u64]) -> u64 {
    values
        .windows(2)
        .fold(0, |unsorted, pair| unsorted | (pair[0] & !pair[1]))
}
