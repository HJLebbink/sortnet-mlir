//! `MergeNetwork::batcher` builds Batcher's odd-even merge of two sorted
//! parts of any two sizes. Every network it returns went through
//! `MergeNetwork::prove`, which tests all `(left + 1) * (right + 1)` inputs of
//! 0s and 1s whose two parts are sorted, so the promise of the type covers
//! every input rather than a sample of them.

use sortnet_network::data::{self, DataFile, DataNetwork};
use sortnet_network::{CheckError, MergeNetwork, Network, NetworkError, Pair, Rng};
use sortnet_testkit::data::count;
use sortnet_testkit::timing::SEED;

fn parts(left: u16, right: u16) -> MergeNetwork {
    MergeNetwork::batcher(count(left), count(right))
        .unwrap_or_else(|e| panic!("{left} + {right}: {e}"))
}

/// `sorted_parts` returns two ascending runs of `left` and `right` random
/// values, as an input of the merge must be.
fn sorted_parts(rng: &mut Rng, left: u16, right: u16) -> Vec<u64> {
    let (left, right) = (usize::from(left), usize::from(right));
    let mut values: Vec<u64> = (0..left + right).map(|_| rng.next_u64() % 1000).collect();
    values[..left].sort_unstable();
    values[left..].sort_unstable();
    values
}

/// Every pair of sizes up to 32 returns a network whose parts hold the sizes
/// it was given, and the call proves it: `MergeNetwork::batcher` hands the
/// compares to `MergeNetwork::prove`, which fails with the input a merge
/// leaves unsorted.
#[test]
fn every_pair_of_sizes_up_to_32_is_proved_to_merge() {
    for left in 1..=32u16 {
        for right in 1..=32u16 {
            let merge = parts(left, right);
            assert_eq!(merge.left(), left, "{left} + {right}");
            assert_eq!(merge.right(), right, "{left} + {right}");
            assert_eq!(merge.network().inputs(), left + right, "{left} + {right}");
        }
    }
}

/// A merge of two parts of 2^k runs in k + 1 layers: one for every time the
/// construction halves both parts, and one for the clean-up pass after them.
#[test]
fn two_parts_of_a_power_of_two_need_the_logarithm_plus_one_of_layers() {
    for k in 1..=6u32 {
        let half = 1_u16 << k;
        let merge = parts(half, half);
        assert_eq!(
            merge.network().layers().len(),
            k as usize + 1,
            "two parts of {half} (= 2^{k})"
        );
    }
}

/// The construction treats the two parts the same way round, so exchanging
/// them changes neither count.
#[test]
fn exchanging_the_parts_keeps_the_compare_and_layer_counts() {
    for (left, right) in [(1, 2), (3, 5), (6, 10), (7, 7), (13, 19), (31, 32)] {
        let one = parts(left, right);
        let other = parts(right, left);
        assert_eq!(
            one.network().compare_count(),
            other.network().compare_count(),
            "{left} + {right} against {right} + {left}"
        );
        assert_eq!(
            one.network().layers().len(),
            other.network().layers().len(),
            "{left} + {right} against {right} + {left}"
        );
    }
}

/// A network that merges every 0/1 input merges every input of integers, by
/// the zero-one principle. This checks the same claim on values instead of on
/// the proof, for shapes whose two parts differ in size.
#[test]
fn sorted_parts_of_random_values_come_out_sorted() {
    let seed = SEED;
    let mut rng = Rng::new(seed);
    for (left, right) in [
        (1, 1),
        (1, 30),
        (30, 1),
        (5, 11),
        (9, 7),
        (16, 16),
        (31, 32),
    ] {
        let merge = parts(left, right);
        for _ in 0..2_000 {
            let mut values = sorted_parts(&mut rng, left, right);
            merge.network().apply(&mut values);
            assert!(
                values.is_sorted(),
                "{left} + {right} (seed {seed:#X}): {values:?}"
            );
        }
    }
}

/// The text that `data::write` makes of a batched merge reads back as the same
/// network, which is what the `batcher` command of `cargo xtask network`
/// writes.
#[test]
fn the_written_file_reads_back_as_the_same_network() {
    let merge = parts(5, 11);
    let file = DataFile {
        network: DataNetwork::Merging(merge.clone()),
        // A note, as the `batcher` command writes one.
        notes: vec![
            "Batcher's odd-even merge of a sorted part of 5 inputs and a sorted part of 11 \
             after it."
                .to_string(),
        ],
    };
    // The folder lies in the target folder of the checkout, so the tests of two checkouts write
    // two files.
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("batcher");
    std::fs::create_dir_all(&dir).expect("the test folder can be made");
    // `data::read` takes the kind and the input count from the file name.
    let path = dir.join("merge-016.txt");
    std::fs::write(&path, data::write(&file)).expect("the file can be written");
    let back = data::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let DataNetwork::Merging(merging) = back.network else {
        panic!("{} is not a merging network", path.display());
    };
    assert_eq!(merging, merge);
    assert_eq!(merging.left(), 5);
    assert_eq!(merging.right(), 11);
}

/// The proof runs on what the construction built: removing any compare of the
/// merge of two parts of four leaves an input unsorted, and
/// `MergeNetwork::prove` names that input.
#[test]
fn every_compare_of_a_merge_is_needed_to_prove_it() {
    let whole = parts(4, 4);
    let compares: Vec<Pair> = whole.network().compares().collect();
    assert_eq!(compares.len(), 9);
    for remove in 0..compares.len() {
        let damaged = compares
            .iter()
            .enumerate()
            .filter(|(keep, _)| *keep != remove)
            .map(|(_, &pair)| pair);
        let network = Network::from_compares(8, damaged).expect("a smaller network");
        let error = MergeNetwork::prove(network, 4).unwrap_err();
        let CheckError::UnsortedZeroOne { input, .. } = error else {
            panic!("removing compare {remove} of the merge gave {error}");
        };
        assert_eq!(input.len(), 8, "removing compare {remove}");
    }
}

/// The two parts together must fit in the 16 bits that a position has.
#[test]
fn parts_wider_than_16_bits_are_an_error() {
    assert_eq!(
        MergeNetwork::batcher(count(40_000), count(40_000)).unwrap_err(),
        NetworkError::TooWide
    );
}
