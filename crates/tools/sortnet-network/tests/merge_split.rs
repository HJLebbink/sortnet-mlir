//! `Network::merge_split` replaces every input by a block and every compare
//! by a merge of two blocks. When the network sorts, the result sorts every
//! input whose blocks are each sorted already.

use sortnet_network::{MergeNetwork, Network, NetworkError, Pair, Rng};
use sortnet_testkit::data::{count, plain};

/// `sorted_blocks` returns `blocks` blocks of `size` random small values,
/// each block sorted.
fn sorted_blocks(rng: &mut Rng, blocks: usize, size: usize) -> Vec<u64> {
    let mut values = Vec::with_capacity(blocks * size);
    for _ in 0..blocks {
        let mut block: Vec<u64> = (0..size).map(|_| rng.next_u64() % 20).collect();
        block.sort_unstable();
        values.extend(block);
    }
    values
}

/// `merged` returns Batcher's odd-even merge of two sorted parts of `half`
/// inputs each, which is the merge that a merge-split of blocks of `half`
/// needs.
fn merged(half: u16) -> MergeNetwork {
    MergeNetwork::batcher(count(half), count(half))
        .unwrap_or_else(|e| panic!("two parts of {half}: {e}"))
}

/// A single compare, merge-split, is the merge network itself.
#[test]
fn one_compare_becomes_the_merge() {
    let merge = merged(4);
    let split = plain("sort-002.txt").merge_split(&merge).unwrap();
    assert_eq!(&split, merge.network());
}

/// The 4-input sorter, merge-split with blocks of 4, sorts every input of 0s
/// and 1s whose 4 blocks are sorted: 5^4 = 625 inputs, which by the zero-one
/// principle covers every such input.
#[test]
fn sorter_of_four_merges_four_sorted_blocks() {
    let network = plain("sort-004.txt");
    let merge = merged(4);
    let split = network.merge_split(&merge).unwrap();
    assert_eq!(split.inputs(), 16);
    assert_eq!(
        split.layers().len(),
        network.layers().len() * merge.network().layers().len()
    );
    assert_eq!(
        split.compare_count(),
        network.compare_count() * merge.network().compare_count()
    );
    for ones in 0..5_u32.pow(4) {
        let mut values: Vec<u8> = (0..4)
            .flat_map(|block| {
                let count = (ones / 5_u32.pow(block)) % 5;
                (0..4).map(move |p| u8::from(p >= 4 - count))
            })
            .collect();
        split.apply(&mut values);
        assert!(values.is_sorted(), "ones {ones}: {values:?}");
    }
}

#[test]
fn sorter_of_eight_merges_eight_sorted_blocks() {
    let split = plain("sort-008.txt").merge_split(&merged(8)).unwrap();
    assert_eq!(split.inputs(), 64);
    let mut rng = Rng::new(11);
    for _ in 0..10_000 {
        let mut values = sorted_blocks(&mut rng, 8, 8);
        split.apply(&mut values);
        assert!(values.is_sorted(), "{values:?}");
    }
}

/// A result whose input count still fits in 16 bits is built, however close the count comes
/// to the limit: 128 blocks of 511 positions are 65,408 inputs, and the merge joins the
/// first block with the last one.
#[test]
fn a_result_just_below_the_limit_of_16_bits_is_built() {
    let ends = Pair::new(0, 127).unwrap();
    let network = Network::new(128, vec![vec![ends]]).unwrap();
    let split = network.merge_split(&merged(511)).unwrap();
    assert_eq!(split.inputs(), 65_408);
    let last = split.compares().map(Pair::hi).max();
    assert_eq!(last, Some(65_407), "the merge reaches the last position");
}

#[test]
fn merge_with_unequal_parts_fails() {
    // Merges one value with two sorted values.
    let pair = |lo, hi| Pair::new(lo, hi).unwrap();
    let network = Network::new(3, vec![vec![pair(0, 1)], vec![pair(1, 2)]]).unwrap();
    let merge = MergeNetwork::prove(network, 1).unwrap();
    let error = plain("sort-004.txt").merge_split(&merge).unwrap_err();
    assert_eq!(error, NetworkError::UnequalMergeParts { left: 1, right: 2 });
}
