//! `Network::serial` runs one network after another on one set of inputs.
//! Joined with the other tools, `Network::serial` builds a sorter from smaller networks.

use sortnet_network::{Layout, MergeNetwork, NetworkError, SortingNetwork};
use sortnet_testkit::data::{count, plain};

#[test]
fn layers_follow_each_other() {
    let first = plain("sort-004.txt");
    let joined = first.serial(&first).unwrap();
    assert_eq!(joined.inputs(), 4);
    assert_eq!(joined.layers().len(), 6);
    assert_eq!(joined.layers()[..3], first.layers()[..]);
    assert_eq!(joined.layers()[3..], first.layers()[..]);
}

/// Sorting 4 blocks of 4 with the 4-input sorter, then merge-split with the
/// same sorter and Batcher's merge of two parts of 4, sorts all 16 inputs. The
/// proof tests every input of 0s and 1s.
#[test]
fn block_sort_then_merge_split_sorts_sixteen() {
    let sort4 = plain("sort-004.txt");
    let blocks = sort4.parallel(count(4), Layout::Blocks).unwrap();
    let merge = MergeNetwork::batcher(count(4), count(4)).expect("two parts of four merge");
    let merges = sort4.merge_split(&merge).unwrap();
    let joined = blocks.serial(&merges).unwrap();
    assert_eq!(joined.compare_count(), 20 + 45);
    assert_eq!(joined.layers().len(), 3 + 9);
    SortingNetwork::prove(joined).expect("the joined network sorts 16 inputs");
}

#[test]
fn unequal_inputs_fail() {
    let sort4 = plain("sort-004.txt");
    let sort8 = plain("sort-008.txt");
    let error = sort4.serial(&sort8).unwrap_err();
    assert_eq!(error, NetworkError::UnequalInputs { first: 4, next: 8 });
}
