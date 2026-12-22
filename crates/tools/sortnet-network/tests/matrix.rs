//! `SortingNetwork::matrix` builds a sorting network for registers × lanes.
//! Each merge round is proved on the groups it joins, so the result is a
//! `SortingNetwork` at any size. Up to 32 inputs a proof still tests every
//! input of 0s and 1s; above that, random inputs check it, as for the large
//! networks in `data/`.

use sortnet_network::check;
use sortnet_network::{Network, NetworkError, Rng, SortingNetwork};
use sortnet_testkit::data::{count, sorter};

/// `proved` returns the network as a plain one, so a test can check it again
/// with a proof or with random inputs.
fn proved(name: &str, lanes_count: u16) -> Network {
    sorter(name)
        .matrix(count(lanes_count))
        .unwrap_or_else(|e| panic!("{name} x {lanes_count}: {e}"))
        .network()
        .clone()
}

fn one_register() -> SortingNetwork {
    SortingNetwork::prove(Network::new(1, Vec::new()).expect("one input needs no compare"))
        .expect("one input is always sorted")
}

#[test]
fn four_registers_of_four_lanes_sorts() {
    let network = sorter("sort-004.txt")
        .matrix(count(4))
        .expect("4 x 4 is built")
        .network()
        .clone();
    assert_eq!(network.inputs(), 16);
    SortingNetwork::prove(network).expect("4 x 4 sorts");
}

#[test]
fn shapes_up_to_32_inputs_sort() {
    for (columns, lane_count, inputs) in [
        (one_register(), 16, 16),
        (sorter("sort-002.txt"), 16, 32),
        (sorter("sort-004.txt"), 8, 32),
        (sorter("sort-008.txt"), 4, 32),
        (sorter("sort-016.txt"), 2, 32),
        // Counts of registers between two powers of two.
        (sorter("sort-006.txt"), 4, 24),
        (sorter("sort-010.txt"), 2, 20),
        (sorter("sort-012.txt"), 2, 24),
        (sorter("sort-017.txt"), 1, 17),
    ] {
        let registers = columns.network().inputs();
        let sorting = columns
            .matrix(count(lane_count))
            .unwrap_or_else(|e| panic!("{registers} x {lane_count}: {e}"));
        assert_eq!(sorting.network().inputs(), inputs);
        SortingNetwork::prove(sorting.network().clone())
            .unwrap_or_else(|e| panic!("{registers} x {lane_count}: {e}"));
    }
}

/// The shapes the lowering is interested in: 64 and 128 positions, which no
/// proof of every 0/1 input can reach. The construction has to carry its own
/// proof to hand back a `SortingNetwork` here.
#[test]
fn the_vector_shapes_return_a_sorting_network() {
    for (name, lane_count, inputs) in [
        ("sort-004.txt", 16, 64),
        ("sort-008.txt", 8, 64),
        ("sort-008.txt", 16, 128),
        ("sort-016.txt", 8, 128),
        ("sort-024.txt", 8, 192),
        ("sort-020.txt", 16, 320),
        ("sort-024.txt", 16, 384),
        ("sort-028.txt", 16, 448),
    ] {
        let sorting = sorter(name)
            .matrix(count(lane_count))
            .unwrap_or_else(|e| panic!("{name} x {lane_count}: {e}"));
        assert_eq!(sorting.network().inputs(), inputs);
    }
}

/// 16 registers of 8 lanes: the 9 layers of `sort-016.txt`, then 3 merge
/// rounds of 4 layers across registers and 1, 2 and 3 layers inside them.
#[test]
fn sixteen_by_eight_has_the_expected_size() {
    let network = proved("sort-016.txt", 8);
    assert_eq!(network.inputs(), 128);
    assert_eq!(network.layers().len(), 9 + (4 + 1) + (4 + 2) + (4 + 3));
    assert_eq!(network.compare_count(), 61 * 8 + 18 * 64);
}

/// 24 registers of 16 lanes: a merge round compares 52 pairs of registers, where 32 registers
/// need 80, because the compares with the 8 registers behind the last one are left out.
#[test]
fn a_round_leaves_out_the_compares_behind_the_last_register() {
    let across = 4 * 52 * 16;
    let inside = 24 * 8 * (1 + 2 + 3 + 4);
    let network = proved("sort-024.txt", 16);
    assert_eq!(network.compare_count(), 122 * 16 + across + inside);
}

/// 4 registers of 16 lanes: the 3 layers of `sort-004.txt`, then 4 merge
/// rounds of 2 layers across registers and 1, 2, 3 and 4 layers inside them.
#[test]
fn four_by_sixteen_has_the_expected_size() {
    let network = proved("sort-004.txt", 16);
    assert_eq!(network.inputs(), 64);
    assert_eq!(
        network.layers().len(),
        3 + (2 + 1) + (2 + 2) + (2 + 3) + (2 + 4)
    );
    assert_eq!(network.compare_count(), 656);
}

/// The layers do not depend on the proof that accompanies them, so the shape
/// that a proof of every 0/1 input can still reach keeps its exact compares:
/// the 2-input sorter in every lane, then one layer across the registers and
/// one inside them for scale 2, and one across and two inside for scale 4.
#[test]
fn two_registers_of_four_lanes_has_the_documented_layers() {
    let sorting = sorter("sort-002.txt")
        .matrix(count(4))
        .expect("2 x 4 is built");
    SortingNetwork::prove(sorting.network().clone()).expect("2 x 4 sorts");
    let layers: Vec<Vec<(u16, u16)>> = sorting
        .network()
        .layers()
        .iter()
        .map(|layer| {
            layer
                .pairs()
                .iter()
                .map(|pair| (pair.lo(), pair.hi()))
                .collect()
        })
        .collect();
    assert_eq!(
        layers,
        [
            [(0, 4), (1, 5), (2, 6), (3, 7)],
            [(0, 5), (1, 4), (2, 7), (3, 6)],
            [(0, 1), (2, 3), (4, 5), (6, 7)],
            [(0, 7), (1, 6), (2, 5), (3, 4)],
            [(0, 3), (1, 2), (4, 7), (5, 6)],
            [(0, 1), (2, 3), (4, 5), (6, 7)],
        ]
    );
}

#[test]
fn large_shapes_sort_random_inputs() {
    let mut rng = Rng::new(17);
    for (name, lane_count) in [
        ("sort-004.txt", 16),
        ("sort-016.txt", 8),
        ("sort-008.txt", 16),
        ("sort-008.txt", 8),
        ("sort-012.txt", 8),
        ("sort-024.txt", 16),
    ] {
        let network = proved(name, lane_count);
        check::random_zero_one(&network, &mut rng, 1 << 14)
            .and_then(|()| check::random_integers(&network, &mut rng, 20_000))
            .unwrap_or_else(|e| panic!("{name} x {lane_count}: {e}"));
    }
}

#[test]
fn lanes_that_are_not_a_power_of_two_fail() {
    assert_eq!(
        sorter("sort-004.txt").matrix(count(6)).unwrap_err(),
        NetworkError::LanesNotPowerOfTwo { lanes: 6 }
    );
}
