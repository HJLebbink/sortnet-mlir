//! `SortingNetwork::matrix` builds a sorting network for registers × lanes.
//! Each merge round is proved on the groups of the round, so the result is a
//! `SortingNetwork` at any size. Up to 32 inputs a proof still tests every
//! input of 0s and 1s; above that, random inputs check the network, as for the
//! large networks in `data/`.

use sortnet_network::{Network, NetworkError, Rng, SortingNetwork};
use sortnet_network::{check, data};
use sortnet_testkit::data::{count, sorter};

/// `built` returns the matrix network of `lanes` lanes over the columns of `data/<name>`.
fn built(name: &str, lanes: u16) -> Network {
    let sorting = sorter(name).matrix(count(lanes));
    let sorting = sorting.unwrap_or_else(|e| panic!("{name} x {lanes}: {e}"));
    sorting.network().clone()
}

#[test]
fn shapes_up_to_32_inputs_sort() {
    let one = Network::new(1, Vec::new()).expect("one input needs no compare");
    let one = SortingNetwork::prove(one).expect("one input is always sorted");
    let one = one.matrix(count(16)).expect("one register of 16 lanes");
    assert_eq!(one.network().inputs(), 16);
    SortingNetwork::prove(one.network().clone()).expect("one register of 16 lanes sorts");
    for (name, lanes, inputs) in [
        ("sort-004.txt", 4, 16),
        ("sort-002.txt", 16, 32),
        ("sort-004.txt", 8, 32),
        ("sort-008.txt", 4, 32),
        ("sort-016.txt", 2, 32),
        // Counts of registers between two powers of two.
        ("sort-006.txt", 4, 24),
        ("sort-010.txt", 2, 20),
        ("sort-012.txt", 2, 24),
        ("sort-017.txt", 1, 17),
    ] {
        let network = built(name, lanes);
        assert_eq!(network.inputs(), inputs);
        SortingNetwork::prove(network).unwrap_or_else(|e| panic!("{name} x {lanes}: {e}"));
    }
}

/// The shapes the lowering is interested in, which no proof of every 0/1 input can reach. The
/// construction has to carry a proof to hand back a `SortingNetwork` here. Random
/// inputs check the promise again.
#[test]
fn the_vector_shapes_return_a_sorting_network() {
    let mut rng = Rng::new(17);
    for (name, lanes, inputs) in [
        ("sort-004.txt", 16, 64),
        ("sort-008.txt", 8, 64),
        ("sort-012.txt", 8, 96),
        ("sort-008.txt", 16, 128),
        ("sort-016.txt", 8, 128),
        ("sort-024.txt", 8, 192),
        ("sort-020.txt", 16, 320),
        ("sort-024.txt", 16, 384),
        ("sort-028.txt", 16, 448),
    ] {
        let network = built(name, lanes);
        assert_eq!(network.inputs(), inputs);
        check::random_zero_one(&network, &mut rng, 1 << 14)
            .and_then(|()| check::random_integers(&network, &mut rng, 20_000))
            .unwrap_or_else(|e| panic!("{name} x {lanes}: {e}"));
    }
}

/// The size of a shape, with the merge rounds behind the layers of the columns.
///
/// - 16 registers of 8 lanes: 3 rounds of 4 layers across registers and 1, 2 and 3 layers
///   inside the registers.
/// - 4 registers of 16 lanes: 4 rounds of 2 layers across registers and 1 to 4 layers inside.
/// - 24 registers of 16 lanes: a round compares 52 pairs of registers, where 32 registers need
///   80, because the compares with the 8 registers behind the last one are left out.
#[test]
fn a_shape_has_the_expected_size() {
    for (name, lanes, layers, compares) in [
        (
            "sort-016.txt",
            8,
            9 + (4 + 1) + (4 + 2) + (4 + 3),
            61 * 8 + 18 * 64,
        ),
        (
            "sort-004.txt",
            16,
            3 + (2 + 1) + (2 + 2) + (2 + 3) + (2 + 4),
            656,
        ),
        (
            "sort-024.txt",
            16,
            12 + (5 + 1) + (5 + 2) + (5 + 3) + (5 + 4),
            122 * 16 + 4 * 52 * 16 + 24 * 8 * 10,
        ),
    ] {
        let network = built(name, lanes);
        assert_eq!(network.layers().len(), layers, "{name} x {lanes}");
        assert_eq!(network.compare_count(), compares, "{name} x {lanes}");
    }
}

/// The layers do not depend on the accompanying proof, so the shape that a proof
/// of every 0/1 input can still reach keeps the exact compares of the shape: the
/// 2-input sorter in every lane, then one layer across the registers and one layer
/// inside the registers for scale 2, and one layer across and two layers inside for
/// scale 4.
#[test]
fn two_registers_of_four_lanes_has_the_documented_layers() {
    let network = built("sort-002.txt", 4);
    let layers: Vec<String> = network.layers().iter().map(data::layer_text).collect();
    assert_eq!(
        layers,
        [
            "[(0,4),(1,5),(2,6),(3,7)]",
            "[(0,5),(1,4),(2,7),(3,6)]",
            "[(0,1),(2,3),(4,5),(6,7)]",
            "[(0,7),(1,6),(2,5),(3,4)]",
            "[(0,3),(1,2),(4,7),(5,6)]",
            "[(0,1),(2,3),(4,5),(6,7)]",
        ]
    );
    SortingNetwork::prove(network).expect("2 x 4 sorts");
}

#[test]
fn lanes_that_are_not_a_power_of_two_fail() {
    assert_eq!(
        sorter("sort-004.txt").matrix(count(6)).unwrap_err(),
        NetworkError::LanesNotPowerOfTwo { lanes: 6 }
    );
}
