//! `SortingNetwork::prove` follows the states that a network can reach. On small networks the
//! answer has to equal the answer of a check that runs every input of 0s and 1s.

use sortnet_network::{CheckError, Network, Pair, Rng, SortingNetwork};
use sortnet_testkit::data::{pair, plain};

/// `sorts` runs `network` on every input of 0s and 1s.
fn sorts(network: &Network) -> bool {
    (0_u32..1 << network.inputs()).all(|bits| {
        let input = (0..network.inputs()).map(|position| bits >> position & 1 == 1);
        let mut values: Vec<bool> = input.collect();
        network.apply(&mut values);
        values.is_sorted()
    })
}

/// `agrees` compares the proof of `network` with [`sorts`], and checks the input that a failed
/// proof names. The answer is whether the network sorts.
fn agrees(network: &Network) -> bool {
    let sorts = sorts(network);
    match SortingNetwork::prove(network.clone()) {
        Ok(_) => assert!(
            sorts,
            "a proof of a network that does not sort: {network:?}"
        ),
        Err(CheckError::UnsortedZeroOne { input, output }) => {
            assert!(!sorts, "no proof of a network that sorts: {network:?}");
            let mut values = input;
            network.apply(&mut values);
            assert_eq!(values, output, "{network:?}");
            assert!(!values.is_sorted(), "{network:?}");
        }
        Err(e) => panic!("{e}: {network:?}"),
    }
    sorts
}

/// Networks of random compares, from too few compares to join the positions up to enough compares
/// to sort.
#[test]
fn the_proof_of_a_random_network_agrees_with_every_input() {
    let mut rng = Rng::new(1);
    let mut sorting = 0;
    for _ in 0..4_000 {
        let inputs = 1 + rng.next_u64() % 9;
        let compares: Vec<Pair> = (0..rng.next_u64() % 120)
            .filter_map(|_| {
                let [a, b] = [(); 2].map(|()| (rng.next_u64() % inputs) as u16);
                (a != b).then(|| pair(a.min(b), a.max(b)))
            })
            .collect();
        let network = Network::from_compares(inputs as u16, compares).expect("a valid network");
        sorting += usize::from(agrees(&network));
    }
    assert!((400..3_600).contains(&sorting), "{sorting} networks sort");
}

/// A network that lacks one compare is close to a network that sorts, so few inputs show the fault.
#[test]
fn the_proof_agrees_with_every_input_when_one_compare_is_missing() {
    for name in [
        "sort-004.txt",
        "sort-006.txt",
        "sort-006-masks.txt",
        "sort-008.txt",
        "sort-010.txt",
    ] {
        let whole = plain(name);
        assert!(agrees(&whole), "{name}");
        for missing in 0..whole.compare_count() {
            let compares = whole.compares().enumerate();
            let compares = compares.filter_map(|(at, pair)| (at != missing).then_some(pair));
            agrees(&Network::from_compares(whole.inputs(), compares).expect("a valid network"));
        }
    }
}
