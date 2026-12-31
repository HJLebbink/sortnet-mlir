//! `SortingNetwork::prove` and `SelectionNetwork::prove` follow the states that a network can
//! reach. On small networks the answer of a proof has to equal the answer of a check that runs
//! every input of 0s and 1s.

use sortnet_network::{CheckError, Network, Pair, Rng, SelectionNetwork, SortingNetwork};
use sortnet_testkit::data::{pair, plain};

/// `holds` runs `network` on every input of 0s and 1s, and returns whether every output passes
/// `check`.
fn holds(network: &Network, check: impl Fn(&[bool]) -> bool) -> bool {
    (0_u32..1 << network.inputs()).all(|bits| {
        let input = (0..network.inputs()).map(|position| bits >> position & 1 == 1);
        let mut values: Vec<bool> = input.collect();
        network.apply(&mut values);
        check(&values)
    })
}

/// `selects` returns whether the positions `outputs` of `values` hold as many 1s as possible.
/// The compares move values and change none, so `values` holds every 1 of the input.
fn selects(values: &[bool], outputs: &[u16]) -> bool {
    let kept = outputs
        .iter()
        .filter(|&&at| values[usize::from(at)])
        .count();
    kept == outputs.len().min(values.iter().filter(|&&bit| bit).count())
}

/// `sort_agrees` compares the proof that `network` sorts with a run of every input, and checks the
/// input that a failed proof names. The answer is whether the network sorts.
fn sort_agrees(network: &Network) -> bool {
    let sorts = holds(network, |values| values.is_sorted());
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

/// `selection_agrees` compares the proof that `network` moves the largest values onto `outputs`
/// with a run of every input, and checks the input that a failed proof names. The answer is
/// whether the network moves the largest values onto the outputs.
fn selection_agrees(network: &Network, outputs: &[u16]) -> bool {
    let right = holds(network, |values| selects(values, outputs));
    match SelectionNetwork::prove(network.clone(), outputs.to_vec()) {
        Ok(_) => assert!(right, "a proof of a wrong {outputs:?} of {network:?}"),
        Err(CheckError::MissingZeroOne {
            input,
            found,
            wanted,
        }) => {
            assert!(!right, "no proof of a right {outputs:?} of {network:?}");
            let mut values = input;
            network.apply(&mut values);
            assert!(!selects(&values, outputs), "{outputs:?} of {network:?}");
            assert!(found < wanted, "{outputs:?} of {network:?}");
        }
        Err(e) => panic!("{e}: {outputs:?} of {network:?}"),
    }
    right
}

/// Networks of random compares, from too few compares to join the positions up to enough compares
/// to sort. The outputs of the selection are random positions.
#[test]
fn the_proofs_of_a_random_network_agree_with_every_input() {
    let mut rng = Rng::new(1);
    let (mut sorting, mut selecting) = (0, 0);
    for _ in 0..4_000 {
        let inputs = 1 + rng.next_u64() % 9;
        let compares: Vec<Pair> = (0..rng.next_u64() % 120)
            .filter_map(|_| {
                let [a, b] = [(); 2].map(|()| (rng.next_u64() % inputs) as u16);
                (a != b).then(|| pair(a.min(b), a.max(b)))
            })
            .collect();
        let network = Network::from_compares(inputs as u16, compares).expect("a valid network");
        sorting += usize::from(sort_agrees(&network));
        let first = rng.next_u64() % inputs;
        // The last positions hold the largest values more often than other positions do.
        let outputs = (first as u16..inputs as u16)
            .filter(|&at| u64::from(at) + 1 == inputs || !rng.next_u64().is_multiple_of(8));
        selecting += usize::from(selection_agrees(&network, &outputs.collect::<Vec<u16>>()));
    }
    assert!((400..3_600).contains(&sorting), "{sorting} networks sort");
    assert!(
        (400..3_600).contains(&selecting),
        "{selecting} networks select"
    );
}

/// A network that lacks one compare is close to a network that sorts, so few inputs show the fault.
#[test]
fn the_proofs_agree_with_every_input_when_one_compare_is_missing() {
    for name in [
        "sort-004.txt",
        "sort-006.txt",
        "sort-006-masks.txt",
        "sort-008.txt",
        "sort-010.txt",
    ] {
        let whole = plain(name);
        let inputs = whole.inputs();
        assert!(sort_agrees(&whole), "{name}");
        for missing in 0..whole.compare_count() {
            let compares = whole.compares().enumerate();
            let compares = compares.filter_map(|(at, pair)| (at != missing).then_some(pair));
            let network = Network::from_compares(inputs, compares).expect("a valid network");
            sort_agrees(&network);
            for first in 0..inputs {
                selection_agrees(&network, &(first..inputs).collect::<Vec<u16>>());
            }
        }
    }
}
