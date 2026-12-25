//! Broken networks and broken files must fail, each with the error that names
//! the broken rule. Each test guards one rule that the reader or a check
//! enforces.

use sortnet_network::check::{self, MAX_PROOF_INPUTS};
use sortnet_network::data::{self, DataNetwork};
use sortnet_network::{
    CheckError, DataError, MergeNetwork, Network, NetworkError, Pair, ParseError, ParseProblem,
    Rng, SortingNetwork,
};
use sortnet_testkit::data::{count, pair, plain};

const SORT_4: &str = "\
# Sorting network for 4 inputs, 5 CEs, 3 layers.
[(0,2),(1,3)]
[(0,1),(2,3)]
[(1,2)]
";

/// `without_compare` returns `network` with the compare at `index` of the flat
/// list of `network` removed.
fn without_compare(network: &Network, index: usize) -> Network {
    let compares = network
        .compares()
        .enumerate()
        .filter(|&(i, _)| i != index)
        .map(|(_, pair)| pair);
    Network::from_compares(network.inputs(), compares).expect("a valid network")
}

#[test]
fn a_valid_text_parses() {
    let file = data::parse(SORT_4).expect("a valid network");
    assert!(matches!(file.network, DataNetwork::Sorting(_)));
    assert_eq!(file.network.network().compare_count(), 5);
}

#[test]
fn a_pair_needs_its_first_position_below_its_second() {
    for (lo, hi) in [(2, 1), (3, 3)] {
        assert_eq!(Pair::new(lo, hi), Err(NetworkError::PairOrder { lo, hi }));
    }
}

/// The first line is a header whose counts match the network. Every other line is a comment
/// or a layer of at least one pair. The two positions of a pair ascend, lie below the input
/// count, and stand in one pair of the layer.
#[test]
fn a_broken_text_names_the_line_and_the_broken_rule() {
    for (whole, broken, message) in [
        (
            "[(1,2)]",
            "[(2,1)]",
            "line 4: pair (2,1) does not have its first position below its second",
        ),
        (
            "[(1,2)]",
            "[(1,4)]",
            "line 4: position 4 is not below the input count 4",
        ),
        ("[(1,2)]", "[]", "line 4: a layer holds no pair"),
        (
            "[(1,2)]",
            "(1,2)",
            "line 4: the line is not a layer such as \"[(0,2),(1,3)]\"",
        ),
        (
            "[(1,2)]",
            "[(1,x)]",
            "line 4: the line is not a layer such as \"[(0,2),(1,3)]\"",
        ),
        (
            "(2,3)]",
            "(1,3)]",
            "line 3: position 1 appears twice in one layer",
        ),
        (
            "5 CEs",
            "6 CEs",
            "line 1: the header states 6 CEs, but the network has 5",
        ),
        (
            "3 layers",
            "4 layers",
            "line 1: the header states 4 layers, but the network has 3",
        ),
        (
            "Sorting network",
            "Sorting net",
            "line 1: the line is not a header",
        ),
        (SORT_4, "", "line 1: the line is not a header"),
    ] {
        let error = data::parse(&SORT_4.replace(whole, broken)).expect_err(broken);
        assert!(error.to_string().starts_with(message), "{error}");
    }
}

#[test]
fn a_merging_network_states_its_two_parts() {
    let parts = "# Inputs 0 to 1 and inputs 2 to 3 must each be sorted already.\n";
    let merge_4 = format!(
        "# Merging network for 4 inputs, 3 CEs, 2 layers.\n{parts}[(0,2),(1,3)]\n[(1,2)]\n"
    );
    let file = data::parse(&merge_4).expect("a valid merging network");
    let DataNetwork::Merging(merging) = &file.network else {
        panic!("a merging network reads as one");
    };
    assert_eq!((merging.left(), merging.right()), (2, 2));
    assert_eq!(data::write(&file), merge_4);

    for (whole, broken) in [("2 to 3", "3 to 3"), ("2 to 3", "2 to 4"), (parts, "")] {
        let (line, problem) = (2, ParseProblem::Split);
        let error = data::parse(&merge_4.replace(whole, broken));
        assert_eq!(error, Err(ParseError { line, problem }), "{broken}");
    }
}

#[test]
fn a_file_name_must_state_the_kind_and_the_input_count() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("broken-data");
    std::fs::create_dir_all(&dir).expect("the test folder can be made");
    let read = |name: &str| {
        let path = dir.join(name);
        std::fs::write(&path, SORT_4).expect("the test file can be written");
        data::read(&path)
    };
    read("sort-004.txt").expect("the name matches the content");
    for name in ["sort-008.txt", "merge-004.txt"] {
        let answer = read(name);
        assert!(
            matches!(answer, Err(DataError::NameMismatch { .. })),
            "{answer:?}"
        );
    }
    assert!(matches!(read("net-4.txt"), Err(DataError::FileName { .. })));
}

#[test]
fn a_network_that_misses_a_compare_fails_its_proof_with_a_true_counter_example() {
    let network = plain("sort-016.txt");
    for index in [0, 30, network.compare_count() - 1] {
        let broken = without_compare(&network, index);
        let error = SortingNetwork::prove(broken.clone()).expect_err("the network is broken");
        let CheckError::UnsortedZeroOne { input, output } = error else {
            panic!("compare {index}: {error}");
        };
        let mut values = input;
        broken.apply(&mut values);
        assert_eq!(values, output, "compare {index}");
        assert!(values.windows(2).any(|w| w[0] && !w[1]), "compare {index}");
    }
}

#[test]
fn a_proof_refuses_more_than_32_inputs() {
    let network = Network::new(MAX_PROOF_INPUTS + 1, vec![]).expect("a network without compares");
    assert_eq!(
        SortingNetwork::prove(network),
        Err(CheckError::TooWideToProve {
            inputs: MAX_PROOF_INPUTS + 1
        })
    );
}

#[test]
fn the_random_checks_find_a_missing_compare_in_a_wide_network() {
    let network = plain("sort-064.txt");
    let broken = without_compare(&network, network.compare_count() - 1);
    let mut rng = Rng::new(1);
    assert!(matches!(
        check::random_zero_one(&broken, &mut rng, 1 << 16),
        Err(CheckError::UnsortedZeroOne { .. })
    ));
    assert!(matches!(
        check::random_integers(&broken, &mut rng, 100_000),
        Err(CheckError::UnsortedIntegers { .. })
    ));
}

#[test]
fn a_merging_network_that_misses_a_compare_fails_its_proof() {
    let merging = MergeNetwork::batcher(count(8), count(8)).expect("two parts of eight merge");
    let network = merging.network().clone();
    let broken = without_compare(&network, 3);
    assert!(matches!(
        MergeNetwork::prove(broken, 8),
        Err(CheckError::UnsortedZeroOne { .. })
    ));
    for left in [0, 16] {
        let error = CheckError::Split { left, inputs: 16 };
        assert_eq!(MergeNetwork::prove(network.clone(), left), Err(error));
    }
}

#[test]
fn two_networks_side_by_side_sort_their_own_inputs() {
    let sort_4 = plain("sort-004.txt");
    let joined = sort_4.beside(&sort_4).expect("8 inputs fit");
    assert_eq!(joined.inputs(), 8);
    assert_eq!(joined.layers().len(), 3);
    assert_eq!(joined.compare_count(), 10);
    let mut values = [4, 3, 2, 1, 8, 7, 6, 5];
    joined.apply(&mut values);
    assert_eq!(values, [1, 2, 3, 4, 5, 6, 7, 8]);

    let wide = Network::new(u16::MAX, vec![]).expect("a network without compares");
    assert_eq!(wide.beside(&sort_4), Err(NetworkError::TooWide));
}

#[test]
fn regrouping_puts_each_compare_in_the_earliest_layer() {
    let compares = [pair(0, 1), pair(2, 3), pair(1, 2), pair(0, 3), pair(4, 5)];
    let network = Network::from_compares(6, compares).expect("valid compares");
    let layers: Vec<String> = network.layers().iter().map(data::layer_text).collect();
    assert_eq!(layers, ["[(0,1),(2,3),(4,5)]", "[(1,2),(0,3)]"]);
    assert_eq!(
        Network::from_compares(4, [pair(1, 4)]),
        Err(NetworkError::OutOfRange {
            position: 4,
            inputs: 4
        })
    );
}
