//! Broken networks and broken files must fail, each with the error that names
//! the broken rule. Each test guards one rule that the reader or a check
//! enforces.

use sortnet_network::check::{self, MAX_PROOF_INPUTS};
use sortnet_network::data::{self, DataNetwork};
use sortnet_network::{
    CheckError, Count, DataError, MergeNetwork, Network, NetworkError, Pair, ParseError,
    ParseProblem, Rng, SortingNetwork,
};
use sortnet_testkit::data::{count, pair, plain};

const SORT_4: &str = "\
# Sorting network for 4 inputs, 5 CEs, 3 layers.
[(0,2),(1,3)]
[(0,1),(2,3)]
[(1,2)]
";

fn parse_problem(text: &str) -> ParseError {
    data::parse(text).expect_err("the text is broken")
}

/// `without_compare` returns `network` with the compare at `index` of its flat
/// list removed.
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
    assert_eq!(
        Pair::new(2, 1),
        Err(NetworkError::PairOrder { lo: 2, hi: 1 })
    );
    assert_eq!(
        Pair::new(3, 3),
        Err(NetworkError::PairOrder { lo: 3, hi: 3 })
    );
    let text = SORT_4.replace("[(1,2)]", "[(2,1)]");
    assert_eq!(
        parse_problem(&text),
        ParseError {
            line: 4,
            problem: ParseProblem::Network(NetworkError::PairOrder { lo: 2, hi: 1 }),
        }
    );
}

#[test]
fn a_position_must_be_below_the_input_count() {
    let text = SORT_4.replace("[(1,2)]", "[(1,4)]");
    assert_eq!(
        parse_problem(&text),
        ParseError {
            line: 4,
            problem: ParseProblem::Network(NetworkError::OutOfRange {
                position: 4,
                inputs: 4
            }),
        }
    );
}

#[test]
fn a_position_appears_at_most_once_in_a_layer() {
    let text = SORT_4.replace("[(0,1),(2,3)]", "[(0,1),(1,3)]");
    assert_eq!(
        parse_problem(&text),
        ParseError {
            line: 3,
            problem: ParseProblem::Network(NetworkError::RepeatedInLayer { position: 1 }),
        }
    );
}

#[test]
fn a_layer_holds_at_least_one_pair() {
    let text = SORT_4.replace("[(1,2)]", "[]");
    assert_eq!(
        parse_problem(&text).problem,
        ParseProblem::Network(NetworkError::EmptyLayer)
    );
}

#[test]
fn the_header_counts_must_match_the_network() {
    let text = SORT_4.replace("5 CEs", "6 CEs");
    assert_eq!(
        parse_problem(&text),
        ParseError {
            line: 1,
            problem: ParseProblem::Count {
                count: Count::Compares,
                header: 6,
                actual: 5
            },
        }
    );
    let text = SORT_4.replace("3 layers", "4 layers");
    assert!(matches!(
        parse_problem(&text).problem,
        ParseProblem::Count {
            count: Count::Layers,
            header: 4,
            actual: 3
        }
    ));
}

#[test]
fn the_first_line_must_be_a_header() {
    let text = SORT_4.replacen(
        "# Sorting network for 4 inputs",
        "# Sorting net for 4 inputs",
        1,
    );
    assert_eq!(
        parse_problem(&text),
        ParseError {
            line: 1,
            problem: ParseProblem::Header
        }
    );
    assert_eq!(parse_problem("").problem, ParseProblem::Header);
}

#[test]
fn every_other_line_is_a_comment_or_a_layer() {
    let text = SORT_4.replace("[(1,2)]", "(1,2)");
    assert_eq!(
        parse_problem(&text),
        ParseError {
            line: 4,
            problem: ParseProblem::Layer
        }
    );
    let text = SORT_4.replace("[(1,2)]", "[(1,x)]");
    assert_eq!(parse_problem(&text).problem, ParseProblem::Layer);
}

#[test]
fn a_merging_network_states_its_two_parts() {
    let merge_4 = "\
# Merging network for 4 inputs, 3 CEs, 2 layers.
# Inputs 0 to 1 and inputs 2 to 3 must each be sorted already.
[(0,2),(1,3)]
[(1,2)]
";
    let file = data::parse(merge_4).expect("a valid merging network");
    let DataNetwork::Merging(merging) = &file.network else {
        panic!("a merging network reads as one");
    };
    assert_eq!((merging.left(), merging.right()), (2, 2));
    assert_eq!(data::write(&file), merge_4);

    for broken in [
        merge_4.replace(
            "# Inputs 0 to 1 and inputs 2 to 3",
            "# Inputs 0 to 1 and inputs 3 to 3",
        ),
        merge_4.replace(
            "# Inputs 0 to 1 and inputs 2 to 3",
            "# Inputs 0 to 1 and inputs 2 to 4",
        ),
        merge_4.replace(
            "# Inputs 0 to 1 and inputs 2 to 3 must each be sorted already.\n",
            "",
        ),
    ] {
        assert_eq!(
            parse_problem(&broken),
            ParseError {
                line: 2,
                problem: ParseProblem::Split
            }
        );
    }
}

#[test]
fn a_file_name_must_state_the_kind_and_the_input_count() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("broken-data");
    std::fs::create_dir_all(&dir).expect("the test folder can be made");
    for (name, expect_mismatch) in [
        ("sort-008.txt", true),
        ("merge-004.txt", true),
        ("net-4.txt", false),
    ] {
        let path = dir.join(name);
        std::fs::write(&path, SORT_4).expect("the test file can be written");
        let error = data::read(&path).expect_err("the name does not match the content");
        match error {
            DataError::NameMismatch { .. } => assert!(expect_mismatch, "{name}"),
            DataError::FileName { .. } => assert!(!expect_mismatch, "{name}"),
            other @ (DataError::Io { .. } | DataError::Parse { .. }) => panic!("{name}: {other}"),
        }
    }
    let path = dir.join("sort-004.txt");
    std::fs::write(&path, SORT_4).expect("the test file can be written");
    data::read(&path).expect("the name matches the content");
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
    assert_eq!(
        MergeNetwork::prove(network.clone(), 0),
        Err(CheckError::Split {
            left: 0,
            inputs: 16
        })
    );
    assert_eq!(
        MergeNetwork::prove(network, 16),
        Err(CheckError::Split {
            left: 16,
            inputs: 16
        })
    );
}

#[test]
fn two_networks_side_by_side_sort_their_own_inputs() {
    let sort_4 = data::parse(SORT_4)
        .expect("a valid network")
        .network
        .network()
        .clone();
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
    let layers: Vec<Vec<Pair>> = network
        .layers()
        .iter()
        .map(|l| l.pairs().to_vec())
        .collect();
    assert_eq!(
        layers,
        vec![
            vec![pair(0, 1), pair(2, 3), pair(4, 5)],
            vec![pair(1, 2), pair(0, 3)]
        ]
    );
    assert_eq!(
        Network::from_compares(4, [pair(1, 4)]),
        Err(NetworkError::OutOfRange {
            position: 4,
            inputs: 4
        })
    );
}
