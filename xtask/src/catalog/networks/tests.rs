use super::*;
use crate::fixtures::{self, at_feature_set, find};

/// Every sort uses the matrix construction over the fewest registers that hold the values
/// and that a network of `data/` sorts. Above the networks of `data/`, and for the two
/// 16-bit floats, the count is a power of two. A sort of one register is the bitonic
/// sorter.
#[test]
fn registers_round_up_to_a_network_of_the_data_folder() {
    let sorters = sorters(fixtures::root()).expect("data/ holds the networks");
    for (length, lanes, element, registers) in [
        (16, 16, Element::U32, 1),
        (2, 2, Element::U32, 1),
        (17, 16, Element::U32, 2),
        (48, 16, Element::U32, 4),
        (96, 16, Element::U32, 6),
        (224, 16, Element::U32, 16),
        (384, 16, Element::U32, 24),
        (128, 2, Element::U32, 64),
        (512, 2, Element::U32, 256),
        (96, 16, Element::F16, 8),
    ] {
        let count = registers_for(length, lanes, element, &sorters);
        assert_eq!(count, registers, "{length} values in {lanes} lanes");
    }
}

/// The candidates of a sort, each with the count of inputs of the network, in the order of
/// the list. A tie keeps the first (design decision D22).
///
/// - In one register, the network of `data/` stands before the bitonic sorter, which pads
///   the values to a power of two, because the construction takes a power of two of lanes.
/// - Beyond one register, the padded matrix network stands before the network of `data/`
///   for the length of the sort, which pads nothing.
/// - The widest sort of the catalog fills 256 registers of 2 values. The columns are above
///   the reach of `data/`, so a matrix of 2 lanes over the widest network sorts the columns.
#[test]
fn a_sort_offers_the_networks_of_its_size_in_order() {
    for (name, feature_set, expected) in [
        (
            "u32_16_asc",
            "avx512",
            "file(data/sort-016.txt) 16, matrix(bitonic,1,16) 16",
        ),
        (
            "u32_12_asc",
            "avx512",
            "file(data/sort-012.txt) 12, matrix(bitonic,1,16) 16",
        ),
        (
            "u32_6_asc",
            "avx512",
            "file(data/sort-006.txt) 6, matrix(bitonic,1,8) 8",
        ),
        (
            "u8_64_asc",
            "avx512",
            "file(data/sort-064.txt) 64, matrix(bitonic,1,64) 64",
        ),
        (
            "u32_16_asc",
            "avx2",
            "matrix(data/sort-002.txt,2,8) 16, file(data/sort-016.txt) 16",
        ),
        (
            "u32_17_asc",
            "avx512",
            "matrix(data/sort-002.txt,2,16) 32, file(data/sort-017.txt) 17",
        ),
        (
            "u64_128_desc",
            "sse42",
            "matrix(data/sort-064.txt,64,2) 128, file(data/sort-128.txt) 128",
        ),
        (
            "u64_512_asc",
            "sse42",
            "matrix(data/sort-128.txt over 2 lanes,256,2) 512",
        ),
    ] {
        let function = find(fixtures::sorts(), &format!("sortnet_sort_{name}"));
        let (_, variants) = at_feature_set(function, feature_set);
        let offered: Vec<String> = variants
            .iter()
            .map(|variant| format!("{} {}", variant.spec(), variant.inputs()))
            .collect();
        assert_eq!(offered.join(", "), expected, "{name} at {feature_set}");
    }
}

/// The matrix construction proves every round that the construction appends, which makes
/// the bitonic sorter of 16 values a sorting network (`docs/design-rules.md` rule 1), and
/// the second network of six values sorts every input too.
#[test]
fn the_second_candidates_of_one_register_sort_every_input() {
    for (name, at, words) in [
        (
            "sortnet_sort_u32_16_asc",
            1,
            "the matrix network of 1 registers of 16 values from the bitonic construction \
             (design decision D1)",
        ),
        ("sortnet_sort_u64_6_asc", 2, "data/sort-006-masks.txt"),
    ] {
        let function = find(fixtures::sorts(), name);
        let variant = &at_feature_set(function, "avx512").1[at];
        assert_eq!(variant.describe(), words);
        SortingNetwork::prove(variant.network.clone()).expect(words);
    }
}

/// Every sort offers the network of `data/` for the length of the sort, which pads nothing.
/// The two 16-bit floats are the exception of design decision D1: a network of a count of
/// float lanes that is no power of two reaches no machine instruction.
///
/// Two lengths have a second network of `data/`, which stands last, so that a tie keeps the
/// network of the rule (design decision D22):
///
/// - The network of 56 inputs with fewer layers joins every sort that offers the first
///   network of 56 inputs. The network is past the reach of a proof, so the random checks of
///   `crates/tools/sortnet-network/tests/data_files.rs` show that the network sorts.
/// - The second network of six inputs joins the sorts of a 64-bit type at a 512-bit register
///   alone, where a layer of a network costs one write to a mask register.
#[test]
fn every_sort_offers_the_networks_of_its_own_length() {
    for function in fixtures::sorts() {
        let (length, element) = (function.length(), function.element());
        let reaches = !element.needs_power_of_two_lanes() || length.is_power_of_two();
        for (feature_set, variants) in function.feature_sets().iter().zip(&function.candidates) {
            let mut expected = Vec::new();
            if reaches && !LENGTHS_WITHOUT_A_NETWORK.contains(&length) {
                expected.push(format!("file(data/sort-{length:03}.txt)"));
            }
            if reaches && length == 56 {
                expected.push("file(data/sort-056-layers.txt)".to_string());
            }
            if length == 6 && element.bits() == 64 && feature_set.name == "avx512" {
                expected.push("file(data/sort-006-masks.txt)".to_string());
            }
            let files: Vec<&Variant> = variants
                .iter()
                .filter(|variant| matches!(variant.source, Source::File { .. }))
                .collect();
            let specs: Vec<String> = files.iter().map(|variant| variant.spec()).collect();
            let place = format!("{} at {}", function.symbol, feature_set.title);
            assert_eq!(specs, expected, "{place}");
            assert!(files.iter().all(|file| file.inputs() == length), "{place}");
            if let [_, second] = &specs[..] {
                assert_eq!(variants.last().map(Variant::spec).as_ref(), Some(second));
            }
        }
    }
}

/// The network of 52 inputs is the network of that length with the fewest layers
/// that the source list gives: 19 layers at 407 compares.
#[test]
fn the_network_of_52_inputs_holds_407_compares_in_19_layers() {
    let root = fixtures::root();
    for (file, compares, layers) in [
        ("data/sort-052.txt", 407, 19),
        ("data/sort-056.txt", 438, 20),
        ("data/sort-056-layers.txt", 455, 19),
        ("data/sort-028.txt", 159, 13),
        ("data/sort-034.txt", 213, 15),
        ("data/sort-040.txt", 269, 16),
        ("data/sort-044.txt", 311, 17),
    ] {
        let read = data::read(&root.join(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
        let DataNetwork::Sorting(sorting) = read.network else {
            panic!("{file} holds a sorting network");
        };
        let network = sorting.network();
        assert_eq!(network.compare_count(), compares, "{file}");
        assert_eq!(network.layers().len(), layers, "{file}");
    }
}

/// The sizes without a network of `data/` have one candidate at every feature set: the
/// matrix network over the registers of [`registers_for`]. The network of `data/` with that
/// count of inputs sorts the columns. Above the reach of `data/`, the widest network of
/// `data/` sorts the columns, over as many lanes as needed.
#[test]
fn the_sizes_without_a_network_of_their_own_are_matrix_networks() {
    let sorters = sorters(fixtures::root()).expect("data/ holds the networks");
    let sorts = fixtures::sorts().iter();
    for function in sorts.filter(|sort| LENGTHS_WITHOUT_A_NETWORK.contains(&sort.length())) {
        let element = function.element();
        for (feature_set, variants) in function.feature_sets().iter().zip(&function.candidates) {
            let lanes = feature_set.register_bits / element.bits();
            let registers = registers_for(function.length(), lanes, element, &sorters);
            let columns = match registers / 128 {
                2.. => format!("data/sort-128.txt over {} lanes", registers / 128),
                _ => format!("data/sort-{registers:03}.txt"),
            };
            let place = format!("{} at {}", function.symbol, feature_set.title);
            assert_eq!(variants.len(), 1, "{place}");
            let spec = format!("matrix({columns},{registers},{lanes})");
            assert_eq!(variants[0].spec(), spec, "{place}");
            assert_eq!(variants[0].inputs(), registers * lanes, "{place}");
        }
    }
}
