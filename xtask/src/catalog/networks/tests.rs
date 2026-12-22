use super::*;
use crate::fixtures::{self, find, first_at};

/// Every sort uses the matrix construction over the fewest registers that hold the values
/// and that a network of `data/` sorts. Above those networks, and for the two 16-bit
/// floats, the count is a power of two. A sort of one register is the bitonic sorter.
#[test]
fn registers_round_up_to_a_network_of_the_data_folder() {
    let sorters = sorters(fixtures::root()).expect("data/ holds the networks");
    let count = |length, lanes| registers_for(length, lanes, Element::U32, &sorters);
    assert_eq!(count(16, 16), 1);
    assert_eq!(count(2, 2), 1);
    assert_eq!(count(17, 16), 2);
    assert_eq!(count(48, 16), 4);
    assert_eq!(count(96, 16), 6);
    assert_eq!(count(224, 16), 16);
    assert_eq!(count(384, 16), 24);
    assert_eq!(count(128, 2), 64);
    assert_eq!(count(512, 2), 256);
    assert_eq!(registers_for(96, 16, Element::F16, &sorters), 8);
}

/// The catalog of the repository picks the network of `data/` for values
/// in one register, and a padded matrix network for more values.
#[test]
fn the_catalog_picks_the_matrix_network_beyond_one_register() {
    let functions = fixtures::sorts();
    let u32_16 = find(functions, "sortnet_sort_u32_16_asc");
    assert!(matches!(
        first_at(u32_16, "avx512").source,
        Source::File { .. }
    ));
    assert!(matches!(
        first_at(u32_16, "avx2").source,
        Source::Matrix {
            registers: 2,
            lanes: 8,
            ..
        }
    ));
    let u32_17 = find(functions, "sortnet_sort_u32_17_asc");
    assert_eq!(first_at(u32_17, "avx512").network.inputs(), 32);
    assert_eq!(first_at(u32_17, "avx512").path(), Some("data/sort-002.txt"));
    let u64_128 = find(functions, "sortnet_sort_u64_128_desc");
    assert!(matches!(
        first_at(u64_128, "sse42").source,
        Source::Matrix {
            registers: 64,
            lanes: 2,
            ..
        }
    ));
    let u8_64 = find(functions, "sortnet_sort_u8_64_asc");
    assert_eq!(first_at(u8_64, "avx512").path(), Some("data/sort-064.txt"));
    assert!(matches!(
        first_at(u8_64, "avx512").source,
        Source::File { .. }
    ));
}

/// A sort of more values than a register holds has the matrix network
/// first and the network of `data/` for the length of the sort second, so that
/// the generator can keep the faster network (design decision D22).
#[test]
fn beyond_one_register_the_network_of_data_is_the_second_candidate() {
    let functions = fixtures::sorts();
    // Index 0 is AVX-512 (`FEATURE_SETS`).
    let u32_17 = &find(functions, "sortnet_sort_u32_17_asc").candidates[0];
    assert_eq!(u32_17.len(), 2, "the matrix network and the file");
    assert!(matches!(
        u32_17[0].source,
        Source::Matrix {
            registers: 2,
            lanes: 16,
            ..
        }
    ));
    assert!(matches!(u32_17[1].source, Source::File { .. }));
    assert_eq!(u32_17[1].path(), Some("data/sort-017.txt"));
    assert_eq!(
        u32_17[1].network.inputs(),
        17,
        "the second candidate pads nothing"
    );
    assert_eq!(
        u32_17[0].describe(),
        "the matrix network of 2 registers of 16 values from data/sort-002.txt (design \
         decision D1)"
    );
    assert_eq!(u32_17[1].describe(), "data/sort-017.txt");
}

/// A sort whose values fit in one register keeps the network of `data/` and offers
/// the bitonic sorter of the register beside the network of `data/`, so that the
/// model of the feature set can keep either (design decision D22). The matrix
/// construction proves every round the construction appends, which makes the
/// bitonic sorter of 16 values a sorting network of 16 inputs
/// (`docs/design-rules.md` rule 1).
#[test]
fn a_one_register_sort_offers_the_bitonic_sorter_as_its_second_candidate() {
    let functions = fixtures::sorts();
    // Index 0 is AVX-512 (`FEATURE_SETS`), where one register holds 16 `u32`.
    let candidates = &find(functions, "sortnet_sort_u32_16_asc").candidates[0];
    assert_eq!(
        candidates.len(),
        2,
        "the network of the file and the bitonic sorter"
    );
    assert!(matches!(candidates[0].source, Source::File { .. }));
    assert!(matches!(
        candidates[1].source,
        Source::Matrix {
            columns: Columns::Bitonic,
            registers: 1,
            lanes: 16
        }
    ));
    assert_eq!(candidates[0].describe(), "data/sort-016.txt");
    assert_eq!(
        candidates[1].describe(),
        "the matrix network of 1 registers of 16 values from the bitonic construction (design \
         decision D1)"
    );
    assert_eq!(
        candidates[1].network.inputs(),
        16,
        "the bitonic candidate is of one register of 16 values"
    );
    SortingNetwork::prove(candidates[1].network.clone())
        .expect("the bitonic sorter of 16 values sorts every input");
}

/// `data/` holds two networks of 56 inputs: the network of the rule of design
/// decision D1 and the network of fewer layers. The second joins every sort
/// of 56 values that holds the first, and no function of another length, so
/// that the two compete at one set of functions and the model keeps the cheaper
/// of the two (design decision D22). The second joins last, so that a tie keeps the
/// rule. The network has 56 inputs, past the reach of a proof, so the random checks
/// of `crates/tools/sortnet-network/tests/data_files.rs` are what show that the
/// network sorts.
#[test]
fn the_second_network_of_56_inputs_joins_where_the_network_of_the_file_joins() {
    let functions = fixtures::sorts();
    for function in functions {
        for (feature_set, variants) in function.feature_sets().iter().zip(&function.candidates) {
            let files: Vec<&str> = variants
                .iter()
                .filter_map(|variant| variant.path())
                .collect();
            let plain = variants.iter().any(|variant| {
                matches!(variant.source, Source::File { .. })
                    && variant.path() == Some("data/sort-056.txt")
            });
            let offered = variants
                .iter()
                .any(|variant| variant.path() == Some("data/sort-056-layers.txt"));
            assert_eq!(
                offered, plain,
                "{} at {} offers the second network of 56 inputs beside the first: {files:?}",
                function.symbol, feature_set.title,
            );
            assert_eq!(
                offered,
                function.length() == 56 && !function.element().needs_power_of_two_lanes(),
                "{} at {} offers the second network of 56 inputs: {offered}",
                function.symbol,
                feature_set.title,
            );
            if offered {
                let last = variants.last().expect("a candidate list is never empty");
                assert_eq!(
                    last.path(),
                    Some("data/sort-056-layers.txt"),
                    "{} at {} offers the second network of 56 inputs last: {files:?}",
                    function.symbol,
                    feature_set.title,
                );
                assert_eq!(
                    last.network.inputs(),
                    56,
                    "{}: the second network of 56 inputs pads nothing",
                    function.symbol
                );
            }
        }
    }
}

/// Each of the four lengths holds a network of the length in `data/`, so every sort
/// of one of the four lengths has that network among the candidates of the sort at
/// every feature set that reaches an instruction at 56 lanes of the type. The two
/// 16-bit floats are the exception the rule of design decision D1 already makes: a
/// network of a count of float lanes that is not a power of two reaches no machine
/// instruction, so only the padded matrix network is the candidate of the floats.
#[test]
fn a_new_length_offers_the_network_of_its_own_length_as_a_candidate() {
    let functions = fixtures::sorts();
    for length in [28, 34, 40, 44] {
        let file = format!("data/sort-{length:03}.txt");
        for element in Element::ALL {
            for order in Order::ALL {
                let name = format!(
                    "sortnet_sort_{}_{length}_{}",
                    element.name(),
                    order.suffix()
                );
                let function = find(functions, &name);
                for (feature_set, variants) in
                    function.feature_sets().iter().zip(&function.candidates)
                {
                    let files: Vec<&str> = variants
                        .iter()
                        .filter_map(|variant| variant.path())
                        .collect();
                    let offered = variants
                        .iter()
                        .any(|variant| variant.path() == Some(file.as_str()));
                    assert_eq!(
                        offered,
                        !element.needs_power_of_two_lanes(),
                        "{} at {} offers {file}: {files:?}",
                        function.symbol,
                        feature_set.title,
                    );
                    if offered {
                        let own = variants
                            .iter()
                            .find(|variant| variant.path() == Some(file.as_str()))
                            .expect("the check above found the network of the length");
                        assert_eq!(
                            own.network.inputs(),
                            length,
                            "{}: the network of {length} inputs pads nothing",
                            function.symbol
                        );
                        assert!(
                            matches!(own.source, Source::File { .. }),
                            "{}",
                            function.symbol
                        );
                    }
                }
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

/// `data/` holds two networks of six inputs: the network of the rule of design
/// decision D1 and the second candidate of a sort of six 64-bit values. The
/// rule keeps the file of the rule, which [`sorters`] reads as the single network
/// of the length, and the second network joins the list last, so that a tie keeps
/// the rule. The second network joins the sorts of a 64-bit type at a 512-bit
/// register alone, where a layer of a network costs one write to a mask register.
#[test]
fn the_second_six_value_network_joins_the_64_bit_sorts_of_one_register_only() {
    let functions = fixtures::sorts();
    for function in functions {
        for (feature_set, variants) in function.feature_sets().iter().zip(&function.candidates) {
            let offered = variants
                .iter()
                .any(|variant| variant.path() == Some("data/sort-006-masks.txt"));
            assert_eq!(
                offered,
                function.length() == 6
                    && function.element().bits() == 64
                    && feature_set.mask_registers(),
                "{} at {} offers the second six-value network: {offered}",
                function.symbol,
                feature_set.title,
            );
        }
    }
    let u64_6 = find(functions, "sortnet_sort_u64_6_asc");
    let candidates = &u64_6.candidates[0];
    assert_eq!(
        candidates[0].path(),
        Some("data/sort-006.txt"),
        "the network of the rule is still the first candidate"
    );
    assert_eq!(candidates[2].path(), Some("data/sort-006-masks.txt"));
    assert_eq!(
        candidates[2].network.inputs(),
        6,
        "the second network pads nothing"
    );
    SortingNetwork::prove(candidates[2].network.clone())
        .expect("the second network of six values sorts every input");
}

/// A sort of one register whose length is no power of two pads the bitonic
/// sorter of the sort to the next power of two, the way the matrix network of
/// several registers pads, because the construction takes a power of two of
/// lanes.
#[test]
fn a_one_register_sort_pads_the_bitonic_sorter_to_a_power_of_two() {
    let functions = fixtures::sorts();
    // Index 0 is AVX-512 (`FEATURE_SETS`), where one register holds 16 `u32`.
    for (length, width) in [(6, 8), (12, 16), (16, 16)] {
        let name = format!("sortnet_sort_u32_{length}_asc");
        let bitonic = &find(functions, &name).candidates[0][1];
        assert_eq!(
            bitonic.source,
            Source::Matrix {
                columns: Columns::Bitonic,
                registers: 1,
                lanes: width,
            },
            "{length} values fit in one register of 16 lanes"
        );
        assert_eq!(bitonic.network.inputs(), width, "{name} pads to {width}");
    }
}

/// The sizes with no network of the sizes of `data/` get a matrix network at
/// every feature set and for every element type, over the registers of
/// [`registers_for`]. The sort pads nothing where the values fill the registers. The network of `data/` of that input
/// count sorts the columns where `data/` holds a network of that count. Above the
/// reach of a network of `data/`, the widest network of `data/` sorts the columns,
/// over as many lanes as needed.
#[test]
fn the_sizes_without_a_network_of_their_own_are_matrix_networks() {
    let functions = fixtures::sorts();
    let sorters = sorters(fixtures::root()).expect("data/ holds the networks");
    const WIDEST_NETWORK_IN_DATA: u16 = 128;
    for &length in LENGTHS_WITHOUT_A_NETWORK.iter() {
        for element in Element::ALL {
            if element.needs_power_of_two_lanes() && !length.is_power_of_two() {
                continue;
            }
            for order in Order::ALL {
                let name = format!(
                    "sortnet_sort_{}_{length}_{}",
                    element.name(),
                    order.suffix()
                );
                let function = find(functions, &name);
                for (feature_set, variants) in
                    function.feature_sets().iter().zip(&function.candidates)
                {
                    let bits = element.bits();
                    let lanes = feature_set.register_bits / bits;
                    let registers = registers_for(length, lanes, element, &sorters);
                    assert_eq!(
                        variants.len(),
                        1,
                        "{name} at {} has no network of data/ to choose instead",
                        feature_set.title
                    );
                    let variant = &variants[0];
                    assert!(
                        matches!(
                            variant.source,
                            Source::Matrix {
                                registers: built_registers,
                                lanes: built_lanes,
                                ..
                            } if built_registers == registers && built_lanes == lanes
                        ),
                        "{name} at {}",
                        feature_set.title
                    );
                    assert_eq!(variant.network.inputs(), registers * lanes, "{name}");
                    let file = if registers > WIDEST_NETWORK_IN_DATA {
                        let lanes = registers / WIDEST_NETWORK_IN_DATA;
                        format!("data/sort-{WIDEST_NETWORK_IN_DATA:03}.txt over {lanes} lanes")
                    } else {
                        format!("data/sort-{registers:03}.txt")
                    };
                    assert_eq!(
                        variant.provenance(),
                        file,
                        "{name} at {}",
                        feature_set.title
                    );
                }
            }
        }
    }
}

/// 512 values of 64 bits at SSE4.2 fill 256 registers of 2 values, which
/// is the widest array the catalog holds and above the reach of `data/`.
/// The columns of the array are sorted by the 128-input network of `data/` built
/// as a matrix of 2 lanes.
#[test]
fn the_widest_sort_builds_its_column_sorter_from_the_widest_network() {
    let functions = fixtures::sorts();
    let u64_512 = find(functions, "sortnet_sort_u64_512_asc");
    assert!(matches!(
        first_at(u64_512, "sse42").source,
        Source::Matrix {
            columns: Columns::Copied { .. },
            registers: 256,
            lanes: 2
        }
    ));
    assert_eq!(
        first_at(u64_512, "sse42").provenance(),
        "data/sort-128.txt over 2 lanes"
    );
}
