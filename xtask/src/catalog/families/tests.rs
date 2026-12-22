use super::*;
use crate::fixtures;
use crate::generation::{NEON_SET, SVE2_SET};

/// The front of a function is the whole registers that the shortest slice fills which the
/// drop-in sort hands to the function: one value more than the next smaller size, and at
/// least 9 values. One register has no front, and neither has a size between two registers.
#[test]
fn the_front_is_what_every_slice_of_the_function_fills() {
    let sizes = [2, 4, 6, 8, 10, 12, 16, 17, 20, 24, 32, 48, 64, 96, 128];
    let front = |element, length| front_of(element, length, sizes.into_iter());
    assert_eq!(front(Element::U32, 8), None);
    assert_eq!(front(Element::U32, 16), Some(8));
    assert_eq!(front(Element::U32, 20), None);
    assert_eq!(front(Element::U32, 24), Some(16));
    assert_eq!(front(Element::U32, 128), Some(96));
    assert_eq!(front(Element::U64, 8), None);
    assert_eq!(front(Element::U64, 12), Some(8));
    assert_eq!(front(Element::U8, 32), None);
    assert_eq!(front(Element::U8, 64), Some(32));
    assert_eq!(front(Element::F16, 64), None);
}

/// The merge family holds one function per size of the table of the family, per
/// type that the instructions compare and per end of the order, each with a single
/// candidate: the network of Batcher's odd-even merge of two sorted parts, which is
/// the routine of `cargo xtask network batcher --left n --right n`.
#[test]
fn the_merge_family_holds_every_size_type_and_end_of_its_table() {
    let functions = fixtures::merges();
    assert_eq!(
        MERGE_SIZES.len() * MERGE_ELEMENTS.len() * Order::ALL.len(),
        functions.len(),
        "the merge family holds another count of functions",
    );
    let mut symbols = BTreeSet::new();
    for function in functions {
        let half = function
            .part()
            .expect("a merge function names the count of values of each of its arrays");
        assert_eq!(function.family(), Kind::Merge, "{}", function.symbol);
        assert!(
            MERGE_SIZES.contains(&half),
            "{} merges two arrays of {half} values, which its table does not hold",
            function.symbol,
        );
        assert!(
            MERGE_ELEMENTS.contains(&function.element()),
            "{} merges {}, which its table does not hold",
            function.symbol,
            function.element().name(),
        );
        assert_eq!(function.length(), half * 2, "{}", function.symbol);
        assert!(
            function.k().is_none() && function.carried().is_none(),
            "{} carries nothing",
            function.symbol,
        );
        assert!(
            !function.extra_forms,
            "{} has a form the family has not",
            function.symbol,
        );
        assert_eq!(
            function.symbol,
            format!("sortnet_{}", function.method),
            "{} names its symbol beside its method",
            function.symbol,
        );
        assert_eq!(
            function.method,
            format!(
                "merge_{}_{half}x{half}_{}",
                function.element().name(),
                function.order.suffix()
            ),
            "{} names its type, both of its sizes and its end of the order",
            function.symbol,
        );
        assert_eq!(
            function.candidates.len(),
            function.feature_sets.len(),
            "{} holds a candidate at another count of feature sets",
            function.symbol,
        );
        for candidates in &function.candidates {
            assert_eq!(
                candidates.len(),
                1,
                "{} offers another network beside its merge",
                function.symbol,
            );
            let variant = &candidates[0];
            assert_eq!(
                variant.network.inputs(),
                function.length(),
                "{} applies a network of another width",
                function.symbol,
            );
            assert_eq!(
                variant.source,
                Source::Batcher { parts: half },
                "{} applies a network that is no odd-even merge of two parts",
                function.symbol,
            );
        }
        assert!(
            symbols.insert(function.symbol.clone()),
            "{} stands twice",
            function.symbol,
        );
    }
}

/// The network of the merge family merges two sorted parts and sorts nothing else: on
/// every pair of sorted halves of 0s and 1s the network answers with the sorted
/// whole, and the network is no sorting network, which is the whole cheapness of the
/// family. A network that sorted the values handed in would cost the sort beside the
/// merge (`docs/design-rules.md` rule 1).
#[test]
fn a_merge_network_merges_two_sorted_parts_and_is_no_sorting_network() {
    for half in [4_u16, 8] {
        let length = half * 2;
        let merge = merge_network(half).expect("the merge of two sorted parts builds");
        let network = merge.network();
        assert_eq!(network.inputs(), length, "a merge of two parts of {half}");
        for left in 0..=half {
            for right in 0..=half {
                // A sorted part of 0s and 1s holds the 0s of the part followed
                // by the 1s of the part.
                let part = |ones: u16, size: u16| -> Vec<bool> {
                    (0..size).map(|place| place >= size - ones).collect()
                };
                let mut values = part(left, half);
                values.extend(part(right, half));
                network.apply(&mut values);
                assert!(
                    values.windows(2).all(|pair| pair[0] <= pair[1]),
                    "the merge of two parts of {half} values leaves {left} 1s in the \
                     first array and {right} in the second unsorted: {values:?}",
                );
            }
        }
        assert!(
            SortingNetwork::prove(network.clone()).is_err(),
            "the merge of two parts of {half} values sorts every input, which makes it \
             the sort of {} values it is handed",
            length,
        );
    }
}

/// The family of the `k` largest and the `k` smallest (design decision D24) holds
/// one function per row of [`TOPK_ROWS`], element type, register count, group of
/// [`topk_groups`] and order, at every feature set whose
/// [`topk_at`] answer is true and that compares the type
/// and pays for the registers, and every function keeps the `k` answers of the
/// function for a store of the function's own. The test reads the whole family: a
/// shape whose network the builder of D24 cannot prove is no function at all, and
/// that is the rule that decides which sizes the family has.
#[test]
fn the_top_k_family_holds_the_shapes_whose_network_is_proved() {
    let functions = fixtures::topks();
    let groups = topk_groups();
    let row = |k: u16| -> &'static [u16] {
        TOPK_ROWS
            .iter()
            .find(|(row_k, _)| *row_k == k)
            .map(|(_, registers)| *registers)
            .expect("the family table holds no such k")
    };
    // A type whose register holds fewer lanes than `k` holds no function of
    // that row, because one group of the network keeps one value per lane.
    let mut shapes = 0;
    for (k, registers) in TOPK_ROWS {
        for element in TOP_ELEMENTS {
            for group in &groups {
                if topk_lanes(group[0], element) < k {
                    continue;
                }
                shapes += registers
                    .iter()
                    .filter(|&&registers| group.iter().all(|set| topk_holds(set, registers)))
                    .count();
            }
        }
    }
    shapes *= Order::ALL.len();
    assert_eq!(
        functions.len(),
        shapes,
        "the family holds one function of every row at every type, register count, \
         feature set and order"
    );
    for function in functions {
        assert_eq!(function.family(), Kind::TopK, "{}", function.symbol);
        // The two Arm feature sets of a shape share one function, because the
        // choice of design decision D23 compares the two listings of the pair and
        // writes the cheaper alone. Every other feature set holds a function of the
        // feature set, and the symbol of the function names that feature set.
        match function.feature_sets.as_slice() {
            [only] => assert!(
                only.name != NEON_SET && only.name != SVE2_SET,
                "{}: an Arm listing of a shape travels with the listing of the other \
                 Arm feature set",
                function.symbol
            ),
            [neon, sve2] => assert!(
                neon.name == NEON_SET && sve2.name == SVE2_SET,
                "{}: only the two Arm feature sets share a function",
                function.symbol
            ),
            _ => panic!(
                "{}: a function of the family holds one feature set, or the two Arm ones",
                function.symbol
            ),
        }
        if let [neon, sve2] = function.feature_sets.as_slice() {
            assert_eq!(
                topk_lanes(neon, function.element()),
                topk_lanes(sve2, function.element()),
                "{}: the two Arm listings of one shape hold the same lanes, which the \
                 check of the family reads from either of them",
                function.symbol
            );
        }
        let k = function.k().expect("a top-k function names its k");
        assert_eq!(
            function.symbol,
            match function.feature_sets.as_slice() {
                [only] => format!("sortnet_{}_{}", function.method, only.name),
                _ => format!("sortnet_{}", function.method),
            },
            "the symbol names the method and, for one listing, the feature set"
        );
        // The largest form of a shape carries no order marker in the name of the
        // form and the smallest form carries the word `Order` writes in a name.
        let marker = match function.order {
            Order::Ascending => "",
            Order::Descending => "_desc",
        };
        assert_eq!(
            function.method,
            format!(
                "topk_{}_{length}_k{k}{marker}",
                function.element().name(),
                length = function.length()
            ),
            "{}: the method names the type, the number of values, the k and the \
             order of the smallest form",
            function.symbol
        );
        assert_eq!(function.k(), Some(k), "{}", function.symbol);
        assert_eq!(
            function.candidates.len(),
            function.feature_sets.len(),
            "{}: every feature set of the function has its own candidate list",
            function.symbol
        );
        assert_eq!(function.candidates[0].len(), 1, "{}", function.symbol);
        let variant = &function.candidates[0][0];
        assert_eq!(
            variant.network.inputs(),
            function.length(),
            "{}: the array holds its registers whole",
            function.symbol
        );
        assert_eq!(
            variant
                .tail(Form::Aligned, function.length())
                .map(|(_, kept)| kept),
            Some(k),
            "{} stores the {k} it keeps at the end of the array",
            function.symbol
        );
        // A row of the family table has the pointer form of design decision D21
        // and the multi form of design decision D17; the two shapes of the
        // parameter check are no row of the table and have neither. Which feature
        // set the two forms stand at is the decision of the generator, not the
        // decision of the catalog (`Function::forms`, design decisions D17 and
        // D21).
        assert_eq!(
            function.extra_forms,
            !topk_check_shape(function),
            "{}: the two extra forms of the family stand beside a row of its table",
            function.symbol,
        );
        let banner = function.banner(variant, Form::Aligned);
        let which = match function.order {
            Order::Ascending => "largest",
            Order::Descending => "smallest",
        };
        assert!(
            banner.contains(&format!(
                "Moves the {k} {which} values of type {}",
                function.element().name()
            )),
            "{}: {banner}",
            function.symbol
        );
        assert!(
            banner.contains(&format!(
                "the selection network of {} over",
                topk_sorter_file(k)
            )),
            "{}: the banner names the sorter of {k} lanes: {banner}",
            function.symbol
        );
        for held in &function.feature_sets {
            let lanes = topk_lanes(held, function.element());
            assert!(
                lanes >= k,
                "{}: a register of {lanes} {} values holds fewer than the {k} it keeps",
                function.symbol,
                function.element().name(),
            );
            assert_eq!(
                function.length() % lanes,
                0,
                "{}: the array of {} does not hold its registers of {lanes} whole",
                function.symbol,
                held.name,
            );
            let registers = function.length() / lanes;
            assert!(
                row(k).contains(&registers),
                "{} stands in {registers} registers, which the row of {k} does not hold",
                function.symbol
            );
            assert!(
                topk_holds(held, registers),
                "{} stands at {} in {registers} registers, which that feature set \
                 does not pay for",
                function.symbol,
                held.name,
            );
        }
    }
    let sizes = |element: Element| -> Vec<u16> {
        let mut sizes: Vec<u16> = functions
            .iter()
            .filter(|function| function.element() == element)
            .map(|function| function.length())
            .collect();
        sizes.sort_unstable();
        sizes
    };
    // The sizes a type holds follow from the width of the type, from the rows
    // whose `k` fits one register of the type, and from the registers each feature
    // set pays for, so a new row of the table adds the sizes of the row at every
    // feature set of the family: one entry per function, which is two entries where
    // the family answers in both orders, and more where two rows hold one size or
    // two feature sets do.
    let expected = |element: Element| -> Vec<u16> {
        let mut sizes: Vec<u16> = Vec::new();
        for (k, registers) in TOPK_ROWS {
            for group in &groups {
                let lanes = topk_lanes(group[0], element);
                for &registers in registers {
                    if lanes >= k && group.iter().all(|set| topk_holds(set, registers)) {
                        sizes.extend(Order::ALL.iter().map(|_| registers * lanes));
                    }
                }
            }
        }
        sizes.sort_unstable();
        sizes
    };
    for element in [Element::U8, Element::U16, Element::U32, Element::F64] {
        assert_eq!(
            sizes(element),
            expected(element),
            "a register of {} values holds {} of them",
            element.name(),
            topk_lanes(top_avx512(), element)
        );
    }
}

/// The top-k family that answers beside the values of the keys (design decisions
/// D24 and D18) holds one function per pair of [`TOPK_KV_PAIRS`], per register
/// count of [`TOPK_ROWS`] and per order, at the single feature set whose
/// instructions compare the keys and move a carried value. Each function takes two
/// arrays the function only reads and hands the `k` keys of the end of the order
/// back beside the paired values, so the stage-1 file names four arrays, carries
/// the values through the op, and stores each answer once.
#[test]
fn the_top_k_family_that_carries_values_takes_two_arrays_and_answers_with_two() {
    let functions = fixtures::topk_key_values();
    let mut expected: Vec<String> = Vec::new();
    for (k, registers) in TOPK_ROWS {
        for pair in TOPK_KV_PAIRS {
            let lanes = topk_lanes(top_avx512(), pair.0);
            if lanes < k {
                continue;
            }
            for &registers in registers {
                if !topk_holds(top_avx512(), registers) {
                    continue;
                }
                let length = registers * lanes;
                if !carried_counts_positions(pair.1, length) {
                    continue;
                }
                for order in Order::ALL {
                    // The largest form of a shape carries no order marker, and the
                    // smallest form names the order of the function as a value
                    // sort does.
                    let marker = match order {
                        Order::Ascending => "",
                        Order::Descending => "_desc",
                    };
                    expected.push(format!(
                        "topk_kv_{}_{}_{length}_k{k}{marker}",
                        pair.0.name(),
                        pair.1.name(),
                    ));
                }
            }
        }
    }
    expected.sort();
    let built: Vec<String> = functions
        .iter()
        .map(|function| function.method.clone())
        .collect();
    assert_eq!(
        built, expected,
        "the family holds one function of every pair at every size of every row, in \
         both forms of the order"
    );
    for function in functions {
        assert_eq!(function.family(), Kind::TopKKeyValue, "{}", function.symbol);
        // The family that carries values stays at the single feature set: design
        // decision D24 records the cost of a carried value beside the keys there,
        // and the check of design decision D24 reads one network per line of the
        // list of the decision, which the two Arm listings of one shape are not.
        assert_eq!(
            function.feature_sets.len(),
            1,
            "{}: the family that carries values holds one listing",
            function.symbol
        );
        let feature_set = function.feature_sets[0];
        assert!(
            std::ptr::eq(feature_set, top_avx512()),
            "{}: the family that carries values stands at another feature set",
            function.symbol
        );
        let k = function.k().expect("a top-k function names its k");
        let carried = function
            .carried()
            .expect("a key-value function names the type of its values");
        assert!(
            !carried.is_float(),
            "{}: a carried value takes no part in the key map of design decision D3, \
             so its type is an integer",
            function.symbol
        );
        assert!(
            carried_counts_positions(carried, function.length()),
            "{}: the {} value type counts every position of an array of {}",
            function.symbol,
            carried.name(),
            function.length()
        );
        assert_eq!(
            function.method,
            format!(
                "topk_kv_{}_{}_{length}_k{k}{marker}",
                function.element().name(),
                carried.name(),
                length = function.length(),
                marker = match function.order {
                    Order::Ascending => "",
                    Order::Descending => "_desc",
                }
            ),
            "the method names both types, the number of values, k and, for the \
             smallest form, its order"
        );
        assert_eq!(
            function.symbol,
            format!("sortnet_{}_{}", function.method, top_avx512().name),
            "the symbol names the method and the feature set"
        );
        let lanes = topk_lanes(feature_set, function.element());
        let registers = function.length() / lanes;
        let variant = &function.candidates[0][0];
        assert_eq!(
            variant.network.inputs(),
            function.length(),
            "{}: the array holds its registers whole",
            function.symbol
        );
        assert_eq!(
            variant.source,
            Source::Selection {
                path: topk_sorter_file(k),
                registers,
                lanes,
            },
            "{}: the network is the selection construction of D24",
            function.symbol
        );
        assert_eq!(
            variant.spec(),
            format!("select({},{registers},{lanes})", topk_sorter_file(k)),
            "{}: the checks rebuild the very network the listing applies",
            function.symbol
        );
        assert_eq!(
            variant
                .tail(Form::Aligned, function.length())
                .map(|(_, kept)| kept),
            Some(k),
            "{} stores the {k} it keeps at the end of the array",
            function.symbol
        );
        assert!(
            !function.extra_forms,
            "{} has neither the multi nor the drop-in form",
            function.symbol
        );
        let stage1 = function.stage1(variant, &function.symbol);
        let (key, value) = (function.element().memory_type(), carried.memory_type());
        let (n, kept) = (function.length(), k);
        assert!(
            stage1.contains(&format!(
                "func.func @{}(%values: memref<{n}x{key}>, %carried: memref<{n}x{value}>, \
                 %out: memref<{kept}x{key}>, %out_carried: memref<{kept}x{value}>)",
                function.symbol
            )),
            "{}: the four arrays of the family, in and out: {stage1}",
            function.symbol
        );
        // A float key reaches the op as the integer key of design decision D3, so
        // the apply works on the mapped names there.
        let (sorted, keys) = if function.element().compares_with_keys() {
            ("%sorted_keys", "%keys")
        } else {
            ("%sorted", "%input")
        };
        assert!(
            stage1.contains(&format!(
                "{sorted}, %sorted_carried = sortnet.apply {keys}, %carried_input \
                 {{network = #network{n}, order = {}, signedness = {}}}",
                function.order.word(),
                function.element().signedness(),
            )),
            "{}: the values ride beside the keys, which the op compares in the order \
             of the function: {stage1}",
            function.symbol,
        );
        let which = match function.order {
            Order::Ascending => "largest",
            Order::Descending => "smallest",
        };
        assert!(
            stage1.contains(&format!(
                "Moves the {kept} {which} values of type {}",
                function.element().name()
            )),
            "{}: the banner of the {which} form: {stage1}",
            function.symbol,
        );
        assert!(
            stage1.contains(&format!(
                "vector.store %carried_answer, %out_carried[%c0] : memref<{kept}x{value}>, \
                 vector<{kept}x{value}>"
            )),
            "{}: the values leave beside the keys: {stage1}",
            function.symbol
        );
        assert!(
            !stage1.contains("vector.store %sorted_carried, %carried["),
            "{}: the array of values the caller owns is never written: {stage1}",
            function.symbol
        );
    }
}

/// The check of the parameter (design decision D24) builds the two shapes of
/// [`TOPK_CHECKS`]: the 4 largest and the 16 largest of 64 `u32`, four registers
/// of 16 lanes apiece. Each shape keeps a separate `k`, which no row of the family
/// table holds, so that the check runs the builder, the lowering and the binding
/// on a count the family does not ship.
#[test]
fn the_parameter_check_builds_a_count_the_family_table_does_not_hold() {
    let checks = fixtures::topk_checks();
    let family = fixtures::topks();
    assert_eq!(
        checks.len(),
        TOPK_CHECKS.len(),
        "the check builds every shape of its own table"
    );
    for function in checks {
        let k = function.k().expect("a top-k function names its k");
        assert_eq!(function.family(), Kind::TopK, "{}", function.symbol);
        assert_eq!(
            function.method,
            format!(
                "topk_{}_{length}_k{k}",
                function.element().name(),
                length = function.length()
            ),
            "the method names the type, the number of values and k"
        );
        let registers = function.length() / topk_lanes(top_avx512(), function.element());
        assert!(
            !TOPK_ROWS
                .iter()
                .any(|(row_k, row)| *row_k == k && row.contains(&registers)),
            "{} answers with the {k} largest of {}, a shape a row of the family table \
             holds too",
            function.symbol,
            function.length(),
        );
        assert!(
            family.iter().all(|other| other.symbol != function.symbol),
            "{} stands in the family as well as in the check",
            function.symbol
        );
        let variant = &function.candidates[0][0];
        assert_eq!(
            variant.network.inputs(),
            function.length(),
            "{}: the array holds its registers whole",
            function.symbol
        );
        assert_eq!(
            variant
                .tail(Form::Aligned, function.length())
                .map(|(_, kept)| kept),
            Some(k),
            "{} stores the {k} it keeps at the end of the array",
            function.symbol
        );
    }
    let mut shapes: Vec<(u16, Element, u16)> = checks
        .iter()
        .map(|function| {
            (
                function.k().expect("a top-k function names its k"),
                function.element(),
                function.length(),
            )
        })
        .collect();
    shapes.sort_by_key(|&(k, _, _)| k);
    assert_eq!(
        shapes,
        TOPK_CHECKS.to_vec(),
        "the check builds the 4 and the 16 largest of 64 u32"
    );
}

/// The family of design decision D18 holds one function for each pair of
/// [`KV_PAIRS`] at each count of [`KV_LENGTHS`] and in each order, at every CPU
/// feature set that builds the key of the function and holds the count of the
/// function. AVX-512 holds all five counts; the four feature sets below AVX-512
/// hold the three counts that fit the registers of the feature set, because design
/// decision D18 records that every pair spills from eight keys up on a machine of
/// 16 registers. A pair the key-value drop-in sort takes holds the short counts of
/// [`KV_SHORT_LENGTHS`] at AVX-512 beside the rest. Every key is an integer or a
/// float the hardware cannot compare, which is the key the key map of design
/// decision D3 turns into an integer before the apply. The catalog offers the
/// multi form of design decision D17 and the pointer form of design decision D21
/// with every function of the family; which feature set builds either form is the
/// check of `crates/sort-functions/sortnet-mlir/tests/listings.rs`, and what
/// either form owes the caller is the check of
/// `crates/sort-functions/sortnet-mlir/tests/kv_forms.rs`. Every candidate network
/// sorts exactly the array of the function, which is what lets a carried value
/// move with the keys of the layer and nothing else. The two orders of one pair
/// and count share one copy of the candidate networks, which differ by the select
/// masks alone.
#[test]
fn the_key_value_family_holds_one_function_per_pair_and_size() {
    let functions = fixtures::key_values();
    let short: usize = KV_PAIRS
        .iter()
        .map(|pair| kv_short_lengths(*pair).len())
        .sum();
    assert_eq!(
        functions.len(),
        (KV_PAIRS.len() * KV_LENGTHS.len() + short) * Order::ALL.len(),
        "the family holds one function of every pair at every count and order"
    );
    for function in functions {
        let carried = function
            .carried()
            .expect("a key-value function carries a type of its own");
        assert_eq!(function.family(), Kind::KeyValue, "{}", function.symbol);
        let built: Vec<&'static str> = FEATURE_SETS
            .iter()
            .filter(|feature_set| {
                kv_at(
                    feature_set,
                    (function.element(), carried),
                    function.length(),
                )
            })
            .map(|feature_set| feature_set.name)
            .collect();
        let found: Vec<&'static str> = function.feature_sets.iter().map(|fs| fs.name).collect();
        assert!(
            !found.is_empty(),
            "{} stands at no feature set",
            function.symbol
        );
        assert_eq!(
            found, built,
            "{}: the family stands at the feature sets that build its key and hold \
             its count",
            function.symbol
        );
        assert!(
            KV_LENGTHS.contains(&function.length())
                || kv_short_lengths((function.element(), carried)).contains(&function.length()),
            "{} sorts {} keys, which the family does not hold",
            function.symbol,
            function.length(),
        );
        assert!(
            !carried.is_float(),
            "{}: a carried value never takes part in the key map of design decision D3",
            function.symbol
        );
        assert!(
            !function.element().is_float() || function.element().hardware().is_none(),
            "{}: only a float the hardware cannot compare reaches the op as an integer \
             key, so no key here has a minimum and a maximum of its own (design decision D3)",
            function.symbol
        );
        assert!(
            function.extra_forms,
            "{} has neither the multi form of design decision D17 nor the pointer form of \
             design decision D21, which the catalog offers with every function of the \
             family and the AVX-512 feature set alone builds",
            function.symbol
        );
        assert_eq!(
            function.symbol,
            format!(
                "sortnet_kv_{}_{}_{}_{}",
                function.element().name(),
                carried.name(),
                function.length(),
                function.order.suffix(),
            ),
            "the symbol names both types, the count and the order, and the name of \
             a listing adds the feature set after it"
        );
        // The plain method of a pair and a count sorts ascending, and `_desc`
        // marks the keys of the function that sorts the other way.
        let marked = match function.order {
            Order::Ascending => "",
            Order::Descending => "_desc",
        };
        assert_eq!(
            function.method,
            format!(
                "sort_kv_{}_{}_{}{marked}",
                function.element().name(),
                carried.name(),
                function.length()
            ),
            "the method names both types, the count and a descending sort"
        );
        assert_eq!(
            function.candidates.len(),
            function.feature_sets.len(),
            "{}: one candidate list of every feature set it stands at",
            function.symbol
        );
        for candidates in &function.candidates {
            for variant in candidates.iter() {
                assert_eq!(
                    usize::from(variant.network.inputs()),
                    usize::from(function.length()),
                    "{}: {} is a network of {} inputs, not of {}",
                    function.symbol,
                    variant.describe(),
                    variant.network.inputs(),
                    function.length(),
                );
            }
        }
    }
    let mut pairs: Vec<(Element, Element)> = functions
        .iter()
        .map(|function| {
            (
                function.element(),
                function
                    .carried()
                    .expect("a key-value function carries a type of its own"),
            )
        })
        .collect();
    pairs.sort_by_key(|&(element, carried)| (element.name(), carried.name()));
    pairs.dedup();
    let mut wanted = KV_PAIRS.to_vec();
    wanted.sort_by_key(|&(element, carried)| (element.name(), carried.name()));
    wanted.dedup();
    assert_eq!(
        pairs, wanted,
        "the family holds exactly the pairs that D18 measured"
    );
    // Every pair stands in the family at every count and in both orders, and the
    // two orders of one pair and count hold one copy of the candidate networks.
    for (element, carried) in KV_PAIRS {
        for &length in &KV_LENGTHS {
            let at = |order: Order| {
                functions
                    .iter()
                    .find(|function| {
                        function.element() == element
                            && function.carried() == Some(carried)
                            && function.length() == length
                            && function.order == order
                    })
                    .unwrap_or_else(|| {
                        panic!(
                            "the family holds no {} sort of {length} {} keys beside a {} \
                             value",
                            order.word(),
                            element.name(),
                            carried.name(),
                        )
                    })
            };
            let ascending = at(Order::Ascending);
            let descending = at(Order::Descending);
            assert_eq!(
                ascending.candidates.len(),
                descending.candidates.len(),
                "the two orders of {} keys beside a {} value at {length} stand at a \
                 different count of feature sets",
                element.name(),
                carried.name(),
            );
            for (at, _) in ascending.candidates.iter().enumerate() {
                assert!(
                    Arc::ptr_eq(&ascending.candidates[at], &descending.candidates[at],),
                    "the two orders of {} keys beside a {} value at {length} carry \
                     their own copy of the candidate networks",
                    element.name(),
                    carried.name(),
                );
            }
        }
    }
}

/// The row that [`top_avx512`] names is the AVX-512 row: the two families that
/// stand at one feature set would otherwise move to another feature set.
#[test]
fn the_families_of_one_feature_set_stand_at_the_avx512_row() {
    assert_eq!(
        top_avx512().token,
        "Avx512",
        "the two families that stand at one feature set name another row than the \
         AVX-512 row"
    );
}

/// The four feature sets below AVX-512 hold the three shortest counts of the
/// family, and AVX-512 holds all five. Design decision D18 records that every pair
/// of the family spills from eight keys up on a machine of 16 registers, so a
/// 128-key or 256-key array at one of the four feature sets below AVX-512 would be
/// slow code. AVX2 holds 128 keys for the two pairs of [`KV_AVX2_PAIRS`], whose
/// function takes less time than the splits. The two feature sets of the 16-bit
/// floats hold none of the family,
/// because the two feature sets build no compare for the keys of the family. A pair
/// the key-value drop-in sort takes holds the short counts of the pair at AVX-512
/// alone.
#[test]
fn the_key_value_family_stops_at_64_keys_below_the_avx512_feature_set() {
    let functions = fixtures::key_values();
    for feature_set in FEATURE_SETS.iter() {
        let holds = kv_family_at(feature_set);
        for (element, carried) in KV_PAIRS {
            for order in Order::ALL {
                let mut lengths: Vec<u16> = functions
                    .iter()
                    .filter(|function| {
                        function.element() == element
                            && function.carried() == Some(carried)
                            && function.order == order
                            && function.builds_at(feature_set)
                    })
                    .map(|function| function.length())
                    .collect();
                lengths.sort_unstable();
                let mut wanted: Vec<u16> = feature_set.kv_lengths.to_vec();
                if std::ptr::eq(feature_set, top_avx512()) {
                    wanted.extend(kv_short_lengths((element, carried)));
                }
                if std::ptr::eq(feature_set, kv_avx2())
                    && KV_AVX2_PAIRS.contains(&(element, carried))
                {
                    wanted.push(KV_AVX2_LENGTH);
                }
                wanted.sort_unstable();
                if !holds {
                    wanted.clear();
                }
                assert_eq!(
                    lengths,
                    wanted,
                    "{} holds another count of keys for the {} sort of {} keys beside \
                     a {} value",
                    feature_set.name,
                    order.word(),
                    element.name(),
                    carried.name(),
                );
            }
        }
    }
}

/// The stable key-value family holds one function of every pair of
/// [`STABLE_KV_PAIRS`], every count of the key-value family and both ends of the
/// order, standing at the feature sets that build both the key and the word the pack
/// writes. Every candidate network is the plain network of that word at the count of
/// the function, which is what lets one network order the pairs (design decision D18).
#[test]
fn the_stable_key_value_family_holds_one_function_per_pair_size_and_order() {
    let functions = fixtures::stable_key_values();
    assert_eq!(
        functions.len(),
        STABLE_KV_PAIRS.len() * KV_LENGTHS.len() * Order::ALL.len(),
        "the family holds one function of every pair at every count and order"
    );
    for function in functions {
        let carried = function.carried_type();
        assert_eq!(
            function.family(),
            Kind::StableKeyValue,
            "{}",
            function.symbol,
        );
        let packed = packed_key(function.element());
        let built: Vec<&'static str> = FEATURE_SETS
            .iter()
            .filter(|feature_set| stable_kv_at(feature_set, function.element(), function.length()))
            .map(|feature_set| feature_set.name)
            .collect();
        let found: Vec<&'static str> = function.feature_sets.iter().map(|fs| fs.name).collect();
        assert!(
            !found.is_empty(),
            "{} stands at no feature set",
            function.symbol
        );
        assert_eq!(
            found, built,
            "{}: the family stands at the feature sets of the key-value row that build \
             the key and the word the pack writes and hold the count",
            function.symbol,
        );
        assert!(
            packed_counts_same_way(packed, function.element()),
            "{}: a {} key reaches the network in a {} word, which does not rank \
             its values the way the key ranks its own",
            function.symbol,
            function.element().name(),
            packed.name(),
        );
        assert!(
            carried_counts_positions(carried, function.length()),
            "{}: a {} value counts no position of an array of {} keys",
            function.symbol,
            carried.name(),
            function.length(),
        );
        assert!(
            !function.extra_forms,
            "{}: the family holds the aligned form alone, because what a slice of keys \
             or a batch of arrays leaves the position field of is an open question",
            function.symbol,
        );
        for feature_set in function.feature_sets() {
            assert_eq!(
                function.forms(feature_set),
                vec![Form::Aligned],
                "{}: only the aligned form of the family",
                function.symbol,
            );
        }
        assert_eq!(
            function.symbol,
            format!(
                "sortnet_kvs_{}_{}_{}_{}",
                function.element().name(),
                carried.name(),
                function.length(),
                function.order.suffix(),
            ),
            "the symbol names both types, the count and the order, and the name of \
             a listing adds the feature set after it",
        );
        let marked = match function.order {
            Order::Ascending => "",
            Order::Descending => "_desc",
        };
        assert_eq!(
            function.method,
            format!(
                "sort_kvs_{}_{}_{}{marked}",
                function.element().name(),
                carried.name(),
                function.length(),
            ),
            "the method names both types, the count and a descending sort",
        );
        assert_eq!(
            function.candidates.len(),
            function.feature_sets.len(),
            "{}: one candidate list of every feature set it stands at",
            function.symbol,
        );
        for candidates in &function.candidates {
            for variant in candidates.iter() {
                assert_eq!(
                    usize::from(variant.network.inputs()),
                    usize::from(function.length()),
                    "{}: {} is a network of {} inputs, not of {}",
                    function.symbol,
                    variant.describe(),
                    variant.network.inputs(),
                    function.length(),
                );
            }
        }
    }
}

/// The rule of [`stable_move`] is the priced page
/// (`docs/stable-move-cost.md`, the section "Both moves at AVX-512"), which
/// names the pair and the count of keys: the function takes the tree of every cell
/// the page prices in fewer cycles and the gather of every cell the page prices in
/// more. The page holds 65 cells, the 60 of the pairs of the family at the machine of
/// 512-bit registers and the 5 of `u32` keys of `u64` values, which no listing of
/// the family stands at, and the split is 52 cells of the tree to 13 of the gather.
///
/// Two cells break the plain shape of the rule, which the counts of the registers
/// alone cannot tell apart. The gather is cheaper for `f32` keys of `u32` values at
/// two registers and the tree at four, because the mapping of design decision D3
/// changes what the two moves cost each other there. The descending sort of `u32`
/// values at two registers ranks the moves the other way round from the ascending
/// sort of that cell, which is what the order of the sort is an argument for:
/// `u32`+`u32` at 32 keys costs 145.25 cycles with the tree and 141.64 with the
/// gather, where the ascending sort of that cell costs 144.74 and 145.59.
#[test]
fn the_stable_move_follows_the_priced_table() {
    let page = std::fs::read_to_string(fixtures::root().join("docs/stable-move-cost.md").as_path())
        .expect("the page of the measured cost of design decision D18 stands in the repository");
    let from = page
        .find("Both moves at AVX-512")
        .expect("the page prices both moves at the machine of 512-bit registers");
    let mut tree = 0;
    let mut gathered = 0;
    let mut cells = 0;
    for line in page[from..]
        .lines()
        .skip(1)
        .take_while(|line| !line.starts_with('#'))
    {
        let row: Vec<&str> = line.split('|').map(str::trim).collect();
        if row.len() < 9 || !row[1].contains('+') {
            continue;
        }
        let pair = row[1].trim_end_matches(" \\*");
        let (key, carried) = pair
            .split_once('+')
            .unwrap_or_else(|| panic!("the row {pair} of the page names no pair"));
        let keys: u16 = row[2]
            .parse()
            .unwrap_or_else(|_| panic!("the row {pair} of the page counts no keys"));
        let gather: f64 = row[5]
            .parse()
            .unwrap_or_else(|_| panic!("the row {pair} of the page prices no gather"));
        let permute: f64 = row[7]
            .parse()
            .unwrap_or_else(|_| panic!("the row {pair} of the page prices no tree"));
        let lanes = (top_avx512().register_bits / element_named(carried).bits()).min(keys);
        let registers = keys / lanes;
        let want = if permute < gather {
            tree += 1;
            Move::Tree
        } else {
            gathered += 1;
            Move::Gather
        };
        assert_eq!(
            stable_move(
                element_named(key),
                element_named(carried),
                registers,
                Order::Ascending
            ),
            want,
            "{pair} at {keys} keys of {registers} registers: the page prices the tree at \
             {permute} cycles and the gather at {gather}",
        );
        cells += 1;
    }
    assert_eq!(cells, 65, "the page prices both moves at 65 cells");
    assert_eq!(tree, 52, "the page prices the tree cheaper at 52 cells");
    assert_eq!(
        gathered, 13,
        "the page prices the gather cheaper at 13 cells"
    );
    // The two cells the counts of registers cannot decide, from the measurements
    // the doc comment names.
    assert_eq!(
        stable_move(Element::F32, Element::U32, 2, Order::Ascending),
        Move::Gather,
        "the mapping of design decision D3 leaves the gather cheaper at two registers",
    );
    assert_eq!(
        stable_move(Element::F32, Element::U32, 4, Order::Ascending),
        Move::Tree,
        "the same mapping leaves the tree cheaper at four registers",
    );
    assert_eq!(
        stable_move(Element::U32, Element::U32, 2, Order::Ascending),
        Move::Tree,
        "the ascending sort of 32 keys of u32 values takes the tree",
    );
    assert_eq!(
        stable_move(Element::U32, Element::U32, 2, Order::Descending),
        Move::Gather,
        "the descending sort of the same cell leaves the gather 3.61 cycles cheaper",
    );
    assert_eq!(
        stable_move(Element::I32, Element::U32, 2, Order::Descending),
        Move::Gather,
        "the descending twin of the u32 key sorts with the gather too",
    );
}

/// `element_named` reads the type one half of a pair of the evidence page is worded
/// with.
fn element_named(name: &str) -> Element {
    match name {
        "u8" => Element::U8,
        "i8" => Element::I8,
        "u16" => Element::U16,
        "i16" => Element::I16,
        "u32" => Element::U32,
        "i32" => Element::I32,
        "f32" => Element::F32,
        "u64" => Element::U64,
        other => panic!("the stable key-value family knows no {other} type"),
    }
}

/// `packed_counts_same_way` tells whether a word of `packed` ranks the values of
/// the word the way an array of `key` ranks the values of the array: of twice the
/// width, unsigned where the key compares as unsigned and signed where the key
/// compares as signed. The pack of a pair then orders as the plain sort of the word
/// orders the values of the word, which is what lets the family apply the plain
/// network (design decision D18).
fn packed_counts_same_way(packed: Element, key: Element) -> bool {
    packed.bits() == key.bits() * 2 && packed.is_unsigned() == key.is_unsigned()
}
