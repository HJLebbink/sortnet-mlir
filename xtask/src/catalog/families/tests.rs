use super::*;
use crate::fixtures;
use crate::generation::{NEON_SET, SVE2_SET};

/// `check` checks what holds for a function of every family: the function belongs to `family`,
/// holds one candidate list for each feature set, and every candidate network reads the whole
/// array of the function and nothing else.
fn check(function: &Function, family: Kind) {
    let symbol = &function.symbol;
    assert_eq!(function.family(), family, "{symbol}");
    assert_eq!(
        function.candidates.len(),
        function.feature_sets.len(),
        "{symbol}: one candidate list for each feature set"
    );
    for variant in function.candidates.iter().flat_map(|list| list.iter()) {
        assert_eq!(
            variant.network.inputs(),
            function.length(),
            "{symbol}: the inputs of {}",
            variant.describe()
        );
    }
}

/// `check_names` checks that a family holds exactly the functions that `expected` names.
fn check_names<'a>(names: impl Iterator<Item = &'a String>, mut expected: Vec<String>) {
    let mut names: Vec<&String> = names.collect();
    names.sort();
    expected.sort();
    assert_eq!(names, expected.iter().collect::<Vec<_>>());
}

/// `check_feature_sets` checks that `function` stands at the feature sets that `holds` names,
/// and at one feature set or more.
fn check_feature_sets(function: &Function, holds: impl Fn(&FeatureSet) -> bool) {
    let wanted = FEATURE_SETS.iter().filter(|feature_set| holds(feature_set));
    let wanted: Vec<&str> = wanted.map(|feature_set| feature_set.name).collect();
    let found: Vec<&str> = function.feature_set_names().collect();
    assert!(!found.is_empty(), "{}", function.symbol);
    assert_eq!(found, wanted, "{}", function.symbol);
}

/// The words of an order in the method name and in the banner of a top-k function.
fn end_words(order: Order) -> (&'static str, &'static str) {
    match order {
        Order::Ascending => ("", "largest"),
        Order::Descending => ("_desc", "smallest"),
    }
}

/// The count of values that `function` keeps at the end of the array.
fn kept_at_the_end(function: &Function) -> Option<u16> {
    let tail = function.candidates[0][0].tail(Form::Aligned, function.length());
    tail.map(|(_, kept)| kept)
}

/// The front of a function is the whole registers that the shortest slice fills which the
/// drop-in sort hands to the function: one value more than the next smaller size, and at
/// least 9 values. One register has no front, and neither has a size between two registers.
#[test]
fn the_front_is_what_every_slice_of_the_function_fills() {
    let sizes = [2, 4, 6, 8, 10, 12, 16, 17, 20, 24, 32, 48, 64, 96, 128];
    for (element, length, front) in [
        (Element::U32, 8, None),
        (Element::U32, 16, Some(8)),
        (Element::U32, 20, None),
        (Element::U32, 24, Some(16)),
        (Element::U32, 128, Some(96)),
        (Element::U64, 8, None),
        (Element::U64, 12, Some(8)),
        (Element::U8, 32, None),
        (Element::U8, 64, Some(32)),
        (Element::F16, 64, None),
    ] {
        let found = front_of(element, length, sizes.into_iter());
        assert_eq!(found, front, "{length} {element:?} values");
    }
}

/// The merge family holds one function per size of the table of the family, per
/// type that the instructions compare and per end of the order, each with a single
/// candidate: the network of Batcher's odd-even merge of two sorted parts, which is
/// the routine of `cargo xtask network batcher --left n --right n`.
#[test]
fn the_merge_family_holds_every_size_type_and_end_of_its_table() {
    let functions = fixtures::merges();
    let mut expected = Vec::new();
    for half in MERGE_SIZES {
        for element in MERGE_ELEMENTS {
            for order in Order::ALL {
                let (name, suffix) = (element.name(), order.suffix());
                expected.push(format!("merge_{name}_{half}x{half}_{suffix}"));
            }
        }
    }
    check_names(functions.iter().map(|function| &function.method), expected);
    for function in functions {
        let symbol = &function.symbol;
        check(function, Kind::Merge);
        assert_eq!(*symbol, format!("sortnet_{}", function.method));
        let half = function.length() / 2;
        assert_eq!(function.part(), Some(half), "{symbol}");
        assert!(
            function.k().is_none() && function.carried().is_none() && !function.extra_forms,
            "{symbol} has a part that no merge has"
        );
        for candidates in &function.candidates {
            assert_eq!(
                candidates.len(),
                1,
                "{symbol}: the merge is the one candidate"
            );
            let merge = Source::Batcher { parts: half };
            assert_eq!(candidates[0].source, merge, "{symbol}");
        }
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
        let merge = merge_network(half).expect("the merge of two sorted parts builds");
        let network = merge.network();
        assert_eq!(network.inputs(), half * 2, "a merge of two parts of {half}");
        for left in 0..=half {
            for right in 0..=half {
                let part = |ones: u16| (0..half).map(move |place| place >= half - ones);
                let mut values: Vec<bool> = part(left).chain(part(right)).collect();
                network.apply(&mut values);
                assert!(
                    values.is_sorted(),
                    "{left} and {right} 1s in two parts of {half}: {values:?}"
                );
            }
        }
        assert!(
            SortingNetwork::prove(network.clone()).is_err(),
            "the merge of two parts of {half} values sorts every input"
        );
    }
}

/// The family of the `k` largest and the `k` smallest (design decision D24) holds
/// one function per row of [`TOPK_ROWS`], element type, register count, group of
/// [`topk_groups`] and order, where the feature sets of the group compare the type in
/// registers of `k` lanes or more and pay for the registers. A shape whose network the builder
/// of D24 cannot prove is no function at all.
#[test]
fn the_top_k_family_holds_the_shapes_whose_network_is_proved() {
    let functions = fixtures::topks();
    let mut expected = Vec::new();
    for (k, registers) in TOPK_ROWS {
        for element in TOP_ELEMENTS {
            for group in topk_groups() {
                let lanes = topk_lanes(group[0], element);
                let held = |count: &&u16| group.iter().all(|set| topk_holds(set, **count));
                for count in registers.iter().filter(held).filter(|_| lanes >= k) {
                    for order in Order::ALL {
                        let (name, length) = (element.name(), count * lanes);
                        let method = format!("topk_{name}_{length}_k{k}{}", end_words(order).0);
                        expected.push(match group[..] {
                            [only] => format!("sortnet_{method}_{}", only.name),
                            _ => format!("sortnet_{method}"),
                        });
                    }
                }
            }
        }
    }
    check_names(functions.iter().map(|function| &function.symbol), expected);
    for function in functions {
        let symbol = &function.symbol;
        check(function, Kind::TopK);
        let sets: Vec<&str> = function.feature_set_names().collect();
        let arm = |name: &str| name == NEON_SET || name == SVE2_SET;
        assert!(
            sets == [NEON_SET, SVE2_SET] || sets.len() == 1 && !arm(sets[0]),
            "{symbol}: only the two Arm feature sets share a function: {sets:?}"
        );
        let mut lanes = function
            .feature_sets
            .iter()
            .map(|set| topk_lanes(set, function.element()));
        let first = lanes.next();
        assert!(
            lanes.all(|lanes| Some(lanes) == first),
            "{symbol}: the listings of one shape hold the same lanes"
        );
        let k = function.k().expect("a top-k function names a k");
        let (name, length) = (function.element().name(), function.length());
        let (ending, which) = end_words(function.order);
        assert_eq!(
            function.method,
            format!("topk_{name}_{length}_k{k}{ending}")
        );
        assert_eq!(function.candidates[0].len(), 1, "{symbol}");
        assert_eq!(kept_at_the_end(function), Some(k), "{symbol}");
        assert_eq!(
            function.extra_forms,
            !topk_check_shape(function),
            "{symbol}: the two extra forms stand beside a row of the table"
        );
        let banner = function.banner(&function.candidates[0][0], Form::Aligned);
        for words in [
            format!("Moves the {k} {which} values of type {name}"),
            format!("the selection network of {} over", sorter_file(k)),
        ] {
            assert!(banner.contains(&words), "{symbol}: {words}: {banner}");
        }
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
        for (key, carried) in TOPK_KV_PAIRS {
            let lanes = topk_lanes(top_avx512(), key);
            for length in registers
                .iter()
                .filter(|count| lanes >= k && topk_holds(top_avx512(), **count))
                .map(|count| count * lanes)
                .filter(|length| carried_counts_positions(carried, *length))
            {
                for order in Order::ALL {
                    let (key, carried) = (key.name(), carried.name());
                    let ending = end_words(order).0;
                    expected.push(format!("topk_kv_{key}_{carried}_{length}_k{k}{ending}"));
                }
            }
        }
    }
    check_names(functions.iter().map(|function| &function.method), expected);
    for function in functions {
        let symbol = &function.symbol;
        check(function, Kind::TopKKeyValue);
        assert_eq!(function.feature_set_names().collect::<Vec<_>>(), ["avx512"]);
        assert_eq!(*symbol, format!("sortnet_{}_avx512", function.method));
        let k = function.k().expect("a top-k function names a k");
        let (element, carried) = (function.element(), function.carried_type());
        let n = function.length();
        assert!(
            !carried.is_float(),
            "{symbol}: a carried value takes no part in the key map of design decision D3"
        );
        assert!(!function.extra_forms, "{symbol}");
        assert_eq!(kept_at_the_end(function), Some(k), "{symbol}");
        let variant = &function.candidates[0][0];
        let lanes = topk_lanes(top_avx512(), element);
        let (path, registers) = (sorter_file(k), n / lanes);
        let spec = format!("select({path},{registers},{lanes})");
        assert_eq!(variant.spec(), spec, "{symbol}");
        let selection = Source::Selection {
            path,
            registers,
            lanes,
        };
        assert_eq!(variant.source, selection, "{symbol}");
        let stage1 = function.stage1(variant, Form::Aligned);
        let (key, value) = (element.memory_type(), carried.memory_type());
        let (sorted, keys) = if element.compares_with_keys() {
            ("%sorted_keys", "%keys")
        } else {
            ("%sorted", "%input")
        };
        let which = end_words(function.order).1;
        for words in [
            format!(
                "func.func @{symbol}(%values: memref<{n}x{key}>, %carried: memref<{n}x{value}>, \
                 %out: memref<{k}x{key}>, %out_carried: memref<{k}x{value}>)"
            ),
            format!(
                "{sorted}, %sorted_carried = sortnet.apply {keys}, %carried_input \
                 {{network = #network{n}, order = {}, signedness = {}}}",
                function.order.word(),
                element.signedness(),
            ),
            format!("Moves the {k} {which} values of type {}", element.name()),
            format!(
                "vector.store %carried_answer, %out_carried[%c0] : memref<{k}x{value}>, \
                 vector<{k}x{value}>"
            ),
        ] {
            assert!(stage1.contains(&words), "{symbol}: {words}: {stage1}");
        }
        assert!(
            !stage1.contains("vector.store %sorted_carried, %carried["),
            "{symbol}: the array of values that the caller owns is never written: {stage1}"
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
    let mut shapes = Vec::new();
    for function in fixtures::topk_checks() {
        let symbol = &function.symbol;
        check(function, Kind::TopK);
        let k = function.k().expect("a top-k function names a k");
        let (element, length) = (function.element(), function.length());
        assert_eq!(
            function.method,
            format!("topk_{}_{length}_k{k}", element.name())
        );
        assert_eq!(kept_at_the_end(function), Some(k), "{symbol}");
        let registers = length / topk_lanes(top_avx512(), element);
        assert!(
            !TOPK_ROWS
                .iter()
                .any(|(row, counts)| *row == k && counts.contains(&registers)),
            "{symbol} is a shape of the family table"
        );
        assert!(
            fixtures::topks()
                .iter()
                .all(|other| other.symbol != *symbol),
            "{symbol} stands in the family as well as in the check"
        );
        shapes.push((k, element, length));
    }
    shapes.sort_by_key(|&(k, _, _)| k);
    assert_eq!(shapes, TOPK_CHECKS);
}

/// The family of design decision D18 holds one function for each pair of
/// [`KV_PAIRS`] at each count of [`KV_LENGTHS`] and in each order, at every CPU
/// feature set that builds the key of the function and holds the count of the
/// function. A pair the key-value drop-in sort takes holds the short counts of
/// [`KV_SHORT_LENGTHS`] at AVX-512 beside the rest, and the counts of [`kv_between_lengths`].
/// No candidate network is wider than the function, because the key of a padding
/// lane can equal a key of the caller. Every key is an integer or a
/// float the hardware cannot compare, which is the key the key map of design
/// decision D3 turns into an integer before the apply. The catalog offers the
/// multi form of design decision D17 and the pointer form of design decision D21
/// with every function of the family. The two orders of one pair and count share one copy of
/// the candidate networks, which differ by the select masks alone.
#[test]
fn the_key_value_family_holds_one_function_per_pair_and_size() {
    let functions = fixtures::key_values();
    let mut expected = Vec::new();
    for pair in KV_PAIRS {
        let between = [top_avx512(), kv_avx2()].map(|set| kv_between_lengths(set, pair));
        let others = kv_short_lengths(pair)
            .iter()
            .chain(between.into_iter().flatten());
        let lengths: BTreeSet<&u16> = KV_LENGTHS.iter().chain(others).collect();
        for length in lengths {
            for order in Order::ALL {
                let (key, carried) = (pair.0.name(), pair.1.name());
                let ending = end_words(order).0;
                expected.push(format!("sort_kv_{key}_{carried}_{length}{ending}"));
            }
        }
    }
    check_names(functions.iter().map(|function| &function.method), expected);
    for function in functions {
        let symbol = &function.symbol;
        check(function, Kind::KeyValue);
        let (key, carried) = (function.element(), function.carried_type());
        let (length, suffix) = (function.length(), function.order.suffix());
        let shape = format!("{}_{}_{length}", key.name(), carried.name());
        let ending = end_words(function.order).0;
        assert_eq!(*symbol, format!("sortnet_kv_{shape}_{suffix}"));
        assert_eq!(function.method, format!("sort_kv_{shape}{ending}"));
        check_feature_sets(function, |set| kv_at(set, (key, carried), length));
        assert!(
            !carried.is_float(),
            "{symbol}: a carried value has no key map"
        );
        assert!(
            !key.is_float() || key.hardware().is_none(),
            "{symbol}: a float that the hardware compares reaches the op as an integer key"
        );
        assert!(
            function.extra_forms,
            "{symbol} lacks the multi and the pointer form"
        );
        let mut variants = function.candidates.iter().flat_map(|list| list.iter());
        assert!(
            variants.all(|variant| variant.network.inputs() == length),
            "{symbol} has a network with padding lanes"
        );
        if function.order == Order::Ascending {
            let twin = fixtures::descending_twin(functions, function);
            assert_eq!(function.candidates.len(), twin.candidates.len(), "{symbol}");
            let mut lists = function.candidates.iter().zip(&twin.candidates);
            assert!(
                lists.all(|(ours, other)| Arc::ptr_eq(ours, other)),
                "{symbol} and {} hold two copies of the candidate networks",
                twin.symbol
            );
        }
    }
}

/// The row that [`top_avx512`] names is the AVX-512 row: the two families that
/// stand at one feature set would otherwise move to another feature set.
#[test]
fn the_families_of_one_feature_set_stand_at_the_avx512_row() {
    assert_eq!(top_avx512().token, "Avx512");
}

/// The four feature sets below AVX-512 hold the three shortest counts of the family, and
/// AVX-512 holds all five. The pairs of the key-value drop-in sort also hold the counts of
/// [`kv_between_lengths`]. Design decision D18 records that every pair of the
/// family spills from eight keys up on a machine of 16 registers, so a 128-key or 256-key array
/// at one of the four feature sets below AVX-512 would be slow code. AVX2 holds 128 keys for
/// the two pairs of [`KV_AVX2_PAIRS`], whose function takes less time than the splits. The two
/// feature sets of the 16-bit floats hold none of the family, because the two feature sets
/// build no compare for the keys of the family. A pair the key-value drop-in sort takes holds
/// the short counts of the pair at AVX-512 alone.
#[test]
fn the_key_value_family_stops_at_64_keys_below_the_avx512_feature_set() {
    for feature_set in FEATURE_SETS.iter() {
        for pair in KV_PAIRS {
            let mut wanted: Vec<u16> = feature_set.kv_lengths.to_vec();
            if std::ptr::eq(feature_set, top_avx512()) {
                wanted.extend(kv_short_lengths(pair));
            }
            wanted.extend(kv_between_lengths(feature_set, pair));
            if std::ptr::eq(feature_set, kv_avx2()) && KV_AVX2_PAIRS.contains(&pair) {
                wanted.push(KV_AVX2_LENGTH);
            }
            wanted.sort_unstable();
            for order in Order::ALL {
                let mut lengths: Vec<u16> = fixtures::key_values()
                    .iter()
                    .filter(|function| (function.element(), function.carried_type()) == pair)
                    .filter(|function| function.order == order && function.builds_at(feature_set))
                    .map(|function| function.length())
                    .collect();
                lengths.sort_unstable();
                assert_eq!(lengths, wanted, "{}: {pair:?} {order:?}", feature_set.name);
            }
        }
    }
}

/// The stable key-value family holds one function of every pair of
/// [`STABLE_KV_PAIRS`], every count of the key-value family and both ends of the
/// order, standing at the feature sets that build both the key and the word the pack
/// writes. Every candidate network is the plain network of that word at the count of
/// the function, which is what lets one network order the pairs (design decision D18). The
/// family holds the aligned form alone.
#[test]
fn the_stable_key_value_family_holds_one_function_per_pair_size_and_order() {
    let functions = fixtures::stable_key_values();
    let mut expected = Vec::new();
    for (key, carried) in STABLE_KV_PAIRS {
        for length in KV_LENGTHS {
            for order in Order::ALL {
                let (key, carried, ending) = (key.name(), carried.name(), end_words(order).0);
                expected.push(format!("sort_kvs_{key}_{carried}_{length}{ending}"));
            }
        }
    }
    check_names(functions.iter().map(|function| &function.method), expected);
    for function in functions {
        let symbol = &function.symbol;
        check(function, Kind::StableKeyValue);
        let (key, carried) = (function.element(), function.carried_type());
        let (length, suffix) = (function.length(), function.order.suffix());
        let shape = format!("{}_{}_{length}", key.name(), carried.name());
        let ending = end_words(function.order).0;
        assert_eq!(*symbol, format!("sortnet_kvs_{shape}_{suffix}"));
        assert_eq!(function.method, format!("sort_kvs_{shape}{ending}"));
        check_feature_sets(function, |set| stable_kv_at(set, key, length));
        // The pack of a pair orders as the plain sort of the word orders the values of the
        // word, which is what lets the family apply the plain network.
        let packed = packed_key(key);
        assert!(
            packed.bits() == key.bits() * 2 && packed.is_unsigned() == key.is_unsigned(),
            "{symbol}: a word of {packed:?} ranks another way than a key of {key:?}"
        );
        assert!(
            carried_counts_positions(carried, length),
            "{symbol}: a {carried:?} value counts no position of an array of {length} keys"
        );
        assert!(!function.extra_forms, "{symbol}");
        for feature_set in function.feature_sets() {
            assert_eq!(function.forms(feature_set), [Form::Aligned], "{symbol}");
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
    let page = crate::files::read_file(&fixtures::root().join("docs/stable-move-cost.md")).unwrap();
    let (_, section) = page
        .split_once("Both moves at AVX-512")
        .expect("the page prices both moves at the machine of 512-bit registers");
    let (mut tree, mut gathered) = (0, 0);
    for line in section
        .lines()
        .skip(1)
        .take_while(|line| !line.starts_with('#'))
    {
        let row: Vec<&str> = line.split('|').map(str::trim).collect();
        if row.len() < 9 || !row[1].contains('+') {
            continue;
        }
        let pair = row[1].trim_end_matches(" \\*");
        let (key, carried) = pair.split_once('+').expect("the row holds a plus sign");
        let named =
            |name: &str| crate::lower::parse_element(name).unwrap_or_else(|e| panic!("{e}"));
        let number = |column: usize| -> f64 {
            let cell = row[column];
            cell.parse()
                .unwrap_or_else(|_| panic!("the row {pair} holds no number in {cell:?}"))
        };
        let (keys, gather, permute) = (number(2) as u16, number(5), number(7));
        let lanes = (top_avx512().register_bits / named(carried).bits()).min(keys);
        let want = if permute < gather {
            tree += 1;
            Move::Tree
        } else {
            gathered += 1;
            Move::Gather
        };
        assert_eq!(
            stable_move(named(key), named(carried), keys / lanes, Order::Ascending),
            want,
            "{pair} at {keys} keys: the tree costs {permute} cycles and the gather {gather}"
        );
    }
    assert_eq!(
        (tree, gathered),
        (52, 13),
        "the cells of the tree and of the gather"
    );
    for (key, registers, order, want) in [
        (Element::F32, 2, Order::Ascending, Move::Gather),
        (Element::F32, 4, Order::Ascending, Move::Tree),
        (Element::U32, 2, Order::Ascending, Move::Tree),
        (Element::U32, 2, Order::Descending, Move::Gather),
        (Element::I32, 2, Order::Descending, Move::Gather),
    ] {
        let found = stable_move(key, Element::U32, registers, order);
        assert_eq!(
            found, want,
            "{key:?} keys at {registers} registers, {order:?}"
        );
    }
}
