use super::*;
use crate::fixtures;

/// The stage text of one stable key-value function packs, sorts, masks and moves,
/// in that order (design decision D18). The mask stands between the sort and the move
/// of every listing of the family: an index that kept the key of the word would read
/// at the address the key sits at, which lies beside the array the caller owns. A run
/// of `cargo xtask gen` writes the lines for every listing of the family, so the
/// check reads the generated file. The listings whose move is the tree of
/// [`Move::Tree`] hold no gather line to read, and the check of the tree reads
/// the tree listings instead.
#[test]
fn every_stable_key_value_listing_masks_the_index_of_its_move() {
    for function in fixtures::stable_key_values() {
        let packed = packed_key(function.element());
        let carried = function.carried_type();
        for (feature_set, candidates) in function.feature_sets().iter().zip(&function.candidates) {
            let variant = candidates
                .first()
                .expect("a function stands at a feature set that holds a network");
            let name = function.name_at(feature_set);
            // The tree holds no gather line, and the check of the tree listings
            // below reads the tree listings instead.
            if function.packed_move(&name) == Move::Tree {
                continue;
            }
            let text = function.stage1(variant, &name);
            let lines: Vec<&str> = text.lines().collect();
            let position = |needle: &str| {
                lines
                    .iter()
                    .position(|line| line.contains(needle))
                    .unwrap_or_else(|| panic!("{}: no line holds {needle}", function.symbol))
            };
            let pack = position("arith.ori %keys_high, %low");
            let apply = position("%sorted_packed = sortnet.apply");
            let mask = position("arith.andi %sorted_packed, %posmask");
            let cast = position("arith.index_cast");
            let gather = position("vector.gather");
            assert!(
                pack < apply && apply < mask && mask < cast && cast < gather,
                "{}: the listing packs the pairs, sorts the words, masks the positions \
                 and moves the values, in that order:\n{text}",
                function.symbol,
            );
            assert_eq!(
                lines
                    .iter()
                    .filter(|line| line.contains("arith.andi"))
                    .count(),
                1,
                "{}: one mask stands between the sort and the move",
                function.symbol,
            );
            assert!(
                lines[gather].contains("%low_sorted"),
                "{}: the move reads the positions alone",
                function.symbol,
            );
            assert!(
                lines[apply].contains(&format!(
                    "vector<{}x{}>",
                    function.length(),
                    packed.memory_type(),
                )),
                "{}: the network orders {} words of the count of the array",
                function.symbol,
                packed.name(),
            );
            assert!(
                lines[gather].contains(&format!(
                    "vector<{}x{}>",
                    function.length(),
                    carried.memory_type(),
                )),
                "{}: the move carries {} values",
                function.symbol,
                carried.name(),
            );
            assert_eq!(
                lines
                    .iter()
                    .filter(|line| line.contains("vector.store"))
                    .count(),
                2,
                "{}: the keys leave through one array and the values through the other",
                function.symbol,
            );
            for line in lines
                .iter()
                .filter(|line| line.contains("vector.store") || line.contains("vector.load"))
            {
                assert!(
                    line.contains("{alignment = 64}"),
                    "{}: every move of the family is aligned: {line}",
                    function.symbol,
                );
            }
            assert!(
                text.contains("in the order they entered in"),
                "{}: the banner states the promise the pack keeps",
                function.symbol,
            );
        }
    }
}

/// The check of the listings whose move is the tree of [`Move::Tree`] in place of a
/// gather. The mask still stands between the sort and the move, and the index of
/// every permute descends from the mask: the masked words, the positions of the
/// chunk, the index of the chunk, the permute. A permute that read the unmasked word
/// would read at the address the key sits at, which lies beside the array the caller
/// owns. The tree of one answer register has as leaves the permutes of a pair of the
/// registers of the array, so the tree holds half the count of the registers in
/// permutes and one fewer register in branches. An array that fills one register of
/// the machine needs one permute of that register and no branch at all. A run of
/// `cargo xtask gen` writes the lines for every listing of the family, so the check
/// reads the generated file.
#[test]
fn every_stable_tree_listing_masks_the_index_of_its_move() {
    let mut listings = 0;
    for function in fixtures::stable_key_values() {
        let carried = function.carried_type();
        let bits = carried.bits();
        let whole = top_avx512().register_bits / bits;
        let lanes = function.length().min(whole);
        let registers = function.length() / lanes;
        for (feature_set, candidates) in function.feature_sets().iter().zip(&function.candidates) {
            let name = function.name_at(feature_set);
            if function.packed_move(&name) != Move::Tree {
                continue;
            }
            listings += 1;
            let variant = candidates
                .first()
                .expect("a function stands at a feature set that holds a network");
            let text = function.stage1(variant, &name);
            let lines: Vec<&str> = text.lines().collect();
            let position = |needle: &str| {
                lines
                    .iter()
                    .position(|line| line.contains(needle))
                    .unwrap_or_else(|| panic!("{}: no line holds {needle}", function.symbol))
            };
            let permutes = lines
                .iter()
                .filter(|line| line.contains("llvm.call_intrinsic"))
                .count();
            let branches = lines
                .iter()
                .filter(|line| line.contains("arith.cmpi uge"))
                .count();
            let pack = position("arith.ori %keys_high, %low");
            let apply = position("%sorted_packed = sortnet.apply");
            let mask = position("arith.andi %sorted_packed, %posmask");
            let first = lines
                .iter()
                .position(|line| line.contains("llvm.call_intrinsic"))
                .unwrap_or_else(|| {
                    panic!(
                        "{}: the tree of the listing holds no permute",
                        function.symbol
                    )
                });
            assert!(
                pack < apply && apply < mask && mask < first,
                "{}: the listing packs the pairs, sorts the words, masks the positions \
                 and permutes the values, in that order:\n{text}",
                function.symbol,
            );
            assert_eq!(
                lines
                    .iter()
                    .filter(|line| line.contains("arith.andi"))
                    .count(),
                1,
                "{}: one mask stands between the sort and the tree",
                function.symbol,
            );
            assert!(
                !text.contains("vector.gather"),
                "{}: the tree replaces the gather of the listing, it does not join it",
                function.symbol,
            );
            let cast = position("%low_sorted = arith.index_cast");
            assert!(
                mask < cast && cast < first,
                "{}: the tree counts its positions out of the masked words alone",
                function.symbol,
            );
            // The words the tree counts from descend from the mask alone. Between the
            // mask and the index stand the flip of a descending position field and the
            // truncation of a pack wider than the key, and each line reads what the
            // line before produced. An index that read the sorted word instead
            // would read at the address the key sits at.
            let mut defined = vec!["%low_masked"];
            for line in &lines[mask + 1..=cast] {
                let read = line
                    .split_whitespace()
                    .nth(3)
                    .unwrap_or_default()
                    .trim_end_matches(',')
                    .to_string();
                assert!(
                    defined.contains(&read.as_str()),
                    "{}: the index of the tree reads {read}, which is no position the \
                     mask took out: {line}",
                    function.symbol,
                );
                defined.push(line.split_whitespace().next().unwrap_or_default());
            }
            for line in lines
                .iter()
                .filter(|line| line.contains("%ix") && line.contains("arith.index_cast"))
            {
                let from = line.split_whitespace().nth(3).unwrap_or_default();
                assert!(
                    from.starts_with("%pos") || from == "%low_sorted",
                    "{}: the index of a chunk of the tree counts the masked positions: \
                     {line}",
                    function.symbol,
                );
            }
            for line in lines
                .iter()
                .filter(|line| line.contains("vector.extract_strided_slice"))
            {
                assert!(
                    line.contains("%low_sorted"),
                    "{}: the positions of a chunk come out of the masked words: {line}",
                    function.symbol,
                );
            }
            for line in lines
                .iter()
                .filter(|line| line.contains("llvm.call_intrinsic"))
            {
                assert!(
                    line.contains(", %ix"),
                    "{}: a permute takes its index from an index of the tree: {line}",
                    function.symbol,
                );
            }
            if registers == 1 {
                assert_eq!(
                    permutes, 1,
                    "{}: an array that fills one register of the machine is one permute",
                    function.symbol,
                );
                assert_eq!(
                    branches, 0,
                    "{}: a tree of one register has no branch to take",
                    function.symbol,
                );
            } else {
                assert_eq!(
                    permutes,
                    usize::from(registers * registers / 2),
                    "{}: every register of the answer permutes half the registers of \
                     the array",
                    function.symbol,
                );
                assert_eq!(
                    branches,
                    usize::from(registers * registers / 2 - registers),
                    "{}: every register of the answer branches one fewer time than it \
                     permutes",
                    function.symbol,
                );
            }
            assert_eq!(
                branches,
                lines
                    .iter()
                    .filter(|line| line.contains("arith.select"))
                    .count(),
                "{}: every branch of the tree compares a position and picks a half",
                function.symbol,
            );
            for line in lines
                .iter()
                .filter(|line| line.contains("vector.store") || line.contains("vector.load"))
            {
                assert!(
                    line.contains("{alignment = 64}"),
                    "{}: every move of the family is aligned: {line}",
                    function.symbol,
                );
            }
            assert!(
                text.contains("a tree of permutes of two registers each"),
                "{}: the banner names the move the listing holds",
                function.symbol,
            );
            assert!(
                text.contains("in the order they entered in"),
                "{}: the banner states the promise the pack keeps",
                function.symbol,
            );
        }
    }
    assert_eq!(
        listings, 100,
        "the tree stands in the 50 cells of the page that price it cheaper, of both orders",
    );
}

/// No feature set narrower than the machine of 512-bit registers takes the tree. The
/// gather is one operation over the whole array, so the width of a register says
/// nothing about the cost of the gather, while the tree reads a register at a time
/// and the measured page prices the tree at the machine alone.
#[test]
fn no_narrower_feature_set_holds_the_tree() {
    for function in fixtures::stable_key_values() {
        for (feature_set, candidates) in function.feature_sets().iter().zip(&function.candidates) {
            let name = function.name_at(feature_set);
            let tree = function.packed_move(&name) == Move::Tree;
            if feature_set.name != top_avx512().name {
                assert!(
                    !tree,
                    "{}: a listing of the {} feature set holds the tree, which only the \
                     machine of 512-bit registers was priced at",
                    function.symbol, feature_set.name,
                );
            }
            let text = function.stage1(
                candidates
                    .first()
                    .expect("a function stands at a feature set that holds a network"),
                &name,
            );
            assert_eq!(
                text.contains("llvm.call_intrinsic"),
                tree,
                "{}: of the {} feature set: the text holds the tree exactly when the \
                 move of the listing is the tree",
                function.symbol,
                feature_set.name,
            );
            assert_eq!(
                text.contains("vector.gather"),
                !tree,
                "{}: of the {} feature set: the text holds a gather exactly when the \
                 move of the listing is the gather",
                function.symbol,
                feature_set.name,
            );
        }
    }
}

/// `llvm.call_intrinsic` takes the name of the intrinsic as an opaque string and
/// verifies nothing about the operand types, and `llc` assembles whatever the name
/// says, so a permute of another element or of a narrower register reaches the
/// machine unnoticed (`docs/mlir-manual.md`, the pitfall of the permute). Every
/// permute of the tree names the intrinsic of the type of the values of the
/// permute and of the width of the register the permute reads, and holds one vector
/// type for the operands of the permute and for the answer of the permute.
#[test]
fn every_tree_permute_names_the_intrinsic_of_its_values() {
    for function in fixtures::stable_key_values() {
        let carried = function.carried_type();
        let bits = carried.bits();
        let whole = top_avx512().register_bits / bits;
        let lanes = function.length().min(whole);
        let pair = permute_intrinsic(carried, whole, Permute::Pair);
        let single = permute_intrinsic(carried, lanes, Permute::Single);
        let one = format!("vector<{lanes}x{}>", carried.memory_type());
        for (feature_set, candidates) in function.feature_sets().iter().zip(&function.candidates) {
            let name = function.name_at(feature_set);
            if function.packed_move(&name) != Move::Tree {
                continue;
            }
            let variant = candidates
                .first()
                .expect("a function stands at a feature set that holds a network");
            let text = function.stage1(variant, &name);
            for line in text
                .lines()
                .filter(|line| line.contains("llvm.call_intrinsic"))
            {
                let called = line.split('"').nth(1).unwrap_or_else(|| {
                    panic!("{}: a permute names no intrinsic: {line}", function.symbol)
                });
                let words: Vec<&str> = called.split('.').collect();
                assert_eq!(
                    words.len(),
                    6,
                    "{}: {called} is no permute of the tree",
                    function.symbol,
                );
                assert_eq!(
                    words[2], "avx512",
                    "{}: {called} permutes at another instruction set",
                    function.symbol,
                );
                let two = words[3] == "vpermi2var";
                assert!(
                    two || words[3] == "permvar",
                    "{}: {called} is neither permute of the tree",
                    function.symbol,
                );
                assert!(
                    carried.bits() <= 32,
                    "{}: the tree holds no {} value, whose register count always \
                     reaches the gather",
                    function.symbol,
                    carried.name(),
                );
                let element = match (carried.bits(), two) {
                    (8, _) => "qi",
                    (16, _) => "hi",
                    (_, true) => "d",
                    _ => "si",
                };
                assert_eq!(
                    words[4],
                    element,
                    "{}: {called} permutes values of {} bits, whose permute of the {} \
                     registers is named for {element}",
                    function.symbol,
                    carried.bits(),
                    if two { "pair of" } else { "single" },
                );
                let width: u16 = words[5].parse().unwrap_or_else(|_| {
                    panic!("{}: {called} reads no register width", function.symbol)
                });
                let want = if two { whole * bits } else { lanes * bits };
                assert_eq!(
                    width,
                    want,
                    "{}: {called} reads a register of {width} bits, not of the {want} \
                     bits of the {} values it picks",
                    function.symbol,
                    carried.name(),
                );
                assert_eq!(
                    called,
                    if two { &pair } else { &single },
                    "{}: {called} is the permute of no register of the array",
                    function.symbol,
                );
                assert!(
                    line.matches(&one).count() >= 3
                        && line.matches("vector<").count() == line.matches(&one).count(),
                    "{}: every operand and the answer of {called} are {one}: {line}",
                    function.symbol,
                );
            }
        }
    }
}
