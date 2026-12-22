use super::*;
use crate::fixtures;

/// The stage-1 text of one stable key-value function at one CPU feature set, with the
/// first candidate network of the feature set.
struct Listing {
    function: &'static Function,
    feature_set: &'static FeatureSet,
    /// Whether the final move is the tree of [`Move::Tree`] in place of a gather.
    tree: bool,
    text: String,
}

/// `listings` returns every listing of the stable key-value family. The family holds the
/// aligned form alone, so the listings are every text the generator writes for the family.
fn listings() -> Vec<Listing> {
    let mut listings = Vec::new();
    for function in fixtures::stable_key_values() {
        for (feature_set, candidates) in function.feature_sets().iter().zip(&function.candidates) {
            let variant = candidates
                .first()
                .expect("a function stands at a feature set that holds a network");
            let name = function.name_at(feature_set);
            listings.push(Listing {
                function,
                feature_set,
                tree: function.packed_move(&name) == Move::Tree,
                text: function.stage1_named(variant, Form::Aligned, &name),
            });
        }
    }
    assert!(!listings.is_empty(), "the family stands at no feature set");
    listings
}

impl Listing {
    /// `name` names the listing in the message of a failure.
    fn name(&self) -> String {
        self.function.name_at(self.feature_set)
    }

    /// `lines` returns the lines that hold `needle`.
    fn lines<'a>(&'a self, needle: &'a str) -> impl Iterator<Item = &'a str> {
        self.text.lines().filter(move |line| line.contains(needle))
    }

    /// `at` returns the place of the first line that holds `needle`.
    fn at(&self, needle: &str) -> usize {
        self.text
            .lines()
            .position(|line| line.contains(needle))
            .unwrap_or_else(|| panic!("{}: no line holds {needle}:\n{}", self.name(), self.text))
    }

    /// `registers` returns the lanes of one register of carried values of the tree, and the
    /// count of the registers of the array.
    fn registers(&self) -> (u16, u16) {
        let whole = top_avx512().register_bits / self.function.carried_type().bits();
        let lanes = self.function.length().min(whole);
        (lanes, self.function.length() / lanes)
    }
}

/// Every stable key-value listing packs the pairs, sorts the words, masks the positions and
/// moves the values, in that order (design decision D18). The word that leaves the network
/// holds the key above the position, so a move that counted with the unmasked word would read
/// at the address the key sits at, which lies beside the array the caller owns.
#[test]
fn every_stable_key_value_listing_masks_the_position_before_the_move() {
    for listing in listings() {
        let (name, text) = (listing.name(), &listing.text);
        let function = listing.function;
        let length = function.length();
        let count = |needle: &str| listing.lines(needle).count();
        let (moved, other) = if listing.tree {
            ("llvm.call_intrinsic", "vector.gather")
        } else {
            ("vector.gather", "llvm.call_intrinsic")
        };
        let steps = [
            "%packed = arith.ori %keys_high, %low",
            "%sorted_packed = sortnet.apply",
            "%low_masked = arith.andi %sorted_packed, %posmask",
            "%low_sorted = arith.index_cast",
            moved,
        ];
        let places = steps.map(|step| listing.at(step));
        assert!(
            places.is_sorted_by(|before, after| before < after),
            "{name}: the steps stand in another order:\n{text}",
        );
        assert_eq!(count("arith.andi"), 1, "{name}: one mask, for the move");
        assert_eq!(count(other), 0, "{name}: one kind of move");
        let line = |at: usize| text.lines().nth(at).expect("a line of the text");
        let words = format!(
            "vector<{length}x{}>",
            packed_key(function.element()).memory_type()
        );
        assert!(line(places[1]).ends_with(&words), "{name}: {text}");
        assert!(line(places[2]).ends_with(&words), "{name}: {text}");
        let mask = format!("%posmask = arith.constant dense<{}> : {words}", length - 1);
        assert_eq!(count(&mask), 1, "{name}: the mask counts {length} keys");
        // The keys leave by a route that reads no masked word, so the one mask is the
        // mask of the move.
        for store in listing
            .lines("vector.store")
            .filter(|line| line.contains("%values"))
        {
            assert!(!store.contains("%low"), "{name}: {store}");
        }
        for access in listing
            .lines("vector.store")
            .chain(listing.lines("vector.load"))
        {
            assert!(access.contains("{alignment = 64}"), "{name}: {access}");
        }
        assert!(
            text.contains("in the order they entered in"),
            "{name}: the banner states the promise the pack keeps",
        );
        if !listing.tree {
            let gather = line(places[4]);
            let values = format!("vector<{length}x{}>", function.carried_type().memory_type());
            assert!(
                gather.contains("%low_sorted") && gather.contains(&values),
                "{name}: {gather}",
            );
            assert_eq!(count("vector.store"), 2, "{name}: one store per array");
        }
    }
}

/// The index of every permute of the tree of [`Move::Tree`] descends from the mask: the
/// masked words, the positions of the chunk, the index of the chunk, the permute. The tree of
/// one answer register has as leaves the permutes of a pair of the registers of the array, so
/// the tree holds half the count of the registers in permutes and one fewer register in
/// branches. An array that fills one register needs one permute of that register and no
/// branch.
#[test]
fn every_index_of_a_stable_tree_descends_from_the_mask() {
    let trees: Vec<Listing> = listings()
        .into_iter()
        .filter(|listing| listing.tree)
        .collect();
    for listing in &trees {
        let name = listing.name();
        // Between the mask and the index stand the flip of a descending position field and
        // the truncation of a pack wider than the key, and each line reads what a line before
        // produced.
        let (mask, cast) = (listing.at("arith.andi"), listing.at("%low_sorted ="));
        let mut defined = vec!["%low_masked"];
        for line in listing.text.lines().skip(mask + 1).take(cast - mask) {
            let mut words = line.split_whitespace();
            let made = words.next().unwrap_or_default();
            let read = words.nth(2).unwrap_or_default().trim_end_matches(',');
            assert!(
                defined.contains(&read),
                "{name}: the index reads {read}: {line}"
            );
            defined.push(made);
        }
        for line in listing
            .lines("arith.index_cast")
            .filter(|line| line.contains("%ix"))
        {
            let from = line.split_whitespace().nth(3).unwrap_or_default();
            assert!(
                from.starts_with("%pos") || from == "%low_sorted",
                "{name}: {line}"
            );
        }
        for line in listing.lines("vector.extract_strided_slice") {
            assert!(line.contains("%low_sorted"), "{name}: {line}");
        }
        for line in listing.lines("llvm.call_intrinsic") {
            assert!(line.contains(", %ix"), "{name}: {line}");
        }
        let (_, registers) = listing.registers();
        let registers = usize::from(registers);
        let permutes = (registers * registers / 2).max(1);
        let count = |needle: &str| listing.lines(needle).count();
        assert_eq!(count("llvm.call_intrinsic"), permutes, "{name}: permutes");
        let branches = permutes - registers.min(permutes);
        assert_eq!(count("arith.cmpi uge"), branches, "{name}: branches");
        assert_eq!(count("arith.select"), branches, "{name}: picks of a half");
        assert!(
            listing
                .text
                .contains("a tree of permutes of two registers each"),
            "{name}: the banner names the move the listing holds",
        );
    }
    assert_eq!(
        trees.len(),
        100,
        "the tree stands in the 50 cells of the page that price it cheaper, of both orders",
    );
}

/// No feature set narrower than the machine of 512-bit registers takes the tree. The
/// gather is one operation over the whole array, so the width of a register says
/// nothing about the cost of the gather, while the tree reads a register at a time
/// and the measured page prices the tree at the machine alone.
#[test]
fn no_narrower_feature_set_holds_the_tree() {
    for listing in listings() {
        assert!(
            !listing.tree || listing.feature_set.name == top_avx512().name,
            "{} holds the tree",
            listing.name(),
        );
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
    for listing in listings().iter().filter(|listing| listing.tree) {
        let name = listing.name();
        let carried = listing.function.carried_type();
        let (lanes, _) = listing.registers();
        let one = format!("vector<{lanes}x{}>", carried.memory_type());
        for line in listing.lines("llvm.call_intrinsic") {
            let called = line.split('"').nth(1).unwrap_or_default();
            let two = called.contains("vpermi2var");
            let element = match (carried.bits(), two) {
                (8, _) => "qi",
                (16, _) => "hi",
                (32, true) => "d",
                (32, false) => "si",
                (bits, _) => panic!("{name}: the tree holds no value of {bits} bits"),
            };
            let expected = if two {
                format!("llvm.x86.avx512.vpermi2var.{element}.512")
            } else {
                format!(
                    "llvm.x86.avx512.permvar.{element}.{}",
                    lanes * carried.bits()
                )
            };
            assert_eq!(called, expected, "{name}: {line}");
            assert!(
                line.matches(&one).count() >= 3
                    && line.matches("vector<").count() == line.matches(&one).count(),
                "{name}: every operand and the answer of {called} are {one}: {line}",
            );
        }
    }
}
