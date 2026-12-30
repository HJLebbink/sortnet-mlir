//! The drop-in sort of design decision D21: the sizes of the padded sorts, the plan that
//! picks the listing of each size, and the dispatchers of the plain and the key-value
//! drop-in sorts (`generated/rust/dispatch.rs` and the files beside the dispatchers).

use super::*;

/// The longest slice a generated aligned sort takes, in values of `bits` bits. The
/// longest slice of a type stands where the aligned sort of the type still takes less time
/// than the sort behind the aligned sort, so a longer slice goes to another route
/// (`crates/sort-functions/sortnet-mlir/src/padded.rs`, design decision D21).
pub(crate) fn longest_padded_sort(bits: u16) -> u16 {
    match bits {
        8 | 16 => 512,
        32 => 256,
        64 => 64,
        other => panic!("no element type of the catalog holds {other} bits"),
    }
}

/// `padded_sorts_rs` returns one invocation of the macro `padded_sorts!`, before rustfmt:
/// per element type of the drop-in sort the bits of the value that sorts last in each
/// order, and per size the two methods of that size: `array` names methods that sort a whole
/// aligned array, and `parts` names methods of the parts form. Every
/// CPU feature set without a masked move has the methods under equal names, so one list
/// serves every such feature set (`crates/sort-functions/sortnet-mlir/src/padded.rs`, design
/// decision D21). A size above [`longest_padded_sort`] of the type sorts no slice, so the
/// file names no such size, and the release keeps no such size either.
pub(crate) fn padded_sorts_rs(functions: &[Function]) -> String {
    let mut text = banner(Comment::Line("//"), None)
        + "\n\
           // Every size of the drop-in sort of a CPU feature set without a masked move: per\n\
           // element type the bits of the value that sorts last in ascending order and in\n\
           // descending order, and per size the ascending and the descending method of a\n\
           // capability token.\n\
           padded_sorts! {\n";
    for element in dispatched_elements(functions) {
        let longest = longest_padded_sort(element.bits());
        let sizes = methods_by_size(
            functions
                .iter()
                .filter(|function| function.element() == element && has_drop_in(function))
                .filter(|function| function.length() <= longest)
                .filter_map(|function| {
                    Some((function, catalog::padded_form(element, function.length())?))
                }),
        );
        let [last, first] = Order::ALL.map(|order| format!("{:#X}", last_bits(element, order)));
        // Writing to a String cannot fail.
        let _ = writeln!(text, "    {}, {last}, {first} {{", element.rust_type());
        for (&size, [ascending, descending]) in &sizes {
            let way = match catalog::padded_form(element, size) {
                Some(Form::Parts) => "parts",
                _ => "array",
            };
            let _ = writeln!(text, "        {size} {way}, {ascending}, {descending};");
        }
        text.push_str("    }\n");
    }
    text.push_str("}\n");
    text
}

/// The sizes of the masked family of the drop-in sort that a dispatcher calls, one entry
/// per element type. For one type and one end of the order, a length goes to the size
/// that costs the fewest modelled cycles among the sizes that hold the length, the smaller
/// size where two sizes cost the same (design decision D21). A masked listing of a size no
/// length goes to answers to no arm of no dispatcher, so no package carries one and no
/// check of the listings counts one (design decision D25).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct DropInPlan {
    /// The size each length goes to, under the name of the element type, one map per end
    /// of the order. A type the feature set of the drop-in sort builds no masked listing
    /// of holds no entry, which answers `false` for every size of the type.
    pub(super) taken: BTreeMap<&'static str, [BTreeMap<u16, u16>; 2]>,
}

impl DropInPlan {
    /// `of` returns the plan of the masked listings of `functions`, read at `cycles`: the
    /// cycles one call of every drop-in listing costs in the `llvm-mca` model, which is
    /// what the picker compares. A drop-in listing without a cost in `cycles` stops the
    /// run, which names the listing, because a picker that guessed would choose a size
    /// nobody measured.
    pub(crate) fn of(functions: &[Function], cycles: &ModelledCycles) -> Result<Self, String> {
        let mut taken = BTreeMap::new();
        for element in dispatched_elements(functions) {
            // The cycles one call costs in the model, by size, one map per end of the order.
            let mut modelled = [BTreeMap::new(), BTreeMap::new()];
            // The lengths up to the count of a size go to a smaller size ([`Function::above`]).
            let mut above = BTreeMap::new();
            for function in functions
                .iter()
                .filter(|function| function.element() == element && has_drop_in(function))
            {
                let listing = drop_in_row(function);
                let cost = cycles.of_listing(&listing).ok_or_else(|| {
                    format!(
                        "{listing}: the {} feature set has no llvm-mca row, so the drop-in \
                         picker has no cost to compare the listing with",
                        drop_in_feature_set().title
                    )
                })?;
                modelled[end_of(function.order)].insert(function.length(), cost);
                above.insert(function.length(), function.above().unwrap_or(0));
            }
            let ends = modelled.map(|costs| {
                by_length(|length| {
                    let mut costs = costs.clone();
                    costs.retain(|size, _| above[size] < length);
                    cheapest(&costs, length)
                })
            });
            taken.insert(element.name(), ends);
        }
        Ok(DropInPlan { taken })
    }

    /// `calls` tells whether at least one dispatcher calls the masked listing of `element`
    /// at `size`, in either end of the order.
    pub(crate) fn calls(&self, element: Element, size: u16) -> bool {
        let ends = self.taken.get(element.name());
        ends.is_some_and(|ends| {
            ends.iter()
                .flat_map(BTreeMap::values)
                .any(|&called| called == size)
        })
    }

    /// `writes` tells whether a run writes the files of `listing`. The masked listing of
    /// a plain sort, at the feature set with a masked move, exists only at a size an arm of
    /// a dispatcher calls, because a listing of another size answers to no length of no
    /// caller. Every other listing exists whatever the dispatchers do: a route of the family
    /// of the listing reads the listing. The run, the bindings, the dispatchers and the
    /// release rule all read the one answer, so none of the four readers can name a listing
    /// that another reader leaves out (design decisions D21 and D25).
    pub(crate) fn writes(&self, listing: &catalog::ListingId) -> bool {
        if let catalog::ListingKind::Sort { element, length } = &listing.kind
            && listing.form == Form::Pointer
            && listing.feature_set.masked_move
        {
            return self.calls(*element, *length);
        }
        true
    }

    /// `arms` returns the groups of consecutive lengths of `element` that go to one size
    /// in `order`: the first length of a group, the last length of the group, and the size
    /// the lengths of the group go to.
    pub(crate) fn arms(&self, element: Element, order: Order) -> Vec<(u16, u16, u16)> {
        self.taken
            .get(element.name())
            .map_or(Vec::new(), |ends| runs(&ends[end_of(order)]))
    }
}

/// `dispatch_rs` returns the Rust text of the dispatchers of the drop-in sort
/// of design decision D21, before rustfmt.
/// `crates/sort-functions/sortnet-mlir/src/dropin.rs` includes the file as the `dispatch`
/// module of `dropin.rs`, and the dispatchers call the drop-in form of a size in the
/// `drop_in` module of the AVX-512 crate.
///
/// For one element type the file holds one function per size that the picker calls,
/// which sorts a slice with the drop-in form of that size, and one function that
/// picks the size of a slice. For one element type, one order and one length, that
/// picker takes the drop-in listing of the fewest modelled cycles among the sizes that
/// hold the slice, the smaller size where two sizes cost the same. The list of
/// functions is the only source of the sizes, so a new size needs no change here.
///
/// The size each length goes to comes from [`DropInPlan`], which the release rule reads
/// as well: a masked listing is in a package exactly when an arm of the dispatch file
/// calls the listing.
pub(crate) fn dispatch_rs(functions: &[Function], plan: &DropInPlan) -> String {
    let mut text = dispatch_header(
        "use crate::dropin::Order;\n\
         use crate::{{drop_in, Avx512, N64}};\n",
    );
    for element in dispatched_elements(functions) {
        // Only the sizes a picker calls need a function that sorts that size alone, which
        // are the sizes whose masked listing the run writes: the file declares no function
        // whose arm no length reaches.
        let name = element.name();
        let ty = element.rust_type();
        let sizes = methods_by_size(
            functions
                .iter()
                .filter(|function| function.element() == element)
                .filter(|function| drop_in_kept(function, Scope::All(plan)))
                .map(|function| (function, Form::Pointer)),
        );
        for (size, [ascending, descending]) in &sizes {
            // rustfmt joins the lines of each signature again, so the template
            // here stays within the column limit of the dispatch source file.
            let _ = writeln!(
                text,
                "\n/// `sort_{name}_{size}` sorts a slice of at most {size} `{ty}` values\n\
                 /// with the drop-in form of the generated sort of {size} values, in the\n\
                 /// order asked for.\n\
                 fn sort_{name}_{size}(cpu: Avx512, values: &mut [{ty}], order: Order)\n\
                 \x20-> bool {{\n\
                 \x20    match order {{",
            );
            for (order, method) in [("Ascending", ascending), ("Descending", descending)] {
                // Writing to a String cannot fail.
                let _ = writeln!(
                    text,
                    "        Order::{order} => drop_in::{method}(cpu, values),"
                );
            }
            let _ = write!(text, "    }}\n    true\n}}\n");
        }
        let _ = writeln!(
            text,
            "\n/// `sort_{name}` sorts `values` with the generated sort whose drop-in form\n\
             /// holds the slice and costs the fewest modelled cycles, and returns whether a\n\
             /// generated sort ran. The size of each arm is the cheapest of the sizes that\n\
             /// hold the lengths of the arm, so one size stands behind several arms. The\n\
             /// answer is `false` when `values` is longer than the largest generated size, and\n\
             /// the caller then sorts the slice as Rust's sort does.\n\
             pub(crate) fn sort_{name}(cpu: Avx512, values: &mut [{ty}], order: Order)\n\
             \x20-> bool {{\n\
             \x20    match (order, values.len()) {{",
        );
        for order in Order::ALL {
            let arms = plan.arms(element, order);
            push_arms(&mut text, order, &arms, &format!("sort_{name}"), "values");
        }
        let _ = write!(text, "        _ => false,\n    }}\n}}\n");
    }
    text
}

/// `dispatch_header` returns the opening of a file of dispatchers: the banner, which
/// names the crate version the file was written for, and then the `use` lines of `uses`.
fn dispatch_header(uses: &str) -> String {
    // The build script of the crate refuses a dispatch file that names another
    // version, because the calls of the dispatch file would then name functions that the
    // bindings do not declare.
    let version = env!("CARGO_PKG_VERSION");
    banner(
        Comment::Line("//"),
        Some(Origin::WrittenFor(&format!("sortnet-mlir {version}"))),
    ) + "\n"
        + uses
}

/// `methods_by_size` returns the methods of the forms of `functions` by size, in size order: the
/// ascending method first, then the descending method. A method stays an empty string where
/// `functions` holds no function of the order, which is how a scope that leaves the listing of that
/// order out reaches a dispatcher.
fn methods_by_size<'a>(
    functions: impl Iterator<Item = (&'a Function, Form)>,
) -> BTreeMap<u16, [String; 2]> {
    let mut sizes: BTreeMap<u16, [String; 2]> = BTreeMap::new();
    for (function, form) in functions {
        sizes.entry(function.length()).or_default()[end_of(function.order)] =
            function.form_method(form);
    }
    sizes
}

/// `push_arms` writes the arms of a picker in `order` to `text`: one arm per group of
/// lengths that go to one size, which calls the function `name` of the size with
/// `arguments`.
fn push_arms(
    text: &mut String,
    order: Order,
    arms: &[(u16, u16, u16)],
    name: &str,
    arguments: &str,
) {
    for &(first, last, size) in arms {
        let lengths = if first == last {
            first.to_string()
        } else {
            format!("{first}..={last}")
        };
        // Writing to a String cannot fail.
        let _ = writeln!(
            text,
            "        (Order::{}, {lengths}) => {name}_{size}(cpu, {arguments}, order),",
            order.variant()
        );
    }
}

/// `end_of` returns the index of `order` in the pair of methods one size holds: the ascending
/// method first, then the descending method.
pub(super) fn end_of(order: Order) -> usize {
    match order {
        Order::Ascending => 0,
        Order::Descending => 1,
    }
}

/// `cheapest` returns the size a slice of `length` values goes to: the size of
/// `modelled` that costs the fewest modelled cycles among the sizes that hold the length,
/// the smaller size where two sizes cost the same. `cheapest` reads the sizes in size
/// order, so the first of a tie is the smaller. `None` for a length that no size of
/// `modelled` holds (design decision D21).
pub(super) fn cheapest(modelled: &BTreeMap<u16, f64>, length: u16) -> Option<u16> {
    modelled
        .range(length..)
        .min_by(|(_, one), (_, other)| one.total_cmp(other))
        .map(|(&size, _)| size)
}

/// `drop_in_row` returns the name the instruction counts give the drop-in listing of
/// `function`: the listing that the dispatcher of `function` calls, and the row whose
/// modelled cycles the picker of design decision D21 compares.
pub(super) fn drop_in_row(function: &Function) -> String {
    catalog::ListingId::of_form(function, Form::Pointer, drop_in_feature_set()).symbol()
}

/// `by_length` returns the size that each length goes to, from two values up to the longest
/// length that `size_of` names a size for. Below two values there is nothing to sort.
fn by_length(size_of: impl Fn(u16) -> Option<u16>) -> BTreeMap<u16, u16> {
    (2..)
        .map_while(|length| Some((length, size_of(length)?)))
        .collect()
}

/// `runs` returns the groups of consecutive lengths that go to one size: the first
/// length of a group, the last length of the group, and the size the lengths of the group
/// go to.
fn runs(taken: &BTreeMap<u16, u16>) -> Vec<(u16, u16, u16)> {
    let mut groups: Vec<(u16, u16, u16)> = Vec::new();
    for (&length, &size) in taken {
        match groups.last_mut() {
            Some((_, last, taken)) if *taken == size && *last + 1 == length => *last = length,
            _ => groups.push((length, length, size)),
        }
    }
    groups
}

/// `dispatched_elements` returns the element types the drop-in sort of design
/// decision D21 reaches with a generated sort: the types of [`Element::ALL`] that
/// have a drop-in listing of the AVX-512 feature set. The
/// dispatcher calls that listing, and only the elements that feature set builds
/// have one. The two 16-bit floats are compared by instructions of two later
/// feature sets, so the drop-in sort leaves their slices to Rust's sort (design
/// decisions D3 and D21).
pub(super) fn dispatched_elements(functions: &[Function]) -> Vec<Element> {
    Element::ALL
        .into_iter()
        .filter(|element| {
            let mut kept = functions.iter().filter(|function| has_drop_in(function));
            kept.any(|function| function.element() == *element)
        })
        .collect()
}

/// `dispatch_stub_rs` returns the Rust text of the element list of the drop-in sort of
/// design decision D21, before rustfmt: the [`Element::ALL`] types that have a dispatcher
/// in [`dispatch_rs`], each beside the dispatcher and the reference
/// sort. `crates/sort-functions/sortnet-mlir/src/dropin.rs` includes the file as the list
/// of the `SortElement` impls of `dropin.rs`. The file also holds the largest length of the
/// catalog, which every target of the crate reads.
pub(crate) fn dispatch_stub_rs(functions: &[Function]) -> String {
    let mut text = banner(Comment::Line("//"), None) + "\nelement_sort! {\n";
    for element in dispatched_elements(functions) {
        let name = element.name();
        let ty = element.rust_type();
        // The floats sort in the order of `total_cmp`, which the key map of design
        // decision D3 gives the generated sorts too.
        let reference = if element.is_float() {
            format!("|values: &mut [{ty}]| values.sort_unstable_by(<{ty}>::total_cmp)")
        } else {
            format!("|values: &mut [{ty}]| values.sort_unstable()")
        };
        // Writing to a String cannot fail.
        let _ = writeln!(text, "    {ty} => sort_{name}, {reference},");
    }
    let _ = write!(
        text,
        "}}\n\n\
         /// The largest count of values a generated listing of the drop-in sort holds.\n\
         /// Every dispatcher declines a longer slice.\n\
         pub(crate) const LARGEST_GENERATED: usize = {};\n",
        catalog::largest_length()
    );
    text
}

/// `drop_in_calls_rs` returns every element type and size whose masked listing an arm of
/// [`dispatch_rs`] calls, in either end of the order, before rustfmt: one line per type and
/// size. The checks of the listings compare the masked listings of the run with the list
/// (`crates/sort-functions/sortnet-mlir/tests/listings.rs`, design decisions D21 and D25).
pub(crate) fn drop_in_calls_rs(functions: &[Function], plan: &DropInPlan) -> String {
    let mut text = banner(Comment::Line("//"), None) + "\ndrop_in_calls! {\n";
    for element in dispatched_elements(functions) {
        let sizes: BTreeSet<u16> = Order::ALL
            .into_iter()
            .flat_map(|order| plan.arms(element, order))
            .map(|(_, _, size)| size)
            .collect();
        for size in sizes {
            // Writing to a String cannot fail.
            let _ = writeln!(text, "    {}, {size};", element.name());
        }
    }
    text.push_str("}\n");
    text
}

/// The pairs of a key type and a carried type that the key-value drop-in sort of design
/// decision D21 takes. Each pair is a row of the key-value family of design decision D18
/// whose listing the AVX-512 feature set builds, and whose keys are the widest of the type a
/// caller reaches for: an unsigned key with a carried value of the width of the key, and a
/// signed key and a float key of the width of the key, each with the unsigned carried value
/// of that width. A float key compares by `total_cmp` (design decision D3). A caller of the
/// two other orders of a pair hands the slices to Rust's sort, and so does a caller of a pair
/// the family does not hold.
pub(crate) const KV_DROP_IN_PAIRS: [(Element, Element); 6] = [
    (Element::U32, Element::U32),
    (Element::I32, Element::U32),
    (Element::F32, Element::U32),
    (Element::U64, Element::U64),
    (Element::I64, Element::U64),
    (Element::F64, Element::U64),
];

/// `kv_dispatch_rs` returns the Rust text of the dispatchers of the key-value drop-in
/// sort of design decision D21, before rustfmt.
/// `crates/sort-functions/sortnet-mlir/src/kvdropin.rs` includes the file as the
/// `kv_dispatch` module of `kvdropin.rs`, and the dispatchers call the masked key-value
/// listing of a size, which is a method of the AVX-512 token.
///
/// For one pair of types the file holds one function per size the family builds, which sorts the
/// pairs with the masked listing of that size, and one function that picks the size of a pair. The
/// size of a pair is the smallest generated size that holds the slices: the table of instruction
/// counts holds the modelled cycles of the aligned listing of a function of the family and nothing
/// of the masked listing of the function, so a key-value picker has no cost to compare the sizes
/// with, unlike the picker of the plain drop-in sort. The list of functions is the only source of
/// the sizes, so a new size needs no change here.
pub(crate) fn kv_dispatch_rs(functions: &[Function]) -> String {
    let mut text = dispatch_header(
        "use crate::dropin::Order;\n\
         use crate::kvdropin::keep_the_pairs;\n\
         use crate::Avx512;\n",
    );
    let (second_largest, largest) = catalog::kv_largest_lengths();
    let _ = write!(
        text,
        "\n/// The largest count of pairs a generated key-value listing holds. Every\n\
         /// dispatcher below declines a longer pair of slices.\n\
         pub(crate) const LARGEST_KV_GENERATED: usize = {largest};\n\
         \n\
         /// The largest count of pairs a generated key-value listing narrower than\n\
         /// [`LARGEST_KV_GENERATED`] holds.\n\
         pub(crate) const SECOND_LARGEST_KV_GENERATED: usize = {second_largest};\n"
    );
    for (element, carried) in KV_DROP_IN_PAIRS {
        let kept = |function: &Function| {
            function.family() == Kind::KeyValue
                && function.element() == element
                && function.carried() == Some(carried)
                && function
                    .forms(drop_in_feature_set())
                    .contains(&Form::Pointer)
        };
        let (key, value) = (element.rust_type(), carried.rust_type());
        let name = pair_name(element, carried);
        let kept = functions.iter().filter(|function| kept(function));
        let sizes = methods_by_size(kept.map(|function| (function, Form::Pointer)));
        let _ = writeln!(
            text,
            "\n/// `sort_kv_{name}` sorts `keys` in `order`, moves the value that entered beside\n\
             /// each key along with the key, and returns whether a generated sort ran. The\n\
             /// answer is `false` for slices longer than the largest generated size, and the\n\
             /// caller then sorts the pairs as Rust's sort does.\n\
             pub(crate) fn sort_kv_{name}(cpu: Avx512, keys: &mut [{key}], values: &mut [{value}],\n\
             \x20order: Order) -> bool {{\n\
             \x20    match (order, keys.len()) {{",
        );
        // The size each length goes to: the smallest size that holds the length, which is
        // the same size in both orders.
        let smallest = |length| sizes.range(length..).next().map(|(&size, _)| size);
        let arms = runs(&by_length(smallest));
        for order in Order::ALL {
            push_arms(
                &mut text,
                order,
                &arms,
                &format!("sort_kv_{name}"),
                "keys, values",
            );
        }
        let _ = write!(text, "        _ => false,\n    }}\n}}\n");
        // A slice as long as a size goes to that size, so an arm calls each size, and each size
        // needs a function that sorts that size alone.
        for (size, [ascending, descending]) in &sizes {
            let _ = writeln!(
                text,
                "\n/// `sort_kv_{name}_{size}` sorts at most {size} pairs of `{key}` keys and\n\
                 /// `{value}` values with the masked key-value listing of {size} pairs, in\n\
                 /// the order asked for, and returns `true`.\n\
                 ///\n\
                 /// The masked read fills every lane behind the pairs with the key that sorts\n\
                 /// last, beside the greatest value of the carried type, so a pair of the\n\
                 /// caller with that key cannot be told apart from a filled lane.\n\
                 /// `keep_the_pairs` gives every such pair a value that entered beside an\n\
                 /// equal key of the caller (design decision D21). The array for the saved\n\
                 /// values has room for {size} values, and the function makes the array only\n\
                 /// when a key of the caller equals the key that sorts last.\n\
                 fn sort_kv_{name}_{size}(cpu: Avx512, keys: &mut [{key}], values: &mut [{value}],\n\
                 \x20order: Order) -> bool {{\n\
                 \x20    match order {{",
            );
            for (order, method) in [("Ascending", ascending), ("Descending", descending)] {
                // Writing to a String cannot fail.
                let _ = writeln!(
                    text,
                    "        Order::{order} => {{\n\
                     \x20        keep_the_pairs(cpu, keys, values, order, || [0{value}; {size}],\n\
                     \x20            |keys, values| {{\n\
                     \x20                cpu.{method}(keys, values)\n\
                     \x20            }});\n\
                     \x20        true\n\
                     \x20    }},"
                );
            }
            let _ = write!(text, "    }}\n}}\n");
        }
    }
    text
}

/// `pair_name` returns the name of one pair of a key type and a carried type in the
/// dispatchers of the key-value drop-in sort: the two type names of the family table
/// joined by an underscore, which is how the family table names a function.
fn pair_name(key: Element, carried: Element) -> String {
    format!("{}_{}", key.name(), carried.name())
}

/// `kv_dispatch_stub_rs` returns the pair list of the key-value drop-in sort of design decision
/// D21, before rustfmt: every [`KV_DROP_IN_PAIRS`] pair beside the dispatcher that the pair calls,
/// the compare that orders the keys of the pair, and the two keys that sort last.
/// `crates/sort-functions/sortnet-mlir/src/kvdropin.rs` includes the file as the list of the
/// `KvElement` impls of `kvdropin.rs`.
pub(crate) fn kv_dispatch_stub_rs() -> String {
    let mut text = banner(Comment::Line("//"), None) + "\nsort_kv_pairs! {\n";
    for (key, carried) in KV_DROP_IN_PAIRS {
        let (key_type, value_type) = (key.rust_type(), carried.rust_type());
        // Writing to a String cannot fail.
        let _ = writeln!(
            text,
            "    {key_type}, {value_type} => sort_kv_{name}, {compare}, {asc}, {desc},",
            name = pair_name(key, carried),
            compare = key_compare(key),
            asc = last_key(key, Order::Ascending),
            desc = last_key(key, Order::Descending),
        );
    }
    text.push_str("}\n");
    text
}

/// `key_compare` returns the closure that orders the keys of `element` the way the
/// key-value drop-in sort of design decision D21 and the generated listing beside the
/// drop-in sort do. An integer key takes the order of the type of the key. A float key
/// reaches the network as the integer key of design decision D3, which is the order
/// `total_cmp` gives, so the two zeros and every NaN payload hold one place each.
fn key_compare(element: Element) -> String {
    let ty = element.rust_type();
    if element.is_float() {
        return format!("|a: &{ty}, b: &{ty}| <{ty}>::total_cmp(a, b)");
    }
    format!("|a: &{ty}, b: &{ty}| a.cmp(b)")
}

/// `last_bits` returns the bits of [`Element::last_bits`], which answers with a signed number
/// of 128 bits, as the bits of one value of the type.
fn last_bits(element: Element, order: Order) -> u64 {
    element.last_bits(order) as u64 & (u64::MAX >> (64 - element.bits()))
}

/// `last_key` returns the literal of the key that sorts last in `order` for `element`, which
/// is the key a masked read puts into every lane behind the count of pairs (design decision
/// D21). For an integer the key is the greatest key of the type ascending and the least key
/// of the type descending. For a float the key is the not-a-number with every payload bit
/// set and the sign of the side the order ends at, the widest key of the order of `total_cmp`
/// (design decision D3): no key of the type sorts behind the not-a-number, so a pair of the
/// caller never shares the bits of a filled lane in a way the sort of the drop-in form cannot
/// answer for. The bits that [`Element::last_bits`] gives the padding of a masked read are
/// the same bits.
fn last_key(element: Element, order: Order) -> String {
    let ty = element.rust_type();
    if !element.is_float() {
        let end = match order {
            Order::Ascending => "MAX",
            Order::Descending => "MIN",
        };
        return format!("{ty}::{end}");
    }
    let width = usize::from(element.bits() / 4);
    let digits = format!("{:0width$X}", last_bits(element, order));
    let grouped = digits
        .as_bytes()
        .chunks(4)
        .map(|group| std::str::from_utf8(group).unwrap_or_default())
        .collect::<Vec<_>>()
        .join("_");
    format!("{ty}::from_bits(0x{grouped})")
}
