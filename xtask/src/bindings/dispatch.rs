//! The drop-in sort of design decision D21: the sizes of the padded sorts, the plan that
//! picks the listing of each size, and the dispatchers of the plain and the key-value
//! drop-in sorts (`generated/rust/dispatch.rs` and the files beside the dispatchers).

use super::*;

/// The longest slice a generated aligned sort takes, in values of `bits` bits. The
/// longest slice of a type stands where the aligned sort of the type still takes less
/// time than the sort behind it, so a longer slice goes to another route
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
/// file names none of them, and the release keeps none either.
pub(crate) fn padded_sorts_rs(functions: &[Function]) -> String {
    let mut text = banner(Comment::Line("//"), None)
        + "\n\
           // Every size of the drop-in sort of a CPU feature set without a masked move: per\n\
           // element type the bits of the value that sorts last in ascending order and in\n\
           // descending order, and per size the ascending and the descending method of a\n\
           // capability token.\n\
           padded_sorts! {\n";
    for element in Element::ALL {
        let longest = longest_padded_sort(element.bits());
        let mut sizes: BTreeMap<u16, [String; 2]> = BTreeMap::new();
        for function in functions
            .iter()
            .filter(|function| function.element() == element && function.family() == Kind::Sort)
            .filter(|function| function.length() <= longest)
            .filter(|function| {
                function
                    .forms(drop_in_feature_set())
                    .contains(&Form::Pointer)
            })
        {
            let method = match catalog::padded_form(element, function.length()) {
                Some(Form::Parts) => function.parts_method(),
                Some(_) => function.method.clone(),
                None => continue,
            };
            sizes.entry(function.length()).or_default()[end_of(function.order)] = method;
        }
        if sizes.is_empty() {
            continue;
        }
        let [last, first] = Order::ALL.map(|order| {
            let bits = element.last_bits(order) as u64 & (u64::MAX >> (64 - element.bits()));
            format!("{bits:#X}")
        });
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
/// that costs the fewest modelled cycles among the sizes that hold it, the smaller size
/// where two of them cost the same (design decision D21). A masked listing of a size no
/// length goes to answers to no arm of no dispatcher, so no package carries one and no
/// check of the listings counts one (design decision D25).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct DropInPlan {
    /// The size each length goes to, under the name of its element type, one map per end
    /// of the order. A type the feature set of the drop-in sort builds no masked listing
    /// of holds no entry, which answers `false` for every size of it.
    pub(super) taken: BTreeMap<&'static str, [BTreeMap<u16, u16>; 2]>,
}

impl DropInPlan {
    /// `of` returns the plan of the masked listings of `functions`, read at `cycles`: the
    /// cycles one call of every drop-in listing costs in the `llvm-mca` model, which is
    /// what the picker compares. A drop-in listing without a cost in `cycles` stops the
    /// run, which names the listing, because a picker that guessed would choose a size
    /// nobody measured.
    pub(crate) fn of(functions: &[Function], cycles: &ModelledCycles) -> Result<Self, String> {
        let feature_set = drop_in_feature_set();
        let masked = |function: &Function| {
            function.family() == Kind::Sort && function.forms(feature_set).contains(&Form::Pointer)
        };
        let mut taken = BTreeMap::new();
        for element in Element::ALL {
            // The cycles one call costs in the model, by size, one map per end of the
            // order. The picker reads them, so every masked listing of the type has to
            // hold a row.
            let mut modelled: [BTreeMap<u16, f64>; 2] = [BTreeMap::new(), BTreeMap::new()];
            for function in functions
                .iter()
                .filter(|function| function.element() == element && masked(function))
            {
                let listing = drop_in_row(function);
                let Some(cost) = cycles.of_listing(&listing) else {
                    return Err(format!(
                        "{listing}: the {} feature set has no llvm-mca row, so the drop-in \
                         picker has no cost to compare it with",
                        feature_set.title
                    ));
                };
                modelled[end_of(function.order)].insert(function.length(), cost);
            }
            // The longest slice the dispatchers of the type sort. A longer one has no
            // size to go to, which leaves it to the caller, whose sort is Rust's own.
            let Some(&largest) = modelled
                .iter()
                .filter_map(|end| end.keys().next_back())
                .max()
            else {
                continue;
            };
            let mut ends = [BTreeMap::new(), BTreeMap::new()];
            for order in Order::ALL {
                let end = end_of(order);
                for length in 2..=largest {
                    if let Some(size) = cheapest(&modelled[end], length) {
                        ends[end].insert(length, size);
                    }
                }
            }
            taken.insert(element.name(), ends);
        }
        Ok(DropInPlan { taken })
    }

    /// `calls` tells whether at least one dispatcher calls the masked listing of `element`
    /// at `size`, in either end of the order.
    pub(crate) fn calls(&self, element: Element, size: u16) -> bool {
        self.taken.get(element.name()).is_some_and(|ends| {
            ends.iter()
                .any(|end| end.values().any(|&called| called == size))
        })
    }

    /// `writes` tells whether a run writes the files of `listing`. The masked listing of
    /// a plain sort, at the feature set with a masked move, exists only at a size an arm of
    /// a dispatcher calls, because a listing of another size answers to no length of no
    /// caller. Every other listing exists whatever the dispatchers do: a route of its own
    /// family reads it. The run, the bindings, the dispatchers and the release rule all
    /// read this one answer, so none of them can name a listing another one leaves out
    /// (design decisions D21 and D25).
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
    /// in `order`: the first length of a group, its last length, and the size they go to.
    pub(crate) fn arms(&self, element: Element, order: Order) -> Vec<(u16, u16, u16)> {
        self.taken
            .get(element.name())
            .map_or(Vec::new(), |ends| runs(&ends[end_of(order)]))
    }
}

/// `dispatch_rs` returns the Rust text of the dispatchers of the drop-in sort
/// of design decision D21, before rustfmt. `crates/sort-functions/sortnet-mlir/src/dropin.rs`
/// includes the file as its `dispatch` module, and the dispatchers call the
/// drop-in form of a size in the `drop_in` module of the AVX-512 crate.
///
/// For one element type the file holds one function per size that the picker calls,
/// which sorts a slice with the drop-in form of that size, and one function that
/// picks the size of a slice. For one element type, one order and one length, that
/// picker takes the drop-in listing of the fewest modelled cycles among the sizes that
/// hold the slice, the smaller size where two of them cost the same. The list of
/// functions is the only source of the sizes, so a new size needs no change here.
///
/// `scope` decides which drop-in listings the dispatchers may call (design
/// decision D25). A size whose listing `scope` leaves out returns `false` for
/// the order of that listing instead of sorting, and the caller of the drop-in
/// sort then sorts the slice the way Rust's sort does.
///
/// The size each length goes to comes from [`DropInPlan`], which the release rule reads
/// as well: a masked listing is in a package exactly when an arm of this file calls it.
pub(crate) fn dispatch_rs(functions: &[Function], scope: Scope) -> String {
    let plan = scope.plan();
    let mut text = dispatch_header(
        "use crate::dropin::Order;\n\
         use crate::{{drop_in, Avx512}};\n",
    );
    let feature_set = drop_in_feature_set();
    for element in dispatched_elements(functions, scope) {
        // Only the sizes a picker calls need a function of their own, which are the sizes
        // whose masked listing the run writes: the file declares none whose arm no length
        // reaches.
        let name = element.name();
        let ty = element.rust_type();
        let sizes = methods_by_size(
            functions
                .iter()
                .filter(|function| function.element() == element)
                .filter(|function| drop_in_kept(function, feature_set, scope)),
        );
        if sizes.is_empty() {
            // The feature set of the drop-in form builds no listing of this type that
            // this scope holds, so the file declares no dispatcher for it
            // either: a method whose listing is missing does not exist (design
            // decision D25).
            continue;
        }
        for (size, [ascending, descending]) in &sizes {
            let fallback = ascending.is_empty() || descending.is_empty();
            // rustfmt joins the lines of each signature again, so the template
            // here stays within the column limit of this file.
            let _ = writeln!(
                text,
                "\n/// `sort_{name}_{size}` sorts a slice of at most {size} `{ty}` values\n\
                 /// with the drop-in form of the generated sort of {size} of them, in the\n\
                 /// order asked for.{fallback}\n\
                 fn sort_{name}_{size}(cpu: Avx512, values: &mut [{ty}], order: Order)\n\
                 \x20-> bool {{\n\
                 \x20    match order {{",
                fallback = if fallback {
                    "\n/// An order whose listing this file does not declare leaves the slice \
                     to\n/// the caller, which sorts it as Rust's sort does."
                } else {
                    ""
                },
            );
            for (order, method) in [("Ascending", ascending), ("Descending", descending)] {
                if method.is_empty() {
                    // Writing to a String cannot fail.
                    let _ = writeln!(text, "        Order::{order} => false,");
                } else if fallback {
                    let _ = writeln!(
                        text,
                        "        Order::{order} => {{\n\
                         \x20           drop_in::{method}(cpu, values);\n\
                         \x20           true\n\
                         \x20       }},"
                    );
                } else {
                    let _ = writeln!(
                        text,
                        "        Order::{order} => drop_in::{method}(cpu, values),"
                    );
                }
            }
            if fallback {
                let _ = write!(text, "    }}\n}}\n");
            } else {
                let _ = write!(text, "    }}\n    true\n}}\n");
            }
        }
        let _ = writeln!(
            text,
            "\n/// `sort_{name}` sorts `values` with the generated sort whose drop-in form\n\
             /// holds them and costs the fewest modelled cycles, and returns whether it sorted\n\
             /// them. The size of each arm is the cheapest of the sizes that hold its lengths,\n\
             /// so one size stands behind several arms. It returns `false` when `values` is\n\
             /// longer than the largest generated size, which the caller then sorts as Rust's\n\
             /// sort does.\n\
             pub(crate) fn sort_{name}(cpu: Avx512, values: &mut [{ty}], order: Order)\n\
             \x20-> bool {{\n\
             \x20    match (order, values.len()) {{",
        );
        for order in Order::ALL {
            // The lengths that go to one size share one arm.
            for (first, last, size) in plan.arms(element, order) {
                let pattern = arm_pattern(first, last);
                let _ = writeln!(
                    text,
                    "        (Order::{}, {pattern}) => sort_{name}_{size}(cpu, values, order),",
                    order.variant()
                );
            }
        }
        let _ = write!(text, "        _ => false,\n    }}\n}}\n");
    }
    text
}

/// `dispatch_header` returns the opening of a file of dispatchers: the banner, which
/// names the crate version the file was written for, and then the `use` lines of `uses`.
fn dispatch_header(uses: &str) -> String {
    // The build script of the crate refuses a dispatch file that names another
    // version, because its calls would then name functions that the bindings do
    // not declare.
    let version = env!("CARGO_PKG_VERSION");
    banner(
        Comment::Line("//"),
        Some(Origin::WrittenFor(&format!("sortnet-mlir {version}"))),
    ) + "\n"
        + uses
}

/// `methods_by_size` returns the drop-in methods of `functions` by size, in size order:
/// the ascending method first and the descending method behind it. A method stays an
/// empty string where `functions` holds no function of its order, which is how a scope
/// that leaves the listing of that order out reaches a dispatcher.
fn methods_by_size<'a>(
    functions: impl Iterator<Item = &'a Function>,
) -> BTreeMap<u16, [String; 2]> {
    let mut sizes: BTreeMap<u16, [String; 2]> = BTreeMap::new();
    for function in functions {
        sizes.entry(function.length()).or_default()[end_of(function.order)] =
            function.drop_in_method();
    }
    sizes
}

/// `arm_pattern` returns the pattern of an arm of a picker that takes the lengths `first`
/// to `last`: the one length where the two are equal, and the range of them otherwise.
fn arm_pattern(first: u16, last: u16) -> String {
    if first == last {
        first.to_string()
    } else {
        format!("{first}..={last}")
    }
}

/// `end_of` returns the index of `order` in the pair of methods one size holds:
/// the ascending method first and the descending method behind it.
pub(super) fn end_of(order: Order) -> usize {
    match order {
        Order::Ascending => 0,
        Order::Descending => 1,
    }
}

/// `cheapest` returns the size a slice of `length` values goes to: the size of
/// `modelled` that costs the fewest modelled cycles among the sizes that hold it, the
/// smaller size where two of them cost the same. The sizes reach [`select::fastest`]
/// in size order, so the first of a tie is the smaller. `None` for a length that no
/// size of `modelled` holds (design decision D21).
pub(super) fn cheapest(modelled: &BTreeMap<u16, f64>, length: u16) -> Option<u16> {
    modelled
        .range(length..)
        .min_by(|(_, one), (_, other)| one.total_cmp(other))
        .map(|(&size, _)| size)
}

/// `drop_in_row` returns the name the instruction counts give the drop-in listing of
/// `function`: the listing its dispatcher calls, and the row whose modelled cycles the
/// picker of design decision D21 compares.
pub(super) fn drop_in_row(function: &Function) -> String {
    catalog::ListingId::of_form(function, Form::Pointer, drop_in_feature_set()).symbol()
}

/// `runs` returns the groups of consecutive lengths that go to one size: the first
/// length of a group, its last length, and the size they go to.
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
/// have a drop-in listing of the AVX-512 feature set which `scope` keeps. The
/// dispatcher calls that listing, and only the elements that feature set builds
/// have one. The two 16-bit floats are compared by instructions of two later
/// feature sets, so the drop-in sort leaves their slices to Rust's sort (design
/// decisions D3 and D21).
pub(super) fn dispatched_elements(functions: &[Function], scope: Scope) -> Vec<Element> {
    let feature_set = drop_in_feature_set();
    let kept = |function: &Function| {
        function.family() == Kind::Sort
            && function.forms(feature_set).contains(&Form::Pointer)
            && scope.keeps(function, Form::Pointer, feature_set)
    };
    Element::ALL
        .into_iter()
        .filter(|element| {
            functions
                .iter()
                .any(|function| function.element() == *element && kept(function))
        })
        .collect()
}

/// `dispatch_stub_rs` returns the Rust text of the element list of the drop-in sort of
/// design decision D21, before rustfmt: the [`Element::ALL`] types that have a dispatcher
/// in [`dispatch_rs`] of the same `scope`, each beside the dispatcher and the reference
/// sort. `crates/sort-functions/sortnet-mlir/src/dropin.rs` includes the file as the list
/// of its `SortElement` impls. The file also holds the largest length of the catalog,
/// which every target of the crate reads.
pub(crate) fn dispatch_stub_rs(functions: &[Function], scope: Scope) -> String {
    let mut text = banner(Comment::Line("//"), None) + "\nelement_sort! {\n";
    for element in dispatched_elements(functions, scope) {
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
    // The length comes from the catalog, not from `scope`. A package then reads the same
    // length as the repository.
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
/// size. The checks of the listings compare the masked listings of the run with this list
/// (`crates/sort-functions/sortnet-mlir/tests/listings.rs`, design decisions D21 and D25).
pub(crate) fn drop_in_calls_rs(functions: &[Function], plan: &DropInPlan) -> String {
    let mut text = banner(Comment::Line("//"), None) + "\ndrop_in_calls! {\n";
    for element in dispatched_elements(functions, Scope::All(plan)) {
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
/// decision D21 takes. Each is a row of the key-value family of design decision D18 whose
/// listing the AVX-512 feature set builds, and whose keys are the widest of the type a
/// caller reaches for: an unsigned key with a carried value of its own width, and a
/// signed key and a float key of the same width, compared by `total_cmp` (design decision
/// D3), each beside it. A caller of the two other orders of a pair hands the slices to
/// Rust's sort, and so does a caller of a pair the family does not hold.
pub(crate) const KV_DROP_IN_PAIRS: [(Element, Element); 6] = [
    (Element::U32, Element::U32),
    (Element::I32, Element::U32),
    (Element::F32, Element::U32),
    (Element::U64, Element::U64),
    (Element::I64, Element::U64),
    (Element::F64, Element::U64),
];

/// `kv_dispatch_rs` returns the Rust text of the dispatchers of the key-value drop-in
/// sort of design decision D21, before rustfmt. `crates/sort-functions/sortnet-mlir/src/kvdropin.rs` includes
/// the file as its `kv_dispatch` module, and the dispatchers call the masked key-value
/// listing of a size, which is a method of the AVX-512 token.
///
/// For one pair of types the file holds one function per size the family builds, which
/// sorts the pairs with the masked listing of that size, and one function that picks the
/// size of a pair. The size of a pair is the smallest generated size that holds it: the
/// table of instruction counts holds the modelled cycles of the aligned listing of a
/// function of the family and nothing of its masked one, so a key-value picker has no
/// cost to compare the sizes with, unlike the picker of the plain drop-in sort. The list
/// of functions is the only source of the sizes, so a new size needs no change here.
///
/// `scope` decides which masked listings the dispatchers may call (design decision D25). A
/// pair whose listings the scope leaves out gets a dispatcher that sorts nothing and
/// answers `false`, which leaves the pair of slices to the caller's sort.
pub(crate) fn kv_dispatch_rs(functions: &[Function], scope: Scope) -> String {
    let mut text = dispatch_header(
        "use crate::dropin::Order;\n\
         use crate::kvdropin::keep_the_pairs;\n\
         use crate::Avx512;\n",
    );
    // The counts come from the catalog, not from `scope`. A package that keeps fewer
    // listings than the repository then reads the same two counts as the repository.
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
    let feature_set = drop_in_feature_set();
    for (element, carried) in KV_DROP_IN_PAIRS {
        let kept = |function: &Function| {
            function.family() == Kind::KeyValue
                && function.element() == element
                && function.carried() == Some(carried)
                && function.forms(feature_set).contains(&Form::Pointer)
                && scope.keeps(function, Form::Pointer, feature_set)
        };
        let (key, value) = (element.rust_type(), carried.rust_type());
        let name = pair_name(element, carried);
        let sizes = methods_by_size(functions.iter().filter(|function| kept(function)));
        // The longest pair a dispatcher of this pair of types sorts, which is also the
        // count of values its buffer of carried values holds.
        let longest = sizes.keys().next_back().copied().unwrap_or(0);
        let _ = writeln!(
            text,
            "\n/// `sort_kv_{name}` sorts `keys` in `order` and moves the value of `values`\n\
             /// that entered beside each of them, and returns whether it sorted them. It\n\
             /// returns `false` for a pair longer than the largest generated size, which the\n\
             /// caller then sorts as Rust's sort does.{sizes}\n\
             pub(crate) fn sort_kv_{name}(cpu: Avx512, keys: &mut [{key}], values: &mut [{value}],\n\
             \x20order: Order) -> bool {{\n\
             \x20    match (order, keys.len()) {{",
            sizes = if sizes.is_empty() {
                "\n/// No listing of this pair reaches a package, so no size and no order\n\
                 /// sorts the pair here (design decision D25)."
            } else {
                ""
            },
        );
        if sizes.is_empty() {
            let _ = write!(text, "        _ => false,\n    }}\n}}\n");
            continue;
        }
        // The size each length goes to: the smallest size that holds the length, which is
        // the same size in both orders. Below two pairs there is nothing to sort.
        let mut taken: BTreeMap<u16, u16> = BTreeMap::new();
        for length in 2..=longest {
            if let Some(&size) = sizes.keys().find(|&&size| size >= length) {
                taken.insert(length, size);
            }
        }
        // The lengths that go to one size share one arm.
        let arms = runs(&taken);
        for order in Order::ALL {
            for &(first, last, size) in &arms {
                let pattern = arm_pattern(first, last);
                if sizes[&size][end_of(order)].is_empty() {
                    // The scope leaves the listing of this order out, so the arm leaves the
                    // pair to the caller.
                    let _ = writeln!(
                        text,
                        "        (Order::{}, {pattern}) => false,",
                        order.variant()
                    );
                    continue;
                }
                let _ = writeln!(
                    text,
                    "        (Order::{}, {pattern}) => sort_kv_{name}_{size}(cpu, keys, values, order),",
                    order.variant()
                );
            }
        }
        let _ = write!(text, "        _ => false,\n    }}\n}}\n");
        // Every size is the smallest one that holds its own length, so an arm calls each
        // size and each needs a function of its own.
        for (size, [ascending, descending]) in &sizes {
            let _ = writeln!(
                text,
                "\n/// `sort_kv_{name}_{size}` sorts at most {size} pairs of `{key}` keys and\n\
                 /// `{value}` values with the masked key-value listing of {size} of them, in\n\
                 /// the order asked for, and returns whether it sorted them.\n\
                 ///\n\
                 /// The masked read fills every lane behind the pairs with the key that sorts\n\
                 /// last beside the greatest value of the carried type, so a pair at that key\n\
                 /// cannot be told apart from one of those lanes. `keep_the_pairs` gives every\n\
                 /// such pair back the value that entered beside its key (design decision D21).\n\
                 /// The array it saves them in holds the pairs of this size, and the step asks\n\
                 /// for it only once a key of the caller holds that key.\n\
                 fn sort_kv_{name}_{size}(cpu: Avx512, keys: &mut [{key}], values: &mut [{value}],\n\
                 \x20order: Order) -> bool {{\n\
                 \x20    match order {{",
            );
            for (order, method) in [("Ascending", ascending), ("Descending", descending)] {
                if method.is_empty() {
                    // The scope leaves the listing of this order out, so the arm leaves the
                    // pair to the caller.
                    let _ = writeln!(text, "        Order::{order} => false,");
                } else {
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
            }
            let _ = write!(text, "    }}\n}}\n");
        }
    }
    text
}

/// `pair_name` returns the name of one pair of a key type and a carried type in the
/// dispatchers of the key-value drop-in sort: the two type names of the family table with
/// an underscore between them, which is how the family names its functions.
fn pair_name(key: Element, carried: Element) -> String {
    format!("{}_{}", key.name(), carried.name())
}

/// `kv_dispatch_stub_rs` returns the pair list of the key-value drop-in sort of design
/// decision D21, before rustfmt: every [`KV_DROP_IN_PAIRS`] pair beside the dispatcher it
/// calls, the compare that orders its keys, and the two keys that sort last.
/// `crates/sort-functions/sortnet-mlir/src/kvdropin.rs` includes the file as the list of its `KvElement` impls.
///
/// A package reads the same list as the repository, because the two functions of the
/// key-value drop-in sort are part of the crate's API in a package too. A package holds no
/// listing of the key-value family, so every dispatcher there sorts nothing and the pair
/// goes to Rust's sort (design decision D25).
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
/// key-value drop-in sort of design decision D21 and the generated listing beside them do.
/// An integer key takes the order of its own type. A float key reaches the network as the
/// integer key of design decision D3, which is the order `total_cmp` gives, so the two zeros
/// and every NaN payload hold one place each.
fn key_compare(element: Element) -> String {
    let ty = element.rust_type();
    if element.is_float() {
        return format!("|a: &{ty}, b: &{ty}| <{ty}>::total_cmp(a, b)");
    }
    format!("|a: &{ty}, b: &{ty}| a.cmp(b)")
}

/// `last_key` returns the literal of the key that sorts last in `order` for `element`, which
/// is the key a masked read puts into every lane behind the count of pairs (design decision
/// D21). For an integer that is its greatest key ascending and its least one descending. For
/// a float it is the not-a-number with every payload bit set and the sign of the side the
/// order ends at, the widest key of the order of `total_cmp` (design decision D3): no key of
/// the type sorts behind it, so a pair of the caller never shares the bits of a filled lane
/// in a way the sort of the drop-in form cannot answer for. Those are the bits
/// [`Element::last_bits`] gives the padding of a masked read.
fn last_key(element: Element, order: Order) -> String {
    let ty = element.rust_type();
    if !element.is_float() {
        let end = match order {
            Order::Ascending => "MAX",
            Order::Descending => "MIN",
        };
        return format!("{ty}::{end}");
    }
    let width = element.bits() as usize;
    // `last_bits` answers with a signed number of 128 bits, so the mask keeps the bits
    // of one value of the type.
    let bits = element.last_bits(order) as u64 & (u64::MAX >> (64 - width));
    let digits = format!("{bits:0digits$X}", digits = width / 4);
    let grouped = digits
        .as_bytes()
        .chunks(4)
        .map(|group| std::str::from_utf8(group).unwrap_or_default())
        .collect::<Vec<_>>()
        .join("_");
    format!("{ty}::from_bits(0x{grouped})")
}
