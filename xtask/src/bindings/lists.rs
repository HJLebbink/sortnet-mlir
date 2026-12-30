//! The lists of functions that the checks and the benchmark include: one line per
//! function of a family, which a macro of the including file reads
//! (`generated/rust/*_functions.rs`). A single call of the macro holds all lines, so a file
//! can include a list in item position and in a function body alike.
//!
//! A line names what a check expands into one test per function: the methods, because a macro
//! cannot build the name of one method out of the name of another, the Rust types, the
//! length, and mostly the order and the CPU feature sets that build the function. A check
//! runs a function at the feature sets of the line and at no other.

use super::*;

/// `macro_list` returns the text of a file that calls the macro `name` with `lines`, before
/// rustfmt, behind the comment lines of `note`.
fn macro_list(name: &str, note: &str, lines: impl IntoIterator<Item = String>) -> String {
    let mut text = banner(Comment::Line("//"), None) + "\n" + note + name + "! {\n";
    for line in lines {
        text += &format!("    {line};\n");
    }
    text + "}\n"
}

/// `family` returns the functions of `kind`, in the order of `functions`.
fn family(functions: &[Function], kind: Kind) -> impl Iterator<Item = &Function> {
    functions
        .iter()
        .filter(move |function| function.family() == kind)
}

/// `selections` returns the functions of the top-k family of design decision D24. The shapes
/// of the parameter check are no rows of the family table and stay out.
fn selections(functions: &[Function]) -> impl Iterator<Item = &Function> {
    family(functions, Kind::TopK).filter(|function| !catalog::topk_check_shape(function))
}

/// `shape` returns the Rust types and the length of `function`, in the order of a line of a
/// list.
fn shape(function: &Function) -> String {
    let carried = function
        .carried()
        .map(|carried| format!("{}, ", carried.rust_type()));
    format!(
        "{}, {}{}",
        function.element().rust_type(),
        carried.unwrap_or_default(),
        function.length()
    )
}

/// `feature_set_list` returns the names of the CPU feature sets of `function`, as a line of a
/// list holds the names.
fn feature_set_list(function: &Function) -> String {
    function.feature_set_names().collect::<Vec<_>>().join(", ")
}

/// `sort_functions_rs` returns the list of the value sorts. The last word of a line says
/// whether the drop-in sort has the masked listing of the function, which only the AVX-512
/// feature set offers (design decision D21). The benchmark times the drop-in sort as a row
/// beside the functions that have the listing.
pub(crate) fn sort_functions_rs(functions: &[Function]) -> String {
    let lines = family(functions, Kind::Sort).map(|function| {
        let drop_in = if has_drop_in(function) {
            "drop_in"
        } else {
            "no_drop_in"
        };
        format!(
            "{}, {}, {}, [{}], {drop_in}",
            function.method,
            shape(function),
            function.order.variant(),
            feature_set_list(function),
        )
    });
    macro_list("sort_functions", "", lines)
}

/// `topk_form_list` returns the list `name` of the top-k functions that have the extra form
/// `form`. The line names the methods of the form, the count of values the function answers
/// with, and the one CPU feature set whose masked move the form needs, because the function
/// itself reaches down to NEON (design decisions D17 and D21).
pub(crate) fn topk_form_list(functions: &[Function], name: &str, form: Form) -> String {
    let feature_set = drop_in_feature_set();
    let lines = selections(functions)
        .filter(|function| function.forms(feature_set).contains(&form))
        .map(|function| {
            let methods = if form == Form::Multi {
                function.multi_methods().join(", ")
            } else {
                function.form_method(form)
            };
            format!(
                "{methods}, {}, {}, {}, [{}]",
                shape(function),
                kept_count(function),
                function.order.variant(),
                feature_set.name,
            )
        });
    macro_list(name, "", lines)
}

/// `topk_list` returns the list `name` of the top-k functions that answer in `order`, with
/// the count of values a function answers with.
///
/// Several functions of one shape write one line together, because the checks name a test
/// after the method alone and the method names no CPU feature set. The line therefore names
/// every feature set that holds a listing of the shape, in the order of [`FEATURE_SETS`].
pub(crate) fn topk_list(functions: &[Function], name: &str, order: Order) -> String {
    let mut shapes: BTreeMap<String, Vec<&'static str>> = BTreeMap::new();
    for function in selections(functions).filter(|function| function.order == order) {
        let line = format!(
            "{}, {}, {}",
            function.method,
            shape(function),
            kept_count(function)
        );
        shapes
            .entry(line)
            .or_default()
            .extend(function.feature_set_names());
    }
    let lines = shapes.into_iter().map(|(line, built)| {
        let names = FEATURE_SETS.iter().map(|feature_set| feature_set.name);
        let names: Vec<&str> = names.filter(|name| built.contains(name)).collect();
        format!("{line}, [{}]", names.join(", "))
    });
    macro_list(name, "", lines)
}

/// `kvs_functions_rs` returns the list of the stable key-value sorts of design decision D18,
/// one line per pair and count. A line names the ascending method and the descending method,
/// so one test of the stability checks (`crates/sort-functions/sortnet-mlir/tests/kvs.rs`)
/// hands one input to both. No line names a network: the keys and the positions of the array
/// alone force the answer of a stable sort, so the checks compare the answer with a
/// reference sort and never replay a network.
pub(crate) fn kvs_functions_rs(functions: &[Function]) -> String {
    let lines = family(functions, Kind::StableKeyValue)
        .filter(|function| function.order == Order::Ascending)
        .map(|function| {
            format!(
                "{method}, {method}{}, {}, [{}]",
                Order::Descending.selection_suffix(),
                shape(function),
                feature_set_list(function),
                method = function.method,
            )
        });
    macro_list("kvs_functions", "", lines)
}

/// `kv_form_functions_rs` returns the list of the key-value sorts that have the two extra
/// forms: the pointer method and the three multi methods. The number behind the length is the
/// shortest count of pairs that the pointer method takes ([`Function::above`]). Both forms stand
/// at the one feature set with the masked move, so a line names no feature set
/// (`crates/sort-functions/sortnet-mlir/tests/kv_forms.rs`, design decisions D17, D18 and
/// D21).
pub(crate) fn kv_form_functions_rs(functions: &[Function]) -> String {
    let lines = family(functions, Kind::KeyValue)
        .filter(|function| {
            function
                .forms(drop_in_feature_set())
                .contains(&Form::Pointer)
        })
        .map(|function| {
            format!(
                "{}, {}, {}, {}, {}",
                function.form_method(Form::Pointer),
                function.multi_methods().join(", "),
                shape(function),
                function.above().map_or(0, |above| above + 1),
                function.order.variant(),
            )
        });
    macro_list("kv_form_functions", "", lines)
}

/// The network each kept listing of a function applies, by the symbol of the function and the
/// name of the CPU feature set that kept the network. A key-value function stands at several
/// feature sets, and the model of each feature set picks a separate candidate network
/// (design decision D22).
pub(crate) type KeptNetworks = BTreeMap<(String, &'static str), String>;

/// `listed_network` returns the network that the listing of `function` at `feature_set`
/// applies. The `Sve2` token of a form without an SVE2 listing calls the NEON listing, so
/// the network of that token is the NEON network (design decision D23).
fn listed_network<'a>(
    networks: &'a KeptNetworks,
    function: &Function,
    feature_set: &FeatureSet,
) -> &'a String {
    let name = listing_row(function, Form::Aligned, feature_set).name;
    networks
        .get(&(function.symbol.clone(), name))
        .unwrap_or_else(|| panic!("{} has no kept network at {name}", function.symbol))
}

/// `kv_list` returns the list `name` of the key-value sorts of design decision D18 whose key
/// is a float or not, as `float` asks. Behind each CPU feature set a line names the network
/// of the listing, because the checks run that network over a carried vector of their own
/// (`crates/sort-functions/sortnet-mlir/tests/kv.rs`, design decisions D22 and D23). The
/// benchmark reads the list of the integer keys alone: the row beside a listing sorts pairs
/// with Rust, which needs keys that are `Ord`.
pub(crate) fn kv_list(
    functions: &[Function],
    networks: &KeptNetworks,
    name: &str,
    float: bool,
) -> String {
    let lines = family(functions, Kind::KeyValue)
        .filter(|function| function.element().is_float() == float)
        .map(|function| {
            let feature_sets = function.feature_sets().iter().map(|feature_set| {
                let network = listed_network(networks, function, feature_set);
                format!("{} {network:?}", feature_set.name)
            });
            format!(
                "{}, {}, {}, [{}]",
                function.method,
                shape(function),
                function.order.variant(),
                feature_sets.collect::<Vec<_>>().join(", "),
            )
        });
    macro_list(name, "", lines)
}

/// `topk_kv_list` returns the list `name` of the top-k functions that carry values and answer
/// in `order`, with the count of values a function answers with and the network of the
/// listing, which the checks run over a carried vector of their own
/// (`crates/sort-functions/sortnet-mlir/tests/topk_kv.rs`, design decisions D18, D22 and
/// D24). The family stands at one CPU feature set, so a line holds one network.
pub(crate) fn topk_kv_list(
    functions: &[Function],
    networks: &KeptNetworks,
    name: &str,
    order: Order,
) -> String {
    let lines = family(functions, Kind::TopKKeyValue)
        .filter(|function| function.order == order)
        .map(|function| {
            let [feature_set] = function.feature_sets() else {
                panic!("{} stands at one feature set", function.symbol);
            };
            format!(
                "{}, {}, {}, {:?}, [{}]",
                function.method,
                shape(function),
                kept_count(function),
                listed_network(networks, function, feature_set),
                feature_set.name,
            )
        });
    macro_list(name, "", lines)
}

/// `merge_functions_rs` returns the list of the merges: a line names the count of values of
/// each of the two sorted arrays, and then the count of values of the answer array, which is
/// the length of the function (`crates/sort-functions/sortnet-mlir/tests/merge.rs`).
pub(crate) fn merge_functions_rs(functions: &[Function]) -> String {
    let lines = family(functions, Kind::Merge).map(|function| {
        format!(
            "{}, {}, {}, {}, {}, [{}]",
            function.method,
            function.element().rust_type(),
            function.length() / 2,
            function.length(),
            function.order.variant(),
            feature_set_list(function),
        )
    });
    macro_list("merge_functions", "", lines)
}

/// `multi_functions_rs` returns the list of the value sorts that have a multi form, with the
/// three methods of the form (`crates/sort-functions/sortnet-mlir/tests/execution.rs`). The
/// multi methods of a key-value sort stand in [`kv_form_functions_rs`], and the multi methods
/// of a top-k function in [`topk_form_list`].
pub(crate) fn multi_functions_rs(functions: &[Function]) -> String {
    let lines = family(functions, Kind::Sort)
        .filter(|function| function.holds_form(Form::Multi))
        .map(|function| {
            format!(
                "{}, {}, {}, [{}]",
                function.multi_methods().join(", "),
                shape(function),
                function.order.variant(),
                feature_set_list(function),
            )
        });
    macro_list("multi_functions", "", lines)
}

/// `drop_in_functions_rs` returns the list of the functions that have a drop-in form
/// (`crates/sort-functions/sortnet-mlir/tests/dropin.rs`, design decision D21).
pub(crate) fn drop_in_functions_rs(functions: &[Function]) -> String {
    let lines = functions
        .iter()
        .filter(|function| has_drop_in(function))
        .map(|function| {
            let order = function.order.variant();
            format!("{}, {}, {order}", function.method, shape(function))
        });
    macro_list(
        "drop_in_functions",
        "// Every function of the drop-in sort: one line per element type, length\n\
         // and order. The masked listing of the AVX-512 feature set reads and writes\n\
         // exactly the values of the slice. A run writes the masked listing of a\n\
         // function of the list only at a size that a dispatcher calls.\n",
        lines,
    )
}
