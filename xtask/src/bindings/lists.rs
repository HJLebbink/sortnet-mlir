//! The lists of functions that the checks and the benchmark include: one line per
//! function of a family, which a macro of the including file reads
//! (`generated/rust/*_functions.rs`).

use super::*;

/// `sort_functions_rs` returns one invocation of the macro `sort_functions!`
/// with one line per function, before rustfmt. A single invocation lets a
/// file include the list in item position and in a function body alike.
///
/// A line names the CPU feature sets that build the function, because they differ by
/// element type: only two feature sets compare the two 16-bit floats. A test and the
/// benchmark call a function at its own feature sets and at no other, and they expand
/// the call only for the architecture of the feature set, which is what keeps a listing
/// of one instruction set out of a build for another.
///
/// The last word of a line says whether the drop-in sort has the masked listing
/// of the function, which only the AVX-512 feature set offers (design decision D21). The
/// benchmark times the drop-in sort as its own row, and expands that row for the
/// functions that have it and for no other.
///
/// The list holds the value sorts alone: a top-k function takes its array
/// read-only and answers through an array of its own, so its checks read
/// [`topk_functions_rs`] (design decision D24).
pub(crate) fn sort_functions_rs(functions: &[Function]) -> String {
    let mut text = banner(Comment::Line("//"), None) + "\nsort_functions! {\n";
    for function in functions
        .iter()
        .filter(|function| function.family() == Kind::Sort)
    {
        let order = function.order.variant();
        let feature_sets = function.feature_set_names().collect::<Vec<_>>().join(", ");
        // The masked listing of the drop-in sort exists at one feature set alone, so a
        // function has it only when that feature set builds the function at all.
        let drop_in = if function
            .forms(drop_in_feature_set())
            .contains(&Form::Pointer)
        {
            "drop_in"
        } else {
            "no_drop_in"
        };
        // Writing to a String cannot fail.
        let _ = writeln!(
            text,
            "    {}, {}, {}, {order}, [{feature_sets}], {drop_in};",
            function.method,
            function.element().rust_type(),
            function.length()
        );
    }
    text.push_str("}\n");
    text
}

/// `topk_functions_rs` returns one invocation of the macro `topk_functions!`
/// with one line per function of the top-k family of design decision D24 that
/// answers with the `k` largest values, before rustfmt. A line names the method,
/// the element type, the length of the array the function reads, the count of
/// values it answers with, and the CPU feature sets that build it, which the
/// execution checks (`crates/sort-functions/sortnet-mlir/tests/topk.rs`) expand into one test per
/// function, as the other lists do. The two shapes of the parameter check are not
/// rows of the family table and leave the list alone.
pub(crate) fn topk_functions_rs(functions: &[Function]) -> String {
    topk_list(functions, "topk_functions!", Order::Ascending)
}

/// `topk_smallest_functions_rs` returns one invocation of the macro
/// `topk_smallest_functions!` with one line per function of the top-k family of
/// design decision D24 that answers with the `k` smallest values, before rustfmt.
/// The lines carry the same fields as those of [`topk_functions_rs`], and the
/// execution checks of the smallest forms include the list.
pub(crate) fn topk_smallest_functions_rs(functions: &[Function]) -> String {
    topk_list(functions, "topk_smallest_functions!", Order::Descending)
}

/// `topk_pointer_functions_rs` returns one invocation of the macro
/// `topk_pointer_functions!` with one line per function of the top-k family of design
/// decision D24 that has the pointer form of design decision D21, before rustfmt. A
/// line names the method of that form, the element type, the largest count of values
/// the form reads, which is the length of the array of its aligned form, the count of
/// values the function answers with, and the CPU feature set of its masked listing,
/// which the execution checks (`crates/sort-functions/sortnet-mlir/tests/topk.rs`) expand into one test
/// per function, as the other lists do.
pub(crate) fn topk_pointer_functions_rs(functions: &[Function]) -> String {
    topk_form_list(functions, "topk_pointer_functions!", Form::Pointer)
}

/// `topk_multi_functions_rs` returns one invocation of the macro
/// `topk_multi_functions!` with one line per function of the top-k family of design
/// decision D24 that has the multi form of design decision D17, before rustfmt. The
/// line names the three methods of the form and the fields of
/// [`topk_pointer_functions_rs`] beside them, and the execution checks of the form
/// name a test after the first of the three.
pub(crate) fn topk_multi_functions_rs(functions: &[Function]) -> String {
    topk_form_list(functions, "topk_multi_functions!", Form::Multi)
}

/// `topk_form_list` returns one invocation of the macro `macro_name`, before rustfmt,
/// with one line per function of the top-k family of design decision D24 that has the
/// form `form` of its listing. Both extra forms of the family stand at the one feature
/// set whose masked move the pointer form needs, so a function that feature set does
/// not build holds no line, and neither does a shape of the parameter check, which is
/// no row of the family table (design decisions D17 and D21). A line names the methods
/// of the form, and the multi form has three of them as a value sort has, the element
/// type, the length of the array the aligned form reads, the count of values the
/// function answers with, the end of the order its answers come from, and the one CPU
/// feature set of its listing.
fn topk_form_list(functions: &[Function], macro_name: &str, form: Form) -> String {
    let mut text = banner(Comment::Line("//"), None) + "\n" + macro_name + " {\n";
    for function in functions
        .iter()
        .filter(|function| function.family() == Kind::TopK)
        .filter(|function| !catalog::topk_check_shape(function))
        .filter(|function| function.forms(drop_in_feature_set()).contains(&form))
    {
        let kept = kept_count(function);
        let methods = match form {
            Form::Parts => unreachable!("no top-k function has parts"),
            Form::Aligned => function.method.clone(),
            Form::Pointer => function.drop_in_method(),
            Form::Multi => {
                let back_to_back = function.multi_method();
                let aligned = function.multi_method_aligned();
                let strided = function.multi_method_strided();
                format!("{back_to_back}, {aligned}, {strided}")
            }
        };
        let order = function.order.variant();
        // Writing to a String cannot fail.
        let _ = writeln!(
            text,
            "    {methods}, {}, {}, {kept}, {order}, [{}];",
            function.element().rust_type(),
            function.length(),
            // Not the feature sets of the function, which reach down to NEON: the
            // listing of this form stands at the one feature set that has the masked
            // move it is written with, and a line naming another is a mistake.
            drop_in_feature_set().name,
        );
    }
    text.push_str("}\n");
    text
}

/// `topk_list` returns one invocation of the macro `macro_name`, before rustfmt,
/// with one line per shape of the top-k family of design decision D24 that answers in
/// `order`, and that the parameter check of `TOPK_CHECKS` does not stand in for.
///
/// Two CPU feature sets of one shape write one line together, because the checks name
/// a test after the method alone and the method of a function of the family names its
/// type, its size and its `k` and nothing else: which listing runs is the token's
/// business. The line therefore names every feature set that holds a listing of the
/// shape, in the order of [`FEATURE_SETS`].
fn topk_list(functions: &[Function], macro_name: &str, order: Order) -> String {
    // One entry per method: the type, the size, the count of answers, and the CPU
    // feature sets that hold a listing of the shape, in the order of [`FEATURE_SETS`].
    let mut shapes: BTreeMap<&str, (String, u16, u16, Vec<&'static str>)> = BTreeMap::new();
    for function in functions
        .iter()
        .filter(|function| function.family() == Kind::TopK)
        .filter(|function| function.order == order)
        .filter(|function| !catalog::topk_check_shape(function))
    {
        let kept = kept_count(function);
        let shape = shapes.entry(function.method.as_str()).or_insert_with(|| {
            (
                function.element().rust_type().to_string(),
                function.length(),
                kept,
                Vec::new(),
            )
        });
        assert_eq!(
            (shape.1, shape.2),
            (function.length(), kept),
            "{} shares the method {} of a shape of another size or count of answers",
            function.symbol,
            function.method,
        );
        shape.3.extend(function.feature_set_names());
    }
    let mut text = banner(Comment::Line("//"), None) + "\n" + macro_name + " {\n";
    for (method, (ty, length, kept, mut feature_sets)) in shapes {
        feature_sets.sort_by_key(|name| {
            bound_feature_sets()
                .position(|feature_set| feature_set.name == *name)
                .expect("a bindings list names a feature set of no crate")
        });
        feature_sets.dedup();
        // Writing to a String cannot fail.
        let _ = writeln!(
            text,
            "    {method}, {ty}, {length}, {kept}, [{}];",
            feature_sets.join(", "),
        );
    }
    text.push_str("}\n");
    text
}

/// `kv_functions_rs` returns one invocation of the macro `kv_functions!` with one
/// line per key-value function of design decision D18 that sorts integer keys, which
/// is the list the execution checks and the benchmark both include.
pub(crate) fn kv_functions_rs(functions: &[Function], networks: &KeptNetworks) -> String {
    kv_list(functions, networks, "kv_functions!", |function| {
        !function.element().is_float()
    })
}

/// `kv_float_functions_rs` returns one invocation of the macro
/// `kv_float_functions!` with one line per key-value function of design decision D18
/// that sorts float keys. The benchmark reads no list of these, because the row it
/// builds beside a listing sorts `(key, value)` pairs with Rust, which needs keys
/// that are `Ord` (design decisions D18 and D3).
pub(crate) fn kv_float_functions_rs(functions: &[Function], networks: &KeptNetworks) -> String {
    kv_list(functions, networks, "kv_float_functions!", |function| {
        function.element().is_float()
    })
}

/// `kvs_functions_rs` returns one invocation of the macro `kvs_functions!` with one line
/// per pair and count of the stable key-value family of design decision D18, before
/// rustfmt. A line names the ascending method and its descending twin, the type of a key,
/// the type of a value, the length of the two arrays, and the CPU feature sets that build
/// the function, which the stability checks (`crates/sort-functions/sortnet-mlir/tests/kvs.rs`) expand into
/// one test per pair and count and one run per feature set, as the other lists do. A
/// macro cannot word one method name out of another, so a line holds both, and one test
/// hands the same input to both orders. No line carries a network: the answer of a stable
/// sort is forced by the keys and the positions of the array alone, so the checks compare
/// it with a reference sort and never replay a network (design decision D18).
pub(crate) fn kvs_functions_rs(functions: &[Function]) -> String {
    let mut text = banner(Comment::Line("//"), None) + "\nkvs_functions! {\n";
    for function in
        stable_functions(functions).filter(|function| function.order == Order::Ascending)
    {
        let [twin] = stable_functions(functions)
            .filter(|other| {
                other.order == Order::Descending
                    && other.element() == function.element()
                    && other.carried() == function.carried()
                    && other.length() == function.length()
            })
            .collect::<Vec<_>>()
            .try_into()
            .unwrap_or_else(|twins: Vec<_>| {
                panic!(
                    "{}: the family builds exactly one descending twin of every function, \
                     not {}",
                    function.symbol,
                    twins.len(),
                )
            });
        let feature_sets = function.feature_set_names().collect::<Vec<_>>().join(", ");
        let (key, carried) = kv_types(function);
        // Writing to a String cannot fail.
        let _ = writeln!(
            text,
            "    {}, {}, {key}, {carried}, {}, [{feature_sets}];",
            function.method,
            twin.method,
            function.length(),
        );
    }
    text.push_str("}\n");
    text
}

/// `stable_functions` returns the functions of the stable key-value family of design
/// decision D18, in the order the catalog sorted them.
fn stable_functions(functions: &[Function]) -> impl Iterator<Item = &Function> {
    functions
        .iter()
        .filter(|function| function.family() == Kind::StableKeyValue)
}

/// `kv_form_functions_rs` returns one invocation of the macro `kv_form_functions!`
/// with one line per key-value function of design decision D18 whose two extra forms
/// the run builds, before rustfmt. A line names the pointer method and the three
/// multi methods, the two element types, the length of each array, and the order the
/// functions sort in, which the execution checks
/// (`crates/sort-functions/sortnet-mlir/tests/kv_forms.rs`) expand into one test per function, as the
/// other lists do. A macro cannot build the name of one method out of the name of
/// another, so a line holds all four names. Both extra forms stand at the AVX-512
/// feature set alone, where the mask of the pointer form exists and the family has
/// its widest arrays (design decisions D17, D18 and D21), so the checks of a line run
/// that token alone.
pub(crate) fn kv_form_functions_rs(functions: &[Function]) -> String {
    let mut text = banner(Comment::Line("//"), None) + "\nkv_form_functions! {\n";
    for function in functions.iter().filter(|function| {
        if function.family() != Kind::KeyValue {
            return false;
        }
        // Both extra forms of the family stand at the one feature set that has the
        // masked move, so a line names a function that holds both of them there.
        let forms = function.forms(drop_in_feature_set());
        forms.contains(&Form::Pointer) && forms.contains(&Form::Multi)
    }) {
        let (key, carried) = kv_types(function);
        let order = function.order.variant();
        let ptr = function.drop_in_method();
        let multi = function.multi_method();
        let aligned = function.multi_method_aligned();
        let strided = function.multi_method_strided();
        let length = function.length();
        // Writing to a String cannot fail.
        let _ = writeln!(
            text,
            "    {ptr}, {multi}, {aligned}, {strided}, {key}, \
             {carried}, {length}, {order};",
        );
    }
    text.push_str("}\n");
    text
}

/// The network each kept listing of a function applies, by the symbol of that
/// function and the name of the CPU feature set that kept it (`xtask/src/generation
/// .rs`). A function of the key-value family stands at several feature sets, and the
/// model of each of them picks its own candidate network (design decision D22).
pub(crate) type KeptNetworks = BTreeMap<(String, &'static str), String>;

/// `listed_network` returns the network the listing of `function` at `feature_set`
/// applies: the one the run kept there, or, for the `Sve2` token of a form whose
/// SVE2 listing the run left out, the NEON one, because that token calls the NEON
/// listing (design decision D23).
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

/// `kv_list` returns one invocation of the macro `macro_name`, before rustfmt, with
/// one line per key-value function of design decision D18 that `wanted` answers for.
/// A line names the method, the type of a key, the type of a carried value, the
/// length of the two arrays, the order the function sorts in, and the CPU feature
/// sets that build the function, each with the network its listing applies, which
/// the execution checks (`crates/sort-functions/sortnet-mlir/tests/kv.rs`) expand into one test per
/// function and one run per feature set, as the other lists do. The network travels
/// because the checks run that same network over a carried vector of their own, and
/// only the kept candidate of a feature set says which network its listing applies
/// (design decisions D18, D22 and D23).
fn kv_list(
    functions: &[Function],
    networks: &KeptNetworks,
    macro_name: &str,
    wanted: impl Fn(&Function) -> bool,
) -> String {
    let mut text = banner(Comment::Line("//"), None) + "\n" + macro_name + " {\n";
    for function in functions
        .iter()
        .filter(|function| function.family() == Kind::KeyValue)
        .filter(|function| wanted(function))
    {
        let feature_sets = function
            .feature_sets()
            .iter()
            .map(|feature_set| {
                format!(
                    "{} {:?}",
                    feature_set.name,
                    listed_network(networks, function, feature_set),
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let (key, carried) = kv_types(function);
        let order = function.order.variant();
        // Writing to a String cannot fail.
        let _ = writeln!(
            text,
            "    {}, {key}, {carried}, {}, {order}, [{feature_sets}];",
            function.method,
            function.length(),
        );
    }
    text.push_str("}\n");
    text
}

/// `topk_kv_functions_rs` returns one invocation of the macro
/// `topk_kv_functions!` with one line per function of the top-k family that
/// carries values and answers with the `k` largest keys, before rustfmt. See
/// [`topk_kv_list`], which writes the lines of both ends of the order.
pub(crate) fn topk_kv_functions_rs(functions: &[Function], networks: &KeptNetworks) -> String {
    topk_kv_list(functions, networks, "topk_kv_functions!", Order::Ascending)
}

/// `topk_kv_smallest_functions_rs` returns one invocation of the macro
/// `topk_kv_smallest_functions!` with one line per function of the top-k family that
/// carries values and answers with the `k` smallest keys, before rustfmt. The lines
/// carry the same fields as those of [`topk_kv_functions_rs`], and the execution
/// checks of the smallest forms include the list, the way the two forms of the plain
/// top-k family each hold a list of their own.
pub(crate) fn topk_kv_smallest_functions_rs(
    functions: &[Function],
    networks: &KeptNetworks,
) -> String {
    topk_kv_list(
        functions,
        networks,
        "topk_kv_smallest_functions!",
        Order::Descending,
    )
}

/// `topk_kv_list` returns one invocation of the macro `macro_name`, before rustfmt,
/// with one line per function of the top-k family that carries values and answers in
/// `order`. A line names the method, the type of a key, the type of a value, the
/// length of the two arrays it reads, the count of values it answers with, the network
/// its listing applies, and the CPU feature sets that build it, which the execution
/// checks (`crates/sort-functions/sortnet-mlir/tests/topk_kv.rs`) expand into one test per function, as the
/// other lists do. The network travels because the checks run that same network
/// over a carried vector of their own, and only the kept candidate says which
/// network the listing applies (design decisions D22, D24 and D18).
fn topk_kv_list(
    functions: &[Function],
    networks: &KeptNetworks,
    macro_name: &str,
    order: Order,
) -> String {
    let mut text = banner(Comment::Line("//"), None) + "\n" + macro_name + " {\n";
    for function in functions
        .iter()
        .filter(|function| function.family() == Kind::TopKKeyValue)
        .filter(|function| function.order == order)
    {
        let feature_sets = function.feature_set_names().collect::<Vec<_>>().join(", ");
        // The family stands at the one feature set whose instructions compare its
        // keys, so one feature set names the network of its listing.
        let [feature_set] = function.feature_sets() else {
            panic!(
                "{} of the family that carries values stands at one feature set",
                function.symbol,
            );
        };
        let network = networks
            .get(&(function.symbol.clone(), feature_set.name))
            .unwrap_or_else(|| panic!("{} has no kept network", function.symbol));
        let (key, value) = kv_types(function);
        let kept = kept_count(function);
        // Writing to a String cannot fail.
        let _ = writeln!(
            text,
            "    {}, {key}, {value}, {}, {kept}, \"{network}\", [{feature_sets}];",
            function.method,
            function.length(),
        );
    }
    text.push_str("}\n");
    text
}

/// `merge_functions_rs` returns one invocation of the macro `merge_functions!`
/// with one line per function of the merge family, before rustfmt. A line names the
/// method, the element type, the count of values of each of the two sorted arrays
/// the function reads, the count of values the answer array of the caller holds, the
/// end of the order both of them stand in, and the CPU feature sets that build the
/// function, which the execution checks (`crates/sort-functions/sortnet-mlir/tests/merge.rs`) expand
/// into one test per function, as the other lists do.
pub(crate) fn merge_functions_rs(functions: &[Function]) -> String {
    let mut text = banner(Comment::Line("//"), None) + "\nmerge_functions! {\n";
    for function in functions
        .iter()
        .filter(|function| function.family() == Kind::Merge)
    {
        // A merge reads two arrays of half its length (`catalog::ListingKind::length`).
        let half = function.length() / 2;
        let order = function.order.variant();
        let feature_sets = function.feature_set_names().collect::<Vec<_>>().join(", ");
        let (ty, length) = (function.element().rust_type(), function.length());
        // Writing to a String cannot fail.
        let _ = writeln!(
            text,
            "    {}, {ty}, {half}, {length}, {order}, [{feature_sets}];",
            function.method,
        );
    }
    text.push_str("}\n");
    text
}

/// `multi_functions_rs` returns one invocation of the macro `multi_functions!`
/// with one line per function of the value-sort family that has a multi form,
/// before rustfmt. A macro cannot build the name of one method out of the name of
/// another, so a line holds all three method names beside the element type, the
/// length, the order and the feature sets of the function
/// (`crates/sort-functions/sortnet-mlir/tests/execution.rs`). The key-value family takes its two extra
/// forms from [`kv_form_functions_rs`], whose methods name two arrays. The top-k
/// family of design decision D24 holds its multi lines in the list of
/// [`topk_multi_functions_rs`], whose lines carry the count of answers too.
pub(crate) fn multi_functions_rs(functions: &[Function]) -> String {
    let mut text = banner(Comment::Line("//"), None) + "\nmulti_functions! {\n";
    for function in functions
        .iter()
        .filter(|function| function.family() == Kind::Sort && function.holds_form(Form::Multi))
    {
        let order = function.order.variant();
        let method = function.multi_method();
        let aligned = function.multi_method_aligned();
        let strided = function.multi_method_strided();
        let feature_sets = function.feature_set_names().collect::<Vec<_>>().join(", ");
        // Writing to a String cannot fail.
        let _ = writeln!(
            text,
            "    {method}, {aligned}, {strided}, {}, {}, {order}, [{feature_sets}];",
            function.element().rust_type(),
            function.length()
        );
    }
    text.push_str("}\n");
    text
}

/// `drop_in_functions_rs` returns one invocation of the macro
/// `drop_in_functions!` with one line per function that has a drop-in form,
/// before rustfmt. The list is smaller than the list of the sort functions:
/// only the AVX-512 feature set has a masked listing, so only the elements that feature set
/// builds appear here (`crates/sort-functions/sortnet-mlir/tests/dropin.rs`, design decision D21).
pub(crate) fn drop_in_functions_rs(functions: &[Function]) -> String {
    let mut text = banner(Comment::Line("//"), None)
        + "\n\
           // Every function of the drop-in sort: one line per element type, length\n\
           // and order. The masked listing of the AVX-512 feature set reads and writes\n\
           // exactly the values of the slice, and it exists for these functions\n\
           // alone.\n\
           drop_in_functions! {\n";
    for function in functions
        .iter()
        // The drop-in sort sorts a slice in place, so its list holds the value sorts
        // alone; the pointer form of the top-k family hands its answers to an array
        // of the caller's own and stands in a list of its own.
        .filter(|function| function.family() == Kind::Sort)
        .filter(|function| {
            function
                .forms(drop_in_feature_set())
                .contains(&Form::Pointer)
        })
    {
        let order = function.order.variant();
        // Writing to a String cannot fail.
        let _ = writeln!(
            text,
            "    {}, {}, {}, {order};",
            function.method,
            function.element().rust_type(),
            function.length()
        );
    }
    text.push_str("}\n");
    text
}
