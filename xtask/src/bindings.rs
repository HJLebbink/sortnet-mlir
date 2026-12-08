//! Writes the Rust side of the listings:
//!
//! - `generated/rust/<feature_set>.rs`, one file per CPU feature set, which the build script
//!   of that feature set's crate copies: the declarations of the feature set's listings,
//!   the methods of its capability token that call them, and, at an x86 feature set, the
//!   run-time feature test that token's `detect` runs
//!   (`docs/design-rules.md` rule 10). The x86 feature sets are declared
//!   `extern "win64"`, which their crate assembles, and the Arm feature sets
//!   `extern "C"`, which is AAPCS64; each file carries the `cfg` that compiles it
//!   only where its listings run. The AVX-512 file also holds the drop-in entry
//!   points of every sort function, which take a slice and read and write exactly
//!   its values with masked moves (design decision D21). The SVE2 file declares the
//!   NEON listing of every form that has no SVE2 listing of its own, which its
//!   methods call and its crate assembles (design decision D23).
//! - `generated/rust/sort_functions.rs`: one line per function, which names
//!   it, its element type, its length and its order. The execution checks
//!   (`crates/sort-functions/sortnet-mlir/tests/execution.rs`) and the benchmark
//!   (`crates/tools/sortnet-bench`) include it, each with its own `sort_functions!` macro.
//! - `generated/rust/multi_functions.rs`: one line per function that has a
//!   multi form, which names its three multi methods, its element type, its
//!   length and its order. The execution checks include it with their own
//!   `multi_functions!` macro.
//! - `generated/rust/topk_functions.rs`: one line per function of the top-k
//!   family of design decision D24, which names its method, its element type, the
//!   length of its array and the count of values it answers with. The execution
//!   checks include it with their own `topk_functions!` macro. The two shapes of
//!   the parameter check stand in no row of the family table, so the list holds
//!   none of them.
//! - `generated/rust/topk_smallest_functions.rs`: one line per function of the
//!   same family that answers with the `k` smallest values, with the same fields,
//!   which the execution checks include with their own
//!   `topk_smallest_functions!` macro.
//! - `generated/rust/kv_functions.rs`: one line per key-value function of design
//!   decision D18 that sorts integer keys, which names its method, the two
//!   element types, the length of its arrays, its order and the network its
//!   listing applies. The execution checks include it with their own
//!   `kv_functions!` macro, and so does the benchmark, whose row beside the listing
//!   sorts `(key, value)` pairs with Rust and therefore needs keys that are `Ord`.
//! - `generated/rust/kv_float_functions.rs`: one line per key-value function of
//!   design decision D18 that sorts float keys, with the same fields. A float key
//!   reaches its listing through the key map of design decision D3, so its checks
//!   compare a key by its bits. The benchmark builds no row of these, because
//!   Rust's comparison sort of pairs needs `Ord`, which a float does not have. The
//!   execution checks include it with their own `kv_float_functions!` macro.
//! - `generated/rust/kvs_functions.rs`: one line per stable key-value function of
//!   design decision D18, which names its method, the two element types, the length of
//!   its arrays, its order and the CPU feature sets that build it. The stability
//!   checks (`crates/sort-functions/sortnet-mlir/tests/kvs.rs`) include it with their own
//!   `kvs_functions!` macro. The release holds no listing of the family
//!   (design decision D25), so no package carries the file.
//! - `generated/rust/kv_form_functions.rs`: one line per key-value function of
//!   design decision D18 whose two extra forms the run builds, which names the
//!   pointer method, the three multi methods, the two element types, the length of
//!   each array and the order. The execution checks include it with their own
//!   `kv_form_functions!` macro
//!   (`crates/sort-functions/sortnet-mlir/tests/kv_forms.rs`, design decisions D17 and D21).
//! - `generated/rust/topk_kv_functions.rs`: one line per function of the top-k
//!   family that carries values and answers with its `k` largest keys, the meeting of
//!   design decisions D24 and D18, which names its method, the two element types, the
//!   length of the arrays it reads, the count of values it answers with and the
//!   network its listing applies. The execution checks include it with their own
//!   `topk_kv_functions!` macro.
//! - `generated/rust/topk_kv_smallest_functions.rs`: the same lines per function of
//!   the same family that answers with its `k` smallest keys, which the execution
//!   checks of those forms include with their `topk_kv_smallest_functions!` macro.
//! - `generated/rust/dispatch.rs`: the dispatchers of the drop-in sort of design
//!   decision D21, which `crates/sort-functions/sortnet-mlir/src/dropin.rs` includes. They hold
//!   the sizes, so the crate never names one.
//! - `generated/rust/drop_in_calls.rs`: one line per element type and size that an arm
//!   of those dispatchers calls. The checks of the listings include it with their own
//!   `drop_in_calls!` macro.
//! - `generated/rust/offer_table.rs`: one arm per CPU feature set, which hands the
//!   feature set's own facts to the macro `sortnet_testkit::offer!`, so that the checks
//!   of a family name a token, a printed name and a register width by reading the row
//!   the listing came from (`crates/tools/sortnet-testkit/src/offer.rs`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::catalog::{self, ARRAY_BYTES, Element, Form, Function, Kind, Order};
use crate::counts::ModelledCycles;
use crate::generation::{
    Arch, Comment, FEATURE_SETS, FeatureSet, Origin, StandsIn, banner, delegate_row, link_name,
    listing_row, token_features,
};
use crate::release::Scope;
use crate::select;

/// `listing_link` returns the name of the listing that the method of `feature_set` runs
/// for `form` of `function`. The name follows the row [`listing_row`] answers for that
/// form, so a declaration and the method that calls it name one listing (design decision
/// D23).
fn listing_link(function: &Function, form: Form, feature_set: &FeatureSet) -> String {
    link_name(
        &function.form_symbol(form),
        listing_row(function, form, feature_set),
    )
}

/// `safety_tail` returns the closing sentences of a method's `// SAFETY:` comment, which
/// say what the token proves about the listing the method calls. The method that runs the
/// listing of the other Arm feature set says why its own token proves enough for that
/// listing too: SVE2 is an Armv9 feature, and Armv9 includes Advanced SIMD, so every CPU
/// that proves SVE2 runs the NEON code (design decision D23).
fn safety_tail(function: &Function, form: Form, feature_set: &FeatureSet) -> String {
    if !std::ptr::eq(listing_row(function, form, feature_set), feature_set) {
        return "The listing is the NEON one: SVE2 is an Armv9 feature, and\n\
                    // Armv9 includes Advanced SIMD, so every CPU that proves SVE2\n\
                    // runs the NEON code."
            .to_string();
    }
    format!(
        "The token proves that the CPU has the {} extensions the listing\n\
             // uses.",
        feature_set.title
    )
}

/// `drop_in_feature_set` returns the one CPU feature set that has the drop-in form of every
/// sort function, because only it can move a slice with a mask
/// (design decision D21).
pub(crate) fn drop_in_feature_set() -> &'static FeatureSet {
    FEATURE_SETS
        .iter()
        .find(|feature_set| feature_set.masked_move)
        .expect("a CPU feature set holds the masked move the drop-in form needs")
}

/// `bound_feature_sets` returns the CPU feature sets that have a crate and a bindings file:
/// every feature set, because `sortnet-mlir` depends on the crates of the x86 feature sets on
/// x86-64 and on the crates of the Arm feature sets on AArch64 Linux.
pub(crate) fn bound_feature_sets() -> impl Iterator<Item = &'static FeatureSet> {
    FEATURE_SETS.iter()
}

/// The `cfg` that compiles the declarations of a feature set only where its listings run. The
/// word is the one the build script of the crate hands its own crate, which keeps the target of
/// an instruction set in the one rule of `xtask/src/build_script/asm_cfg.rs`.
const X86_CFG: &str = "#[cfg(sortnet_asm_x86)]\n";
const ARM_CFG: &str = "#[cfg(sortnet_asm_arm)]\n";

/// `cfg_of` returns the `cfg` of the instruction-set family of `feature_set`. The feature set
/// crate holds the file in a module that carries it already, and every item of
/// the file carries it too, so that the file reads as a unit on its own.
fn cfg_of(feature_set: &FeatureSet) -> &'static str {
    match feature_set.arch {
        Arch::X86 => X86_CFG,
        Arch::Arm => ARM_CFG,
    }
}

/// The name of the run-time feature test that [`feature_check`] writes. The `detect`
/// method of the capability token of an x86 feature set crate runs it.
const FEATURE_CHECK: &str = "has_features";

/// `feature_check` returns the text of the run-time feature test of the x86 feature set
/// `feature_set`: one check of every name [`token_features`] names. The macro asks the
/// processor about one feature, and its path stands in full at each call because the file
/// carries the `cfg` of its own instruction set and imports no name of the other. `llc`
/// lowers the listings of the feature set with exactly these features on, so a listing
/// holds no instruction the test leaves unproven (design decision D6).
fn feature_check(feature_set: &FeatureSet) -> String {
    let checks: Vec<String> = token_features(feature_set)
        .into_iter()
        .map(|name| format!("std::arch::is_x86_feature_detected!(\"{name}\")"))
        .collect();
    let mut text = String::new();
    text.push_str(cfg_of(feature_set));
    // Writing to a String cannot fail.
    let _ = write!(
        text,
        "\
/// `{FEATURE_CHECK}` returns whether the processor has every feature that the listings
/// of this feature set may use. `cargo xtask gen` writes these checks from the `llc`
/// flags of the feature set.
pub(super) fn {FEATURE_CHECK}() -> bool {{
    {}
}}

",
        checks.join("\n    && ")
    );
    text
}

/// `extern_header` returns the comment and the opening line of the extern block of
/// `feature_set`, which name the calling convention its listings follow.
fn extern_header(feature_set: &FeatureSet) -> String {
    match feature_set.arch {
        Arch::X86 => "// The listings follow the Win64 calling convention on every target\n\
                       // (design decision D6).\n\
                       unsafe extern \"win64\" {\n"
            .to_string(),
        Arch::Arm => "// The Arm listings are lowered for AArch64 Linux and follow the\n\
                       // AArch64 calling convention, AAPCS64 (design decision D23).\n\
                       unsafe extern \"C\" {\n"
            .to_string(),
    }
}

/// `feature_set_rs` returns the bindings of `feature_set` that `cargo xtask gen` writes for
/// the repository: they declare every listing of the feature set. `plan`, the answer of
/// the drop-in picker, reaches one answer of this file: it names the size whose masked
/// listing a dispatcher calls, which is the size whose listing the run wrote, so the file
/// declares a drop-in function of that size and of no other.
pub(crate) fn feature_set_rs(
    functions: &[Function],
    feature_set: &'static FeatureSet,
    plan: &DropInPlan,
) -> String {
    feature_set_rs_of(functions, feature_set, Scope::All(plan))
}

/// `release_feature_set_rs` returns the bindings of `feature_set` that a package carries:
/// they declare exactly the listings the release holds at that feature set (design
/// decision D25), which `cargo xtask package` writes into the crate beside the
/// listings it copies. `plan` is the drop-in picker's answer of the run that wrote those
/// listings, so the file declares a masked method for every size a packaged dispatcher
/// calls and for none it leaves out.
pub(crate) fn release_feature_set_rs(
    functions: &[Function],
    feature_set: &'static FeatureSet,
    plan: &DropInPlan,
) -> String {
    feature_set_rs_of(functions, feature_set, Scope::Release(plan))
}

/// `feature_set_rs_of` returns the Rust text of the bindings of `feature_set`, before rustfmt:
/// the declarations of that feature set's listings, the methods of its capability
/// token that call them, and, for an x86 feature set, the feature test of [`feature_check`]
/// that token's `detect` runs. The feature set crate includes the file into the one
/// module that may use unsafe code (`docs/design-rules.md` rule 10).
///
/// A function of the Arm pair records which of its forms have a listing of their own at
/// the SVE2 feature set; the `Sve2` method of another one calls its NEON listing, which
/// the crate of the SVE2 feature set assembles as well (design decision D23).
/// [`crate::generation::listing_row`] reads that record, and every name this file gives a
/// listing comes from its answer.
///
/// `scope` is the listings the file declares: every one of the feature set, or the
/// ones the release holds (design decision D25). A declaration names the listing
/// its method calls, so a listing that `scope` leaves out leaves both its
/// declaration and its method out of the file. The package therefore needs no
/// `cfg` to hide a method whose listing it does not carry.
fn feature_set_rs_of(
    functions: &[Function],
    feature_set: &'static FeatureSet,
    scope: Scope,
) -> String {
    // The feature set holds the functions whose element its `llc` flags can compare.
    // The two 16-bit floats need the instructions of one feature set each, and an
    // element that needs no extra instruction reaches no listing at those two
    // feature sets (see [`FeatureSet::builds`]), so a feature set names only some functions.
    let built: Vec<&Function> = functions
        .iter()
        .filter(|function| function.builds_at(feature_set))
        .collect();
    // The types of `sortnet-mlir-core` that the signatures name: `Aligned` only where a
    // method of the file takes one, and the two newtypes of the 16-bit floats only
    // where a function of the feature set sorts one of them. A package holds the
    // masked listings alone, so a file that declares no aligned method must not import
    // the type either, or the package warns about an import it never uses.
    // One walk of a function answers both halves of its entry, so a family cannot be
    // declared at a feature set without its method, nor the reverse.
    let entries: Vec<(String, String)> = built
        .iter()
        .map(|function| emitters(function, feature_set, scope))
        .collect();
    let mut names: Vec<&str> = Vec::new();
    // The method of the aligned form takes an `Aligned` array, and a multi form has a
    // method that takes a slice of them. The methods of the pointer form take plain
    // slices.
    let takes_aligned = |form: &Form| match form {
        Form::Aligned | Form::Multi => true,
        Form::Pointer => false,
    };
    if built.iter().any(|function| {
        kept_forms(function, feature_set, scope)
            .iter()
            .any(takes_aligned)
    }) {
        names.push("Aligned");
    }
    for newtype in ["BF16", "F16"] {
        if built
            .iter()
            .any(|function| function.element.rust_type() == newtype)
        {
            names.push(newtype);
        }
    }
    let mut text = banner(Comment::Line("//"), None);
    // Writing to a String cannot fail.
    let _ = writeln!(text, "\nuse crate::{};", feature_set.token);
    if !names.is_empty() {
        // Writing to a String cannot fail.
        let _ = writeln!(text, "use sortnet_mlir_core::{{{}}};", names.join(", "));
    }
    text.push('\n');
    // An Arm feature set holds no generated feature test: no flag of its row turns on a
    // feature, so the check its own crate makes of the one feature of its instruction set
    // is enough (design decision D23).
    if feature_set.arch == Arch::X86 {
        text.push_str(&feature_check(feature_set));
    }
    text.push_str(cfg_of(feature_set));
    text.push_str(&extern_header(feature_set));
    for (declaration, _) in &entries {
        text.push_str(declaration);
    }
    text.push_str("}\n\n");
    text.push_str(cfg_of(feature_set));
    // Writing to a String cannot fail.
    let _ = writeln!(text, "impl {} {{", feature_set.token);
    for (_, method) in &entries {
        text.push_str(method);
    }
    text.push_str("}\n");
    if feature_set.masked_move {
        text.push_str(&drop_in_module(functions, feature_set, scope));
    }
    text
}

/// `emitters` returns the text one function adds to the `extern` block and to the
/// `impl` block of the file of `feature_set`: the declarations of the listings it calls
/// and the methods of the capability token that call them. The family is asked once for
/// the pair, and [`kept_forms`] decides which of its shapes reach the file, so the two
/// halves always name the same shapes.
fn emitters(
    function: &Function,
    feature_set: &'static FeatureSet,
    scope: Scope,
) -> (String, String) {
    let forms = kept_forms(function, feature_set, scope);
    if forms.is_empty() {
        return (String::new(), String::new());
    }
    // Writing to a String cannot fail. Every form of the feature set is declared
    // under the name of the listing its method calls, which is the listing of the
    // feature set itself except at the SVE2 feature set.
    let mut declaration = String::new();
    let mut method = String::new();
    if forms.contains(&Form::Aligned) {
        let (declared, called) = match function.family() {
            Kind::Sort => (
                format!(
                    "fn {}(values: *mut {});",
                    listing_link(function, Form::Aligned, feature_set),
                    function.element.rust_type()
                ),
                format!(
                    "/// `{method}` sorts {length} `{ty}` values in place, in {order} order.\n\
                     #[inline]\n\
                     pub fn {method}(self, values: &mut Aligned<[{ty}; {length}]>) {{\n\
                     // SAFETY: the array holds {length} values at a 64-byte boundary.\n\
                     // {safety}\n\
                     unsafe {{ {link}(values.0.as_mut_ptr()) }}\n\
                     }}",
                    method = function.method,
                    length = function.length(),
                    ty = function.element.rust_type(),
                    order = function.order.word(),
                    safety = safety_tail(function, Form::Aligned, feature_set),
                    link = listing_link(function, Form::Aligned, feature_set),
                ),
            ),
            // The pointer and multi forms of the family come beside the plain one,
            // because their listing takes the answers of the multi beside its arrays.
            Kind::TopK => {
                let mut declared = topk_declaration(function, feature_set);
                let mut called = topk_method(function, feature_set);
                if forms.contains(&Form::Pointer) {
                    declared.push_str(&topk_pointer_declaration(function, feature_set));
                    called.push('\n');
                    called.push_str(&topk_pointer_method(function, feature_set));
                }
                if forms.contains(&Form::Multi) {
                    declared.push_str(&topk_multi_declaration(function, feature_set));
                    called.push('\n');
                    called.push_str(&topk_multi_methods(function, feature_set));
                }
                (declared, called)
            }
            Kind::KeyValue => (
                kv_declaration(function, feature_set),
                kv_method(function, feature_set),
            ),
            Kind::StableKeyValue => (
                kvs_declaration(function, feature_set),
                kvs_method(function, feature_set),
            ),
            Kind::TopKKeyValue => (
                topk_kv_declaration(function, feature_set),
                topk_kv_method(function, feature_set),
            ),
            Kind::Merge => (
                merge_declaration(function, feature_set),
                merge_method(function, feature_set),
            ),
            // A kernel of the GPU family holds no CPU feature set, so no loop over the
            // built functions ever brings one here (`docs/gpu-lowering.md`).
            Kind::GpuSort => unreachable!("a GPU kernel is bound by no CPU feature set"),
        };
        let _ = writeln!(declaration, "{declared}");
        let _ = writeln!(method, "{called}");
    }
    if forms.contains(&Form::Multi) && function.family() != Kind::TopK {
        let (declared, called) = if function.family() == Kind::KeyValue {
            (
                kv_multi_declaration(function, feature_set),
                kv_multi_methods(function, feature_set),
            )
        } else {
            (
                format!(
                    "fn {}(values: *mut {}, count: usize, stride: usize);",
                    listing_link(function, Form::Multi, feature_set),
                    function.element.rust_type()
                ),
                multi_methods(function, feature_set),
            )
        };
        let _ = writeln!(declaration, "{declared}");
        method.push_str(&called);
    }
    if forms.contains(&Form::Pointer) && function.family() == Kind::KeyValue {
        let _ = writeln!(declaration, "{}", kv_ptr_declaration(function, feature_set));
        method.push_str(&kv_ptr_method(function, feature_set));
    }
    (declaration, method)
}

/// `topk_declaration` returns the extern declaration of the listing of a top-k
/// function: it reads the array of its caller and writes the values it keeps to
/// the array of their own the caller gives (design decision D24).
fn topk_declaration(function: &Function, feature_set: &'static FeatureSet) -> String {
    let ty = function.element.rust_type();
    format!(
        "fn {}(values: *const {ty}, out: *mut {ty});",
        listing_link(function, Form::Aligned, feature_set),
    )
}

/// `kept_count` returns the count of values a top-k function hands back its caller.
/// The catalog sizes that count when it builds the function, and every method of the
/// family writes exactly that many values to the answer array of the caller.
fn kept_count(function: &Function) -> u16 {
    function
        .k()
        .expect("a top-k function hands values back its caller sized")
}

/// `topk_method` returns the method of the token of `feature_set` for a top-k
/// function, before rustfmt. It takes the array read-only and writes the values
/// the network keeps into the caller's array, whose length the function's type
/// fixes: a listing writes exactly those and no other position of memory
/// (design decision D24). The order the function carries says whether those are the
/// `k` largest values of the array or its `k` smallest.
fn topk_method(function: &Function, feature_set: &'static FeatureSet) -> String {
    let length = function.length();
    let kept = kept_count(function);
    let ty = function.element.rust_type();
    let which = function.order.topk_word();
    format!(
        "/// `{method}` writes the {kept} {which} of `values` into `out`, in any order.\n\
         #[inline]\n\
         pub fn {method}(self, values: &Aligned<[{ty}; {length}]>, out: &mut [{ty}; {kept}]) {{\n\
         // SAFETY: the array holds {length} values at a 64-byte boundary, which the\n\
         // listing reads and writes nothing into, and `out` holds the {kept} values\n\
         // the listing writes to them.\n\
         // {safety}\n\
         unsafe {{ {link}(values.0.as_ptr(), out.as_mut_ptr()) }}\n\
         }}",
        method = function.method,
        ty = ty,
        safety = safety_tail(function, Form::Aligned, feature_set),
        link = listing_link(function, Form::Aligned, feature_set),
    )
}

/// `topk_pointer_declaration` returns the extern declaration of the pointer form of a
/// top-k function: it reads the first `length` values that stand at the caller's
/// pointer and writes the values it keeps to the array of their own the caller gives
/// (design decisions D21 and D24).
fn topk_pointer_declaration(function: &Function, feature_set: &'static FeatureSet) -> String {
    let ty = function.element.rust_type();
    format!(
        "fn {}(values: *const {ty}, length: usize, out: *mut {ty});",
        listing_link(function, Form::Pointer, feature_set),
    )
}

/// `topk_pointer_method` returns the method of the token of `feature_set` for the
/// pointer form of a top-k function, before rustfmt. The caller names the count of
/// values it hands over, up to the length the listing was built for: the listing
/// reads exactly that many of them under a mask, so it reads no byte beside the values
/// the caller owns and needs no aligned copy of them, and the lanes behind the mask
/// hold the value that sorts last and never enter the answer (design decisions D4 and
/// D21). Neither array needs a 64-byte boundary.
fn topk_pointer_method(function: &Function, feature_set: &'static FeatureSet) -> String {
    let length = function.length();
    let kept = kept_count(function);
    let ty = function.element.rust_type();
    let which = function.order.topk_word();
    format!(
        "/// `{method}_ptr` writes the {kept} {which} of the first `length` values of\n\
         /// `values` into `out`, in any order. `values` holds at most {length} values,\n\
         /// the length the listing was built for, and the listing reads no byte beside\n\
         /// the `length` it is given.\n\
         #[inline]\n\
         pub fn {method}_ptr(self, values: &[{ty}], out: &mut [{ty}; {kept}]) {{\n\
         // The listing holds a network over {length} values and reads its array under\n\
         // a mask of the count: a longer slice would leave the network with too few\n\
         // values to answer from, and no read of the listing reaches that far anyway.\n\
         assert!(\n\
             values.len() <= {length},\n\
             \"`{method}_ptr` takes at most {length} values, and the caller gave {{}}\",\n\
             values.len(),\n\
         );\n\
         // SAFETY: the slice holds at least `length` values, which are the only ones\n\
         // the listing reads, and `out` holds the {kept} values the listing writes.\n\
         // {safety}\n\
         unsafe {{\n\
         \x20   {link}(values.as_ptr(), values.len(), out.as_mut_ptr());\n\
         }}\n\
         }}",
        method = function.method,
        safety = safety_tail(function, Form::Pointer, feature_set),
        link = listing_link(function, Form::Pointer, feature_set),
    )
}

/// `topk_multi_declaration` returns the extern declaration of the multi form of a
/// top-k function: `count` arrays of the function's length stand `stride` values
/// apart at the input pointer, and the answers of their function stand `out_stride`
/// values apart at the output pointer (design decisions D17 and D24).
fn topk_multi_declaration(function: &Function, feature_set: &'static FeatureSet) -> String {
    let ty = function.element.rust_type();
    format!(
        "fn {}(values: *const {ty}, count: usize, stride: usize, out: *mut {ty}, out_stride: \
         usize);",
        listing_link(function, Form::Multi, feature_set),
    )
}

/// `stride_expr` returns the line of the aligned multi form that names `binding` the
/// distance between two arrays: the compiler pads an aligned array to the next
/// multiple of 64 bytes, so one array can start further than `length` values past the
/// last. The form belongs to design decision D17.
fn stride_expr(binding: &str, ty: &str, length: u16) -> String {
    let aligned = format!("std::mem::size_of::<Aligned<[{ty}; {length}]>>()");
    let value = format!("std::mem::size_of::<{ty}>()");
    format!("let {binding} =\n    {aligned} / {value};")
}

/// `count_expr` returns the line of the strided multi form that names `binding` how
/// many arrays of `count` values stand a whole `stride` inside `slice`, which is every
/// array whose values all lie inside the caller's slice (design decision D17).
fn count_expr(binding: &str, slice: &str, count: u16, stride: &str) -> String {
    format!(
        "let {binding} = if {slice}.len() < {count} {{\n0\n}} else {{\n1 + \
         ({slice}.len() - {count}) / {stride}\n}};"
    )
}

/// `comment_lines` returns `prose` as a run of comment lines, each one `token`, a
/// space, and the words that fall on that line. The caller breaks its own prose: a
/// comment of the generated code is as wide as rustfmt leaves at the indent its
/// statement lands at, and only the caller knows the words it is putting there.
fn comment_lines(token: &str, prose: &str) -> String {
    format!("{token} {prose}").replace('\n', &format!("\n{token} "))
}

/// `safety_frame` returns the `// SAFETY:` comment above the block that calls a
/// listing: `proof` is the one sentence naming the facts about the caller's slices and
/// strides that make the call sound, written without its full stop, which the frame
/// writes; `safety` is the sentence [`safety_tail`] answers for the listing the block
/// runs (`docs/design-rules.md` rule 10).
fn safety_frame(proof: &str, safety: &str) -> String {
    format!(
        "{}\n// {safety}",
        comment_lines("//", &format!("SAFETY: {proof}."))
    )
}

/// `stride_comment` returns the comment above the count of arrays of the strided form.
/// An array of that form starts at 0, at `stride`, at twice `stride`, and on, and all
/// its values have to lie inside the slices `inside` names; the answers of a top-k
/// function stand at a stride of their own beside the arrays (design decision D17).
fn stride_comment(inside: &str) -> String {
    comment_lines(
        "//",
        &format!("An array starts at 0, at `stride`, at twice `stride`, and on, {inside}"),
    )
}

/// `padded_stride_comment` returns the comment above the `stride` of the aligned form:
/// the compiler pads an `Aligned` object to a whole 64-byte block, so one array can
/// start further than `length` values past the last. `both` is the words that say what
/// the two strides of a key-value function differ by beside that, and nothing for a
/// function that sorts one kind of array.
fn padded_stride_comment(length: u16, both: &str) -> String {
    comment_lines(
        "//",
        &format!(
            "The compiler pads an aligned array to the next multiple of 64 bytes, so one\narray \
             can start further than {length} values past the last{both}."
        ),
    )
}

/// `stride_check` returns the check of a strided method that refuses a stride with no
/// room for an array, because two arrays at a shorter stride would share a value.
/// `stride` is the name of the stride, `count` the values an array holds, `subject`
/// what stands at that stride, and `unit` what the values of that subject are called.
fn stride_check(stride: &str, count: u16, subject: &str, unit: &str) -> String {
    let message =
        format!("a stride of {{{stride}}} values has no room for {subject} of {count} {unit}");
    format!("assert!(\n    {stride} >= {count},\n    \"{message}\"\n);")
}

/// `answer_count_check` returns the check of a top-k multi method that its answers stand
/// one per array, which the type of the two slices cannot say. `method` is the name the
/// message gives the method that found the two slices uneven.
fn answer_count_check(method: &str) -> String {
    let message = format!(
        "`{method}` writes one answer per array, and the caller gave {{}} arrays and \
                 {{}} answers"
    );
    format!(
        "assert!(\n    values.len() == out.len(),\n    \"{message}\",\n    values.len(),\n    \
         out.len(),\n);"
    )
}

/// `pairs_check` returns the message of the check of a key-value multi method that its
/// two slices hold the same count of pairs: a carried value moves with the key beside
/// it, so a method given an uneven pair of slices would sort a key whose value it was
/// never given.
fn pairs_check() -> &'static str {
    "\"a carried value moves with the key beside it, so the two slices hold the same count of \
     pairs\""
}

/// `topk_multi_call` returns the block that calls the multi listing of a top-k function:
/// it takes the pointer of the first array and of the first answer, the count of
/// arrays, and the distance between two arrays of each kind in values, which are the
/// only facts the three layouts of the multi differ in (design decision D17).
fn topk_multi_call(link: &str, count: &str, stride: &str, out_stride: &str) -> String {
    format!(
        "unsafe {{\n    {link}(\n        values.as_ptr().cast(),\n        {count},\n        \
         {stride},\n        out.as_mut_ptr().cast(),\n        {out_stride},\n    );\n}}"
    )
}

/// `topk_multi_methods` return the three methods of the multi form of design decision
/// D17 of a top-k function, before rustfmt: the arrays back to back, one aligned array
/// each, and a caller's stride, the last taking its answer array at a stride of its
/// own too. The listing reads and writes exactly the values of each array, so an array
/// of the multi needs no aligned copy of its own (design decision D17).
fn topk_multi_methods(function: &Function, feature_set: &'static FeatureSet) -> String {
    let length = function.length();
    let kept = kept_count(function);
    let ty = function.element.rust_type();
    let which = function.order.topk_word();
    let back_to_back = function.multi_method();
    let aligned = function.multi_method_aligned();
    let strided = function.multi_method_strided();
    let link = listing_link(function, Form::Multi, feature_set);
    let safety = safety_tail(function, Form::Multi, feature_set);
    let stride_line = stride_expr("stride", ty, length);
    let arrays = count_expr("arrays", "values", length, "stride");
    let answers = count_expr("answers", "out", kept, "out_stride");
    let answers_check = answer_count_check(function.method.as_str());
    let aligned_answers_check = answer_count_check(&aligned);
    let answers_note = comment_lines(
        "//",
        "One answer per array: a slice of answers shorter than the arrays would\nleave an \
         answer unwritten, and a longer one would stand beside the multi.",
    );
    let padding_comment = padded_stride_comment(length, "");
    let back_call = topk_multi_call(
        &link,
        "values.len()",
        &length.to_string(),
        &kept.to_string(),
    );
    let aligned_call = topk_multi_call(&link, "values.len()", "stride", &kept.to_string());
    let back_frame = safety_frame(
        &format!(
            "the arrays of `values` sit back to back, so each next array\nstarts {length} values \
             past the last, and the answers of `out` sit back to\nback at {kept} values each"
        ),
        &safety,
    );
    let aligned_frame = safety_frame(
        &format!(
            "the array of an `Aligned` sits at the start of it, so each next\narray starts \
             `stride` values past the last, and the answers of `out` sit\nback to back at {kept} \
             values each"
        ),
        &safety,
    );
    let strided_frame = safety_frame(
        &format!(
            "the arrays of `values` stand `stride` values apart and each of them\nholds {length} \
             values, and the answers of `out` stand `out_stride` values\napart and each of them \
             holds {kept} values, for the `count` of them both\nspans"
        ),
        &safety,
    );
    let stride_ok = stride_check("stride", length, "an array", "values");
    let out_stride_ok = stride_check("out_stride", kept, "an answer", "values");
    let starts = stride_comment(
        "as long as all\nits values lie inside the caller's slice, and an answer beside it as \
         long\nas all its values lie inside the answer slice.",
    );
    // Writing to a String cannot fail.
    format!(
        "/// `{back_to_back}` writes the {kept} {which} of every array of `values`, each\n\
         /// of {length} `{ty}` values, into the answer of its own in `out`. The arrays\n\
         /// follow one another in memory, and so do their answers.\n\
         #[inline]\n\
         pub fn {back_to_back}(self, values: &[[{ty}; {length}]], out: &mut [[{ty}; {kept}]]) \
         {{\n\
         {answers_note}\n\
         {answers_check}\n\
         {back_frame}\n\
         {back_call}\n\
         }}\n\
         \n\
         /// `{aligned}` writes the {kept} {which} of every array of `values`, each of\n\
         /// {length} `{ty}` values, into the answer of its own in `out`. Every array\n\
         /// starts at a 64-byte boundary.\n\
         #[inline]\n\
         pub fn {aligned}(self, values: &[Aligned<[{ty}; {length}]>], out: &mut [[{ty}; \
         {kept}]]) {{\n\
         {padding_comment}\n\
         {stride_line}\n\
         {aligned_answers_check}\n\
         {aligned_frame}\n\
         {aligned_call}\n\
         }}\n\
         \n\
         /// `{strided}` writes the {kept} {which} of the {length} `{ty}` values that\n\
         /// start at every multiple of `stride`, into the answer of its own in the\n\
         /// values that start at every multiple of `out_stride`. It panics when a\n\
         /// stride is shorter than the arrays it stands between, because two of them\n\
         /// would then share a value.\n\
         #[inline]\n\
         pub fn {strided}(\n\
         \x20   self,\n\
         \x20   values: &[{ty}],\n\
         \x20   stride: usize,\n\
         \x20   out: &mut [{ty}],\n\
         \x20   out_stride: usize,\n\
         ) {{\n\
         {stride_ok}\n\
         {out_stride_ok}\n\
         {starts}\n\
         {arrays}\n\
         {answers}\n\
         let count = arrays.min(answers);\n\
         if count == 0 {{\n\
         return;\n\
         }}\n\
         {strided_frame}\n\
         unsafe {{\n\
         \x20   {link}(values.as_ptr(), count, stride, out.as_mut_ptr(), out_stride);\n\
         }}\n\
         }}",
    )
}

/// `topk_kv_declaration` returns the extern declaration of the listing of a
/// top-k function that carries values: it reads the two arrays of its caller and
/// writes the `k` largest keys to an array of their own beside their values
/// (design decisions D24 and D18).
fn topk_kv_declaration(function: &Function, feature_set: &'static FeatureSet) -> String {
    let (key, value) = kv_types(function);
    format!(
        "fn {}(keys: *const {key}, values: *const {value}, out: *mut {key}, out_carried: *mut \
         {value});",
        listing_link(function, Form::Aligned, feature_set),
    )
}

/// `topk_kv_method` returns the method of the token of `feature_set` for a top-k
/// function that carries values, before rustfmt. It takes the array of keys and
/// the array beside it read-only and writes the `k` keys of its end of the order, the
/// largest or the smallest, into an array of the caller's own, beside the values that
/// entered at their positions. Both answer arrays hold exactly `kept` values, the
/// length the method's type fixes (design decisions D24 and D18).
fn topk_kv_method(function: &Function, feature_set: &'static FeatureSet) -> String {
    let length = function.length();
    let kept = kept_count(function);
    let (key, value) = kv_types(function);
    let which = function.order.topk_word();
    format!(
        "/// `{method}` writes the {kept} {which} of `keys` into `out`, in any order, beside\n\
         /// the {kept} `{value}` values that entered beside those keys in `values`. A value\n\
         /// leaves with the key that entered beside it, and the sort is not stable: two equal\n\
         /// keys may answer with either of their values.\n\
         #[inline]\n\
         pub fn {method}(self, keys: &Aligned<[{key}; {length}]>, values: \
         &Aligned<[{value}; {length}]>, out: &mut [{key}; {kept}], out_carried: &mut \
         [{value}; {kept}]) {{\n\
         // SAFETY: each input array holds {length} values at a 64-byte boundary, which the\n\
         // listing reads and writes nothing into, and each answer array holds the {kept}\n\
         // values the listing writes to them.\n\
         // {safety}\n\
         unsafe {{ {link}(keys.0.as_ptr(), values.0.as_ptr(), out.as_mut_ptr(), out_carried\n\
         .as_mut_ptr()) }}\n\
         }}",
        method = function.method,
        safety = safety_tail(function, Form::Aligned, feature_set),
        link = listing_link(function, Form::Aligned, feature_set),
    )
}

/// `merge_declaration` returns the extern declaration of the listing of a merge
/// function: it reads the two sorted arrays their caller owns and writes the merged
/// values to the array of their own the caller hands over.
fn merge_declaration(function: &Function, feature_set: &'static FeatureSet) -> String {
    let ty = function.element.rust_type();
    format!(
        "fn {}(first: *const {ty}, second: *const {ty}, out: *mut {ty});",
        listing_link(function, Form::Aligned, feature_set),
    )
}

/// `merge_method` returns the method of the token of `feature_set` for a merge
/// function, before rustfmt. It reads the two arrays of `half` values each, which
/// hold them sorted in the order the function names, and writes the `2 * half`
/// merged values to an array of the caller's own, whose length the method's type
/// fixes. All three arrays stand at a 64-byte boundary, which the type of each of
/// them guarantees. The two input arrays need no order between them: either of them
/// may hold the smaller values.
fn merge_method(function: &Function, feature_set: &'static FeatureSet) -> String {
    let half = function
        .part()
        .expect("a merge function names the count of values of each of its two arrays");
    let length = function.length();
    let ty = function.element.rust_type();
    let order = function.order.word();
    format!(
        "/// `{method}` merges the {half} `{ty}` values of `first` and the {half} values of\n\
         /// `second` into the {length} values of `out`, in {order} order. Each of the two\n\
         /// arrays it reads holds its {half} values in that order already, which the caller\n\
         /// sees to; the function reads both and writes nothing into either. The two arrays\n\
         /// need no order between them: either of them may hold the smaller values. The move\n\
         /// is not stable: two equal values may leave in either order. Each of the three\n\
         /// arrays starts at a 64-byte boundary, which the type of each of them promises.\n\
         #[inline]\n\
         pub fn {method}(self, first: &Aligned<[{ty}; {half}]>, second: &Aligned<[{ty}; {half}]>, \
         out: &mut Aligned<[{ty}; {length}]>) {{\n\
         // SAFETY: each of the three arrays starts at a 64-byte boundary, which the type of\n\
         // each of them promises. Each of the two arrays holds {half} values, which the\n\
         // listing reads and writes nothing into, and `out` holds the {length} values the\n\
         // listing writes to them.\n\
         // {safety}\n\
         unsafe {{ {link}(first.0.as_ptr(), second.0.as_ptr(), out.0.as_mut_ptr()) }}\n\
         }}",
        method = function.method,
        safety = safety_tail(function, Form::Aligned, feature_set),
        link = listing_link(function, Form::Aligned, feature_set),
    )
}

/// `kv_declaration` returns the extern declaration of the listing of a key-value
/// function: it sorts the keys in place and moves the carried values of the array
/// beside them (design decision D18).
fn kv_declaration(function: &Function, feature_set: &'static FeatureSet) -> String {
    let (key, carried) = kv_types(function);
    format!(
        "fn {}(keys: *mut {key}, carried: *mut {carried});",
        listing_link(function, Form::Aligned, feature_set),
    )
}

/// `kv_method` returns the method of the token of `feature_set` for a key-value
/// function. It sorts `keys` and moves `carried` exactly as the keys move, so that
/// a value leaves beside the key that entered beside it. The sort is not stable:
/// a network compares positions far apart, so two equal keys may leave with their
/// values swapped (design decision D18).
fn kv_method(function: &Function, feature_set: &'static FeatureSet) -> String {
    let length = function.length();
    let (key, carried) = kv_types(function);
    // The plain method of a pair and a count sorts ascending, so only a descending
    // sort has an order to name.
    let order = match function.order {
        Order::Ascending => "",
        Order::Descending => "in descending order, ",
    };
    format!(
        "/// `{method}` sorts {length} `{key}` keys in place, {order}and moves the {length}\n\
         /// `{carried}` values of `carried` exactly as the keys move, so that a value\n\
         /// leaves beside the key that entered beside it. The sort is not stable: two\n\
         /// equal keys may leave with their values swapped.\n\
         #[inline]\n\
         pub fn {method}(self, keys: &mut Aligned<[{key}; {length}]>, carried: &mut Aligned<[{carried}; {length}]>) {{\n\
         // SAFETY: each array holds {length} values at a 64-byte boundary, which the\n\
         // listing reads and writes, and nothing beside them.\n\
         // {safety}\n\
         unsafe {{ {link}(keys.0.as_mut_ptr(), carried.0.as_mut_ptr()) }}\n\
         }}",
        method = function.method,
        safety = safety_tail(function, Form::Aligned, feature_set),
        link = listing_link(function, Form::Aligned, feature_set),
    )
}

/// `kv_types` returns the Rust type of a key and of a carried value of a key-value
/// function.
fn kv_types(function: &Function) -> (&'static str, &'static str) {
    let carried = function
        .carried()
        .expect("a key-value function names the type of its carried values");
    (function.element.rust_type(), carried.rust_type())
}

/// `kvs_declaration` returns the extern declaration of the listing of a stable
/// key-value function of design decision D18: it sorts the keys in place and moves
/// every value to the position its key takes.
fn kvs_declaration(function: &Function, feature_set: &'static FeatureSet) -> String {
    let (key, carried) = kv_types(function);
    format!(
        "fn {}(keys: *mut {key}, values: *mut {carried});",
        listing_link(function, Form::Aligned, feature_set),
    )
}

/// `kvs_method` returns the method of the token of `feature_set` for a stable
/// key-value function of design decision D18. It sorts `keys` and moves every value of
/// `values` to the position its key takes, so two equal keys leave with their values
/// in the order they entered in. The listing packs the key and the position of every
/// pair into one wider word, which is what ranks a tie by the position; the word's
/// position field is masked out before the move, which is what keeps the move inside
/// the two arrays the caller owns.
fn kvs_method(function: &Function, feature_set: &'static FeatureSet) -> String {
    let length = function.length();
    let (key, carried) = kv_types(function);
    // The plain method of a pair and a count sorts ascending, so only a descending
    // sort has an order to name.
    let order = match function.order {
        Order::Ascending => "",
        Order::Descending => "in descending order, ",
    };
    // A descending sort ranks the larger word first, so a tie is broken back to
    // front and the position field is flipped before the move. The promise the
    // family makes is the same at both ends of the order.
    let tie = match function.order {
        Order::Ascending => "Two equal keys leave with their values in the order they entered in.",
        Order::Descending => {
            "Two equal keys leave with their values in the order they entered in, the way \
             the ascending function of the same pair leaves them."
        }
    };
    format!(
        "/// `{method}` sorts {length} `{key}` keys in place, {order}and moves the {length}\n\
         /// `{carried}` values of `values` to the positions their keys take. {tie}\n\
         #[inline]\n\
         pub fn {method}(self, keys: &mut Aligned<[{key}; {length}]>, values: &mut Aligned<[{carried}; {length}]>) {{\n\
         // SAFETY: each array holds {length} values at a 64-byte boundary, which the\n\
         // listing reads and writes, and nothing beside them.\n\
         // {safety}\n\
         unsafe {{ {link}(keys.0.as_mut_ptr(), values.0.as_mut_ptr()) }}\n\
         }}",
        method = function.method,
        safety = safety_tail(function, Form::Aligned, feature_set),
        link = listing_link(function, Form::Aligned, feature_set),
    )
}

/// `kv_ptr_declaration` returns the extern declaration of the pointer form of a
/// key-value function: the first place of the two slices of one pair and the count
/// of pairs to sort (design decisions D18 and D21).
fn kv_ptr_declaration(function: &Function, feature_set: &'static FeatureSet) -> String {
    let (key, carried) = kv_types(function);
    format!(
        "fn {}(keys: *mut {key}, carried: *mut {carried}, length: usize);",
        listing_link(function, Form::Pointer, feature_set),
    )
}

/// `kv_multi_declaration` returns the extern declaration of the multi form of a
/// key-value function: the first array of each of the two kinds, the count of
/// pairs, and the distance from one array to the next in values of its own array.
/// The two distances are separate because a key and its carried value need not be
/// the same width (design decisions D17 and D18).
fn kv_multi_declaration(function: &Function, feature_set: &'static FeatureSet) -> String {
    let (key, carried) = kv_types(function);
    format!(
        "fn {}(keys: *mut {key}, carried: *mut {carried}, count: usize, stride: usize, \
         carried_stride: usize);",
        listing_link(function, Form::Multi, feature_set),
    )
}

/// `kv_ptr_method` returns the method of the token of `feature_set` for the pointer
/// form of a key-value function. It takes the two slices of one pair and sorts the
/// values of the keys with the values beside them, reading and writing exactly the
/// places the caller owns (design decisions D4, D18 and D21).
fn kv_ptr_method(function: &Function, feature_set: &FeatureSet) -> String {
    let length = function.length();
    let order = function.order.word();
    let (key, carried) = kv_types(function);
    let method = function.drop_in_method();
    let link = listing_link(function, Form::Pointer, feature_set);
    let safety = safety_tail(function, Form::Pointer, feature_set);
    // Writing to a String cannot fail.
    format!(
        "\n/// `{method}` sorts the values of `keys` in place, in {order} order, and moves\n\
         /// the values of `carried` that stood beside them: a value leaves beside the key\n\
         /// that entered beside it. The mask of the length moves only what the two slices\n\
         /// own, so neither needs a copy into an aligned array (design decisions D4 and\n\
         /// D21). Each slice holds at most {length} values, and the two hold the same\n\
         /// count.\n\
         ///\n\
         /// The read fills every lane behind the count with the key that sorts last in\n\
         /// its order, beside the greatest value of the carried type, so those lanes end\n\
         /// up behind every pair it is handed. A pair whose own key equals that key\n\
         /// cannot be told apart from one of the filled lanes, so its carried value may\n\
         /// come out as the value a filled lane holds. Every other pair keeps the value\n\
         /// that entered beside its own key, and no place beside the pairs the caller\n\
         /// owns changes.\n\
         #[inline]\n\
         pub fn {method}(self, keys: &mut [{key}], carried: &mut [{carried}]) {{\n\
         assert_eq!(\n\
             keys.len(),\n\
             carried.len(),\n\
             \"a carried value moves with the key beside it, so the two slices hold the \
              same count of pairs\"\n\
         );\n\
         assert!(\n\
             keys.len() <= {length},\n\
             \"the masked listing of {length} pairs sorts at most {length} of them\"\n\
         );\n\
         // SAFETY: the two checks above keep the count of pairs within what the caller\n\
         // owns of either slice and within the {length} the listing sorts, and the mask\n\
         // of that length moves no place beside them.\n\
         // {safety}\n\
         unsafe {{ {link}(keys.as_mut_ptr(), carried.as_mut_ptr(), keys.len()) }}\n\
         }}\n"
    )
}

/// `kv_multi_methods` returns the three multi methods of a key-value function at
/// `feature_set`, before rustfmt. As the three of a value sort, they all call the
/// one multi listing, here with the pointer of the first array of each kind, the
/// count of pairs, and the two strides.
///
/// The two methods that sort the caller's own storage keep the last pair of the
/// multi out of the listing's reach when a listing reads beside an array: the
/// listing sorts the pairs before it, and the last one goes to the array method on
/// copies that sit in `Aligned` objects of their own, whose padding holds the bytes
/// such a load reads. The aligned method needs nothing of the sort, because every
/// array it is handed already sits in an object of its own.
fn kv_multi_methods(function: &Function, feature_set: &FeatureSet) -> String {
    let length = function.length();
    let order = function.order.word();
    let (key, carried) = kv_types(function);
    let link = listing_link(function, Form::Multi, feature_set);
    let safety = safety_tail(function, Form::Multi, feature_set);
    let back_to_back = function.multi_method();
    let aligned = function.multi_method_aligned();
    let strided = function.multi_method_strided();
    let array = function.method.as_str();
    let stride_line = stride_expr("stride", key, length);
    let carried_stride_line = stride_expr("carried_stride", carried, length);
    let count_line = count_expr("count", "keys", length, "stride");
    let pairs = pairs_check();
    let padding_comment = padded_stride_comment(
        length,
        ", and the two kinds\ndiffer by the width of their values",
    );
    let starts = stride_comment("as long as\nall its values lie inside the slice of keys.");
    let stride_ok = stride_check("stride", length, "an array", "keys");
    let carried_stride_ok = stride_check("carried_stride", length, "an array", "values");
    let back_frame = safety_frame(
        &format!(
            "the arrays of each slice sit back to back, so each next array\nstarts {length} \
             values past the last; the two slices hold the same count\nof arrays of {length} \
             values each, which the check above settles"
        ),
        &safety,
    );
    let aligned_frame = safety_frame(
        &format!(
            "the array of an `Aligned` sits at the start of it, so every array of\neither slice \
             starts its `stride` values past the last and holds {length}\nvalues. The padding \
             that follows an array is part of its own object, which is\nwhere a load of a whole \
             block reaches beside an array"
        ),
        &safety,
    );
    // A listing loads an array in whole 64-byte blocks, so the last array of either
    // slice would be read beside its end. The two methods that sort the caller's own
    // storage keep that one pair out of the listing's reach: `head` is the text that
    // splits it off, `call` the listing run over the arrays before it, and `tail` the
    // text that sorts the pair of its own through the array method, on copies that sit
    // in `Aligned` objects, whose padding is what a load beside an array reaches.
    let (head, call, tail, strided_head, strided_tail, strided_frame, strided_call) =
        if reads_past_its_array(function) {
            (
                String::from(
                    "// A listing loads an array in whole 64-byte blocks, so the last array of a\n\
                     // slice would be read past its end, where the caller's slice holds nothing.\n\
                     // The listing sorts the arrays before the last one of either kind, and the\n\
                     // last of both goes through the array form on copies, whose padding is part\n\
                     // of the very object the load reads.\n\
                     let (Some((last_keys, head_keys)), Some((last_carried, head_carried))) =\n\
                     \x20   (keys.split_last_mut(), carried.split_last_mut())\n\
                     else {\n\
                     return;\n\
                     };\n",
                ),
                format!(
                    "unsafe {{\n\
                     \x20   {link}(head_keys.as_mut_ptr().cast(), head_carried.as_mut_ptr().cast(),\n\
                     \x20   \x20   head_keys.len(), {length}, {length})\n\
                     }};\n"
                ),
                format!(
                    "let mut keys_copy = Aligned(*last_keys);\n\
                     let mut carried_copy = Aligned(*last_carried);\n\
                     self.{array}(&mut keys_copy, &mut carried_copy);\n\
                     *last_keys = keys_copy.0;\n\
                     *last_carried = carried_copy.0;\n"
                ),
                String::from(
                    "if count == 0 {\n\
                     return;\n\
                     }\n\
                     // A listing loads an array in whole 64-byte blocks, so the last array of\n\
                     // either slice would be read past its end, where the slice holds nothing. The\n\
                     // listing sorts the arrays before the last one, and the last of both goes\n\
                     // through the array form on copies, whose padding is part of the very object\n\
                     // the load reads.\n\
                     let (head_keys, last_keys) = keys.split_at_mut((count - 1) * stride);\n\
                     let (head_carried, last_carried) =\n\
                     \x20   carried.split_at_mut((count - 1) * carried_stride);\n",
                ),
                format!(
                    "let mut keys_array = [last_keys[0]; {length}];\n\
                     keys_array.copy_from_slice(&last_keys[..{length}]);\n\
                     let mut carried_array = [last_carried[0]; {length}];\n\
                     carried_array.copy_from_slice(&last_carried[..{length}]);\n\
                     let mut keys_copy = Aligned(keys_array);\n\
                     let mut carried_copy = Aligned(carried_array);\n\
                     self.{array}(&mut keys_copy, &mut carried_copy);\n\
                     last_keys[..{length}].copy_from_slice(&keys_copy.0);\n\
                     last_carried[..{length}].copy_from_slice(&carried_copy.0);\n"
                ),
                safety_frame(
                    &format!(
                        "every array of either head starts at its `stride` multiple inside\nits \
                         slice and keeps all {length} of its values inside it"
                    ),
                    &safety,
                ),
                format!(
                    "unsafe {{\n\
                     \x20   {link}(head_keys.as_mut_ptr(), head_carried.as_mut_ptr(), count - 1,\n\
                     \x20   \x20   stride, carried_stride)\n\
                     }};\n"
                ),
            )
        } else {
            (
                String::new(),
                format!(
                    "unsafe {{\n\
                     \x20   {link}(keys.as_mut_ptr().cast(), carried.as_mut_ptr().cast(),\n\
                     \x20   \x20   keys.len(), {length}, {length})\n\
                     }}\n"
                ),
                String::new(),
                String::new(),
                String::new(),
                safety_frame(
                    &format!(
                        "every array counted of either slice starts at its `stride` multiple\n\
                         inside it and keeps all {length} of its values inside it, which the \
                         checks\nabove settle for the carried slice too"
                    ),
                    &safety,
                ),
                format!(
                    "unsafe {{\n\
                     \x20   {link}(keys.as_mut_ptr(), carried.as_mut_ptr(), count, stride,\n\
                     \x20   \x20   carried_stride)\n\
                     }}\n"
                ),
            )
        };
    // Writing to a String cannot fail.
    let mut text = String::new();
    let _ = write!(
        text,
        "\n/// `{back_to_back}` sorts every array of `keys` and the array of `carried`\n\
         /// beside it, each of {length} values, in place, in {order} order. The arrays\n\
         /// of each kind follow one another in memory.\n\
         #[inline]\n\
         pub fn {back_to_back}(self, keys: &mut [[{key}; {length}]], carried: &mut \
         [[{carried}; {length}]]) {{\n\
         assert_eq!(keys.len(), carried.len(), {pairs});\n\
         {head}{back_frame}\n\
         {call}{tail}}}\n"
    );
    let _ = write!(
        text,
        "\n/// `{aligned}` sorts every array of `keys` and the array of `carried` beside\n\
         /// it, each of {length} values, in place, in {order} order. Every array starts at\n\
         /// a 64-byte boundary.\n\
         #[inline]\n\
         pub fn {aligned}(self, keys: &mut [Aligned<[{key}; {length}]>], carried: &mut \
         [Aligned<[{carried}; {length}]>]) {{\n\
         assert_eq!(keys.len(), carried.len(), {pairs});\n\
         {padding_comment}\n\
         {stride_line}\n\
         {carried_stride_line}\n\
         {aligned_frame}\n\
         unsafe {{\n\
         \x20   {link}(keys.as_mut_ptr().cast(), carried.as_mut_ptr().cast(), keys.len(),\n\
         \x20   \x20   stride, carried_stride)\n\
         }}\n\
         }}\n"
    );
    let _ = write!(
        text,
        "\n/// `{strided}` sorts the {length} `{key}` keys that start at every multiple\n\
         /// of `stride`, beside the {length} `{carried}` values that start at every\n\
         /// multiple of `carried_stride`, in place, in {order} order. It panics when a\n\
         /// stride leaves no room for an array, or when the carried slice holds no room\n\
         /// for the arrays the keys count gives.\n\
         #[inline]\n\
         pub fn {strided}(self, keys: &mut [{key}], carried: &mut [{carried}],\n\
         \x20   stride: usize, carried_stride: usize) {{\n\
         {stride_ok}\n\
         {carried_stride_ok}\n\
         {starts}\n\
         {count_line}\n\
         assert!(\n\
             count == 0 || carried.len() >= (count - 1) * carried_stride + {length},\n\
             \"the carried slice holds no room for {{count}} arrays at a stride of {{carried_stride}} values\"\n\
         );\n\
         {strided_head}{strided_frame}\n\
         {strided_call}{strided_tail}}}\n"
    );
    text
}

/// `kept_forms` returns the forms of `function` at `feature_set` that a set of
/// bindings declares there. [`catalog::Function::forms`] answers which forms the run
/// writes, and a form whose listing `scope` leaves out declares neither its listing
/// nor its method (design decision D25).
fn kept_forms(function: &Function, feature_set: &'static FeatureSet, scope: Scope) -> Vec<Form> {
    function
        .forms(feature_set)
        .into_iter()
        .filter(|form| scope.keeps(function, *form, feature_set))
        .collect()
}

/// `drop_in_module` returns the `drop-in` part of the bindings of the one feature set
/// that has the drop-in form: the masked listing of every function and one
/// function per element type, length and order that sorts a slice with it. The
/// dispatchers of `sortnet-mlir` call these, which is why the module is public,
/// and out of the docs, because a caller has to keep the slice within the size of
/// the listing by itself: the dispatcher of design decision D21 is what does that.
///
/// `scope` decides which of them the file declares, so that a package holds no
/// drop-in function whose masked listing it left out (design decision D25). The answer
/// of the drop-in picker decides both scopes alike for a plain sort, because the run
/// writes the masked listing of a size that answer names and no other, and a function
/// of another size would call an assembly file that no run writes.
fn drop_in_module(
    functions: &[Function],
    feature_set: &'static FeatureSet,
    scope: Scope,
) -> String {
    let mut text = format!(
        "\n/// The drop-in entry points of design decision D21: one function per element\n\
         /// type, length and order, which sorts the values of a slice in place with the\n\
         /// masked listing of that length.\n\
         ///\n\
         /// The mask of the length reads and writes exactly the values of the slice, so\n\
         /// the caller has to keep the slice within the values the listing sorts.\n\
         {}#[doc(hidden)]\n\
         pub mod drop_in {{\n\
         use crate::{};\n\n",
        cfg_of(feature_set),
        feature_set.token,
    );
    text.push_str(&extern_header(feature_set));
    for function in functions
        .iter()
        .filter(|function| drop_in_kept(function, feature_set, scope))
    {
        // Writing to a String cannot fail.
        let _ = writeln!(
            text,
            "fn {}(values: *mut {}, length: usize);",
            link_name(&function.drop_in_symbol(), drop_in_feature_set()),
            function.element.rust_type()
        );
    }
    text.push_str("}\n");
    for function in functions
        .iter()
        .filter(|function| drop_in_kept(function, feature_set, scope))
    {
        let _ = writeln!(
            text,
            "\n/// `{method}` sorts the values of `values` in place, in {order} order.\n\
             /// `values` holds at most {length} `{ty}` values; the caller of the drop-in\n\
             /// sort keeps its slice within the size of this listing, and the mask of the\n\
             /// length moves no value beyond it.\n\
             #[inline]\n\
             pub fn {method}(_cpu: {token}, values: &mut [{ty}]) {{\n\
             // SAFETY: the mask of the length reads and writes exactly the first\n\
             // `values.len()` places of the slice, which the caller of the drop-in sort\n\
             // keeps within the {length} values this listing sorts, and the token\n\
             // proves that the CPU has the {name} extensions the listing uses.\n\
             unsafe {{ {link}(values.as_mut_ptr(), values.len()) }}\n\
             }}",
            method = function.drop_in_method(),
            length = function.length(),
            ty = function.element.rust_type(),
            order = function.order.word(),
            token = feature_set.token,
            name = feature_set.title,
            link = link_name(&function.drop_in_symbol(), drop_in_feature_set()),
        );
    }
    text.push_str("}\n");
    text
}

/// `drop_in_kept` tells whether the masked drop-in listing of `function` stands at
/// `feature_set` within `scope`, which is the one question the module of drop-in entry
/// points and the dispatchers both ask. A function must sort values, because its
/// drop-in function sorts a slice in place and a top-k function answers through an
/// array of its own instead. Its listing must be the pointer form of the feature set
/// that has the masked move, the drop-in picker must name that size, and `scope` must
/// hold the listing (design decisions D21, D24 and D25).
fn drop_in_kept(function: &Function, feature_set: &'static FeatureSet, scope: Scope) -> bool {
    function.family() == Kind::Sort
        && function.forms(feature_set).contains(&Form::Pointer)
        && scope.plan().writes(&catalog::ListingId::of_form(
            function,
            Form::Pointer,
            feature_set,
        ))
        && scope.keeps(function, Form::Pointer, feature_set)
}

/// `reads_past_its_array` tells whether the listing of `function` may read bytes
/// beside an array it loads. A listing loads an array in whole 64-byte blocks,
/// so an array whose byte count is not a whole number of blocks is loaded past
/// its last value, into whatever follows it. The rule is the one the listings
/// honour today and the widest one they need to honour: none of them reaches
/// further than the block its last value ends in. A key-value listing loads two
/// arrays, the keys and the carried values beside them, so either of the two can
/// be read beside (design decisions D6, D17 and D18).
fn reads_past_its_array(function: &Function) -> bool {
    let bytes = |element: Element| usize::from(function.length()) * (element.bits() as usize / 8);
    !bytes(function.element).is_multiple_of(ARRAY_BYTES)
        || function
            .carried()
            .is_some_and(|carried| !bytes(carried).is_multiple_of(ARRAY_BYTES))
}

/// `multi_methods` returns the three multi methods of `function` at `feature_set`,
/// before rustfmt. All three call the one multi listing with the pointer of the
/// first array, the number of arrays, and the distance from one array to the
/// next in values, which is the only thing their three layouts differ in
/// (design decision D17). The `Sve2` token of a function whose multi form has no
/// SVE2 listing calls the NEON multi listing (design decision D23).
///
/// The two forms that sort the caller's own storage keep the last array of the
/// multi out of the listing's reach when the listing reads beside an array: the
/// listing sorts the arrays before it, and the last array is sorted by the
/// single-array method on a copy that sits in an `Aligned` object, whose padding
/// belongs to that object and holds the bytes such a load reads. The aligned
/// form needs nothing of the sort, because every array it is handed already sits
/// in an object of its own.
fn multi_methods(function: &Function, feature_set: &FeatureSet) -> String {
    let ty = function.element.rust_type();
    let length = function.length();
    let order = function.order.word();
    let link = listing_link(function, Form::Multi, feature_set);
    let safety = safety_tail(function, Form::Multi, feature_set);
    let back_to_back = function.multi_method();
    let aligned = function.multi_method_aligned();
    let strided = function.multi_method_strided();
    let plain = function.method.as_str();
    let stride_line = stride_expr("stride", ty, length);
    let count_line = count_expr("count", "values", length, "stride");
    // A listing loads an array in whole 64-byte blocks, so the last array of the
    // caller's slice would be read beside its end. The two methods that sort the
    // caller's own storage keep that one array out of the listing's reach: `head`
    // is the text that splits it off and `tail` the text that sorts it through the
    // single-array method, on a copy that sits in an `Aligned` object of its own,
    // whose padding is what a load beside the array reaches. The arrays the
    // listing does sort stand under the name `head` there and `values` when the
    // method hands the whole slice to the listing.
    let (arrays, head, tail, strided_head, strided_tail, strided_frame, strided_call) =
        if reads_past_its_array(function) {
            (
                "head",
                String::from(
                    "// The listing loads an array in whole 64-byte blocks, so the last array of\n\
                     // the slice would be read past its end, where the caller's slice holds\n\
                     // nothing. The listing sorts the arrays before the last one; the last goes\n\
                     // through the single-array form on a copy, whose padding is part of the very\n\
                     // object the load reads.\n\
                     let Some((last, head)) = values.split_last_mut() else {\n\
                     return;\n\
                     };\n",
                ),
                format!(
                    "let mut copy = Aligned(*last);\n\
                     self.{plain}(&mut copy);\n\
                     *last = copy.0;\n"
                ),
                String::from(
                    "if count == 0 {\n\
                     return;\n\
                     }\n\
                     // The listing loads an array in whole 64-byte blocks, so the last array would\n\
                     // be read past its end, where the slice holds nothing. The listing sorts the\n\
                     // arrays before the last one; the last goes through the single-array form on a\n\
                     // copy, whose padding is part of the very object the load reads.\n\
                     let (head, last) = values.split_at_mut((count - 1) * stride);\n",
                ),
                format!(
                    "let mut array = [last[0]; {length}];\n\
                     array.copy_from_slice(&last[..{length}]);\n\
                     let mut copy = Aligned(array);\n\
                     self.{plain}(&mut copy);\n\
                     last[..{length}].copy_from_slice(&copy.0);\n"
                ),
                safety_frame(
                    &format!(
                        "every array of `head` starts at a multiple of `stride` inside the\nslice \
                         and keeps all {length} of its values inside it"
                    ),
                    &safety,
                ),
                format!("unsafe {{ {link}(head.as_mut_ptr(), count - 1, stride) }}\n"),
            )
        } else {
            (
                "values",
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                safety_frame(
                    &format!(
                        "every array counted starts at a multiple of `stride` inside the slice\nand \
                         keeps all {length} of its values inside it"
                    ),
                    &safety,
                ),
                format!("unsafe {{ {link}(values.as_mut_ptr(), count, stride) }}\n"),
            )
        };
    let back_frame = safety_frame(
        &format!(
            "the arrays of `{arrays}` sit back to back, so each next array starts\n{length} \
             values past the last; every array holds {length} values"
        ),
        &safety,
    );
    let padding_comment = padded_stride_comment(length, "");
    let aligned_frame = safety_frame(
        &format!(
            "the array of an `Aligned` sits at the start of it, so every array of\n`values` \
             starts `stride` values past the last and holds {length} values. The\npadding that \
             follows an array is part of its own object, which is where a load\nof a whole block \
             reaches beside an array"
        ),
        &safety,
    );
    let stride_ok = stride_check("stride", length, "an array", "values");
    let starts = stride_comment("as long as all\nits values lie inside the slice.");
    // Writing to a String cannot fail.
    let mut text = String::new();
    let _ = write!(
        text,
        "\n/// `{back_to_back}` sorts every array of `values`, each of {length} `{ty}` values,\n\
         /// in place, in {order} order. The arrays follow one another in memory.\n\
         #[inline]\n\
         pub fn {back_to_back}(self, values: &mut [[{ty}; {length}]]) {{\n\
         {head}{back_frame}\n\
         unsafe {{ {link}({arrays}.as_mut_ptr().cast(), {arrays}.len(), {length}) }}\n\
         {tail}}}\n"
    );
    let _ = write!(
        text,
        "\n/// `{aligned}` sorts every array of `values`, each of {length} `{ty}` values, in\n\
         /// place, in {order} order. Every array starts at a 64-byte boundary.\n\
         #[inline]\n\
         pub fn {aligned}(self, values: &mut [Aligned<[{ty}; {length}]>]) {{\n\
         {padding_comment}\n\
         {stride_line}\n\
         {aligned_frame}\n\
         unsafe {{ {link}(values.as_mut_ptr().cast(), values.len(), stride) }}\n\
         }}\n"
    );
    let _ = write!(
        text,
        "\n/// `{strided}` sorts the {length} `{ty}` values that start at every multiple of\n\
         /// `stride` with room for all of them, in place, in {order} order. It panics when\n\
         /// `stride` is less than {length}, because two arrays would then share a value.\n\
         #[inline]\n\
         pub fn {strided}(self, values: &mut [{ty}], stride: usize) {{\n\
         {stride_ok}\n\
         {starts}\n\
         {count_line}\n\
         {strided_head}{strided_frame}\n\
         {strided_call}{strided_tail}}}\n"
    );
    text
}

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
            function.element.rust_type(),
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
        let kept = function
            .k()
            .expect("a top-k function answers with the values it keeps");
        let methods = match form {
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
            function.element.rust_type(),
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
        let kept = function
            .k()
            .expect("a top-k function answers with the values it keeps");
        let shape = shapes.entry(function.method.as_str()).or_insert_with(|| {
            (
                function.element.rust_type().to_string(),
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
        !function.element.is_float()
    })
}

/// `kv_float_functions_rs` returns one invocation of the macro
/// `kv_float_functions!` with one line per key-value function of design decision D18
/// that sorts float keys. The benchmark reads no list of these, because the row it
/// builds beside a listing sorts `(key, value)` pairs with Rust, which needs keys
/// that are `Ord` (design decisions D18 and D3).
pub(crate) fn kv_float_functions_rs(functions: &[Function], networks: &KeptNetworks) -> String {
    kv_list(functions, networks, "kv_float_functions!", |function| {
        function.element.is_float()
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
                    && other.element == function.element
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
        let kept = function
            .k()
            .expect("a top-k function answers with the values it keeps");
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
        let half = function
            .part()
            .expect("a merge function names the count of values of each of its two arrays");
        let order = function.order.variant();
        let feature_sets = function.feature_set_names().collect::<Vec<_>>().join(", ");
        let (ty, length) = (function.element.rust_type(), function.length());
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
            function.element.rust_type(),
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
            function.element.rust_type(),
            function.length()
        );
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
    taken: BTreeMap<&'static str, [BTreeMap<u16, u16>; 2]>,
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
                .filter(|function| function.element == element && masked(function))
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

/// `dispatch_rs` returns the dispatchers that `cargo xtask gen` writes for the
/// repository: they call the drop-in form of every size the picker takes, in both orders.
/// `plan` is that picker's answer, read from the modelled cycles of the same run, which
/// the release rule reads too, so a package holds a masked listing exactly where a
/// dispatcher calls one (design decisions D21 and D25).
pub(crate) fn dispatch_rs(functions: &[Function], plan: &DropInPlan) -> String {
    dispatch_rs_of(functions, Scope::All(plan))
}

/// `release_dispatch_rs` returns the dispatchers a package carries: they call the masked
/// drop-in listing of every size the release holds, in both orders, because a package of
/// the release holds exactly those listings (design decisions D21 and D25). `plan` comes
/// from the modelled cycles of the run that wrote the listings the package stages, so the
/// package picks a size as that run picked it.
pub(crate) fn release_dispatch_rs(functions: &[Function], plan: &DropInPlan) -> String {
    dispatch_rs_of(functions, Scope::Release(plan))
}

/// `dispatch_rs_of` returns the Rust text of the dispatchers of the drop-in sort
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
/// decision D25). A size whose listing of one order the release leaves out
/// returns `false` for that order instead of sorting, and the caller of the
/// drop-in sort then sorts the slice the way Rust's sort does. That is how a
/// package, which holds no descending listing, answers a descending call.
///
/// The size each length goes to comes from [`DropInPlan`], which the release rule reads
/// as well: a masked listing is in a package exactly when an arm of this file calls it.
fn dispatch_rs_of(functions: &[Function], scope: Scope) -> String {
    let plan = scope.plan();
    let mut text = dispatch_header(
        "use crate::dropin::Order;\n\
         use sortnet_mlir_avx512::{{drop_in, Avx512}};\n",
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
                .filter(|function| function.element == element)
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
fn end_of(order: Order) -> usize {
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
fn cheapest(modelled: &BTreeMap<u16, f64>, length: u16) -> Option<u16> {
    let candidates: Vec<(u16, f64)> = modelled
        .range(length..)
        .map(|(&size, &cost)| (size, cost))
        .collect();
    let costs: Vec<f64> = candidates.iter().map(|&(_, cost)| cost).collect();
    candidates
        .get(select::fastest(&costs))
        .map(|&(size, _)| size)
}

/// `drop_in_row` returns the name the instruction counts give the drop-in listing of
/// `function`: the listing its dispatcher calls, and the row whose modelled cycles the
/// picker of design decision D21 compares.
fn drop_in_row(function: &Function) -> String {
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
fn dispatched_elements(functions: &[Function], scope: Scope) -> Vec<Element> {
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
                .any(|function| function.element == *element && kept(function))
        })
        .collect()
}

/// `dispatch_stub_rs` returns the element list of the drop-in sort of design
/// decision D21, before rustfmt: the [`Element::ALL`] types that have a
/// dispatcher in [`dispatch_rs`], each beside the dispatcher it calls and the
/// reference sort it must return exactly. `crates/sort-functions/sortnet-mlir/src/dropin.rs` includes
/// the file as the list of its `SortElement` impls. The file also holds the largest
/// length of the catalog, which every target of the crate reads.
pub(crate) fn dispatch_stub_rs(functions: &[Function], plan: &DropInPlan) -> String {
    dispatch_stub_rs_of(functions, Scope::All(plan))
}

/// `release_dispatch_stub_rs` returns the element list a package carries: the
/// list of [`Scope::Release`], the scope of the dispatchers written beside it, so
/// the file names no dispatcher the package leaves out (design decision D25). `plan`
/// is the drop-in picker's answer those dispatchers were written from.
pub(crate) fn release_dispatch_stub_rs(functions: &[Function], plan: &DropInPlan) -> String {
    dispatch_stub_rs_of(functions, Scope::Release(plan))
}

/// `dispatch_stub_rs_of` returns the Rust text of the element list of `scope`,
/// before rustfmt.
fn dispatch_stub_rs_of(functions: &[Function], scope: Scope) -> String {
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

/// `kv_dispatch_rs` returns the dispatchers that `cargo xtask gen` writes for the
/// repository: the key-value drop-in sort of design decision D21 calls the masked
/// key-value listing of the smallest generated size that holds its pairs, in both orders.
pub(crate) fn kv_dispatch_rs(functions: &[Function], plan: &DropInPlan) -> String {
    kv_dispatch_rs_of(functions, Scope::All(plan))
}

/// `release_kv_dispatch_rs` returns the dispatchers a package carries: they call the
/// masked key-value listing of the smallest generated size that holds the pairs, in both
/// orders, because the package of the release holds exactly those listings of the six
/// pairs of the key-value drop-in sort (design decisions D21 and D25). A pair the family
/// builds no masked listing of gets a dispatcher that sorts nothing and answers `false`,
/// which leaves the pair to the caller, as Rust's sort sorts it.
pub(crate) fn release_kv_dispatch_rs(functions: &[Function], plan: &DropInPlan) -> String {
    kv_dispatch_rs_of(functions, Scope::Release(plan))
}

/// `kv_dispatch_rs_of` returns the Rust text of the dispatchers of the key-value drop-in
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
/// answers `false`, which is how a package, which holds no listing of the family, answers
/// every call.
fn kv_dispatch_rs_of(functions: &[Function], scope: Scope) -> String {
    let mut text = dispatch_header(
        "use crate::dropin::Order;\n\
         use crate::kvdropin::keep_the_pairs;\n\
         use sortnet_mlir_avx512::Avx512;\n",
    );
    // The counts come from the catalog, not from `scope`. A package, whose dispatchers call
    // no listing, then reads the same two counts as the repository.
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
                && function.element == element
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

/// `feature_set_names_rs` returns the Rust text of the CPU feature set facts that the
/// checks of the listings read, before rustfmt: the two arrays of names, one per
/// instruction-set family, of the [`FEATURE_SETS`] that build a type with no hardware
/// minimum and maximum, which are the feature sets that hold every sort of the library;
/// and one row per feature set, which states what the folder of `generated/asm/` of that
/// set must hold. The checks of the listings walk the folder of each one
/// (`crates/sort-functions/sortnet-mlir/tests/listings.rs`).
pub(crate) fn feature_set_names_rs() -> String {
    let mut text = banner(Comment::Line("//"), None);
    for (array, comment, arch) in [
        (
            "X86_SETS",
            "The x86 feature sets, which the crate assembles on x86-64",
            Arch::X86,
        ),
        (
            "ARM_SETS",
            "The Arm feature sets, which the crate assembles on AArch64 Linux \
             (design decision D23)",
            Arch::Arm,
        ),
    ] {
        let names: Vec<String> = FEATURE_SETS
            .iter()
            .filter(|feature_set| feature_set.arch == arch && feature_set.builds(Element::U32))
            .map(|feature_set| format!("\"{}\"", feature_set.name))
            .collect();
        // Writing to a String cannot fail.
        let _ = write!(
            text,
            "\n/// {comment}.\npub(crate) const {array}: [&str; {}] = [{}];\n",
            names.len(),
            names.join(", ")
        );
    }
    text.push_str(SET_TABLE_HEADER);
    // Writing to a String cannot fail.
    let _ = write!(
        text,
        "/// One row per CPU feature set of the table of `xtask/src/generation.rs`, in its \
         order.\npub(crate) const SETS: [Set; {}] = [\n",
        FEATURE_SETS.len(),
    );
    for feature_set in &FEATURE_SETS {
        // Writing to a String cannot fail.
        let _ = writeln!(
            text,
            "    Set {{ name: \"{name}\", masked_move: {masked_move}, \
             stands_in: \"{stands_in}\" }},",
            name = feature_set.name,
            masked_move = feature_set.masked_move,
            stands_in = delegate_row(feature_set, StandsIn::Call).map_or("", |other| other.name),
        );
    }
    text.push_str("];\n");
    text
}

/// `SET_TABLE_HEADER` holds the doc comments of the row type that
/// [`feature_set_names_rs`] writes after the two arrays of names.
const SET_TABLE_HEADER: &str = r#"
/// `Set` states what the listings of one CPU feature set must hold. `cargo xtask gen`
/// writes one row per line of the table of `xtask/src/generation.rs`, which is where a
/// listing is lowered from, so a check of the listings asks its feature set instead of
/// naming one.
pub(crate) struct Set {
    /// The word the folder of `generated/asm/` and the generated lists carry.
    pub(crate) name: &'static str,
    /// Whether the row holds the masked move of design decisions D21 and D4: a load and a
    /// store that a mask register selects. The pointer form of a family, the drop-in
    /// module, and the two extra forms of the key-value family stand at such a feature
    /// set alone, because LLVM has no masked load at another.
    pub(crate) masked_move: bool,
    /// The feature set whose listing stands in for this set's own where `llvm-mca`
    /// models it the cheaper of the two, empty where the set writes every listing itself
    /// (design decision D23). A set that has one ships a listing of a form only where it
    /// beats the other, so it holds a subset of what the rows of a family say, and every
    /// listing it ships has that set's own beside it.
    pub(crate) stands_in: &'static str,
}
"#;

/// `offer_table_rs` returns the Rust text of the table that `sortnet_testkit::offer_at!`
/// reads, before rustfmt: one arm per row of [`FEATURE_SETS`], which hands that row's own
/// facts to `offer!`. An arm names the target that assembles its listing with
/// [`Arch::word`], the capability token of [`FeatureSet::token`], the name an assertion
/// prints from [`FeatureSet::title`], the width of one register from
/// [`FeatureSet::register_bits`], and the word of [`FeatureSet::name`] that the generated
/// lists carry. A check names a feature set by that word, so a word that no row carries
/// stops its build (`crates/tools/sortnet-testkit/src/offer.rs`).
pub(crate) fn offer_table_rs() -> String {
    let mut text = banner(Comment::Line("//"), None);
    text.push_str(
        r#"
/// `offer_table!` is the table of the CPU feature sets that `sortnet_testkit::offer_at!`
/// hands its work to. `cargo xtask gen` writes one arm per row of the table of
/// `xtask/src/generation.rs`, so the token, the printed name and the width of a register
/// are the row's own. The last arm answers a word that no row carries, which stops the
/// build of a check whose list names a feature set that no listing was written for.
#[macro_export]
macro_rules! offer_table {
"#,
    );
    for feature_set in &FEATURE_SETS {
        // Writing to a String cannot fail.
        let _ = writeln!(
            text,
            "    ({name}, $($work:tt)*) => {{\n        $crate::offer!(@of {target}, \
             ::sortnet_mlir::{token}, \"{title}\", {bits}, {name}, $($work)*);\n    }};",
            name = feature_set.name,
            target = feature_set.arch.word(),
            token = feature_set.token,
            title = feature_set.title,
            bits = feature_set.register_bits,
        );
    }
    text.push_str(
        r#"    ($other:ident, $($work:tt)*) => {
        compile_error!(
            "the table of sortnet-testkit holds no CPU feature set of that name, so a \
             generated list names one that no check of a family can run"
        );
    };
}
"#,
    );
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;
    use crate::generation::{NEON_SET, SVE2_SET};
    use sortnet_network::data::DataNetwork;
    use sortnet_network::{Network, Pair};

    /// `two` is a function of two `u32` values for the tests.
    fn two() -> Function {
        catalog::two(Order::Ascending)
    }

    /// The table that `sortnet_testkit::offer_at!` reads holds one arm per row of
    /// `FEATURE_SETS`, and each arm hands over the facts of its own row: its token, the
    /// name an assertion prints, and the width of one of its registers. The table ends
    /// with the arm that answers a word no row carries, which is
    /// how a list naming a feature set that no listing was written for stops a build
    /// (`crates/tools/sortnet-testkit/src/offer.rs`).
    #[test]
    fn the_offer_table_hands_each_row_its_own_facts() {
        let table = offer_table_rs();
        assert!(
            table.starts_with("// Generated by cargo xtask gen. Do not edit by hand.\n"),
            "the table carries no banner:\n{table}"
        );
        assert!(
            table.contains("macro_rules! offer_table {\n"),
            "the table opens no macro:\n{table}"
        );
        for feature_set in &FEATURE_SETS {
            let name = feature_set.name;
            let arm = table
                .split("    (")
                .find(|arm| arm.starts_with(&format!("{name}, ")))
                .unwrap_or_else(|| panic!("the table holds no arm of the {name} row:\n{table}"));
            assert!(
                arm.contains(&format!("::sortnet_mlir::{},", feature_set.token))
                    && arm.contains(&format!("\"{}\",", feature_set.title))
                    && arm.contains(&format!(", {}, ", feature_set.register_bits)),
                "the arm of the {name} row holds facts of another row:\n{arm}"
            );
        }
        assert_eq!(
            table.matches("$crate::offer!(@of ").count(),
            FEATURE_SETS.len(),
            "the table holds one arm per CPU feature set:\n{table}"
        );
        assert!(
            table.contains("($other:ident, $($work:tt)*) => {"),
            "the table leaves an unknown word unanswered:\n{table}"
        );
    }

    /// The table the checks of the listings read holds one row per feature set of
    /// `FEATURE_SETS`, and each row carries the two facts of its own line: whether the
    /// row holds a masked move, and the feature set whose listing stands in for its own
    /// (`crates/sort-functions/sortnet-mlir/tests/listings.rs`).
    #[test]
    fn the_feature_set_table_states_the_masked_move_and_the_standing_in_of_each_row() {
        let table = feature_set_names_rs();
        assert!(
            table.starts_with("// Generated by cargo xtask gen. Do not edit by hand.\n"),
            "the table carries no banner:\n{table}"
        );
        assert!(
            table.contains("pub(crate) struct Set {"),
            "the table names no row type:\n{table}"
        );
        assert!(
            table.contains(&format!(
                "pub(crate) const SETS: [Set; {}] = [\n",
                FEATURE_SETS.len(),
            )),
            "the table opens no list of rows:\n{table}"
        );
        for feature_set in &FEATURE_SETS {
            let name = feature_set.name;
            let row = table
                .lines()
                .find(|row| row.contains(&format!("name: \"{name}\",")))
                .unwrap_or_else(|| panic!("the table holds no row of the {name} line:\n{table}"));
            let stands_in =
                delegate_row(feature_set, StandsIn::Call).map_or("", |other| other.name);
            assert!(
                row.contains(&format!("masked_move: {},", feature_set.masked_move))
                    && row.contains(&format!("stands_in: \"{stands_in}\"")),
                "the row of the {name} line holds facts of another line: {row}"
            );
        }
        assert_eq!(
            table.matches("Set { name: ").count(),
            FEATURE_SETS.len(),
            "the table holds one row per CPU feature set:\n{table}"
        );
    }

    /// `cfg_before` returns the `cfg` attribute that sits directly above `at`,
    /// comments and blank lines between them allowed, or the empty string when
    /// the item carries none.
    fn cfg_before(text: &str, at: usize) -> String {
        for line in text[..at].lines().rev() {
            let line = line.trim();
            if line.is_empty() || line.starts_with("//") {
                continue;
            }
            return if line.starts_with("#[cfg(") {
                format!("{line}\n")
            } else {
                String::new()
            };
        }
        String::new()
    }

    /// The position just after the item that `header` starts.
    fn item(text: &str, header: &str) -> usize {
        text.find(header)
            .unwrap_or_else(|| panic!("the bindings hold no {header:?}"))
    }

    /// `listing_files` returns the names that the CPU feature set that runs another
    /// feature set's listing in place of its own gives the listings of `forms` of
    /// `function` (design decision D23). A run reports the files it wrote by these names.
    fn listing_files(function: &Function, forms: &[Form]) -> Vec<std::path::PathBuf> {
        let caller = crate::generation::calling_row()
            .expect("a CPU feature set runs a listing in place of another");
        forms
            .iter()
            .filter_map(|form| function.listing(*form, caller))
            .map(|listing| std::path::PathBuf::from(format!("{}.s", listing.stem())))
            .collect()
    }

    /// `with_own_listings` returns a copy of `function` that carries a listing of its
    /// own for each form of `forms` at that feature set, as a run that wrote exactly
    /// those files records it (design decision D23).
    fn with_own_listings(function: &Function, forms: &[Form]) -> Function {
        let files = listing_files(function, forms);
        crate::generation::with_own_listings(std::slice::from_ref(function), &files)
            .into_iter()
            .next()
            .expect("the copy of one function is one function")
    }

    /// `bindings` returns the bindings of `function` when every form of it has a
    /// listing of its own at the SVE2 feature set, as a full `gen` run writes for a
    /// function of the 8, 16 or 32-bit types only where the model makes the SVE2
    /// listing faster than the NEON one (design decision D23). The text holds the
    /// file of every feature set, one after another, in the order of `FEATURE_SETS`.
    fn bindings(function: &Function) -> String {
        all_feature_sets(&[with_own_listings(function, &[Form::Aligned, Form::Multi])])
    }

    /// `without_sve2` returns the bindings of `function` when no form of it has a
    /// listing of its own at the SVE2 feature set.
    fn without_sve2(function: &Function) -> String {
        all_feature_sets(&[with_own_listings(function, &[])])
    }

    /// `takes_every_size` returns a picker's answer that sends every length to the masked
    /// listing of its own size, so [`DropInPlan::calls`] answers true for every masked
    /// listing of `functions`. The bindings of a feature set declare the drop-in function
    /// of each size that answer names, so a test of the shape of a declaration reads this
    /// answer rather than the one of a measured run.
    fn takes_every_size(functions: &[Function]) -> DropInPlan {
        let mut taken: BTreeMap<&'static str, [BTreeMap<u16, u16>; 2]> = BTreeMap::new();
        for function in functions
            .iter()
            .filter(|function| function.family() == Kind::Sort)
        {
            let ends = taken
                .entry(function.element.name())
                .or_insert_with(|| [BTreeMap::new(), BTreeMap::new()]);
            ends[end_of(function.order)].insert(function.length(), function.length());
        }
        DropInPlan { taken }
    }

    /// `all_feature_sets` returns the bindings file of every feature set, one after another,
    /// as the tests of the whole see them. Each feature set crate includes one file. The
    /// scope of these files is [`Scope::All`], which holds everything the run wrote except
    /// the masked listing of a plain sort, whose size the picker answers for. The answer
    /// below names every size, so these files hold the drop-in function of every function.
    fn all_feature_sets(functions: &[Function]) -> String {
        let mut text = String::new();
        for feature_set in bound_feature_sets() {
            text.push_str(&feature_set_rs(
                functions,
                feature_set,
                &takes_every_size(functions),
            ));
        }
        text
    }

    /// `feature_set_bindings` returns the bindings file of one feature set for `function`,
    /// with every form shipped at the SVE2 feature set.
    fn feature_set_bindings(function: &Function, feature_set: &'static FeatureSet) -> String {
        let functions = [with_own_listings(function, &[Form::Aligned, Form::Multi])];
        feature_set_rs(&functions, feature_set, &takes_every_size(&functions))
    }

    /// The crate calls the Arm listings, so the Arm feature sets are bound: each gets
    /// a declaration of the calling convention its listing follows, `extern "C"`
    /// for AAPCS64, and one method per function on its own token. An Arm listing
    /// declared `extern "win64"` would receive its pointer in the wrong register.
    #[test]
    fn the_arm_feature_sets_are_declared_in_the_aarch64_calling_convention() {
        let function = two();
        let text = bindings(&function);
        for name in ["neon", "sve2"] {
            assert!(
                text.contains(&format!("fn sortnet_lower_two_u32_asc_{name}_v")),
                "the extern of {name} is missing"
            );
        }
        let c = item(&text, "unsafe extern \"C\" {");
        assert_eq!(
            cfg_before(&text, c),
            ARM_CFG,
            "the AAPCS64 block carries no AArch64 Linux cfg"
        );
        let win64 = item(&text, "unsafe extern \"win64\" {");
        assert!(win64 < c, "the two conventions are out of order");
        assert!(
            !text[win64..c].contains("_neon_v") && !text[win64..c].contains("_sve2_v"),
            "an Arm listing is declared with the Win64 convention"
        );
        for token in ["Neon", "Sve2"] {
            let at = item(&text, &format!("impl {token} {{"));
            assert_eq!(
                cfg_before(&text, at),
                ARM_CFG,
                "impl {token} carries no AArch64 Linux cfg"
            );
        }
    }

    /// Each instruction set compiles only where its listings run, because rustc
    /// rejects the Win64 convention on AArch64 and the AArch64 listing assembles
    /// only on Linux.
    #[test]
    fn every_bound_group_carries_the_cfg_of_its_target() {
        let text = bindings(&two());
        for token in ["Avx512", "Avx2", "Sse42"] {
            let at = item(&text, &format!("impl {token} {{"));
            assert_eq!(
                cfg_before(&text, at),
                X86_CFG,
                "impl {token} carries no x86-64 cfg"
            );
        }
        let win64 = item(&text, "unsafe extern \"win64\" {");
        assert_eq!(
            cfg_before(&text, win64),
            X86_CFG,
            "the Win64 block carries no x86-64 cfg"
        );
    }

    /// The feature test that `cargo xtask gen` writes into the bindings of an x86 feature
    /// set asks the processor about every feature its listings may use. [`token_features`]
    /// draws that list from the `llc` flags of the row, which name every feature `llc` may
    /// emit an instruction of (design decision D6). The test carries the `cfg` of its feature
    /// set, because the `detect` method that runs it compiles there alone. An Arm feature
    /// set holds no such text: the build script of a crate copies this file to the host
    /// that builds it, and `std::arch::is_aarch64_feature_detected!` refuses to compile on
    /// any other target, so the one check of an Arm feature set stays in the crate that
    /// owns its token (design decision D23).
    #[test]
    fn the_generated_feature_test_of_each_token_checks_every_feature_its_listings_may_use() {
        for feature_set in bound_feature_sets() {
            let text = feature_set_bindings(&two(), feature_set);
            if feature_set.arch == Arch::Arm {
                assert!(
                    !text.contains(FEATURE_CHECK),
                    "{} holds a generated feature test that no flag of its row fills",
                    feature_set.name
                );
                continue;
            }
            let checks = token_features(feature_set);
            assert!(
                !checks.is_empty(),
                "{} writes a feature test that asks the processor about no feature",
                feature_set.name
            );
            let at = item(
                &text,
                &format!("pub(super) fn {FEATURE_CHECK}() -> bool {{"),
            );
            assert_eq!(
                cfg_before(&text, at),
                X86_CFG,
                "{}: its feature test carries no x86-64 cfg, so it would compile where no \
                 listing of the feature set runs",
                feature_set.name
            );
            for name in &checks {
                assert!(
                    text.contains(&format!("std::arch::is_x86_feature_detected!(\"{name}\")")),
                    "{}: its feature test leaves out {name}, which its llc flags turn on",
                    feature_set.name
                );
            }
            assert_eq!(
                text.matches("std::arch::is_x86_feature_detected!(").count(),
                checks.len(),
                "{}: its feature test holds another number of checks than its llc flags \
                 name features",
                feature_set.name
            );
        }
    }

    /// Every feature set that builds the function declares its listing and its method,
    /// so a feature set left out of the declarations is missing from the tokens too.
    /// A feature set that compares another type declares neither: its file would hold
    /// a listing no run writes (see [`FeatureSet::builds`]).
    #[test]
    fn every_bound_feature_set_declares_its_listings_and_its_method() {
        let function = two();
        let text = bindings(&function);
        for feature_set in function.feature_sets() {
            assert!(
                text.contains(&format!(
                    "fn sortnet_lower_two_u32_asc_{}_v",
                    feature_set.name
                )),
                "the extern of {} is missing",
                feature_set.name
            );
            assert!(
                text.contains(&format!("impl {} {{", feature_set.token)),
                "the token type {} is missing",
                feature_set.token
            );
        }
        assert_eq!(bound_feature_sets().count(), FEATURE_SETS.len());
    }

    /// The `Sve2` method of a function whose SVE2 listing is not shipped binds
    /// no SVE2 symbol and calls the NEON listing, saying why where the method is
    /// made: SVE2 is an Armv9 feature and Armv9 includes Advanced SIMD, so the
    /// `Sve2` token proves enough for either listing (design decision D23).
    #[test]
    fn the_sve2_method_of_an_unshipped_listing_calls_the_neon_listing() {
        let function = two();
        let text = without_sve2(&function);
        assert!(
            !text.contains(&link_name(&function.symbol, FeatureSet::row(SVE2_SET))),
            "the bindings bind a listing that no run writes:\n{text}"
        );
        assert!(
            text.contains(&format!(
                "unsafe {{ {}(values.0.as_mut_ptr()) }}",
                link_name(&function.symbol, FeatureSet::row(NEON_SET))
            )),
            "the Sve2 method does not call the NEON listing:\n{text}"
        );
        assert_eq!(
            text.matches("The listing is the NEON one").count(),
            1,
            "the reason for the call stands in the comment of that method"
        );
        assert!(
            !bindings(&function).contains("The listing is the NEON one"),
            "a shipped listing says nothing about the NEON one"
        );
    }

    /// The three multi methods of the `Sve2` token of a function whose multi
    /// form has no SVE2 listing all call the NEON multi listing, each with its
    /// own stride argument (design decision D23). The function's array fills a
    /// whole 64-byte block, so every one of its methods hands the whole span to
    /// its listing and the call of each names the listing it reaches.
    #[test]
    fn the_multi_sve2_methods_of_an_unshipped_listing_call_the_neon_listing() {
        let function = multi_whole_block();
        let length = function.length();
        let text = without_sve2(&function);
        let sve2 = FeatureSet::row(SVE2_SET);
        assert!(
            !text.contains(&link_name(&function.multi_symbol(), sve2)),
            "the bindings bind a multi listing that no run writes:\n{text}"
        );
        let neon = FeatureSet::row(NEON_SET);
        let link = link_name(&function.multi_symbol(), neon);
        // The Sve2 impl is the last of the file, so its text runs to the end.
        let body = &text[item(&text, "impl Sve2 {")..];
        for call in [
            format!("unsafe {{ {link}(values.as_mut_ptr().cast(), values.len(), {length}) }}"),
            format!("unsafe {{ {link}(values.as_mut_ptr().cast(), values.len(), stride) }}"),
            format!("unsafe {{ {link}(values.as_mut_ptr(), count, stride) }}"),
        ] {
            assert!(
                body.contains(&call),
                "a multi method of the Sve2 token does not call the NEON listing \
                 {link}:\n{body}"
            );
        }
        assert_eq!(
            body.matches("The listing is the NEON one").count(),
            4,
            "one reason comment on every method that calls the NEON listing"
        );
    }

    /// The `Sve2` token of a function whose array listing the run wrote and whose multi
    /// listing it left out calls the SVE2 listing from its array method and the NEON
    /// listing from each of its three multi methods. One answer for the two forms of
    /// one function would name a listing that no run writes, and the crate would fail
    /// to link (design decision D23).
    #[test]
    fn the_sve2_method_of_each_form_calls_the_listing_the_run_wrote_for_that_form() {
        let function = multi_whole_block();
        let sve2 = FeatureSet::row(SVE2_SET);
        let neon = FeatureSet::row(NEON_SET);
        let array = link_name(&function.symbol, sve2);
        let multi = link_name(&function.multi_symbol(), neon);
        let standing_in = link_name(&function.multi_symbol(), sve2);
        let text = all_feature_sets(&[with_own_listings(&function, &[Form::Aligned])]);
        assert!(
            text.contains(&format!("unsafe {{ {array}(values.0.as_mut_ptr()) }}")),
            "the array method of the Sve2 token does not call its own listing \
             {array}:\n{text}"
        );
        let called = declarations(&text);
        assert!(
            called.contains(&array) && called.contains(&multi),
            "the bindings declare the two listings their methods call, and they hold \
             {called:?}:\n{text}"
        );
        assert!(
            !called.contains(&standing_in),
            "the bindings declare the multi listing of {} that no run wrote:\n{text}",
            function.symbol
        );
        // The Sve2 impl is the last of the file, so its text runs to the end.
        let body = &text[item(&text, "impl Sve2 {")..];
        assert_eq!(
            body.matches("The listing is the NEON one").count(),
            3,
            "the array method calls its own listing, so only the three multi methods \
             say why they call the NEON one"
        );
    }

    /// `multi_function` is the function of the tests that holds the two extra forms
    /// of design decisions D17 and D21, which only the functions of the catalog carry.
    fn multi_function() -> Function {
        let mut function = two();
        function.extra_forms = true;
        function
    }

    /// `multi_whole_block` is a multi function whose array is exactly one
    /// 64-byte block: sixteen `u32` values. A listing loads such an array in
    /// blocks and reaches no byte beside it, so its methods need no copy of the
    /// last array.
    fn multi_whole_block() -> Function {
        let layers = (0..8)
            .map(|pair| vec![Pair::new(2 * pair, 2 * pair + 1).unwrap()])
            .collect();
        let network = Network::new(16, layers).unwrap();
        let mut function = Function::experiment(
            DataNetwork::Plain(network),
            Element::U32,
            Order::Ascending,
            "sixteen",
            "test".into(),
        );
        function.extra_forms = true;
        function
    }

    /// A listing loads an array in whole 64-byte blocks, so the two methods that
    /// sort the caller's own storage keep the last array of the multi out of
    /// that read when the array ends in the middle of a block: the listing sorts
    /// the arrays before it, and the last one goes through the single-array
    /// method on a copy that sits in an `Aligned` object (design decision D6).
    #[test]
    fn the_multi_methods_sort_the_last_array_of_a_part_block_multi_alone() {
        let function = multi_function();
        let text = bindings(&function);
        let back_to_back = function.multi_method();
        let strided = function.multi_method_strided();
        for (method, call) in [
            (
                back_to_back.as_str(),
                "(head.as_mut_ptr().cast(), head.len(), 2)",
            ),
            (strided.as_str(), "(head.as_mut_ptr(), count - 1, stride)"),
        ] {
            let body = &text[item(&text, &format!("pub fn {method}("))..];
            assert!(
                body.contains(call),
                "{method} does not hand the arrays before the last one to its listing:\n{body}"
            );
            assert!(
                body.contains(&format!("self.{}(&mut copy)", function.method)),
                "{method} does not sort its last array through the single-array form:\n{body}"
            );
            assert!(
                body.contains("copy = Aligned(*last)") || body.contains("copy = Aligned(array)"),
                "{method} does not put its copy of the last array in an aligned \
                 object:\n{body}"
            );
        }
    }

    /// The aligned form needs no copy of its last array at any length, because
    /// every array it is handed already sits in an `Aligned` object, whose
    /// padding is part of the object the listing reads.
    #[test]
    fn the_aligned_multi_method_hands_every_array_of_its_slice_to_its_listing() {
        for function in [multi_function(), multi_whole_block()] {
            let text = bindings(&function);
            let aligned = function.multi_method_aligned();
            let at = item(&text, &format!("pub fn {aligned}("));
            // The body of this method only: the strided one follows it, and that
            // one does cut its last array out of the listing.
            let body = match text[at..].find("\npub fn ") {
                Some(next) => &text[at..at + next],
                None => &text[at..],
            };
            assert!(
                body.contains("(values.as_mut_ptr().cast(), values.len(), stride)"),
                "{aligned} does not hand the whole slice to its listing:\n{body}"
            );
            assert!(
                !body.contains("head."),
                "{aligned} sorts some array of its slice beside its listing:\n{body}"
            );
        }
    }

    /// A multi whose array fills whole 64-byte blocks is loaded block by block
    /// and never read beside its last array, so its methods hand the whole span
    /// to the listing and copy nothing.
    #[test]
    fn a_whole_block_multi_hands_its_last_array_to_the_listing_too() {
        let text = bindings(&multi_whole_block());
        assert!(
            text.contains("(values.as_mut_ptr().cast(), values.len(), 16)"),
            "the back-to-back method of a whole-block multi does not sort every array:\n{text}"
        );
        assert!(
            text.contains("(values.as_mut_ptr(), count, stride)"),
            "the strided method of a whole-block multi does not sort every array:\n{text}"
        );
        assert!(
            !text.contains("let mut copy = Aligned("),
            "a whole-block multi copies an array it never reads beside:\n{text}"
        );
    }

    /// The listing of the multi form takes the pointer of the first array, the
    /// number of arrays, and the distance between two arrays in values, which is
    /// all one listing needs to know to sort every layout the bindings offer
    /// (design decision D17).
    #[test]
    fn the_multi_listing_is_declared_with_a_pointer_a_count_and_a_stride() {
        let function = multi_function();
        let symbol = function.multi_symbol();
        for feature_set in function.feature_sets() {
            let text = feature_set_bindings(&function, feature_set);
            let link = link_name(&symbol, feature_set);
            assert_eq!(
                text.matches(&format!(
                    "fn {link}(values: *mut u32, count: usize, \
                                       stride: usize);"
                ))
                .count(),
                1,
                "{link} is declared once in the file of {}:\n{text}",
                feature_set.name
            );
        }
    }

    /// `drop_in_form` is the function of the tests that holds the two extra forms of
    /// design decisions D21 and D17, which only the functions of the catalog carry.
    fn drop_in_form() -> Function {
        let mut function = two();
        function.extra_forms = true;
        function
    }

    /// The drop-in form exists at the one feature set that has a masked move, as a
    /// module that is public because the drop-in crate calls it and out of the
    /// docs because a caller has to keep its slice within the listing, and its
    /// function calls the masked listing with the pointer of the slice and its
    /// length (design decision D21).
    #[test]
    fn the_drop_in_form_is_a_public_module_of_the_feature_set_that_has_a_mask() {
        let function = drop_in_form();
        let feature_set = FEATURE_SETS
            .iter()
            .find(|feature_set| feature_set.masked_move)
            .expect("a CPU feature set holds the masked move the drop-in form needs");
        let text = feature_set_bindings(&function, feature_set);
        assert!(
            text.contains("#[doc(hidden)]\npub mod drop_in {"),
            "the drop-in entry points are not a public module out of the docs:\n{text}"
        );
        assert!(
            text.contains(&format!(
                "pub fn {}(_cpu: {}, values: &mut [u32]) {{",
                function.drop_in_method(),
                feature_set.token
            )),
            "the drop-in function takes no token and no slice:\n{text}"
        );
        assert!(
            text.contains(&format!(
                "unsafe {{ {}(values.as_mut_ptr(), values.len()) }}",
                link_name(&function.drop_in_symbol(), feature_set)
            )),
            "the drop-in function does not call the masked listing of its length:\n{text}"
        );
        assert!(
            text.contains("// SAFETY: the mask of the length"),
            "the drop-in function names no reason for its unsafe call:\n{text}"
        );
        for other in FEATURE_SETS.iter().filter(|other| !other.masked_move) {
            assert!(
                !feature_set_bindings(&function, other).contains("pub mod drop_in"),
                "{} holds a drop-in form, which needs a masked move",
                other.name
            );
        }
    }

    /// The names a bindings file declares: the line of an extern listing starts
    /// with `fn sortnet_`, which no other line of the file does.
    fn declarations(text: &str) -> BTreeSet<String> {
        text.lines()
            .filter_map(|line| line.strip_prefix("fn sortnet_"))
            .map(|rest| format!("sortnet_{}", rest.split('(').next().unwrap_or(rest)))
            .collect()
    }

    /// The names the release bindings of `feature_set` have to declare: the listing of
    /// every form of every function of the catalog that the release holds (design
    /// decision D25), under the name its method calls it by.
    fn kept_declarations(
        functions: &[Function],
        feature_set: &'static FeatureSet,
    ) -> BTreeSet<String> {
        let release = Scope::Release(plan());
        let mut names = BTreeSet::new();
        for function in functions {
            let forms = function.forms(feature_set);
            if forms.contains(&Form::Aligned) && release.keeps(function, Form::Aligned, feature_set)
            {
                names.insert(listing_link(function, Form::Aligned, feature_set));
            }
            if forms.contains(&Form::Multi) && release.keeps(function, Form::Multi, feature_set) {
                names.insert(listing_link(function, Form::Multi, feature_set));
            }
            let keeps_drop_in = function.family() == Kind::Sort
                && forms.contains(&Form::Pointer)
                && release.keeps(function, Form::Pointer, feature_set);
            if keeps_drop_in {
                names.insert(link_name(&function.drop_in_symbol(), drop_in_feature_set()));
            }
        }
        names
    }

    /// The release bindings of a feature set declare every listing the release holds
    /// there and no listing the release leaves out, so that a package needs no
    /// `cfg` to hide a method whose listing it does not carry (design decision
    /// D25). The set of declared names is the same set the rule keeps, of the
    /// whole catalog, at every feature set.
    #[test]
    fn the_release_bindings_declare_exactly_the_listings_the_release_holds() {
        let built = fixtures::sorts();
        let files: Vec<std::path::PathBuf> = built
            .iter()
            .flat_map(|function| listing_files(function, &[Form::Aligned, Form::Multi]))
            .collect();
        let functions = crate::generation::with_own_listings(built, &files);
        for feature_set in bound_feature_sets() {
            let text = release_feature_set_rs(&functions, feature_set, plan());
            assert_eq!(
                declarations(&text),
                kept_declarations(&functions, feature_set),
                "the release bindings of {} declare another set of listings than the \
                 release holds",
                feature_set.name
            );
            assert!(
                !text.contains("_desc("),
                "the release bindings of {} offer a descending method, whose listing \
                 the package leaves out",
                feature_set.name
            );
            assert!(
                !text.contains("_multi("),
                "the release bindings of {} offer a multi method, whose listing the \
                 package leaves out",
                feature_set.name
            );
            if !feature_set.masked_move {
                assert!(
                    !text.contains("pub mod drop_in"),
                    "the release bindings of {} hold a drop-in form, which needs a \
                     masked move",
                    feature_set.name
                );
            }
        }
    }

    /// The dispatchers of a package sort a slice in both ends of the order with a
    /// generated masked listing: a package of the release holds the masked listing of
    /// every size the run built (design decisions D21 and D25). An end no dispatcher
    /// calls would leave the slice to the caller, which sorts it as Rust's sort does.
    /// The two half-width float types are no part of the release, because the feature
    /// set of the drop-in sort builds no listing of them.
    #[test]
    fn the_release_dispatchers_sort_both_orders_with_a_generated_listing() {
        let functions: Vec<Function> = fixtures::sorts()
            .iter()
            .filter(|function| crate::release::holds_any(function, plan()))
            .cloned()
            .collect();
        let text = release_dispatch_rs(&functions, plan());
        assert!(
            !text.contains(") => false,"),
            "a release dispatcher leaves one end of the order to the caller, whose sort \
             is Rust's own:\n{text}"
        );
        let outside_the_release = [Element::F16, Element::BF16];
        for element in Element::ALL {
            let name = element.name();
            for order in ["Ascending", "Descending"] {
                let calls = text.contains(&format!("Order::{order} => drop_in::sort_{name}_"));
                let owns_a_dispatcher = text.contains(&format!("fn sort_{name}_2("));
                assert_eq!(
                    calls, owns_a_dispatcher,
                    "the dispatcher of {name} does not call a generated listing in the \
                     {order:?} order, or calls one for a size it declares nothing about"
                );
                if outside_the_release.contains(&element) {
                    assert!(
                        !owns_a_dispatcher,
                        "{name} is built by no feature set the drop-in sort runs, so no \
                         package carries a dispatcher of it"
                    );
                }
            }
        }
        assert!(
            text.contains(&format!(
                "// Generated by cargo xtask gen for sortnet-mlir {}.",
                env!("CARGO_PKG_VERSION")
            )),
            "the release dispatchers carry no version the build script can check"
        );
    }

    /// The cycles of the run that wrote `generated/`, which the tests of the
    /// dispatchers read the way `cargo xtask package` reads them.
    fn modelled() -> ModelledCycles {
        crate::generation::modelled_cycles_of_last_run()
            .expect("cargo xtask gen wrote the instruction counts the dispatchers read")
    }

    /// The answer of the drop-in picker of that same run, which is what a release scope
    /// reads for the sizes a dispatcher calls, and what the dispatchers of the repository
    /// were written from.
    fn plan() -> &'static DropInPlan {
        crate::fixtures::drop_in_plan()
    }

    /// `costs` returns the modelled cycles of every drop-in listing of `element` in
    /// `order`, each beside the size it sorts.
    fn costs(
        functions: &[Function],
        cycles: &ModelledCycles,
        element: Element,
        order: Order,
    ) -> Vec<(u16, f64)> {
        let feature_set = drop_in_feature_set();
        functions
            .iter()
            .filter(|function| {
                function.element == element
                    && function.order == order
                    && function.family() == Kind::Sort
                    && function.forms(feature_set).contains(&Form::Pointer)
            })
            .map(|function| {
                let row = drop_in_row(function);
                (
                    function.length(),
                    cycles
                        .of_listing(&row)
                        .unwrap_or_else(|| panic!("{row}: the table holds no row")),
                )
            })
            .collect()
    }

    /// The model rates a bigger function cheaper than the one that just holds the
    /// slice, so the picker takes the bigger one (design decision D21).
    #[test]
    fn a_slice_goes_to_the_larger_size_when_the_model_rates_that_one_cheaper() {
        let modelled: BTreeMap<u16, f64> =
            [(8, 26.5), (16, 26.3), (32, 23.0)].into_iter().collect();
        assert_eq!(cheapest(&modelled, 8), Some(32));
        assert_eq!(cheapest(&modelled, 27), Some(32));
    }

    /// Where the model rates the smaller function cheaper, the picker keeps it, and a
    /// slice that outgrows it goes to the size the model rates cheapest of the rest.
    #[test]
    fn a_slice_goes_to_the_smallest_size_when_the_model_rates_that_one_cheaper() {
        let modelled: BTreeMap<u16, f64> =
            [(8, 20.0), (16, 24.0), (32, 23.0)].into_iter().collect();
        assert_eq!(cheapest(&modelled, 8), Some(8));
        assert_eq!(cheapest(&modelled, 9), Some(32));
    }

    /// Two sizes the model rates equal cost one call the same, so the smaller of them
    /// takes the slice, and a run picks that size every time it reads the same table.
    #[test]
    fn a_tie_between_two_sizes_goes_to_the_smaller_size() {
        let modelled: BTreeMap<u16, f64> =
            [(8, 23.0), (16, 23.0), (32, 24.0)].into_iter().collect();
        assert_eq!(cheapest(&modelled, 8), Some(8));
        assert_eq!(cheapest(&modelled, 9), Some(16));
    }

    /// A length above every generated size has no size to go to, which leaves the
    /// slice to Rust's sort.
    #[test]
    fn a_length_above_every_generated_size_has_no_size_to_go_to() {
        let modelled: BTreeMap<u16, f64> = [(8, 20.0), (16, 21.0)].into_iter().collect();
        assert_eq!(cheapest(&modelled, 17), None);
    }

    /// A drop-in listing the model never measured stops the run with its name: the
    /// picker that guessed would call a size nobody timed (design decision D21).
    #[test]
    fn a_drop_in_listing_without_modelled_cycles_stops_the_run() {
        let functions = fixtures::sorts();
        let none = ModelledCycles::of_table("", drop_in_feature_set().title);
        let error = DropInPlan::of(functions, &none).expect_err("no listing holds a row");
        assert!(
            error.starts_with("sortnet_sort_") && error.contains("_ptr"),
            "the run names no listing: {error}"
        );
        assert!(error.contains("llvm-mca"), "the run says no cause: {error}");
    }

    /// Every arm of a picker calls, of the sizes that hold its lengths, a size whose
    /// modelled cycles no other size that holds them beats, and no arm calls a size
    /// that leaves a value of its slice behind (design decision D21).
    #[test]
    fn every_drop_in_arm_calls_the_size_the_model_rates_cheapest_among_those_that_hold_it() {
        let functions = fixtures::sorts();
        let cycles = modelled();
        let text = dispatch_rs(functions, plan());
        for element in dispatched_elements(functions, Scope::All(&DropInPlan::default())) {
            let name = element.name();
            let largest = functions
                .iter()
                .filter(|function| function.element == element)
                .map(|function| function.length())
                .max()
                .expect("a dispatched element has a size");
            for order in Order::ALL {
                let costs = costs(functions, &cycles, element, order);
                let arms = fixtures::arms(&text, name, order);
                assert!(!arms.is_empty(), "{name} holds no arm of {order:?}");
                let mut covered: BTreeSet<u16> = BTreeSet::new();
                for (first, last, size) in arms {
                    assert!(size >= last, "{name} {first}..={last} calls {size}");
                    for length in first..=last {
                        covered.insert(length);
                        let called = costs
                            .iter()
                            .find(|(candidate, _)| *candidate == size)
                            .map(|&(_, cost)| cost)
                            .unwrap_or_else(|| panic!("{name}_{size} has no row"));
                        let holding: Vec<(u16, f64)> = costs
                            .iter()
                            .filter(|(candidate, _)| *candidate >= length)
                            .copied()
                            .collect();
                        let best = holding
                            .iter()
                            .map(|&(_, cost)| cost)
                            .fold(f64::INFINITY, f64::min);
                        assert_eq!(called, best, "{name} {length} of {order:?}");
                        let smallest = holding
                            .iter()
                            .filter(|&&(_, cost)| cost == best)
                            .map(|&(size, _)| size)
                            .min()
                            .expect("a size holds every slice");
                        assert_eq!(size, smallest, "{name} {length} of {order:?}");
                    }
                }
                assert_eq!(
                    covered,
                    (2..=largest).collect(),
                    "{name} leaves a length of {order:?} to no arm"
                );
            }
        }
    }

    /// The dispatchers declare one function of one size exactly where an arm calls that
    /// size: a declaration no arm reaches would leave the file holding a function nothing
    /// calls, and an arm with no declaration behind it would call a function the file does
    /// not hold. The set of declarations is the picker's answer, the same answer the
    /// release rule reads (design decisions D21 and D25).
    #[test]
    fn every_function_of_the_dispatch_file_stands_behind_an_arm() {
        let text = dispatch_rs(fixtures::sorts(), plan());
        for element in Element::ALL {
            let name = element.name();
            let prefix = format!("fn sort_{name}_");
            let declared: BTreeSet<u16> = text
                .lines()
                .filter_map(|line| line.strip_prefix(&prefix))
                .filter_map(|rest| rest.split('(').next())
                .filter_map(|size| size.parse().ok())
                .collect();
            let called: BTreeSet<u16> = Order::ALL
                .into_iter()
                .flat_map(|order| {
                    fixtures::arms(&text, name, order)
                        .into_iter()
                        .map(|(_, _, size)| size)
                })
                .collect();
            assert_eq!(
                declared, called,
                "{name} declares another set of sizes than the one its arms call"
            );
        }
    }

    /// The list of the drop-in calls holds one line per type and size that an arm of the
    /// dispatchers calls, and no other line. The checks of the listings compare the masked
    /// listings of a run with that list (design decisions D21 and D25).
    #[test]
    fn the_drop_in_call_list_names_every_size_an_arm_calls() {
        let functions = fixtures::sorts();
        let dispatch = dispatch_rs(functions, plan());
        let mut called = BTreeSet::new();
        for element in Element::ALL {
            for order in Order::ALL {
                for (_, _, size) in fixtures::arms(&dispatch, element.name(), order) {
                    called.insert(format!("{}, {size};", element.name()));
                }
            }
        }
        let listed: BTreeSet<String> = drop_in_calls_rs(functions, plan())
            .lines()
            .filter_map(|line| line.strip_prefix("    "))
            .map(str::to_string)
            .collect();
        assert!(!called.is_empty(), "no arm of a dispatcher calls a size");
        assert_eq!(listed, called);
    }

    /// The largest lengths the crate reads are the largest sizes the dispatchers call: the
    /// longest slice of a plain dispatcher, and the two largest sizes of a key-value one. A
    /// package reads the same lengths as the repository, even where its scope keeps no
    /// listing, because the files take them from the catalog (design decision D25).
    #[test]
    fn the_largest_lengths_are_the_largest_sizes_the_dispatchers_call() {
        let constants = |text: &str| -> Vec<String> {
            text.lines()
                .filter(|line| line.starts_with("pub(crate) const "))
                .map(str::to_string)
                .collect()
        };
        let dispatch = dispatch_rs(fixtures::sorts(), plan());
        let mut longest = 0;
        for element in Element::ALL {
            for order in Order::ALL {
                for (_, last, _) in fixtures::arms(&dispatch, element.name(), order) {
                    longest = longest.max(last);
                }
            }
        }
        let stub = constants(&dispatch_stub_rs(fixtures::sorts(), plan()));
        assert_eq!(
            stub,
            [format!(
                "pub(crate) const LARGEST_GENERATED: usize = {longest};"
            )]
        );
        assert_eq!(constants(&release_dispatch_stub_rs(&[], plan())), stub);
        let key_value = kv_dispatch_rs(fixtures::key_values(), plan());
        let sizes: BTreeSet<u16> = key_value
            .lines()
            .filter_map(|line| line.strip_prefix("fn sort_kv_"))
            .filter_map(|rest| rest.split('(').next()?.rsplit('_').next()?.parse().ok())
            .collect();
        let [.., second_largest, largest] = sizes.into_iter().collect::<Vec<u16>>()[..] else {
            panic!("the key-value dispatchers call fewer than two sizes");
        };
        assert_eq!(
            constants(&key_value),
            [
                format!("pub(crate) const LARGEST_KV_GENERATED: usize = {largest};"),
                format!("pub(crate) const SECOND_LARGEST_KV_GENERATED: usize = {second_largest};"),
            ]
        );
        assert_eq!(
            constants(&release_kv_dispatch_rs(&[], plan())),
            constants(&key_value)
        );
    }

    /// Every token offers the three multi methods of a function that has the
    /// form, and each of them calls the one listing of its feature set.
    #[test]
    fn every_token_offers_the_three_multi_methods() {
        let function = multi_function();
        let symbol = function.multi_symbol();
        let method = function.multi_method();
        let text = bindings(&function);
        for feature_set in function.feature_sets() {
            let at = item(&text, &format!("impl {} {{", feature_set.token));
            // The body of this token's impl only, which ends where the next one
            // starts, so that a method of another feature set cannot stand in for it.
            let body = match text[at..].find("\nimpl ") {
                Some(next) => &text[at..at + next],
                None => &text[at..],
            };
            let link = link_name(&symbol, feature_set);
            for suffix in ["", "_aligned", "_strided"] {
                assert!(
                    body.contains(&format!("pub fn {method}{suffix}(")),
                    "{} has no {method}{suffix}",
                    feature_set.name
                );
                assert!(
                    body.contains(&format!("unsafe {{ {link}(")),
                    "{method}{suffix} does not call {link}"
                );
            }
        }
    }

    /// The strided method counts the arrays of the storage itself, and refuses a
    /// stride that leaves no room for an array, because two arrays would then
    /// share a value.
    #[test]
    fn the_strided_method_counts_its_arrays_and_checks_the_stride() {
        let text = bindings(&multi_function());
        assert!(
            text.contains("stride >= 2,"),
            "the stride of two values is not checked:\n{text}"
        );
        assert!(
            text.contains("1 + (values.len() - 2) / stride"),
            "the count of the arrays is not worked out from the length:\n{text}"
        );
    }

    /// A function without the multi form is missing from the list the execution
    /// checks include, so that no test is made of a method that does not exist.
    /// A function without the multi form is missing from the list the execution
    /// checks include, so that no test is made of a method that does not exist.
    /// A line names the three methods, the element type, the length, the order
    /// and the feature sets that build the function, which the checks expand one row
    /// per feature set.
    #[test]
    fn the_multi_list_holds_the_three_methods_of_every_multi_function() {
        let expected = two().feature_set_names().collect::<Vec<_>>().join(", ");
        let text = multi_functions_rs(&[two(), multi_function()]);
        assert!(
            text.starts_with("// Generated by cargo xtask gen. Do not edit by hand.\n"),
            "the list carries no banner:\n{text}"
        );
        assert!(
            text.contains(&format!(
                "    lower_two_u32_asc_multi, lower_two_u32_asc_multi_aligned, \
                 lower_two_u32_asc_multi_strided, u32, 2, Ascending, [{expected}];\n"
            )),
            "{text}"
        );
        assert_eq!(
            text.matches(';').count(),
            1,
            "the experiment function has no multi form:\n{text}"
        );
    }

    /// The two key-value lists of design decision D18 hold the whole family, each
    /// function in exactly one of them: the integer keys in the list the benchmark
    /// reads too, the float keys in the list the execution checks read alone. A line
    /// names the method, the two types, the length, the order, and every CPU feature
    /// set that builds the function with the network its listing applies
    /// (`crates/sort-functions/sortnet-mlir/tests/kv.rs`).
    #[test]
    fn the_two_key_value_lists_hold_every_function_of_the_family_once() {
        let functions = fixtures::key_values();
        let networks = functions
            .iter()
            .flat_map(|function| {
                function
                    .feature_sets()
                    .iter()
                    .zip(function.candidates())
                    .map(move |(feature_set, candidates)| {
                        (
                            (function.symbol.clone(), feature_set.name),
                            candidates[0].spec(),
                        )
                    })
            })
            .collect::<BTreeMap<_, _>>();
        // Every function has a listing of its own at the SVE2 feature set in this
        // test, so each entry of a line names the network of its own feature set.
        let files: Vec<std::path::PathBuf> = functions
            .iter()
            .flat_map(|function| listing_files(function, &[Form::Aligned, Form::Multi]))
            .collect();
        let listed = crate::generation::with_own_listings(functions, &files);
        let integer = kv_functions_rs(&listed, &networks);
        let float = kv_float_functions_rs(&listed, &networks);
        assert_eq!(
            integer.matches(';').count() + float.matches(';').count(),
            functions.len(),
            "the two key-value lists do not hold every function exactly once"
        );
        for function in functions {
            let (key, carried) = kv_types(function);
            let order = match function.order {
                Order::Ascending => "Ascending",
                Order::Descending => "Descending",
            };
            let feature_sets = function
                .feature_sets()
                .iter()
                .map(|feature_set| {
                    format!(
                        "{} {:?}",
                        feature_set.name,
                        networks[&(function.symbol.clone(), feature_set.name)],
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            let list = if function.element.is_float() {
                &float
            } else {
                &integer
            };
            assert!(
                list.contains(&format!(
                    "    {}, {key}, {carried}, {}, {order}, [{feature_sets}];",
                    function.method,
                    function.length(),
                )),
                "{} is missing from the list of its keys:\n{list}",
                function.symbol,
            );
        }
    }

    /// Every stable key-value listing masks the position out of the word the network
    /// sorted before its move reads it (design decision D18). The listing packs a key and a
    /// position of its own into one word, so the word that leaves the network holds the key
    /// above the position, and a move that counted with that word would read at the address
    /// the key sits at, which lies beside the array the caller owns. The check reads the
    /// text the run writes into `generated/mlir/` for every function of the family, both
    /// orders, and every CPU feature set the function stands at, which is everything the
    /// generator can write for the family: the family holds the aligned form alone, and one
    /// function writes the mask and the move together, so the mask stands in no listing as
    /// an option a call leaves out.
    #[test]
    fn every_stable_key_value_listing_masks_the_position_of_its_move_before_the_move() {
        let mut listings = 0;
        for function in fixtures::stable_key_values() {
            let length = usize::from(function.length());
            for (feature_set, variants) in function.feature_sets().iter().zip(function.candidates())
            {
                let variant = variants
                    .first()
                    .expect("a function stands at a feature set that holds a network");
                let name = function.name_at(feature_set);
                listings += 1;
                let text = function.stage1(variant, &name);
                let lines: Vec<&str> = text.lines().collect();
                let held = |needle: &str| {
                    lines
                        .iter()
                        .position(|line| line.contains(needle))
                        .unwrap_or_else(|| panic!("`{name}` holds no line with {needle}:\n{text}"))
                };
                let pack = held("%packed = arith.ori %keys_high, %low");
                let apply = held("%sorted_packed = sortnet.apply");
                let mask = held("%low_masked = arith.andi");
                let moved = lines
                    .iter()
                    .position(|line| {
                        line.contains("vector.gather") || line.contains("llvm.call_intrinsic")
                    })
                    .unwrap_or_else(|| panic!("`{name}` holds no move of the family:\n{text}"));
                assert!(
                    pack < apply && apply < mask && mask < moved,
                    "`{name}` packs the pairs, sorts the words, masks the positions and \
                     moves the values, in that order:\n{text}",
                );
                assert_eq!(
                    lines
                        .iter()
                        .filter(|line| line.contains("arith.andi"))
                        .count(),
                    1,
                    "`{name}` holds another mask than the one between the network and the \
                     move:\n{text}",
                );
                let masked = lines[mask];
                assert!(
                    masked.contains("%sorted_packed") || masked.contains("%sorted_words"),
                    "`{name}` masks a word the network did not sort: {masked}",
                );
                assert!(
                    masked.contains(&format!("vector<{length}x")),
                    "`{name}` masks an array of another count than its own: {masked}",
                );
                assert!(
                    lines.iter().any(|line| {
                        line.contains("%posmask = arith.constant")
                            && line.contains(&format!("dense<{}>", length - 1))
                    }),
                    "`{name}` holds no constant wide enough to count the positions of \
                     {length} keys:\n{text}",
                );
                // The mask belongs to the move alone. The keys leave through their own
                // array by a route that never reads a masked word, so the one mask cannot be
                // the mask of the keys read as a move that forgot its own.
                for line in lines
                    .iter()
                    .filter(|line| line.contains("vector.store") && line.contains("%values"))
                {
                    assert!(
                        !line.contains("%low"),
                        "`{name}` stores its keys out of a position the mask took, which \
                         leaves the move with no mask of its own: {line}",
                    );
                }
            }
        }
        assert!(
            listings > 0,
            "the stable key-value family stands at no feature set, so the check of its mask \
             read no listing",
        );
    }

    /// The list of the stable key-value family holds one line per pair and count, naming
    /// both methods of the pair, its two types, the count of its arrays and the CPU feature
    /// sets that build it. The stability checks (`crates/sort-functions/sortnet-mlir/tests/kvs.rs`) make one
    /// test per line and hand the same input to both methods of a line, so a line that
    /// names a pair twice, or a pair the family holds not at all, is a function read twice
    /// over or read by nothing.
    #[test]
    fn the_stable_key_value_list_holds_both_orders_of_every_pair_and_count_once() {
        let family = fixtures::stable_key_values();
        let text = kvs_functions_rs(family);
        let lines: Vec<&str> = text
            .lines()
            .filter(|line| line.trim_start().starts_with("sort_kvs_"))
            .collect();
        let pairs = family
            .iter()
            .filter(|function| function.order == Order::Ascending)
            .count();
        assert_eq!(
            lines.len(),
            pairs,
            "the list of the stable key-value family holds {} lines for {} pairs and counts",
            lines.len(),
            pairs,
        );
        for function in family
            .iter()
            .filter(|function| function.order == Order::Ascending)
        {
            let twin = family
                .iter()
                .find(|other| {
                    other.order == Order::Descending
                        && other.element == function.element
                        && other.carried() == function.carried()
                        && other.length() == function.length()
                })
                .expect("the family builds both orders of every function");
            let (key, carried) = kv_types(function);
            let feature_sets = function.feature_set_names().collect::<Vec<_>>().join(", ");
            let line = format!(
                "    {}, {}, {key}, {carried}, {}, [{feature_sets}];",
                function.method,
                twin.method,
                function.length(),
            );
            assert_eq!(
                lines.iter().filter(|held| **held == line.as_str()).count(),
                1,
                "{}: the line of its pair and count is not the one line the list holds:\n{text}",
                function.symbol,
            );
        }
    }
}
