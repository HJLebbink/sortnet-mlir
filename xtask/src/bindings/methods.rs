//! The declarations of the listings of one CPU feature set and the methods of the
//! capability token that call the listings, family by family and form by form, with the
//! drop-in entry points of design decision D21. The module `bindings` writes the head of
//! each file and picks the emitter of each family.

use super::*;

/// `emitters` returns the text one function adds to the `extern` block and to the
/// `impl` block of the file of `feature_set`: the declarations of the listings it calls
/// and the methods of the capability token that call them. The family is asked once for
/// the pair, and [`kept_forms`] decides which of its shapes reach the file, so the two
/// halves always name the same shapes.
pub(super) fn emitters(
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
                    function.element().rust_type()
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
                    ty = function.element().rust_type(),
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
                    function.element().rust_type()
                ),
                multi_methods(function, feature_set),
            )
        };
        let _ = writeln!(declaration, "{declared}");
        method.push_str(&called);
    }
    if forms.contains(&Form::Parts) {
        let (declared, called) = parts_binding(function, feature_set);
        let _ = writeln!(declaration, "{declared}");
        method.push_str(&called);
    }
    if forms.contains(&Form::Pointer) && function.family() == Kind::KeyValue {
        let _ = writeln!(declaration, "{}", kv_ptr_declaration(function, feature_set));
        method.push_str(&kv_ptr_method(function, feature_set));
    }
    (declaration, method)
}

/// `parts_binding` returns the declaration of the parts listing of `function` at `feature_set`
/// and the method that calls the listing, before rustfmt. The method takes the two parts of
/// every array as two arrays, so the types state the whole contract of the listing (design
/// decision D21).
fn parts_binding(function: &Function, feature_set: &'static FeatureSet) -> (String, String) {
    let (front, last) = function.front().expect("the function has the parts form");
    let arrays: Vec<(&str, &str)> = match function.carried() {
        None => vec![("values", function.element().rust_type())],
        Some(carried) => vec![
            ("keys", function.element().rust_type()),
            ("carried", carried.rust_type()),
        ],
    };
    let list = |part: fn(&str, &str) -> String| -> String {
        let parts: Vec<String> = arrays.iter().map(|(name, ty)| part(name, ty)).collect();
        parts.join(", ")
    };
    let link = listing_link(function, Form::Parts, feature_set);
    let declared = format!(
        "fn {link}({});",
        list(|name, ty| format!("{name}_front: *mut {ty}, {name}_last: *mut {ty}")),
    );
    let takes: Vec<String> = arrays
        .iter()
        .map(|(name, ty)| format!("{name}: (&mut [{ty}; {front}], &mut [{ty}; {last}])"))
        .collect();
    let what = match function.carried() {
        None => "the values",
        Some(_) => "the keys, and moves the values of `carried` with the keys,",
    };
    let called = format!(
        "/// `{method}` sorts {what} in {order} order. The first {front} and the last\n\
         /// {last} of {length} stand in two arrays.\n\
         #[inline]\n\
         pub fn {method}(self, {takes}) {{\n\
         // SAFETY: the arrays hold the values that the listing reads and writes.\n\
         // {safety}\n\
         unsafe {{ {link}({gives}) }}\n\
         }}\n",
        method = function.parts_method(),
        order = function.order.word(),
        length = function.length(),
        takes = takes.join(", "),
        safety = safety_tail(function, Form::Parts, feature_set),
        gives = list(|name, _| format!("{name}.0.as_mut_ptr(), {name}.1.as_mut_ptr()")),
    );
    (declared, called)
}

/// `topk_declaration` returns the extern declaration of the listing of a top-k
/// function: it reads the array of its caller and writes the values it keeps to
/// the array of their own the caller gives (design decision D24).
fn topk_declaration(function: &Function, feature_set: &'static FeatureSet) -> String {
    let ty = function.element().rust_type();
    format!(
        "fn {}(values: *const {ty}, out: *mut {ty});",
        listing_link(function, Form::Aligned, feature_set),
    )
}

/// `kept_count` returns the count of values a top-k function hands back its caller.
/// The catalog sizes that count when it builds the function, and every method of the
/// family writes exactly that many values to the answer array of the caller.
pub(super) fn kept_count(function: &Function) -> u16 {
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
    let ty = function.element().rust_type();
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
    let ty = function.element().rust_type();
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
    let ty = function.element().rust_type();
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
    let ty = function.element().rust_type();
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
    let ty = function.element().rust_type();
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
    let ty = function.element().rust_type();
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
    let length = function.length();
    // A merge reads two arrays of half its length (`catalog::ListingKind::length`).
    let half = length / 2;
    let ty = function.element().rust_type();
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
pub(super) fn kv_types(function: &Function) -> (&'static str, &'static str) {
    let carried = function
        .carried()
        .expect("a key-value function names the type of its carried values");
    (function.element().rust_type(), carried.rust_type())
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
pub(super) fn kept_forms(
    function: &Function,
    feature_set: &'static FeatureSet,
    scope: Scope,
) -> Vec<Form> {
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
pub(super) fn drop_in_module(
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
            function.element().rust_type()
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
            ty = function.element().rust_type(),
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
pub(super) fn drop_in_kept(
    function: &Function,
    feature_set: &'static FeatureSet,
    scope: Scope,
) -> bool {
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
    !bytes(function.element()).is_multiple_of(ARRAY_BYTES)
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
    let ty = function.element().rust_type();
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
