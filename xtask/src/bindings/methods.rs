//! The declarations of the listings of one CPU feature set and the methods of the
//! capability token that call the listings, family by family and form by form, with the
//! drop-in entry points of design decision D21. The module `bindings` writes the head of
//! each file and picks the emitter of each family.

use super::*;

/// `emitters` returns the text one function adds to the `extern` block and to the
/// `impl` block of the file of `feature_set`: the declarations of the listings the function
/// calls and the methods of the capability token that call the listings. One walk over
/// [`kept_forms`] writes both texts, so the two texts always name equal forms. Every form
/// is declared under the name of the listing that the method calls, which is the listing of
/// `feature_set` except at the SVE2 feature set.
pub(super) fn emitters(
    function: &Function,
    feature_set: &'static FeatureSet,
    scope: Scope,
) -> (String, String) {
    let mut forms = kept_forms(function, feature_set, scope);
    // The files hold the multi form in front of the pointer and the parts form, and behind
    // the pointer form in the top-k family.
    if function.family() != Kind::TopK {
        forms.sort_by_key(|form| matches!(form, Form::Pointer | Form::Parts));
    }
    let (mut declarations, mut methods) = (String::new(), String::new());
    for form in forms {
        let names = Names::of(function, form, feature_set);
        let (arguments, method) = match (function.family(), form) {
            (Kind::Sort, Form::Aligned) => sort_method(&names),
            (Kind::Sort, Form::Multi) => multi_methods(function, &names),
            // The module of [`drop_in_module`] declares the masked listing of a plain sort.
            (Kind::Sort, Form::Pointer) => continue,
            (Kind::Sort | Kind::KeyValue, Form::Parts) => parts_method(function, &names),
            (Kind::TopK, Form::Aligned) => topk_method(function, &names),
            (Kind::TopK, Form::Pointer) => topk_pointer_method(function, &names),
            (Kind::TopK, Form::Multi) => topk_multi_methods(function, &names),
            (Kind::KeyValue | Kind::StableKeyValue, Form::Aligned) => kv_method(function, &names),
            (Kind::KeyValue, Form::Pointer) => kv_ptr_method(&names),
            (Kind::KeyValue, Form::Multi) => kv_multi_methods(function, &names),
            (Kind::TopKKeyValue, Form::Aligned) => topk_kv_method(function, &names),
            (Kind::Merge, Form::Aligned) => merge_method(&names),
            (Kind::TopK, Form::Parts)
            | (
                Kind::StableKeyValue | Kind::TopKKeyValue | Kind::Merge,
                Form::Pointer | Form::Multi | Form::Parts,
            )
            | (Kind::GpuSort, _) => {
                unreachable!("{}: no CPU listing has the {form:?} form", function.symbol)
            }
        };
        // Writing to a String cannot fail.
        let _ = writeln!(declarations, "fn {}({arguments});", names.link);
        methods.push_str(&method);
    }
    (declarations, methods)
}

/// `Names` holds the words that the text of every method takes from the function, the form
/// and the CPU feature set of the method. Each function below returns the arguments of the
/// `extern` declaration of the listing and the text of the methods, before rustfmt.
struct Names {
    /// The Rust method of the form ([`Function::form_method`]).
    method: String,
    /// The name of the listing that the method calls ([`listing_link`]).
    link: String,
    /// The closing sentences of the `// SAFETY:` comment ([`safety_tail`]).
    safety: String,
    /// The count of values of one array.
    length: u16,
    /// The Rust type of a value, which is the type of a key where the function carries values.
    ty: &'static str,
    /// The Rust type of a carried value, and an empty text for a function without one.
    carried: &'static str,
    /// The order of the sorted values, in one word.
    order: &'static str,
}

impl Names {
    fn of(function: &Function, form: Form, feature_set: &FeatureSet) -> Names {
        Names {
            method: function.form_method(form),
            link: listing_link(function, form, feature_set),
            safety: safety_tail(function, form, feature_set),
            length: function.length(),
            ty: function.element().rust_type(),
            carried: function.carried().map_or("", Element::rust_type),
            order: function.order.word(),
        }
    }

    /// `proof` returns the `// SAFETY:` comment above the block that calls the listing.
    /// `facts` is the one sentence, without the full stop, that names the facts about the
    /// slices and the strides of the caller that make the call sound
    /// (`docs/design-rules.md` rule 10).
    fn proof(&self, facts: &str) -> String {
        format!(
            "{}\n// {}",
            comment(&format!("SAFETY: {facts}.")),
            self.safety
        )
    }
}

/// `sort_method` returns the method that sorts one aligned array.
fn sort_method(names: &Names) -> (String, String) {
    let Names {
        method,
        link,
        safety,
        length,
        ty,
        order,
        ..
    } = names;
    let text = format!(
        "/// `{method}` sorts {length} `{ty}` values in place, in {order} order.\n\
         #[inline]\n\
         pub fn {method}(self, values: &mut Aligned<[{ty}; {length}]>) {{\n\
         // SAFETY: the array holds {length} values at a 64-byte boundary.\n\
         // {safety}\n\
         unsafe {{ {link}(values.0.as_mut_ptr()) }}\n\
         }}\n"
    );
    (format!("values: *mut {ty}"), text)
}

/// `parts_method` returns the method that calls the parts listing. The method takes the two
/// parts of every array as two arrays, so the types state the whole contract of the listing
/// (design decision D21).
fn parts_method(function: &Function, names: &Names) -> (String, String) {
    let Names {
        method,
        link,
        safety,
        length,
        ty,
        carried,
        order,
    } = names;
    let (front, last) = function.front().expect("the function has the parts form");
    let (arrays, what) = match function.carried() {
        None => (vec![("values", ty)], "the values"),
        Some(_) => (
            vec![("keys", ty), ("carried", carried)],
            "the keys, and moves the values of `carried` with the keys,",
        ),
    };
    let list = |part: &dyn Fn(&str, &str) -> String| -> String {
        let parts: Vec<String> = arrays.iter().map(|(name, ty)| part(name, ty)).collect();
        parts.join(", ")
    };
    let takes = list(&|name, ty| format!("{name}: (&mut [{ty}; {front}], &mut [{ty}; {last}])"));
    let gives = list(&|name, _| format!("{name}.0.as_mut_ptr(), {name}.1.as_mut_ptr()"));
    let text = format!(
        "/// `{method}` sorts {what} in {order} order. The first {front} and the last\n\
         /// {last} of {length} stand in two arrays.\n\
         #[inline]\n\
         pub fn {method}(self, {takes}) {{\n\
         // SAFETY: the arrays hold the values that the listing reads and writes.\n\
         // {safety}\n\
         unsafe {{ {link}({gives}) }}\n\
         }}\n"
    );
    let arguments = list(&|name, ty| format!("{name}_front: *mut {ty}, {name}_last: *mut {ty}"));
    (arguments, text)
}

/// `kept_count` returns the count of values that a top-k function answers with, which is
/// the length of the answer array of every method of the family.
pub(super) fn kept_count(function: &Function) -> u16 {
    function.k().expect("a top-k function names a k")
}

/// `topk_method` returns the method of a top-k function. The method takes the array
/// read-only and writes the values the network keeps into an array of the caller, whose
/// length the type of the method fixes: a listing writes exactly those values and no other
/// position of memory (design decision D24). The order of the function says whether the
/// kept values are the `k` largest or the `k` smallest values of the array.
fn topk_method(function: &Function, names: &Names) -> (String, String) {
    let Names {
        method,
        link,
        safety,
        length,
        ty,
        ..
    } = names;
    let (kept, which) = (kept_count(function), function.order.topk_word());
    let text = format!(
        "/// `{method}` writes the {kept} {which} of `values` into `out`, in any order.\n\
         #[inline]\n\
         pub fn {method}(self, values: &Aligned<[{ty}; {length}]>, out: &mut [{ty}; {kept}]) {{\n\
         // SAFETY: the array holds {length} values at a 64-byte boundary, which the\n\
         // listing reads and writes nothing into, and `out` holds the {kept} values\n\
         // the listing writes to them.\n\
         // {safety}\n\
         unsafe {{ {link}(values.0.as_ptr(), out.as_mut_ptr()) }}\n\
         }}\n"
    );
    (format!("values: *const {ty}, out: *mut {ty}"), text)
}

/// `topk_pointer_method` returns the method of the pointer form of a top-k function. The
/// caller names the count of the values, up to the length the listing was built for. The
/// listing reads exactly that many values under a mask, so the listing reads no byte beside
/// the values of the caller and needs no aligned copy of the values. The lanes behind the
/// mask hold the value that sorts last and never enter the answer (design decisions D4, D21
/// and D24). Neither array needs a 64-byte boundary.
fn topk_pointer_method(function: &Function, names: &Names) -> (String, String) {
    let Names {
        method,
        link,
        safety,
        length,
        ty,
        ..
    } = names;
    let (kept, which) = (kept_count(function), function.order.topk_word());
    let text = format!(
        "/// `{method}` writes the {kept} {which} of the first `length` values of\n\
         /// `values` into `out`, in any order. `values` holds at most {length} values,\n\
         /// the length the listing was built for, and the listing reads no byte beside\n\
         /// the `length` it is given.\n\
         #[inline]\n\
         pub fn {method}(self, values: &[{ty}], out: &mut [{ty}; {kept}]) {{\n\
         // The listing holds a network over {length} values and reads its array under\n\
         // a mask of the count: a longer slice would leave the network with too few\n\
         // values to answer from, and no read of the listing reaches that far anyway.\n\
         assert!(\n\
             values.len() <= {length},\n\
             \"`{method}` takes at most {length} values, and the caller gave {{}}\",\n\
             values.len(),\n\
         );\n\
         // SAFETY: the slice holds at least `length` values, which are the only ones\n\
         // the listing reads, and `out` holds the {kept} values the listing writes.\n\
         // {safety}\n\
         unsafe {{\n\
         \x20   {link}(values.as_ptr(), values.len(), out.as_mut_ptr());\n\
         }}\n\
         }}\n"
    );
    let arguments = format!("values: *const {ty}, length: usize, out: *mut {ty}");
    (arguments, text)
}

/// `stride_expr` returns the line of the aligned multi form that names `binding` the
/// distance between two arrays: the compiler pads an aligned array to the next
/// multiple of 64 bytes, so one array can start further than `length` values past the
/// last. The form belongs to design decision D17.
fn stride_expr(binding: &str, ty: &str, length: u16) -> String {
    format!(
        "let {binding} =\n    std::mem::size_of::<Aligned<[{ty}; {length}]>>() / \
         std::mem::size_of::<{ty}>();"
    )
}

/// `count_expr` returns the line of the strided multi form that names `binding` how
/// many arrays of `count` values stand a whole `stride` inside `slice`, which is every
/// array whose values all lie inside the slice of the caller (design decision D17).
fn count_expr(binding: &str, slice: &str, count: u16, stride: &str) -> String {
    format!(
        "let {binding} = if {slice}.len() < {count} {{\n0\n}} else {{\n1 + \
         ({slice}.len() - {count}) / {stride}\n}};"
    )
}

/// `comment` returns `prose` as comment lines. The caller breaks the lines of the prose,
/// because only the caller knows the indent at which rustfmt leaves the comment.
fn comment(prose: &str) -> String {
    format!("// {prose}").replace('\n', "\n// ")
}

/// `stride_comment` returns the comment above the count of arrays of the strided form.
/// `inside` names the slices that hold all values of an array; the answers of a top-k
/// function stand at a second stride beside the arrays (design decision D17).
fn stride_comment(inside: &str) -> String {
    comment(&format!(
        "An array starts at 0, at `stride`, at twice `stride`, and on, {inside}"
    ))
}

/// `padded_stride_comment` returns the comment above the `stride` of the aligned form.
/// `both` is the words that say what the two strides of a key-value function differ by, and
/// nothing for a function that sorts one kind of array.
fn padded_stride_comment(length: u16, both: &str) -> String {
    comment(&format!(
        "The compiler pads an aligned array to the next multiple of 64 bytes, so one\narray can \
         start further than {length} values past the last{both}."
    ))
}

/// `stride_check` returns the check of a strided method that refuses a stride with no
/// room for an array, because two arrays at a shorter stride would share a value.
/// `stride` is the name of the stride, `count` the values an array holds, `subject`
/// what stands at that stride, and `unit` what the values of that subject are called.
fn stride_check(stride: &str, count: u16, subject: &str, unit: &str) -> String {
    format!(
        "assert!(\n    {stride} >= {count},\n    \"a stride of {{{stride}}} values has no room for \
         {subject} of {count} {unit}\"\n);"
    )
}

/// `answer_count_check` returns the check of a top-k multi method that the caller hands over
/// one answer per array, which the type of the two slices cannot say. `method` is the name
/// that the message of the check gives the method.
fn answer_count_check(method: &str) -> String {
    format!(
        "assert!(\n    values.len() == out.len(),\n    \"`{method}` writes one answer per array, \
         and the caller gave {{}} arrays and {{}} answers\",\n    values.len(),\n    out.len(),\n);"
    )
}

/// The check of a key-value method that the two slices hold an equal count of values or
/// arrays: a carried value moves with the key beside the value, so a method that takes an
/// uneven pair of slices would sort a key without a value.
const PAIRS_CHECK: &str = "assert_eq!(keys.len(), carried.len(), \"a carried value moves with the \
                           key beside it, so the two slices hold the same count of pairs\");";

/// `topk_multi_methods` returns the three methods of the multi form of a top-k function: the
/// arrays back to back, one aligned array each, and a stride of the caller, the last with
/// the answers at a second stride of the caller. The listing reads and writes exactly the
/// values of each array, so no array needs an aligned copy (design decisions D17 and D24).
fn topk_multi_methods(function: &Function, names: &Names) -> (String, String) {
    let Names {
        link, length, ty, ..
    } = names;
    let length = *length;
    let (kept, which) = (kept_count(function), function.order.topk_word());
    let [back_to_back, aligned, strided] = function.multi_methods();
    // The three layouts differ in the count of the arrays and in the two distances alone.
    let call = |stride: &str| {
        format!(
            "unsafe {{\n{link}(values.as_ptr().cast(), values.len(), {stride}, \
             out.as_mut_ptr().cast(), {kept});\n}}"
        )
    };
    let (back_call, aligned_call) = (call(&length.to_string()), call("stride"));
    let stride_line = stride_expr("stride", ty, length);
    let arrays = count_expr("arrays", "values", length, "stride");
    let answers = count_expr("answers", "out", kept, "out_stride");
    let answers_check = answer_count_check(&function.method);
    let aligned_answers_check = answer_count_check(&aligned);
    let padding_comment = padded_stride_comment(length, "");
    let back_proof = names.proof(&format!(
        "the arrays of `values` sit back to back, so each next array\nstarts {length} values past \
         the last, and the answers of `out` sit back to\nback at {kept} values each"
    ));
    let aligned_proof = names.proof(&format!(
        "the array of an `Aligned` sits at the start of it, so each next\narray starts `stride` \
         values past the last, and the answers of `out` sit\nback to back at {kept} values each"
    ));
    let strided_proof = names.proof(&format!(
        "the arrays of `values` stand `stride` values apart and each of them\nholds {length} \
         values, and the answers of `out` stand `out_stride` values\napart and each of them holds \
         {kept} values, for the `count` of them both\nspans"
    ));
    let stride_ok = stride_check("stride", length, "an array", "values");
    let out_stride_ok = stride_check("out_stride", kept, "an answer", "values");
    let starts = stride_comment(
        "as long as all\nits values lie inside the caller's slice, and an answer beside it as \
         long\nas all its values lie inside the answer slice.",
    );
    let text = format!(
        "/// `{back_to_back}` writes the {kept} {which} of every array of `values`, each\n\
         /// of {length} `{ty}` values, into the answer of its own in `out`. The arrays\n\
         /// follow one another in memory, and so do their answers.\n\
         #[inline]\n\
         pub fn {back_to_back}(self, values: &[[{ty}; {length}]], out: &mut [[{ty}; {kept}]]) \
         {{\n\
         // One answer per array: a slice of answers shorter than the arrays would\n\
         // leave an answer unwritten, and a longer one would stand beside the multi.\n\
         {answers_check}\n\
         {back_proof}\n\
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
         {aligned_proof}\n\
         {aligned_call}\n\
         }}\n\
         \n\
         /// `{strided}` writes the {kept} {which} of the {length} `{ty}` values that\n\
         /// start at every multiple of `stride`, into the answer of its own in the\n\
         /// values that start at every multiple of `out_stride`. It panics when a\n\
         /// stride is shorter than the arrays it stands between, because two of them\n\
         /// would then share a value.\n\
         #[inline]\n\
         pub fn {strided}(self, values: &[{ty}], stride: usize, out: &mut [{ty}], \
         out_stride: usize) {{\n\
         {stride_ok}\n\
         {out_stride_ok}\n\
         {starts}\n\
         {arrays}\n\
         {answers}\n\
         let count = arrays.min(answers);\n\
         if count == 0 {{\n\
         return;\n\
         }}\n\
         {strided_proof}\n\
         unsafe {{\n\
         {link}(values.as_ptr(), count, stride, out.as_mut_ptr(), out_stride);\n\
         }}\n\
         }}\n",
    );
    let arguments = format!(
        "values: *const {ty}, count: usize, stride: usize, out: *mut {ty}, out_stride: usize"
    );
    (arguments, text)
}

/// `topk_kv_method` returns the method of a top-k function that carries values. The method
/// takes the array of keys and the array beside the keys read-only, and writes the `k` keys
/// of one end of the order into an array of the caller, beside the values that entered at
/// the positions of the keys (design decisions D24 and D18).
fn topk_kv_method(function: &Function, names: &Names) -> (String, String) {
    let Names {
        method,
        link,
        safety,
        length,
        ty,
        carried,
        ..
    } = names;
    let (kept, which) = (kept_count(function), function.order.topk_word());
    let text = format!(
        "/// `{method}` writes the {kept} {which} of `keys` into `out`, in any order, beside\n\
         /// the {kept} `{carried}` values that entered beside those keys in `values`. A value\n\
         /// leaves with the key that entered beside it, and the sort is not stable: two equal\n\
         /// keys may answer with either of their values.\n\
         #[inline]\n\
         pub fn {method}(self, keys: &Aligned<[{ty}; {length}]>, values: \
         &Aligned<[{carried}; {length}]>, out: &mut [{ty}; {kept}], out_carried: &mut \
         [{carried}; {kept}]) {{\n\
         // SAFETY: each input array holds {length} values at a 64-byte boundary, which the\n\
         // listing reads and writes nothing into, and each answer array holds the {kept}\n\
         // values the listing writes to them.\n\
         // {safety}\n\
         unsafe {{ {link}(keys.0.as_ptr(), values.0.as_ptr(), out.as_mut_ptr(), \
         out_carried.as_mut_ptr()) }}\n\
         }}\n"
    );
    let arguments = format!(
        "keys: *const {ty}, values: *const {carried}, out: *mut {ty}, out_carried: *mut {carried}"
    );
    (arguments, text)
}

/// `merge_method` returns the method of a merge function. The method reads two arrays of
/// half the length each, sorted in the order of the function, and writes the merged values
/// to an array of the caller. The types of the three arrays guarantee the 64-byte boundary.
fn merge_method(names: &Names) -> (String, String) {
    let Names {
        method,
        link,
        safety,
        length,
        ty,
        order,
        ..
    } = names;
    let half = length / 2;
    let text = format!(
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
         }}\n"
    );
    (
        format!("first: *const {ty}, second: *const {ty}, out: *mut {ty}"),
        text,
    )
}

/// `kv_method` returns the method of a key-value function (design decision D18). The method
/// sorts `keys` and moves the values of the second array with the keys. The plain sort is not
/// stable: a network compares positions far apart, so two equal keys may leave with their
/// values swapped. The stable sort packs the key and the position of every pair into one
/// wider word, which ranks a tie by the position, so two equal keys leave with their values
/// in the order the values entered in.
fn kv_method(function: &Function, names: &Names) -> (String, String) {
    let Names {
        method,
        link,
        safety,
        length,
        ty,
        carried,
        ..
    } = names;
    // The plain name of a pair and a count is the ascending sort, so only a descending sort
    // has an order to name. A descending stable sort ranks the larger word first and breaks
    // a tie back to front, and the promise of the family is equal at both ends of the order.
    let (order, twin) = match function.order {
        Order::Ascending => ("", "."),
        Order::Descending => (
            "in descending order, ",
            ", the way the ascending function of the same pair leaves them.",
        ),
    };
    let (array, promise) = if function.family() == Kind::StableKeyValue {
        let tie = "Two equal keys leave with their values in the order they entered in";
        (
            "values",
            format!("to the positions their keys take. {tie}{twin}"),
        )
    } else {
        let promise = "exactly as the keys move, so that a value\n\
                       /// leaves beside the key that entered beside it. The sort is not stable: two\n\
                       /// equal keys may leave with their values swapped.";
        ("carried", promise.to_string())
    };
    let text = format!(
        "/// `{method}` sorts {length} `{ty}` keys in place, {order}and moves the {length}\n\
         /// `{carried}` values of `{array}` {promise}\n\
         #[inline]\n\
         pub fn {method}(self, keys: &mut Aligned<[{ty}; {length}]>, {array}: &mut \
         Aligned<[{carried}; {length}]>) {{\n\
         // SAFETY: each array holds {length} values at a 64-byte boundary, which the\n\
         // listing reads and writes, and nothing beside them.\n\
         // {safety}\n\
         unsafe {{ {link}(keys.0.as_mut_ptr(), {array}.0.as_mut_ptr()) }}\n\
         }}\n"
    );
    (format!("keys: *mut {ty}, {array}: *mut {carried}"), text)
}

/// `kv_ptr_method` returns the method of the pointer form of a key-value function. The
/// method takes the two slices of one pair and sorts the keys with the values beside the
/// keys, and reads and writes exactly the places the caller owns (design decisions D4, D18
/// and D21).
fn kv_ptr_method(names: &Names) -> (String, String) {
    let Names {
        method,
        link,
        safety,
        length,
        ty,
        carried,
        order,
    } = names;
    let text = format!(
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
         pub fn {method}(self, keys: &mut [{ty}], carried: &mut [{carried}]) {{\n\
         {PAIRS_CHECK}\n\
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
    );
    (
        format!("keys: *mut {ty}, carried: *mut {carried}, length: usize"),
        text,
    )
}

/// `kv_multi_methods` returns the three multi methods of a key-value function. As the three
/// of a value sort, all three call the one multi listing, here with the pointer of the first
/// array of each kind, the count of pairs, and two strides, because a key and a carried value
/// need not have one width (design decisions D17 and D18).
///
/// The two methods that sort the storage of the caller keep the last pair of arrays away
/// from a listing that reads beside an array: the listing sorts the pairs before the last
/// pair, and the last pair goes to the array method on copies in `Aligned` objects, whose
/// padding holds the bytes such a load reads. The aligned method needs no copy, because
/// every array sits in a separate object already.
fn kv_multi_methods(function: &Function, names: &Names) -> (String, String) {
    let Names {
        link,
        length,
        ty,
        carried,
        order,
        ..
    } = names;
    let length = *length;
    let [back_to_back, aligned, strided] = function.multi_methods();
    let array = &function.method;
    let stride_line = stride_expr("stride", ty, length);
    let carried_stride_line = stride_expr("carried_stride", carried, length);
    let count_line = count_expr("count", "keys", length, "stride");
    let padding_comment = padded_stride_comment(
        length,
        ", and the two kinds\ndiffer by the width of their values",
    );
    let starts = stride_comment("as long as\nall its values lie inside the slice of keys.");
    let stride_ok = stride_check("stride", length, "an array", "keys");
    let carried_stride_ok = stride_check("carried_stride", length, "an array", "values");
    let back_proof = names.proof(&format!(
        "the arrays of each slice sit back to back, so each next array\nstarts {length} values \
         past the last; the two slices hold the same count\nof arrays of {length} values each, \
         which the check above settles"
    ));
    let aligned_proof = names.proof(&format!(
        "the array of an `Aligned` sits at the start of it, so every array of\neither slice starts \
         its `stride` values past the last and holds {length}\nvalues. The padding that follows an \
         array is part of its own object, which is\nwhere a load of a whole block reaches beside \
         an array"
    ));
    // `head` splits the last pair of arrays off, and `tail` sorts that pair through the array
    // method. The arrays that the listing sorts carry the prefix `part` in their names.
    let past = reads_past_its_array(function);
    let (part, count, end) = if past {
        ("head_", "count - 1", ";")
    } else {
        ("", "count", "")
    };
    let strided_proof = names.proof(&if past {
        format!(
            "every array of either head starts at its `stride` multiple inside\nits slice and \
             keeps all {length} of its values inside it"
        )
    } else {
        format!(
            "every array counted of either slice starts at its `stride` multiple\ninside it and \
             keeps all {length} of its values inside it, which the checks\nabove settle for the \
             carried slice too"
        )
    });
    let [head, tail, strided_head, strided_tail] = if past {
        [
            "// A listing loads an array in whole 64-byte blocks, so the last array of a\n\
             // slice would be read past its end, where the caller's slice holds nothing.\n\
             // The listing sorts the arrays before the last one of either kind, and the\n\
             // last of both goes through the array form on copies, whose padding is part\n\
             // of the very object the load reads.\n\
             let (Some((last_keys, head_keys)), Some((last_carried, head_carried))) =\n\
             \x20   (keys.split_last_mut(), carried.split_last_mut())\n\
             else {\n\
             return;\n\
             };\n"
                .to_string(),
            format!(
                "let mut keys_copy = Aligned(*last_keys);\n\
                 let mut carried_copy = Aligned(*last_carried);\n\
                 self.{array}(&mut keys_copy, &mut carried_copy);\n\
                 *last_keys = keys_copy.0;\n\
                 *last_carried = carried_copy.0;\n"
            ),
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
             \x20   carried.split_at_mut((count - 1) * carried_stride);\n"
                .to_string(),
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
        ]
    } else {
        Default::default()
    };
    let text = format!(
        "\n/// `{back_to_back}` sorts every array of `keys` and the array of `carried`\n\
         /// beside it, each of {length} values, in place, in {order} order. The arrays\n\
         /// of each kind follow one another in memory.\n\
         #[inline]\n\
         pub fn {back_to_back}(self, keys: &mut [[{ty}; {length}]], carried: &mut \
         [[{carried}; {length}]]) {{\n\
         {PAIRS_CHECK}\n\
         {head}{back_proof}\n\
         unsafe {{ {link}({part}keys.as_mut_ptr().cast(), {part}carried.as_mut_ptr().cast(), \
         {part}keys.len(), {length}, {length}) }}{end}\n\
         {tail}}}\n\
         \n/// `{aligned}` sorts every array of `keys` and the array of `carried` beside\n\
         /// it, each of {length} values, in place, in {order} order. Every array starts at\n\
         /// a 64-byte boundary.\n\
         #[inline]\n\
         pub fn {aligned}(self, keys: &mut [Aligned<[{ty}; {length}]>], carried: &mut \
         [Aligned<[{carried}; {length}]>]) {{\n\
         {PAIRS_CHECK}\n\
         {padding_comment}\n\
         {stride_line}\n\
         {carried_stride_line}\n\
         {aligned_proof}\n\
         unsafe {{ {link}(keys.as_mut_ptr().cast(), carried.as_mut_ptr().cast(), keys.len(), \
         stride, carried_stride) }}\n\
         }}\n\
         \n/// `{strided}` sorts the {length} `{ty}` keys that start at every multiple\n\
         /// of `stride`, beside the {length} `{carried}` values that start at every\n\
         /// multiple of `carried_stride`, in place, in {order} order. It panics when a\n\
         /// stride leaves no room for an array, or when the carried slice holds no room\n\
         /// for the arrays the keys count gives.\n\
         #[inline]\n\
         pub fn {strided}(self, keys: &mut [{ty}], carried: &mut [{carried}], \
         stride: usize, carried_stride: usize) {{\n\
         {stride_ok}\n\
         {carried_stride_ok}\n\
         {starts}\n\
         {count_line}\n\
         assert!(\n\
             count == 0 || carried.len() >= (count - 1) * carried_stride + {length},\n\
             \"the carried slice holds no room for {{count}} arrays at a stride of {{carried_stride}} values\"\n\
         );\n\
         {strided_head}{strided_proof}\n\
         unsafe {{ {link}({part}keys.as_mut_ptr(), {part}carried.as_mut_ptr(), {count}, stride, \
         carried_stride) }}{end}\n\
         {strided_tail}}}\n"
    );
    let arguments = format!(
        "keys: *mut {ty}, carried: *mut {carried}, count: usize, stride: usize, \
         carried_stride: usize"
    );
    (arguments, text)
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
    let mut forms = function.forms(feature_set);
    forms.retain(|form| scope.keeps(function, *form, feature_set));
    forms
}

/// `drop_in_module` returns the `drop-in` part of the bindings of `feature_set`, the one
/// feature set that has the drop-in form: the masked listing of every function and one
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
    let (token, title) = (feature_set.token, feature_set.title);
    let (mut declarations, mut methods) = (String::new(), String::new());
    for function in functions
        .iter()
        .filter(|function| drop_in_kept(function, scope))
    {
        let Names {
            method,
            link,
            length,
            ty,
            order,
            ..
        } = Names::of(function, Form::Pointer, feature_set);
        // Writing to a String cannot fail.
        let _ = writeln!(declarations, "fn {link}(values: *mut {ty}, length: usize);");
        let _ = writeln!(
            methods,
            "\n/// `{method}` sorts the values of `values` in place, in {order} order.\n\
             /// `values` holds at most {length} `{ty}` values; the caller of the drop-in\n\
             /// sort keeps its slice within the size of this listing, and the mask of the\n\
             /// length moves no value beyond it.\n\
             #[inline]\n\
             pub fn {method}(_cpu: {token}, values: &mut [{ty}]) {{\n\
             // SAFETY: the mask of the length reads and writes exactly the first\n\
             // `values.len()` places of the slice, which the caller of the drop-in sort\n\
             // keeps within the {length} values this listing sorts, and the token\n\
             // proves that the CPU has the {title} extensions the listing uses.\n\
             unsafe {{ {link}(values.as_mut_ptr(), values.len()) }}\n\
             }}"
        );
    }
    format!(
        "\n/// The drop-in entry points of design decision D21: one function per element\n\
         /// type, length and order, which sorts the values of a slice in place with the\n\
         /// masked listing of that length.\n\
         ///\n\
         /// The mask of the length reads and writes exactly the values of the slice, so\n\
         /// the caller has to keep the slice within the values the listing sorts.\n\
         {}#[doc(hidden)]\n\
         pub mod drop_in {{\n\
         use crate::{token};\n\n\
         {}{declarations}}}\n\
         {methods}}}\n",
        cfg_of(feature_set),
        extern_header(feature_set),
    )
}

/// `drop_in_kept` tells whether the masked drop-in listing of `function` stands in `scope`,
/// which is the one question the module of drop-in entry points and the dispatchers both
/// ask: the drop-in picker must name the size of the listing, and `scope` must hold the
/// listing (design decisions D21, D24 and D25).
pub(super) fn drop_in_kept(function: &Function, scope: Scope) -> bool {
    let listing = || catalog::ListingId::of_form(function, Form::Pointer, drop_in_feature_set());
    has_drop_in(function)
        && scope.plan().writes(&listing())
        && scope.keeps(function, Form::Pointer, drop_in_feature_set())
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
    [Some(function.element()), function.carried()]
        .into_iter()
        .flatten()
        .map(|element| usize::from(function.length() * (element.bits() / 8)))
        .any(|bytes| !bytes.is_multiple_of(ARRAY_BYTES))
}

/// `multi_methods` returns the three multi methods of a value sort. All three call the one
/// multi listing with the pointer of the first array, the count of arrays, and the distance
/// from one array to the next in values, which is the only thing the three layouts differ in
/// (design decision D17). The `Sve2` token of a function whose multi form has no SVE2 listing
/// calls the NEON multi listing (design decision D23).
///
/// The two methods that sort the storage of the caller keep the last array away from a
/// listing that reads beside an array: the listing sorts the arrays before the last array,
/// and the single-array method sorts the last array on a copy in an `Aligned` object, whose
/// padding holds the bytes such a load reads. The aligned method needs no copy, because
/// every array sits in a separate object already.
fn multi_methods(function: &Function, names: &Names) -> (String, String) {
    let Names {
        link,
        length,
        ty,
        order,
        ..
    } = names;
    let length = *length;
    let [back_to_back, aligned, strided] = function.multi_methods();
    let plain = &function.method;
    let stride_line = stride_expr("stride", ty, length);
    let count_line = count_expr("count", "values", length, "stride");
    // `head` splits the last array off, and `tail` sorts that array through the single-array
    // method. `arrays` names the arrays that the listing sorts.
    let past = reads_past_its_array(function);
    let (arrays, count) = if past {
        ("head", "count - 1")
    } else {
        ("values", "count")
    };
    let strided_proof = names.proof(&if past {
        format!(
            "every array of `head` starts at a multiple of `stride` inside the\nslice and keeps \
             all {length} of its values inside it"
        )
    } else {
        format!(
            "every array counted starts at a multiple of `stride` inside the slice\nand keeps all \
             {length} of its values inside it"
        )
    });
    let [head, tail, strided_head, strided_tail] = if past {
        [
            "// The listing loads an array in whole 64-byte blocks, so the last array of\n\
             // the slice would be read past its end, where the caller's slice holds\n\
             // nothing. The listing sorts the arrays before the last one; the last goes\n\
             // through the single-array form on a copy, whose padding is part of the very\n\
             // object the load reads.\n\
             let Some((last, head)) = values.split_last_mut() else {\n\
             return;\n\
             };\n"
                .to_string(),
            format!(
                "let mut copy = Aligned(*last);\n\
                 self.{plain}(&mut copy);\n\
                 *last = copy.0;\n"
            ),
            "if count == 0 {\n\
             return;\n\
             }\n\
             // The listing loads an array in whole 64-byte blocks, so the last array would\n\
             // be read past its end, where the slice holds nothing. The listing sorts the\n\
             // arrays before the last one; the last goes through the single-array form on a\n\
             // copy, whose padding is part of the very object the load reads.\n\
             let (head, last) = values.split_at_mut((count - 1) * stride);\n"
                .to_string(),
            format!(
                "let mut array = [last[0]; {length}];\n\
                 array.copy_from_slice(&last[..{length}]);\n\
                 let mut copy = Aligned(array);\n\
                 self.{plain}(&mut copy);\n\
                 last[..{length}].copy_from_slice(&copy.0);\n"
            ),
        ]
    } else {
        Default::default()
    };
    let back_proof = names.proof(&format!(
        "the arrays of `{arrays}` sit back to back, so each next array starts\n{length} values \
         past the last; every array holds {length} values"
    ));
    let padding_comment = padded_stride_comment(length, "");
    let aligned_proof = names.proof(&format!(
        "the array of an `Aligned` sits at the start of it, so every array of\n`values` starts \
         `stride` values past the last and holds {length} values. The\npadding that follows an \
         array is part of its own object, which is where a load\nof a whole block reaches beside \
         an array"
    ));
    let stride_ok = stride_check("stride", length, "an array", "values");
    let starts = stride_comment("as long as all\nits values lie inside the slice.");
    let text = format!(
        "\n/// `{back_to_back}` sorts every array of `values`, each of {length} `{ty}` values,\n\
         /// in place, in {order} order. The arrays follow one another in memory.\n\
         #[inline]\n\
         pub fn {back_to_back}(self, values: &mut [[{ty}; {length}]]) {{\n\
         {head}{back_proof}\n\
         unsafe {{ {link}({arrays}.as_mut_ptr().cast(), {arrays}.len(), {length}) }}\n\
         {tail}}}\n\
         \n/// `{aligned}` sorts every array of `values`, each of {length} `{ty}` values, in\n\
         /// place, in {order} order. Every array starts at a 64-byte boundary.\n\
         #[inline]\n\
         pub fn {aligned}(self, values: &mut [Aligned<[{ty}; {length}]>]) {{\n\
         {padding_comment}\n\
         {stride_line}\n\
         {aligned_proof}\n\
         unsafe {{ {link}(values.as_mut_ptr().cast(), values.len(), stride) }}\n\
         }}\n\
         \n/// `{strided}` sorts the {length} `{ty}` values that start at every multiple of\n\
         /// `stride` with room for all of them, in place, in {order} order. It panics when\n\
         /// `stride` is less than {length}, because two arrays would then share a value.\n\
         #[inline]\n\
         pub fn {strided}(self, values: &mut [{ty}], stride: usize) {{\n\
         {stride_ok}\n\
         {starts}\n\
         {count_line}\n\
         {strided_head}{strided_proof}\n\
         unsafe {{ {link}({arrays}.as_mut_ptr(), {count}, stride) }}\n\
         {strided_tail}}}\n"
    );
    (
        format!("values: *mut {ty}, count: usize, stride: usize"),
        text,
    )
}
