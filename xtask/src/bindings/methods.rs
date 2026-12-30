//! The declarations of the listings of one CPU feature set and the methods of the
//! capability token that call the listings, family by family and form by form, with the
//! drop-in entry points of design decision D21. The module `bindings` writes the head of
//! each file and picks the emitter of each family.

use sortnet_network::data::wrap;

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
            (Kind::KeyValue, Form::Pointer) => kv_ptr_method(&names, function.above()),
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
    /// `facts` holds the sentences, without the last full stop, that name the facts about the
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
/// length the type of the method fixes: a listing writes exactly the kept values and no
/// other position of memory (design decision D24). The order of the function says whether the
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
         // listing reads and writes nothing into, and `out` has room for the {kept}\n\
         // values that the listing writes.\n\
         // {safety}\n\
         unsafe {{ {link}(values.0.as_ptr(), out.as_mut_ptr()) }}\n\
         }}\n"
    );
    (format!("values: *const {ty}, out: *mut {ty}"), text)
}

/// `topk_pointer_method` returns the method of the pointer form of a top-k function. The
/// length of the slice is the count of the values, from the count of the answer up to the
/// length the listing was built for. The listing reads exactly that many values under a
/// mask, so the listing reads no byte beside the values of the caller and needs no aligned
/// copy of the values. The lanes behind the mask hold the value that sorts last and never
/// enter the answer (design decisions D4, D21 and D24). Neither array needs a 64-byte
/// boundary.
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
    let bounds = comment(&format!(
        "The listing holds a network over {length} values and reads the array under a mask of the \
         count. The mask reaches no more than {length} values. Fewer values than the answer holds \
         would leave the padding behind the mask in the answer."
    ));
    let text = format!(
        "/// `{method}` writes the {kept} {which} of `values` into `out`, in any order.\n\
         /// `values` holds at least {kept} values, the count of the answer, and at most\n\
         /// {length} values, the length the listing was built for. The method panics on any\n\
         /// other count, and the listing reads no byte outside `values`.\n\
         #[inline]\n\
         pub fn {method}(self, values: &[{ty}], out: &mut [{ty}; {kept}]) {{\n\
         {bounds}\n\
         assert!(\n\
             ({kept}..={length}).contains(&values.len()),\n\
             \"`{method}` takes {kept} to {length} values, and the caller gave {{}}\",\n\
             values.len(),\n\
         );\n\
         // SAFETY: the listing reads exactly the `values.len()` values of the slice, and\n\
         // `out` has room for the {kept} values that the listing writes.\n\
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

/// The greatest width of a comment behind the `// `: 100 columns without the indent of a
/// method body, where every comment of [`comment`] stands.
const COMMENT_WIDTH: usize = 100 - "        // ".len();

/// `comment` returns `prose` as the comment lines of a method body.
fn comment(prose: &str) -> String {
    format!("// {}", wrap(prose, COMMENT_WIDTH).join("\n// "))
}

/// `last_array_comment` returns the comment above the split of the last array from the
/// arrays that the listing sorts. `last` says where the last array goes (design decision D17).
fn last_array_comment(last: &str) -> String {
    comment(&format!(
        "The listing loads an array in whole 64-byte blocks, so a load of the last array would \
         pass the end of the slice. The listing sorts the arrays before the last one, and {last}, \
         whose padding is part of the very object the load reads."
    ))
}

/// `stride_comment` returns the comment above the count of arrays of the strided form.
/// `inside` names the slice that holds all values of an array (design decision D17).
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
        "The compiler pads an aligned array to the next multiple of 64 bytes, so one array can \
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

/// `room_check` returns the check of a strided method that `slice` has room for `count`
/// arrays of `length` values at a distance of `stride`. The message names the slice as
/// `subject` and the arrays as `unit`. No slice holds `usize::MAX` values, so the check
/// refuses a room past the range of `usize`.
fn room_check(
    slice: &str,
    count: &str,
    stride: &str,
    length: u16,
    subject: &str,
    unit: &str,
) -> String {
    format!(
        "assert!(\n    {count} == 0\n        || {slice}.len()\n            >= ({count} - \
         1).saturating_mul({stride}).saturating_add({length}),\n    \"{subject} holds no room for \
         {{{count}}} {unit} at a stride of {{{stride}}} values\"\n);"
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
const PAIRS_CHECK: &str = "assert_eq!(keys.len(), carried.len(), \"a carried value moves with a \
                           key, so the two slices hold the same count of pairs\");";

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
    let answers_ok = room_check(
        "out",
        "arrays",
        "out_stride",
        kept,
        "the answer slice",
        "answers",
    );
    let answers_check = answer_count_check(&back_to_back);
    let aligned_answers_check = answer_count_check(&aligned);
    let padding_comment = padded_stride_comment(length, "");
    let back_proof = names.proof(&format!(
        "the check above gives `out` one answer per array. The arrays of `values` sit back to \
         back, so each next array starts {length} values past the last, and the answers of `out` \
         sit back to back at {kept} values each"
    ));
    let aligned_proof = names.proof(&format!(
        "the check above gives `out` one answer per array. An `Aligned` starts with the array, so \
         each next array starts `stride` values past the last, and the answers of `out` sit back \
         to back at {kept} values each"
    ));
    let strided_proof = names.proof(&format!(
        "the arrays of `values` stand `stride` values apart, and each array holds {length} \
         values. The answers of `out` stand `out_stride` values apart, and each answer holds \
         {kept} values. The check above gives `out` room for every answer"
    ));
    let stride_ok = stride_check("stride", length, "an array", "values");
    let out_stride_ok = stride_check("out_stride", kept, "an answer", "values");
    let starts = stride_comment("as long as all values of the array lie inside `values`.");
    let text = format!(
        "/// `{back_to_back}` writes the {kept} {which} of array `n` of `values` into\n\
         /// array `n` of `out`, for every `n`. Each array of `values` holds {length} `{ty}`\n\
         /// values. The arrays follow one another in memory, and so do the answers.\n\
         #[inline]\n\
         pub fn {back_to_back}(self, values: &[[{ty}; {length}]], out: &mut [[{ty}; {kept}]]) \
         {{\n\
         // One answer per array: the listing writes an answer for every array, so the\n\
         // answers of a shorter `out` would land past the end of `out`, and a longer\n\
         // `out` would keep old values behind the answers.\n\
         {answers_check}\n\
         {back_proof}\n\
         {back_call}\n\
         }}\n\
         \n\
         /// `{aligned}` writes the {kept} {which} of array `n` of `values` into array `n`\n\
         /// of `out`, for every `n`. Each array of `values` holds {length} `{ty}` values and\n\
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
         /// start at `n * stride` into the {kept} values of `out` that start at\n\
         /// `n * out_stride`, for every array `n`. The method panics when `stride` is less\n\
         /// than {length} or `out_stride` is less than {kept}, because two arrays would then\n\
         /// share a value, and when `out` has no room for one answer per array.\n\
         #[inline]\n\
         pub fn {strided}(self, values: &[{ty}], stride: usize, out: &mut [{ty}], \
         out_stride: usize) {{\n\
         {stride_ok}\n\
         {out_stride_ok}\n\
         {starts}\n\
         {arrays}\n\
         {answers_ok}\n\
         if arrays == 0 {{\n\
         return;\n\
         }}\n\
         {strided_proof}\n\
         unsafe {{\n\
         {link}(values.as_ptr(), arrays, stride, out.as_mut_ptr(), out_stride);\n\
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
        "/// `{method}` writes the {kept} {which} of `keys` into `out`, in any order. Each\n\
         /// place of `out_carried` gets the `{carried}` value of `values` that entered beside\n\
         /// the key at that place of `out`. The method is not stable: of two equal keys, the\n\
         /// answer may hold either key with the value of that key.\n\
         #[inline]\n\
         pub fn {method}(self, keys: &Aligned<[{ty}; {length}]>, values: \
         &Aligned<[{carried}; {length}]>, out: &mut [{ty}; {kept}], out_carried: &mut \
         [{carried}; {kept}]) {{\n\
         // SAFETY: each input array holds {length} values at a 64-byte boundary, which the\n\
         // listing reads and writes nothing into, and each answer array has room for the\n\
         // {kept} values that the listing writes.\n\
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
         /// `second` into the {length} values of `out`, in {order} order. The caller hands\n\
         /// over `first` and `second` sorted in {order} order, and the method writes nothing\n\
         /// into either array. Either array may hold the smaller values. The merge is not\n\
         /// stable: two equal values may leave in either order. The type of each of the\n\
         /// three arrays promises a start at a 64-byte boundary.\n\
         #[inline]\n\
         pub fn {method}(self, first: &Aligned<[{ty}; {half}]>, second: &Aligned<[{ty}; {half}]>, \
         out: &mut Aligned<[{ty}; {length}]>) {{\n\
         // SAFETY: the type of each of the three arrays promises a start at a 64-byte\n\
         // boundary. `first` and `second` hold {half} values each, which the listing reads\n\
         // and writes nothing into, and `out` has room for the {length} values that the\n\
         // listing writes.\n\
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
            ", at the descending order as at the ascending order.",
        ),
    };
    let (array, promise) = if function.family() == Kind::StableKeyValue {
        let tie = "The sort is stable: the values of equal keys leave in the order of entry";
        (
            "values",
            format!("to the positions of the keys that entered beside the values. {tie}{twin}"),
        )
    } else {
        let promise = "exactly as the keys move, so that a value\n\
                       /// leaves beside the key that entered beside the value. The sort is not\n\
                       /// stable: two equal keys may leave with the values swapped.";
        ("carried", promise.to_string())
    };
    let text = format!(
        "/// `{method}` sorts {length} `{ty}` keys in place, {order}and moves the {length}\n\
         /// `{carried}` values of `{array}` {promise}\n\
         #[inline]\n\
         pub fn {method}(self, keys: &mut Aligned<[{ty}; {length}]>, {array}: &mut \
         Aligned<[{carried}; {length}]>) {{\n\
         // SAFETY: each array holds {length} values at a 64-byte boundary, and the listing\n\
         // reads and writes the {length} values of each array and nothing else.\n\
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
fn kv_ptr_method(names: &Names, above: Option<u16>) -> (String, String) {
    let Names {
        method,
        link,
        safety,
        length,
        ty,
        carried,
        order,
    } = names;
    let shortest = above.map_or(0, |above| above + 1);
    let text = format!(
        "\n/// `{method}` sorts the values of `keys` in place, in {order} order, and moves\n\
         /// each value of `carried` with the key that entered beside the value. The listing\n\
         /// moves only the values of the two slices, so no slice needs a copy\n\
         /// into an aligned array (design decisions D4 and D21). Each slice holds from\n\
         /// {shortest} to {length} values, and the two slices are equally long.\n\
         ///\n\
         /// The read fills every lane behind the count with the key that sorts last in\n\
         /// {order} order, beside the greatest value of the carried type, so the filled\n\
         /// lanes end up behind every pair of the caller. A pair of the caller with exactly\n\
         /// that key cannot be told apart from a filled lane, so the carried value of such a\n\
         /// pair may come out as the greatest value of the carried type. Every other pair\n\
         /// keeps the value that entered beside the key, and no place outside the two\n\
         /// slices changes.\n\
         #[inline]\n\
         pub fn {method}(self, keys: &mut [{ty}], carried: &mut [{carried}]) {{\n\
         {PAIRS_CHECK}\n\
         assert!(\n\
             ({shortest}..={length}).contains(&keys.len()),\n\
             \"the masked listing of {length} pairs sorts from {shortest} to {length} pairs\"\n\
         );\n\
         // SAFETY: the two checks above keep the count of pairs within both slices and\n\
         // within the counts that the listing sorts, so the listing reads and writes\n\
         // no place outside the slices.\n\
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
        ", and the two strides differ by the width of the two types",
    );
    let starts = stride_comment("as long as all keys of the array lie inside the slice.");
    let stride_ok = stride_check("stride", length, "an array", "keys");
    let carried_stride_ok = stride_check("carried_stride", length, "an array", "values");
    let carried_ok = room_check(
        "carried",
        "count",
        "carried_stride",
        length,
        "the carried slice",
        "arrays",
    );
    let back_proof = names.proof(&format!(
        "the arrays of each slice sit back to back, so each next array starts {length} values \
         past the last; the two slices hold the same count of arrays of {length} values each, \
         which the check above settles"
    ));
    let aligned_proof = names.proof(&format!(
        "an `Aligned` starts with the array, so each next array of a slice starts one stride of \
         the slice past the last and holds {length} values. The padding behind an array is part \
         of the `Aligned`, so a load of a whole block stays inside the object"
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
            "every array of a head starts at a multiple of the stride of the slice, and all \
             {length} values of the array lie inside the head"
        )
    } else {
        format!(
            "every counted array starts at a multiple of the stride of the slice, and all \
             {length} values of the array lie inside the slice, which the checks above settle for \
             the carried slice too"
        )
    });
    let last_array =
        last_array_comment("the last array of both kinds goes through the array form on copies");
    let [head, tail, strided_head, strided_tail] = if past {
        [
            format!(
                "{last_array}\n\
                 let (Some((last_keys, head_keys)), Some((last_carried, head_carried))) =\n\
                 \x20   (keys.split_last_mut(), carried.split_last_mut())\n\
                 else {{\n\
                 return;\n\
                 }};\n"
            ),
            format!(
                "let mut keys_copy = Aligned(*last_keys);\n\
                 let mut carried_copy = Aligned(*last_carried);\n\
                 self.{array}(&mut keys_copy, &mut carried_copy);\n\
                 *last_keys = keys_copy.0;\n\
                 *last_carried = carried_copy.0;\n"
            ),
            format!(
                "if count == 0 {{\n\
                 return;\n\
                 }}\n\
                 {last_array}\n\
                 let (head_keys, last_keys) = keys.split_at_mut((count - 1) * stride);\n\
                 let (head_carried, last_carried) =\n\
                 \x20   carried.split_at_mut((count - 1) * carried_stride);\n"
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
        ]
    } else {
        Default::default()
    };
    let text = format!(
        "\n/// `{back_to_back}` sorts array `n` of `keys` in place, in {order} order, and\n\
         /// moves the values of array `n` of `carried` with the keys, for every `n`. Each\n\
         /// array holds {length} values. The arrays of each kind follow one another in\n\
         /// memory.\n\
         #[inline]\n\
         pub fn {back_to_back}(self, keys: &mut [[{ty}; {length}]], carried: &mut \
         [[{carried}; {length}]]) {{\n\
         {PAIRS_CHECK}\n\
         {head}{back_proof}\n\
         unsafe {{ {link}({part}keys.as_mut_ptr().cast(), {part}carried.as_mut_ptr().cast(), \
         {part}keys.len(), {length}, {length}) }}{end}\n\
         {tail}}}\n\
         \n/// `{aligned}` sorts array `n` of `keys` in place, in {order} order, and moves\n\
         /// the values of array `n` of `carried` with the keys, for every `n`. Each array\n\
         /// holds {length} values and starts at a 64-byte boundary.\n\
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
         \n/// `{strided}` sorts the {length} `{ty}` keys that start at `n * stride`, in\n\
         /// place, in {order} order, and moves the {length} `{carried}` values that start at\n\
         /// `n * carried_stride` with the keys, for every array `n`. The method panics when a\n\
         /// stride leaves no room for an array, or when `carried` has no room for as many\n\
         /// arrays as `keys` holds.\n\
         #[inline]\n\
         pub fn {strided}(self, keys: &mut [{ty}], carried: &mut [{carried}], \
         stride: usize, carried_stride: usize) {{\n\
         {stride_ok}\n\
         {carried_stride_ok}\n\
         {starts}\n\
         {count_line}\n\
         {carried_ok}\n\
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
/// writes, and a form whose listing `scope` leaves out declares neither the listing of the
/// form nor the method of the form (design decision D25).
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
/// function per element type, length and order that sorts a slice with the masked listing.
/// The dispatchers of `sortnet-mlir` call the drop-in functions, which is why the module is
/// public, and out of the docs, because a caller has to keep the slice within the size of
/// the listing: the dispatcher of design decision D21 is what does that.
///
/// `scope` decides which of the drop-in functions the file declares, so that a package holds
/// no drop-in function whose masked listing the package left out (design decision D25). The
/// answer of the drop-in picker decides both scopes alike for a plain sort, because the run
/// writes the masked listing of a size that answer names and no other, and a function
/// of another size would call an assembly file that no run writes.
pub(super) fn drop_in_module(
    functions: &[Function],
    feature_set: &'static FeatureSet,
    scope: Scope,
) -> String {
    let (token, title) = (feature_set.token, feature_set.title);
    let (mut declarations, mut methods) = (String::new(), String::new());
    let numbers = |function: &Function| function.element() == Element::N64;
    let kept = |function: &&Function| drop_in_kept(function, scope);
    let number = match functions.iter().filter(kept).any(numbers) {
        true => "use super::N64;\n",
        false => "",
    };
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
        let shortest = function.above().map_or(0, |above| above + 1);
        let _ = writeln!(
            methods,
            "\n/// `{method}` sorts the values of `values` in place, in {order} order.\n\
             /// `values` holds from {shortest} to {length} `{ty}` values, and the listing moves\n\
             /// no value outside the slice.\n\
             #[inline]\n\
             pub fn {method}(_cpu: {token}, values: &mut [{ty}]) {{\n\
             assert!(\n\
                 ({shortest}..={length}).contains(&values.len()),\n\
                 \"the masked listing of {length} values sorts from {shortest} to {length} values\"\n\
             );\n\
             // SAFETY: the check above keeps the slice within the lengths that the listing\n\
             // sorts, so the listing reads and writes no place outside the slice, and the token\n\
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
         use crate::{token};\n{number}\n\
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

/// `reads_past_its_array` tells whether the listing of `function` may read bytes beside the array
/// the listing loads. A listing loads an array in whole 64-byte blocks, so an array whose byte
/// count is not a whole number of blocks is loaded past the last value of the array, into the bytes
/// that follow the array. The rule is the one the listings honour and the widest rule the listings
/// need: no listing reaches further than the block that holds the last value of the array. A
/// key-value listing loads two arrays, the keys and the carried values beside the keys, so a read
/// can pass the end of either array (design decisions D6, D17 and D18).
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
            "every array of `head` starts at a multiple of `stride`, and all {length} values of \
             the array lie inside `head`"
        )
    } else {
        format!(
            "every counted array starts at a multiple of `stride`, and all {length} values of \
             the array lie inside the slice"
        )
    });
    let last_array =
        last_array_comment("the last array goes through the single-array form on a copy");
    let [head, tail, strided_head, strided_tail] = if past {
        [
            format!(
                "{last_array}\n\
                 let Some((last, head)) = values.split_last_mut() else {{\n\
                 return;\n\
                 }};\n"
            ),
            format!(
                "let mut copy = Aligned(*last);\n\
                 self.{plain}(&mut copy);\n\
                 *last = copy.0;\n"
            ),
            format!(
                "if count == 0 {{\n\
                 return;\n\
                 }}\n\
                 {last_array}\n\
                 let (head, last) = values.split_at_mut((count - 1) * stride);\n"
            ),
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
        "the arrays of `{arrays}` sit back to back, so each next array starts {length} values \
         past the last; every array holds {length} values"
    ));
    let padding_comment = padded_stride_comment(length, "");
    let aligned_proof = names.proof(&format!(
        "an `Aligned` starts with the array, so each next array starts `stride` values past the \
         last and holds {length} values. The padding behind an array is part of the `Aligned`, \
         so a load of a whole block stays inside the object"
    ));
    let stride_ok = stride_check("stride", length, "an array", "values");
    let starts = stride_comment("as long as all values of the array lie inside the slice.");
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
         \n/// `{strided}` sorts the {length} `{ty}` values that start at `n * stride`, in\n\
         /// place, in {order} order, for every array `n` that fits the slice. The method\n\
         /// panics when `stride` is less than {length}, because two arrays would then share\n\
         /// a value.\n\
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
