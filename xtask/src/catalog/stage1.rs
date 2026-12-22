//! The stage-1 MLIR text of a function of the catalog, which the passes of the MLIR
//! dialect `sortnet` lower. The shape of one stage-1 file decides the signature, the
//! prologue, the load of the arrays, the apply of the network and the store of the
//! result. The module `packed` writes the text of the stable key-value sort, and the
//! module `banners` writes the comments above each function.

use super::*;

/// `network_attribute` returns the network in the syntax of
/// `#sortnet.network`: the input count, then one list of pairs per layer. The
/// three lists a selection carries (design decision D26) come only when
/// `selection` says the function stores the kept values alone. The three lists are
/// permission for the pass to leave a position behind, so a function that
/// writes the whole array must carry no list: the function needs every position of
/// every layer.
pub(super) fn network_attribute(variant: &Variant, selection: Option<&Selection>) -> String {
    let network = &variant.network;
    let mut text = format!("#sortnet.network<{}", network.inputs());
    for layer in network.layers() {
        // Writing to a String cannot fail.
        let _ = write!(text, ", {}", data::layer_text(layer));
    }
    if let Some(selection) = selection {
        text.push_str(&selection.attribute());
    }
    text.push('>');
    text
}

impl Function {
    /// `stage1` returns the MLIR of the function with the network of
    /// `variant`, before any lowering, naming the function `name`. The
    /// generator passes [`Function::name_at`]; a test that wants the plain
    /// symbol passes the plain symbol.
    pub(crate) fn stage1(&self, variant: &Variant, name: &str) -> String {
        self.stages(variant, Form::Aligned, name)
    }

    /// `stage1_masked` returns the MLIR of the drop-in form of the function
    /// (design decision D21). The form takes the first place of a slice and the
    /// number of values to move, and reads and writes exactly that many values
    /// with masked moves, so the caller needs neither the 64-byte alignment of
    /// design decision D6 nor a copy into an aligned array (design decision D4).
    /// The `length` parameter never exceeds the size of the function, which the
    /// dispatcher of the drop-in sort sees to.
    pub(crate) fn stage1_masked(&self, variant: &Variant) -> String {
        let name = self.drop_in_symbol();
        self.stages(variant, Form::Pointer, &name)
    }

    /// `stage1_parts` returns the MLIR of the parts form of the function (design decision D21).
    pub(crate) fn stage1_parts(&self, variant: &Variant) -> String {
        self.stages(variant, Form::Parts, &self.form_symbol(Form::Parts))
    }

    /// `stage1_multi` returns the MLIR of the multi form of the function
    /// (design decision D17). The form takes the first array, a count and a stride,
    /// and sorts `count` arrays one after another, each array `stride` values past
    /// the last. The form reads and writes exactly the values of each array, with
    /// unaligned moves, because the caller's stride keeps no array but the
    /// first at a 64-byte boundary.
    pub(crate) fn stage1_multi(&self, variant: &Variant) -> String {
        let name = self.multi_symbol();
        self.stages(variant, Form::Multi, &name)
    }

    /// `stage1_kernel` returns the multi form of the function under the function's own
    /// symbol rather than under the `_multi` symbol of design decision D17. The pass
    /// `--sortnet-to-gpu` names the kernel after the function that holds the apply
    /// operation, and a host loads a kernel by the name the catalog gives the case, so
    /// the two names have to be one name (design decision D11).
    pub(crate) fn stage1_kernel(&self, variant: &Variant) -> String {
        self.stages(variant, Form::Multi, &self.symbol)
    }

    /// `stages` returns the MLIR of the function with the network of `variant`
    /// and the array access of `form`, before any lowering. When the network
    /// has more inputs than the function has values, the vector the network
    /// sorts is of the network's size and holds the key that sorts last
    /// everywhere else. The padding therefore stays behind the values, and no
    /// memory past the values is written.
    fn stages(&self, variant: &Variant, form: Form, name: &str) -> String {
        if self.family() == Kind::StableKeyValue {
            assert_eq!(
                form,
                Form::Aligned,
                "{}: the stable key-value family holds the aligned form alone",
                self.symbol,
            );
            return self.packed_stages(variant, name);
        }
        let shape = Stage1Shape::of(self, variant, form, name);
        let mut text = self.banner(variant, form);
        text.push_str(&shape.prologue());
        text.push_str(&shape.load());
        let element = self.element();
        let (n, m) = (shape.n(), shape.m);
        let (key, value) = (shape.key(), shape.value());
        let (ind, key, value) = (shape.ind, key.as_str(), value.as_str());
        let wide_move = shape.wide_move;
        // The names of the vector the network sorts: before and after the
        // sort, each without and with the padding.
        let (unsorted, padded, sorted, sorted_padded) = if element.compares_with_keys() {
            text.push_str(&emit_float_map(&FloatMap {
                end: End::ToKeys,
                ind,
                bitcast: form != Form::Pointer,
                values: value,
                keys: key,
                stem: "input",
                from: "%input",
                bits: "%input_bits",
                to: "%keys",
            }));
            (
                "%keys",
                "%padded_keys",
                "%sorted_keys",
                "%sorted_padded_keys",
            )
        } else {
            ("%input", "%padded", "%sorted", "%sorted_padded")
        };
        let attributes = format!(
            "{{network = #network{m}, order = {}, signedness = {}}}",
            self.order.word(),
            element.signedness(),
        );
        let simple = m == n || wide_move;
        // The carried vector of a key-value sort enters the op beside the keys and
        // leaves the op paired with the keys: the second result holds, at every
        // position, the carried value that entered beside the key of the first result
        // there (design decision D18).
        let (apply_keys, apply_carried, key_result, carried_result) = if simple {
            (unsorted, "%carried_input", sorted, "%sorted_carried")
        } else {
            (
                padded,
                "%padded_carried",
                sorted_padded,
                "%sorted_padded_carried",
            )
        };
        let (payload, payload_types, results) = match &shape.carried {
            Some(carried) => (
                format!(", {apply_carried}"),
                format!(", {}", carried.vector(if simple { shape.width } else { m })),
                format!("{key_result}, {carried_result}"),
            ),
            None => (String::new(), String::new(), key_result.to_string()),
        };
        let padded_type = shape.keys(m);
        let carried_types = match &shape.carried {
            Some(carried) if !simple => Some((carried.vector(n), carried.vector(m))),
            _ => None,
        };
        let carried_widen = carried_types.as_ref().map(|(narrow, wide)| Widen {
            values: "%carried_input",
            filler: "%carried_filler",
            padded: "%padded_carried",
            sorted_padded: "%sorted_padded_carried",
            sorted: "%sorted_carried",
            narrow: narrow.as_str(),
            wide: wide.as_str(),
            count: n,
        });
        text.push_str(&emit_apply(&Apply {
            ind,
            results: &results,
            operand: apply_keys,
            payload: &payload,
            attributes: &attributes,
            operand_type: if simple { key } else { &padded_type },
            payload_types: &payload_types,
            keys: (!simple).then(|| Widen {
                values: unsorted,
                filler: "%filler",
                padded,
                sorted_padded,
                sorted,
                narrow: key,
                wide: &padded_type,
                count: n,
            }),
            carried: carried_widen,
        }));
        if element.compares_with_keys() {
            text.push_str(&emit_float_map(&FloatMap {
                end: End::FromKeys,
                ind,
                bitcast: form != Form::Pointer,
                values: value,
                keys: key,
                stem: "sorted",
                from: "%sorted_keys",
                bits: "%sorted_bits",
                to: "%sorted",
            }));
        }
        text.push_str(&shape.store());
        text
    }
}

/// `key_map` returns the three lines of the mapping of design decision D3 that turn
/// the vector `from` of type `key` into the vector `to`, under `stem`, at the
/// indentation `ind`: the sign of every value, the bits to flip with the sign, and
/// the result. Applying the map twice gives the key back, so the three lines also
/// turn the keys back, which is what keeps the pair exact. The constant each line reads is named at
/// the top of the function that calls the helper.
fn key_map(ind: &str, key: &str, stem: &str, from: &str, to: &str) -> String {
    format!(
        "{ind}%{stem}_sign = arith.shrsi {from}, %sign_shift : {key}\n\
         {ind}%{stem}_flip = arith.shrui %{stem}_sign, %one : {key}\n\
         {ind}{to} = arith.xori {from}, %{stem}_flip : {key}\n"
    )
}

/// Which end of the float mapping of design decision D3 [`emit_float_map`] writes: the
/// crossing of the values of an array into keys, or the crossing of keys back into
/// values.
#[derive(Clone, Copy)]
pub(super) enum End {
    /// The values of the array become the keys the network compares, so the bitcast to
    /// the key type stands in front of the mapping.
    ToKeys,
    /// The keys the network compared become the values of the array again, so the bitcast
    /// to the memory type stands behind the mapping.
    FromKeys,
}

/// One step of the float mapping of design decision D3: the three lines of [`key_map`]
/// and the one bitcast that crosses between the type the array holds and the key type the
/// network compares. Both stage-1 writers make this step at both ends, and
/// [`emit_float_map`] writes it.
pub(super) struct FloatMap<'a> {
    /// Which end of the mapping the step is.
    pub(super) end: End,
    /// The indentation of the lines.
    pub(super) ind: &'a str,
    /// Whether the step writes a bitcast of its own. The masked move of the pointer form
    /// already carries the bits of the float, so that form hands the bits to the mapping
    /// without a bitcast.
    pub(super) bitcast: bool,
    /// The type of the vector where the array holds the values.
    pub(super) values: &'a str,
    /// The type of the vector of keys the network compares.
    pub(super) keys: &'a str,
    /// The name [`key_map`] gives the sign and the flip of the step.
    pub(super) stem: &'a str,
    /// The vector the mapping reads.
    pub(super) from: &'a str,
    /// The vector the bitcast makes: read by the mapping at the [`End::ToKeys`] end and
    /// by the bitcast at the [`End::FromKeys`] end.
    pub(super) bits: &'a str,
    /// The vector the step ends with: written by the mapping at the [`End::ToKeys`] end
    /// and by the bitcast at the [`End::FromKeys`] end.
    pub(super) to: &'a str,
}

/// `emit_float_map` returns the lines of one [`FloatMap`]: the three lines of
/// [`key_map`] and, at the end the step names, the bitcast between the memory type and
/// the key type.
pub(super) fn emit_float_map(step: &FloatMap<'_>) -> String {
    let FloatMap {
        end,
        ind,
        bitcast,
        values,
        keys,
        stem,
        from,
        bits,
        to,
    } = step;
    let cast = if *bitcast {
        match *end {
            End::ToKeys => format!("{ind}{bits} = arith.bitcast {from} : {values} to {keys}\n"),
            End::FromKeys => format!("{ind}{to} = arith.bitcast {bits} : {keys} to {values}\n"),
        }
    } else {
        String::new()
    };
    match *end {
        End::ToKeys => format!("{}{}", cast, key_map(ind, keys, stem, bits, to)),
        End::FromKeys => format!("{}{}", key_map(ind, keys, stem, from, bits), cast),
    }
}

/// One vector of a stage-1 file widened into the register the network sorts, and narrowed
/// back. A network with more inputs than the function has values needs both: the pad
/// gives the lanes beside the values the filler that sorts them last, and the unpad takes
/// only the values of the array back out of the sorted register.
pub(super) struct Widen<'a> {
    /// The value the read made, which the insert widens.
    pub(super) values: &'a str,
    /// The constant the lanes beside the values take.
    pub(super) filler: &'a str,
    /// The value the insert makes, which the apply reads.
    pub(super) padded: &'a str,
    /// The value the apply writes.
    pub(super) sorted_padded: &'a str,
    /// The value the extract makes out of `sorted_padded`.
    pub(super) sorted: &'a str,
    /// The type of the vector the read made.
    pub(super) narrow: &'a str,
    /// The type of the register the network sorts.
    pub(super) wide: &'a str,
    /// The count of values the extract takes back out of the sorted register.
    pub(super) count: u16,
}

/// The pad, the apply and the unpad of one stage-1 file: the two steps that move the
/// values of an array between the width of the array and the width of the network, and the
/// `sortnet.apply` of design decision D2 between them. Both stage-1 writers make this
/// block, and [`emit_apply`] writes it.
pub(super) struct Apply<'a> {
    /// The indentation of the lines.
    pub(super) ind: &'a str,
    /// The values the apply writes, separated by a comma where the function carries values
    /// beside its keys.
    pub(super) results: &'a str,
    /// The vector the apply reads.
    pub(super) operand: &'a str,
    /// The values the apply reads beside `operand`, as the op spells them: the comma and
    /// the carried vector of a key-value sort, and nothing for every other family.
    pub(super) payload: &'a str,
    /// The network, the order and the signedness of the op.
    pub(super) attributes: &'a str,
    /// The type of `operand`.
    pub(super) operand_type: &'a str,
    /// The types of the values beside `operand`, as the op spells them.
    pub(super) payload_types: &'a str,
    /// The widening of the vector the network sorts, and `None` where the network is no
    /// wider than the array, which leaves neither a pad nor an unpad.
    pub(super) keys: Option<Widen<'a>>,
    /// The widening of the carried vector, which stands beside the widening of the keys
    /// (design decision D18).
    pub(super) carried: Option<Widen<'a>>,
}

/// `emit_apply` returns the lines of one [`Apply`]: the inserts that pad, the apply of the
/// network, and the extracts that unpad. The pad of a vector stands in front of the apply
/// and its unpad behind the apply, so the network reads whole registers while the values
/// beside the register keep the padding that ranks them last.
pub(super) fn emit_apply(apply: &Apply<'_>) -> String {
    let Apply {
        ind,
        results,
        operand,
        payload,
        attributes,
        operand_type,
        payload_types,
        keys,
        carried,
    } = apply;
    let pad = |part: &Widen<'_>| {
        format!(
            "{ind}{padded} = vector.insert_strided_slice {values}, {filler} {{offsets = [0], \
             strides = [1]}} : {narrow} into {wide}\n",
            padded = part.padded,
            values = part.values,
            filler = part.filler,
            narrow = part.narrow,
            wide = part.wide,
        )
    };
    let unpad = |part: &Widen<'_>| {
        format!(
            "{ind}{sorted} = vector.extract_strided_slice {sorted_padded} {{offsets = [0], \
             sizes = [{count}], strides = [1]}} : {wide} to {narrow}\n",
            sorted = part.sorted,
            sorted_padded = part.sorted_padded,
            count = part.count,
            wide = part.wide,
            narrow = part.narrow,
        )
    };
    let mut text = String::new();
    if let Some(keys) = keys {
        text.push_str(&pad(keys));
    }
    if let Some(carried) = carried {
        text.push_str(&pad(carried));
    }
    let _ = writeln!(
        text,
        "{ind}{results} = sortnet.apply {operand}{payload} {attributes} : \
         {operand_type}{payload_types}"
    );
    if let Some(keys) = keys {
        text.push_str(&unpad(keys));
    }
    if let Some(carried) = carried {
        text.push_str(&unpad(carried));
    }
    text
}

/// `emit_signature` returns the opening lines of the function of a stage-1 file: the
/// `func.func` line that names the function and its arguments, the opening brace, and the
/// index constants the function names once at its top. Every form of the generic writer
/// and the stable key-value writer open their function this way.
pub(super) fn emit_signature(name: &str, arguments: &str, constants: &[(&str, u32)]) -> String {
    let mut text = format!("func.func @{name}({arguments}) {{\n");
    for (constant, value) in constants {
        let _ = writeln!(text, "  %{constant} = arith.constant {value} : index");
    }
    text
}

/// The carried array of a key-value sort (design decision D18): one value beside
/// each key, moved by every compare that moves the paired key and read by no
/// compare. The pass never compares a carried value, so the type of a value answers
/// nothing about signedness.
struct Carried {
    /// The type of one carried value.
    element: Element,
}

impl Carried {
    /// `vector` returns the MLIR type of `count` carried values.
    fn vector(&self, count: u16) -> String {
        format!("vector<{count}x{}>", self.element.memory_type())
    }

    /// `memref` returns the MLIR type of the array `count` carried values arrive in.
    fn memref(&self, count: u16) -> String {
        format!("memref<{count}x{}>", self.element.memory_type())
    }

    /// `rows` returns the MLIR type of the whole span of carried arrays the multi
    /// form walks, where the caller's stride decides where each array starts.
    fn rows(&self) -> String {
        format!("memref<?x{}>", self.element.memory_type())
    }

    /// `pad` returns the literal a carried lane behind the mask of the pointer form
    /// holds. Nothing reads the literal back: the key beside the lane sorts last, so
    /// the lane ends up behind every pair the caller owns, and no move writes the lane
    /// out. Any value of the type would do; the literal is the value the key reads
    /// already name.
    fn pad(&self) -> String {
        self.element.pad(Order::Ascending)
    }
}

/// The answer of a top-k function, where it leaves the function: the values the network
/// kept, out of the vector the network sorted, into the array of the caller
/// ([`Stage1Shape::emit_answer_store`], design decision D24).
struct Answer<'a> {
    /// The indentation of the two lines.
    ind: &'a str,
    /// The sorted vector the kept values are extracted out of.
    sorted: &'a str,
    /// The offset of the first kept value in that vector.
    first: u16,
    /// The count of values the answer holds.
    count: u16,
    /// The lines the form writes between the extraction and the store, each one ended by
    /// a line feed, such as the answer offset of the multi form.
    between: &'a str,
    /// The array the store writes to, with the index of the array and the type of the
    /// array, as the store names them.
    destination: &'a str,
}

/// The shape of one stage-1 file: what the function sorts, the lane count of the
/// vector the file moves, and how the array reaches memory. The three parts of
/// the file build on the three facts, each with one decision per way of reaching
/// the array.
struct Stage1Shape<'a> {
    /// The function the file is for.
    function: &'a Function,
    /// The network the file applies.
    variant: &'a Variant,
    /// How the function reaches the array.
    form: Form,
    /// The inputs of the network, at least `n`.
    m: u16,
    /// The lanes of the vector the function moves and sorts.
    width: u16,
    /// The MLIR type of one value in memory.
    stored: String,
    /// The carried array of a key-value sort, which the function moves beside the
    /// keys, and `None` for every other family (design decision D18).
    carried: Option<Carried>,
    /// The name the function in the text carries. The name is the symbol of the
    /// function at every family but the key-value family, which names the function
    /// after the feature set at which the listing of the function stands (design
    /// decision D18).
    name: String,
    /// The indent of a line inside the loop of the multi form.
    ind: &'static str,
    /// Whether the read moves the whole register of the network under a mask.
    wide_move: bool,
}

impl Stage1Shape<'_> {
    /// `of` returns the shape of the stage-1 file of `function`, with the network
    /// of `variant`, the array access of `form`, and `name` as the name of the
    /// function in the text.
    fn of<'a>(
        function: &'a Function,
        variant: &'a Variant,
        form: Form,
        name: &str,
    ) -> Stage1Shape<'a> {
        let n = function.length();
        let m = variant.network.inputs();
        let element = function.element();
        // The unaligned read of a float that the hardware compares moves the whole
        // register of the network under a mask, as the drop-in form does. The odd
        // width of the array is not a type `llc` can legalize for `f16` or `bf16`
        // once the move is unaligned, and the lanes behind the mask hold the
        // padding, so one masked move covers the values of the array and the lanes
        // the network needs beyond the values. Every other element reads a vector of
        // `n` lanes.
        let wide_move = form == Form::Multi && m > n && element.hardware().is_some();
        let width = match form {
            // The masked read and the masked write of the pointer form move the
            // lanes of the slice, and the filler holds the padding lanes of the
            // register, so the moves stay inside what the caller owns and the
            // network still sees whole registers.
            Form::Pointer | Form::Aligned | Form::Parts => n,
            Form::Multi if wide_move => m,
            Form::Multi => n,
        };
        let stored = match form {
            // The masked form of a float that maps moves the mapped bits of the
            // values, because the key maps the bits (design decision D3). A float
            // the hardware compares moves as the float type in every form.
            Form::Pointer if element.compares_with_keys() => format!("i{}", element.bits()),
            Form::Pointer | Form::Aligned | Form::Multi | Form::Parts => element.memory_type(),
        };
        // One array sorts at the top level of the function, and the multi form
        // sorts the arrays inside the body of the loop.
        let ind = if form == Form::Multi { "    " } else { "  " };
        Stage1Shape {
            function,
            variant,
            form,
            m,
            width,
            stored,
            carried: function.carried().map(|element| Carried { element }),
            name: name.to_string(),
            ind,
            wide_move,
        }
    }

    /// `n` is the count of values of the function's array.
    fn n(&self) -> u16 {
        self.function.length()
    }

    /// `element` is the type of one value of the array.
    fn element(&self) -> Element {
        self.function.element()
    }

    /// `key` is the MLIR type of the vector of keys the network sorts.
    fn key(&self) -> String {
        self.keys(self.width)
    }

    /// `value` is the MLIR type of the vector the moves carry.
    fn value(&self) -> String {
        format!("vector<{}x{}>", self.width, self.stored)
    }

    /// `memref` is the MLIR type of the argument one array arrives as.
    fn memref(&self) -> String {
        format!("memref<{}x{}>", self.n(), self.stored)
    }

    /// `rows` is the MLIR type of the whole span of arrays of the multi form, where
    /// the caller's stride decides where each array starts.
    fn rows(&self) -> String {
        format!("memref<?x{}>", self.stored)
    }

    /// `out` is the count of values the function writes to a separate array,
    /// which the caller owns: the `k` largest of a top-k function, and `None` for a
    /// function that writes the answer back into the array the function read (design
    /// decision D24).
    fn out(&self) -> Option<u16> {
        self.function.k()
    }

    /// `merge` is the count of values of each of the two sorted arrays a merge
    /// function reads, and `None` for every other family. The two arrays are the only
    /// way into the file: the halves of the arrays are read one after the other into
    /// the vector of `n` values the network takes, and the merged values leave
    /// through the array the caller owns.
    fn merge(&self) -> Option<u16> {
        self.function.part()
    }

    /// `keys` returns the MLIR type of a vector of `count` values of the type the
    /// network sorts, the bits as an integer for a float that maps.
    fn keys(&self, count: u16) -> String {
        format!("vector<{count}x{}>", self.element().sorted_type())
    }

    /// `parts` is the count of the values in each of the two parts of the parts form.
    fn parts(&self) -> (u16, u16) {
        self.function
            .front()
            .expect("the function has the parts form")
    }

    /// `join` returns the lines that read the two parts of an array of `stored` values into
    /// `result`, one vector of the type `vector`. `array` stands in front of the names of the
    /// two arguments.
    fn join(&self, result: &str, array: &str, stored: &str, vector: &str) -> String {
        let (front, last) = self.parts();
        let zero = if stored.starts_with('i') { "0" } else { "0.0" };
        let part = |count| {
            (
                format!("memref<{count}x{stored}>"),
                format!("vector<{count}x{stored}>"),
            )
        };
        let ((front_memref, front_vector), (last_memref, last_vector)) = (part(front), part(last));
        format!(
            "  %{array}empty = arith.constant dense<{zero}> : {vector}\n  \
             %{array}front_read = vector.load %{array}front[%c0] : {front_memref}, {front_vector}\n  \
             %{array}last_read = vector.load %{array}last[%c0] : {last_memref}, {last_vector}\n  \
             %{array}half = vector.insert_strided_slice %{array}front_read, %{array}empty \
             {{offsets = [0], strides = [1]}} : {front_vector} into {vector}\n  \
             {result} = vector.insert_strided_slice %{array}last_read, %{array}half \
             {{offsets = [{front}], strides = [1]}} : {last_vector} into {vector}\n"
        )
    }

    /// `divide` returns the lines that write `sorted`, one vector of the type `vector`, to the
    /// two parts that [`Stage1Shape::join`] reads.
    fn divide(&self, sorted: &str, array: &str, stored: &str, vector: &str) -> String {
        let (front, last) = self.parts();
        let part = |name: &str, from: u16, count: u16| {
            format!(
                "  %{array}{name}_sorted = vector.extract_strided_slice {sorted} \
                 {{offsets = [{from}], sizes = [{count}], strides = [1]}} : \
                 {vector} to vector<{count}x{stored}>\n  \
                 vector.store %{array}{name}_sorted, %{array}{name}[%c0] : \
                 memref<{count}x{stored}>, vector<{count}x{stored}>\n"
            )
        };
        part("front", 0, front) + &part("last", front, last)
    }

    /// `emit_answer_store` returns the two lines that take the answer of a top-k
    /// function out of the sorted vector and hand it to the caller: `%answer`, the kept
    /// values extracted at the offset `first` of the sorted vector, and the store of
    /// those values to the array of the caller. The answer vector holds values of the
    /// type the function's array holds, so the extraction and the store name one type.
    fn emit_answer_store(&self, answer: &Answer<'_>) -> String {
        let Answer {
            ind,
            sorted,
            first,
            count,
            between,
            destination,
        } = answer;
        let kept = format!("vector<{count}x{}>", self.stored);
        format!(
            "{ind}%answer = vector.extract_strided_slice {sorted} {{offsets = [{first}], sizes = \
             [{count}], strides = [1]}} : {} to {kept}\n{between}{ind}vector.store %answer, \
             {destination}, {kept}",
            self.value(),
        )
    }

    /// `prologue` returns the comment on the float order, the alias of the
    /// network, the signature, and the constants the form needs before the first
    /// read of the array.
    fn prologue(&self) -> String {
        let n = self.n();
        let m = self.m;
        let element = self.element();
        let form = self.form;
        let (key, memref, rows) = (self.key(), self.memref(), self.rows());
        let (key, memref, rows) = (key.as_str(), memref.as_str(), rows.as_str());
        let stored = self.stored.as_str();
        let ind = self.ind;
        let wide_move = self.wide_move;
        let mut text = String::new();
        if element.compares_with_keys() {
            text.push_str(
                "// The floats sort in the order of Rust's total_cmp: each value maps to an\n\
                 // integer key, the keys sort as signed integers, and the same mapping\n\
                 // turns them back (design decision D3).\n",
            );
        }
        let _ = write!(
            text,
            "\n#network{m} = {}\n\n",
            // The three lists of a selection are on offer only where the store
            // lets the pass leave a position behind.
            network_attribute(
                self.variant,
                self.variant.tail(form, n).map(|(selection, _)| selection)
            ),
        );
        match form {
            Form::Aligned => {
                // The second array of a top-k function holds the values the network
                // keeps, which the caller owns: nothing of the array the function reads
                // reaches memory (design decision D24). The second array of a key-value
                // function holds the values the function carries beside the keys
                // (design decision D18). A function of both families takes both input
                // arrays and hands back both answer arrays.
                let arguments = match (self.out(), &self.carried) {
                    (Some(kept), Some(carried)) => format!(
                        "%values: {memref}, %carried: {}, %out: memref<{kept}x{stored}>, \
                         %out_carried: {}",
                        carried.memref(n),
                        carried.memref(kept),
                    ),
                    (Some(kept), None) => {
                        format!("%values: {memref}, %out: memref<{kept}x{stored}>")
                    }
                    (None, Some(carried)) => {
                        format!("%values: {memref}, %carried: {}", carried.memref(n))
                    }
                    // The two sorted arrays of a merge function form the whole
                    // input, each half the length the network divides by two, and
                    // the merged values answer through the array of the caller's
                    // own.
                    (None, None) => match self.merge() {
                        Some(half) => {
                            let part = format!("memref<{half}x{stored}>");
                            format!("%first: {part}, %second: {part}, %out: {memref}")
                        }
                        None => format!("%values: {memref}"),
                    },
                };
                text.push_str(&emit_signature(&self.name, &arguments, &[("c0", 0)]));
            }
            Form::Pointer => {
                // The pointer form of a key-value sort takes the two slices of one
                // pair, the key slice and the value slice, and reads the first
                // `length` places of each (design decision D21). The answers of a
                // top-k function leave through an array of the caller's own; a
                // value sort writes the answer back into the read array (design
                // decision D24).
                let carried = self.carried.as_ref().map_or(String::new(), |carried| {
                    format!("%carried: {}, ", carried.memref(n))
                });
                let out = match self.out() {
                    Some(kept) => format!(", %out: memref<{kept}x{stored}>"),
                    None => String::new(),
                };
                text.push_str(&emit_signature(
                    &self.name,
                    &format!("%values: {memref}, {carried}%length: index{out}"),
                    &[("c0", 0)],
                ));
            }
            Form::Multi => {
                // The multi form of a key-value sort walks the arrays of keys and
                // the carried arrays at two strides: the two element types differ,
                // so one distance in values cannot answer for both types (design
                // decisions D17 and D18). The multi form of a top-k function answers
                // through an array of the caller's own, at a stride of the answers
                // beside the strides of the read arrays (design decisions D17 and
                // D24).
                let (carried, carried_stride) =
                    self.carried
                        .as_ref()
                        .map_or((String::new(), ""), |carried| {
                            (
                                format!("%carried: {}, ", carried.memref(n)),
                                ", %carried_stride: index",
                            )
                        });
                let out = match self.out() {
                    Some(kept) => {
                        format!(", %out: memref<{kept}x{stored}>, %out_stride: index")
                    }
                    None => String::new(),
                };
                text.push_str(&emit_signature(
                    &self.name,
                    &format!(
                        "%first: {memref}, {carried}%count: index, %stride: \
                         index{carried_stride}{out}"
                    ),
                    &[("c0", 0), ("c1", 1)],
                ));
            }
            Form::Parts => {
                let (front, last) = self.parts();
                let mut arguments =
                    format!("%front: memref<{front}x{stored}>, %last: memref<{last}x{stored}>");
                if let Some(carried) = &self.carried {
                    let (front, last) = (carried.memref(front), carried.memref(last));
                    // Writing to a String cannot fail.
                    let _ = write!(
                        arguments,
                        ", %carried_front: {front}, %carried_last: {last}"
                    );
                }
                text.push_str(&emit_signature(&self.name, &arguments, &[("c0", 0)]));
            }
        }
        if element.compares_with_keys() {
            let _ = write!(
                text,
                "  %sign_shift = arith.constant dense<{}> : {key}\n  \
                 %one = arith.constant dense<1> : {key}\n",
                element.bits() - 1
            );
        }
        match form {
            Form::Aligned | Form::Multi | Form::Pointer | Form::Parts => {
                if m > n {
                    // The padding, of the type the network sorts, so that the padding
                    // stays behind the values of the array.
                    let _ = writeln!(
                        text,
                        "  %filler = arith.constant dense<{}> : {}",
                        element.filler(self.function.order),
                        self.keys(m)
                    );
                    if let Some(carried) = &self.carried {
                        // The carried values of the padding lanes hold no value the
                        // function stores: the keys of the padding lanes sort last, so
                        // the padding lanes and the carried values of the padding lanes
                        // both stay behind the values of the array.
                        let _ = writeln!(
                            text,
                            "  %carried_filler = arith.constant dense<0> : {}",
                            carried.vector(m)
                        );
                    }
                }
                if wide_move {
                    // The mask of the read and of the write: the lanes of the array,
                    // and none of the padding beside the lanes.
                    let _ = writeln!(text, "  %c{n} = arith.constant {n} : index");
                    let _ = writeln!(text, "  %mask = vector.create_mask %c{n} : vector<{m}xi1>");
                }
            }
        }
        if form == Form::Multi {
            // The pointer arrives as the static memref of the first array,
            // because the bare-pointer calling convention passes only a
            // pointer. The cast widens the memref to the `count * stride` values the
            // multi spans, and an unaligned move reads each array there, so
            // the caller's stride needs no alignment (design decision D17). The
            // carried array of a key-value sort spans an equal count of carried
            // values at a separate stride.
            let _ = writeln!(text, "  %span = arith.muli %count, %stride : index");
            let _ = writeln!(
                text,
                "  %values = memref.reinterpret_cast %first to offset: [0], \
                 sizes: [%span], strides: [1] : {memref} to {rows}",
            );
            if let Some(carried) = &self.carried {
                let _ = writeln!(
                    text,
                    "  %carried_span = arith.muli %count, %carried_stride : index"
                );
                let _ = writeln!(
                    text,
                    "  %carried_values = memref.reinterpret_cast %carried to offset: [0], \
                     sizes: [%carried_span], strides: [1] : {} to {}",
                    carried.memref(n),
                    carried.rows(),
                );
            }
            if let Some(kept) = self.out() {
                // The answers of a top-k function leave through an array the caller
                // owns, at a stride the caller chooses. The answer array gets a
                // widening equal to the widening of the arrays the function reads, so
                // the stride of the answer array needs no alignment either (design
                // decisions D17 and D24).
                let _ = writeln!(
                    text,
                    "  %answer_span = arith.muli %count, %out_stride : index"
                );
                let _ = writeln!(
                    text,
                    "  %answers = memref.reinterpret_cast %out to offset: [0], \
                     sizes: [%answer_span], strides: [1] : memref<{kept}x{stored}> to {rows}",
                );
            }
            let _ = write!(
                text,
                "  scf.for %array = %c0 to %count step %c1 {{\n\
                 {ind}%offset = arith.muli %array, %stride : index\n"
            );
            if self.carried.is_some() {
                let _ = writeln!(
                    text,
                    "{ind}%carried_offset = arith.muli %array, %carried_stride : index"
                );
            }
        }
        text
    }

    /// `load` returns the lines that move one array into the vector the network
    /// sorts.
    fn load(&self) -> String {
        let m = self.m;
        let n = self.n();
        let element = self.element();
        let form = self.form;
        let (memref, rows, value) = (self.memref(), self.rows(), self.value());
        let (memref, rows, value) = (memref.as_str(), rows.as_str(), value.as_str());
        let stored = self.stored.as_str();
        let width = self.width;
        let ind = self.ind;
        let wide_move = self.wide_move;
        let aligned = aligned_attribute();
        let mut text = String::new();
        match form {
            Form::Parts => {
                text.push_str(&self.join("%input", "", stored, value));
                if let Some(carried) = &self.carried {
                    let (stored, vector) = (carried.element.memory_type(), carried.vector(width));
                    text.push_str(&self.join("%carried_input", "carried_", &stored, &vector));
                }
            }
            Form::Aligned | Form::Multi => {
                // `%values` is the argument of the aligned form and the cast
                // result of the multi form; the multi reads each array where the index
                // of the array meets the stride. Only the aligned form promises a
                // 64-byte start, so only the aligned form says so.
                let (at, read_from, at_64) = if form == Form::Multi {
                    ("%offset", rows, "")
                } else {
                    ("%c0", memref, aligned.as_str())
                };
                if let Some(half) = self.merge() {
                    // The two sorted arrays of a merge function are read one per
                    // array, each exactly the `half` of values of the array, and the two
                    // inserts put the halves one behind the other in the vector the
                    // network takes. The value the empty vector starts at never
                    // survives: every lane of the vector is written by one of the two
                    // reads. The lowering of the two reads and the two inserts is
                    // one aligned move per array and one insert of the second
                    // into the register of the first, so the merge costs nothing
                    // beside what the sort of the values already costs.
                    let part = format!("vector<{half}x{stored}>");
                    let part_memref = format!("memref<{half}x{stored}>");
                    let zero = if self.element().is_float() {
                        "0.0"
                    } else {
                        "0"
                    };
                    let _ = writeln!(
                        text,
                        "{ind}%empty = arith.constant dense<{zero}> : {value}\n\
                         {ind}%input_first = vector.load %first[%c0]{aligned} : \
                         {part_memref}, {part}\n\
                         {ind}%input_second = vector.load %second[%c0]{aligned} : \
                         {part_memref}, {part}\n\
                         {ind}%lower = vector.insert_strided_slice %input_first, %empty \
                         {{offsets = [0], strides = [1]}} : {part} into {value}\n\
                         {ind}%input = vector.insert_strided_slice %input_second, %lower \
                         {{offsets = [{half}], strides = [1]}} : {part} into {value}"
                    );
                } else if wide_move {
                    // The lanes behind the mask keep the padding of the filler, so
                    // the read needs no second step to reach the width of the
                    // network.
                    let _ = writeln!(
                        text,
                        "{ind}%input = vector.maskedload %values[{at}], %mask, %filler : \
                         {read_from}, vector<{m}xi1>, {value} into {value}"
                    );
                } else {
                    let _ = writeln!(
                        text,
                        "{ind}%input = vector.load %values[{at}]{at_64} : {read_from}, {value}"
                    );
                }
                if let Some(carried) = &self.carried {
                    // The carried array of the aligned form starts at a 64-byte
                    // boundary like the keys do, which the type of the caller's
                    // array guarantees. The multi form reads each carried array
                    // where the index of the array meets the stride the caller chooses,
                    // the way the multi form reads the keys. Either way the two reads
                    // move matching lanes, which is what keeps a value beside the paired
                    // key (design decision D18).
                    let (at, read_from, at_64, carried_from) = if form == Form::Multi {
                        ("%carried_offset", carried.rows(), "", "%carried_values")
                    } else {
                        ("%c0", carried.memref(n), aligned.as_str(), "%carried")
                    };
                    if wide_move {
                        let _ = writeln!(
                            text,
                            "{ind}%carried_input = vector.maskedload {carried_from}[{at}], \
                             %mask, %carried_filler : {read_from}, vector<{m}xi1>, {} into {}",
                            carried.vector(width),
                            carried.vector(width),
                        );
                    } else {
                        let _ = writeln!(
                            text,
                            "{ind}%carried_input = vector.load {carried_from}[{at}]{at_64} : {}, {}",
                            read_from,
                            carried.vector(width),
                        );
                    }
                }
            }
            Form::Pointer => {
                // The padding sits in the bits domain, where the read of a
                // float stays until the key map turns the padding (design decision D3).
                // A sort hands the padded lanes to the far end of the sorted array, so
                // the lanes take the value that sorts last; a function of the top-k
                // family picks the answer of the function from one end of the order
                // alone, so the lanes behind the mask of the function have to sit at
                // the other end, at the opposite value of that order (design decisions
                // D24 and D21).
                let behind = match self.function.family() {
                    Kind::TopK => match self.function.order {
                        Order::Ascending => Order::Descending,
                        Order::Descending => Order::Ascending,
                    },
                    Kind::Sort | Kind::KeyValue | Kind::TopKKeyValue | Kind::GpuSort => {
                        self.function.order
                    }
                    // A merge function is read by two whole aligned arrays and
                    // answers through a third array, so the family has no masked form
                    // whose lanes would need a padding value at all. The stable
                    // key-value family holds no masked form either, so no masked read
                    // stands in the listing of the family.
                    Kind::Merge | Kind::StableKeyValue => {
                        unreachable!("{}: its family builds no masked form", self.function.symbol)
                    }
                };
                let _ = writeln!(
                    text,
                    "  %pad = arith.constant {} : {stored}",
                    element.pad(behind)
                );
                let _ = writeln!(
                    text,
                    "  %mask = vector.create_mask %length : vector<{width}xi1>"
                );
                let loaded = if element.compares_with_keys() {
                    "%input_bits"
                } else {
                    "%input"
                };
                let _ = writeln!(
                    text,
                    "  {loaded} = vector.transfer_read %values[%c0], %pad, %mask \
                     {{in_bounds = [true]}} : {memref}, {value}"
                );
                if let Some(carried) = &self.carried {
                    // One mask moves the carried values of the slice beside the keys,
                    // so both arrays are read to one place and no lane beside the
                    // pairs of the caller enters the network (design decisions D4,
                    // D18 and D21).
                    let _ = writeln!(
                        text,
                        "  %carried_pad = arith.constant {} : {}",
                        carried.pad(),
                        carried.element.memory_type(),
                    );
                    let _ = writeln!(
                        text,
                        "  %carried_input = vector.transfer_read %carried[%c0], \
                         %carried_pad, %mask {{in_bounds = [true]}} : {}, {}",
                        carried.memref(n),
                        carried.vector(width),
                    );
                }
            }
        }
        text
    }

    /// `store` returns the lines that write the sorted vector back to memory and
    /// close the function and the loop of the multi form.
    fn store(&self) -> String {
        let n = self.n();
        let m = self.m;
        let element = self.element();
        let form = self.form;
        let stored = self.stored.as_str();
        let (memref, rows, value) = (self.memref(), self.rows(), self.value());
        let (memref, rows, value) = (memref.as_str(), rows.as_str(), value.as_str());
        let ind = self.ind;
        let wide_move = self.wide_move;
        let width = self.width;
        let aligned = aligned_attribute();
        // The masked form writes the whole vector of the network's width: the
        // mask leaves out every lane behind the values of the slice.
        let kept = if element.compares_with_keys() && form == Form::Pointer {
            "%sorted_bits"
        } else {
            "%sorted"
        };
        let mut text = String::new();
        match form {
            Form::Aligned => {
                // A selection promises the kept positions alone. When the kept
                // positions are the last of the array, the function moves the kept
                // values and leaves the rest of the array where the caller left the
                // rest: the whole-array store would write back values the network
                // never ordered, and costs a move per register (design decision D26).
                let store = match (self.variant.tail(form, n), self.out()) {
                    // The kept values leave through the array the caller owns.
                    // Nothing of the array the function read reaches memory, so no
                    // position but the kept ones is written (design decision D24).
                    (Some((_, kept)), Some(out)) => {
                        let first = n - kept;
                        let destination = format!("%out[%c0] : memref<{out}x{stored}>");
                        let keys = self.emit_answer_store(&Answer {
                            ind: "  ",
                            sorted: "%sorted",
                            first,
                            count: kept,
                            between: "",
                            destination: &destination,
                        });
                        // The kept values leave beside the kept keys: the two
                        // moves read matching lanes of the two reordered vectors,
                        // so a pair reaches the caller as the pair that entered
                        // together (design decision D18).
                        match &self.carried {
                            Some(carried) => format!(
                                "{keys}\n  %carried_answer = vector.extract_strided_slice \
                                 %sorted_carried {{offsets = [{first}], sizes = [{kept}], \
                                 strides = [1]}} : {} to {}\n  \
                                 vector.store %carried_answer, %out_carried[%c0] : {}, {}\n  ",
                                carried.vector(n),
                                carried.vector(kept),
                                carried.memref(kept),
                                carried.vector(kept),
                            ),
                            None => format!("{keys}\n  "),
                        }
                    }
                    (Some((_, kept)), None) => {
                        let first = n - kept;
                        let destination = format!("%values[%c{first}] : {memref}");
                        let keys = self.emit_answer_store(&Answer {
                            ind: "  ",
                            sorted: "%sorted",
                            first,
                            count: kept,
                            between: "",
                            destination: &destination,
                        });
                        format!("  %c{first} = arith.constant {first} : index\n{keys}\n  ")
                    }
                    // The merged values of a merge function leave through the answer
                    // array the caller holds. The answer array stands at a 64-byte
                    // boundary beside the two input arrays, which the type of the
                    // caller's array guarantees, so the move of the answer says so and
                    // the whole answer leaves in aligned moves (design decision D6).
                    (None, _) if self.merge().is_some() => format!(
                        "  vector.store %sorted, %out[%c0]{aligned} : {memref}, {value}\n  "
                    ),
                    (None, _) => {
                        // A key-value sort writes the sorted keys back to the key
                        // array and the carried values back to the carried array, the
                        // array each value came from. The two moves together keep
                        // every value paired with the key the value entered with
                        // (design decision D18).
                        let mut moved = format!(
                            "  vector.store %sorted, %values[%c0]{aligned} : {memref}, {value}\n"
                        );
                        if let Some(c) = &self.carried {
                            let _ = writeln!(
                                moved,
                                "  vector.store %sorted_carried, %carried[%c0]{aligned} : {}, {}",
                                c.memref(n),
                                c.vector(n),
                            );
                        }
                        moved.push_str("  ");
                        moved
                    }
                };
                let _ = write!(
                    text,
                    "{store}return\n\
                     }}\n"
                );
            }
            Form::Pointer => {
                if let Some(out) = self.out() {
                    // The pointer form of a top-k function hands the values the
                    // network keeps to the array of the caller's own and writes
                    // nothing else: the lanes the mask left out of the read hold the
                    // value that sorts last and reach neither the answer nor the
                    // array the function reads (design decisions D21 and D24).
                    let first = n - out;
                    let destination = format!("%out[%c0] : memref<{out}x{stored}>");
                    let keys = self.emit_answer_store(&Answer {
                        ind: "  ",
                        sorted: kept,
                        first,
                        count: out,
                        between: "",
                        destination: &destination,
                    });
                    let _ = write!(text, "{keys}\n  return\n}}\n");
                } else {
                    let mut moved = format!(
                        "  vector.transfer_write {kept}, %values[%c0], %mask \
                         {{in_bounds = [true]}} : {value}, {memref}\n"
                    );
                    if let Some(carried) = &self.carried {
                        // One mask writes both arrays, so the pairs the caller owns
                        // leave as the pairs that entered, and the write touches no
                        // byte beyond the pairs (design decisions D4, D18 and D21).
                        let _ = writeln!(
                            moved,
                            "  vector.transfer_write %sorted_carried, %carried[%c0], %mask \
                             {{in_bounds = [true]}} : {}, {}",
                            carried.vector(width),
                            carried.memref(n),
                        );
                    }
                    let _ = write!(text, "{moved}  return\n}}\n");
                }
            }
            Form::Parts => {
                text.push_str(&self.divide("%sorted", "", stored, value));
                if let Some(carried) = &self.carried {
                    let (stored, vector) = (carried.element.memory_type(), carried.vector(width));
                    text.push_str(&self.divide("%sorted_carried", "carried_", &stored, &vector));
                }
                text.push_str("  return\n}\n");
            }
            Form::Multi => {
                let moved = match self.out() {
                    // The answers of a top-k function leave through the array of the
                    // caller's own, `out_stride` values apart, while the read arrays
                    // hold the values the caller put there (design decisions D17 and
                    // D24).
                    Some(out) => {
                        let first = n - out;
                        let destination = format!("%answers[%out_offset] : {rows}");
                        let between =
                            format!("{ind}%out_offset = arith.muli %array, %out_stride : index\n");
                        self.emit_answer_store(&Answer {
                            ind,
                            sorted: kept,
                            first,
                            count: out,
                            between: &between,
                            destination: &destination,
                        })
                    }
                    None if wide_move => {
                        // One masked move writes the values of the array and leaves the
                        // padding behind the values unread and unwritten.
                        format!(
                            "{ind}vector.maskedstore %values[%offset], %mask, %sorted : \
                             {rows}, vector<{m}xi1>, {value}"
                        )
                    }
                    None => {
                        format!(
                            "{ind}vector.store %sorted, %values[%offset] : \
                             memref<?x{stored}>, {value}"
                        )
                    }
                };
                let carried = self
                    .carried
                    .as_ref()
                    .map(|carried| {
                        let store = if wide_move {
                            format!(
                                "vector.maskedstore %carried_values[%carried_offset], %mask, \
                                 %sorted_carried : {}, vector<{m}xi1>, {}",
                                carried.rows(),
                                carried.vector(width),
                            )
                        } else {
                            format!(
                                "vector.store %sorted_carried, %carried_values[%carried_offset] \
                                 : {}, {}",
                                carried.rows(),
                                carried.vector(width),
                            )
                        };
                        format!("{ind}{store}\n")
                    })
                    .unwrap_or_default();
                let _ = write!(
                    text,
                    "{moved}\n{carried}  \
                     }}\n  \
                     return\n\
                     }}\n"
                );
            }
        }
        text
    }
}

#[cfg(test)]
mod tests;
