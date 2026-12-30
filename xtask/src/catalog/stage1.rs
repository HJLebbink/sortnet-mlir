//! The stage-1 MLIR text of a function of the catalog, which the passes of the MLIR
//! dialect `sortnet` lower. The shape of one stage-1 file decides the signature, the
//! prologue, the load of the arrays, the apply of the network and the store of the
//! result. The module `packed` writes the text of the stable key-value sort, and the
//! module `banners` writes the comments above each function.

use super::*;

/// The comment above the function of a float that maps to keys.
pub(super) const FLOAT_ORDER: &str = "// The floats sort in the order of Rust's total_cmp: each value maps to an\n\
     // integer key, the keys sort as signed integers, and the same mapping\n\
     // turns them back (design decision D3).\n";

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
    /// `stage1` returns the MLIR of `form` of the function with the network of `variant`
    /// under the symbol of the form, before any lowering.
    pub(crate) fn stage1(&self, variant: &Variant, form: Form) -> String {
        self.stage1_named(variant, form, &self.form_symbol(form))
    }

    /// `stage1_named` returns the text of [`Function::stage1`] for a function named `name`.
    /// When the network has more inputs than the function has values, the vector the network
    /// sorts is of the network's size and holds the key that sorts last
    /// everywhere else. The padding therefore stays behind the values, and no
    /// memory past the values is written.
    pub(crate) fn stage1_named(&self, variant: &Variant, form: Form, name: &str) -> String {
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
        let element = self.element();
        let (m, width, ind) = (shape.m, shape.width, shape.ind);
        let (key, value) = (shape.keys(width), shape.stored.vector(width));
        let float = element.compares_with_keys();
        // The masked move of the pointer form carries the bits of a float already, so
        // the form needs no bitcast at either end of the key map.
        let bitcast = form != Form::Pointer;
        let mut text = self.banner(variant, form) + &shape.prologue() + &shape.load();
        if float {
            text += &emit_keys_of_floats(ind, bitcast, &value, &key);
        }
        let (plain, end) = if float {
            ("%keys", "_keys")
        } else {
            ("%input", "")
        };
        let keys = Lanes::named(plain, "%filler", end, key.clone(), shape.keys(m));
        // The carried vector of a key-value sort enters the op beside the keys and
        // leaves the op paired with the keys: the second result holds, at every
        // position, the carried value that entered beside the key of the first result
        // there (design decision D18).
        let carried = shape.carried.as_ref().map(|carried| {
            let (narrow, wide) = (carried.vector(width), carried.vector(m));
            Lanes::named(
                "%carried_input",
                "%carried_filler",
                "_carried",
                narrow,
                wide,
            )
        });
        let vectors: Vec<Lanes> = std::iter::once(keys).chain(carried).collect();
        text += &emit_apply(ind, (self.order, element), (width, m), &vectors);
        if float {
            let (bits, to) = ("%sorted_bits", "%sorted");
            text += &emit_floats_of_keys(ind, bitcast, &value, &key, bits, to);
        }
        text + &shape.store()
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

/// `emit_keys_of_floats` returns the lines that turn the values of an array into the
/// keys the network compares (design decision D3): the bitcast of `%input` from the
/// vector type `values` to the vector type `keys`, and the [`key_map`] into `%keys`.
/// `bitcast` is false where the read hands over the bits of the floats as
/// `%input_bits`.
pub(super) fn emit_keys_of_floats(ind: &str, bitcast: bool, values: &str, keys: &str) -> String {
    let cast = if bitcast {
        format!("{ind}%input_bits = arith.bitcast %input : {values} to {keys}\n")
    } else {
        String::new()
    };
    cast + &key_map(ind, keys, "input", "%input_bits", "%keys")
}

/// `emit_floats_of_keys` returns the lines that turn `%sorted_keys` into the values of
/// the array again (design decision D3): the [`key_map`] into `bits`, and the bitcast of
/// `bits` into `to`. `bitcast` is false where the write takes `bits`.
pub(super) fn emit_floats_of_keys(
    ind: &str,
    bitcast: bool,
    values: &str,
    keys: &str,
    bits: &str,
    to: &str,
) -> String {
    let cast = if bitcast {
        format!("{ind}{to} = arith.bitcast {bits} : {keys} to {values}\n")
    } else {
        String::new()
    };
    key_map(ind, keys, "sorted", "%sorted_keys", bits) + &cast
}

/// The names and the types one vector of a stage-1 file has on the way through the
/// network. A network with more inputs than the vector has values reads a wider vector:
/// the lanes beside the values take the filler that sorts last, and only the values
/// come back out of the sorted vector.
pub(super) struct Lanes {
    /// The vector the read made.
    pub(super) plain: String,
    /// The constant the lanes beside the values take.
    pub(super) filler: String,
    /// The vector that `plain` and `filler` form, which a wider network reads.
    pub(super) padded: String,
    /// The vector a wider network writes.
    pub(super) sorted_padded: String,
    /// The sorted values.
    pub(super) sorted: String,
    /// The type of `plain` and `sorted`.
    pub(super) narrow: String,
    /// The type of `filler`, `padded` and `sorted_padded`.
    pub(super) wide: String,
}

impl Lanes {
    /// `named` returns the lanes of the vector `plain` with the padding `filler`. The names
    /// of the three vectors behind the read end in `end`.
    fn named(plain: &str, filler: &str, end: &str, narrow: String, wide: String) -> Lanes {
        Lanes {
            plain: plain.to_string(),
            filler: filler.to_string(),
            padded: format!("%padded{end}"),
            sorted_padded: format!("%sorted_padded{end}"),
            sorted: format!("%sorted{end}"),
            narrow,
            wide,
        }
    }
}

/// `emit_apply` returns the lines that send `vectors`, the keys and then the carried values,
/// through the `sortnet.apply` of design decision D2, which sorts in the order of `by` and
/// compares as the type of `by` does. `sizes` holds the count of values of each vector and
/// the count of inputs of the network. When the network is wider, the inserts that pad stand
/// in front of the apply and the extracts that unpad behind the apply.
pub(super) fn emit_apply(
    ind: &str,
    by: (Order, Element),
    sizes: (u16, u16),
    vectors: &[Lanes],
) -> String {
    let (count, inputs) = sizes;
    let (mut pads, mut unpads) = (String::new(), String::new());
    let mut lists: [Vec<&str>; 3] = Default::default();
    for lanes in vectors {
        let Lanes {
            plain,
            filler,
            padded,
            sorted_padded,
            sorted,
            narrow,
            wide,
        } = lanes;
        let mut words = [sorted, plain, narrow];
        if inputs > count {
            words = [sorted_padded, padded, wide];
            pads += &format!(
                "{ind}{padded} = vector.insert_strided_slice {plain}, {filler} {{offsets = [0], \
                 strides = [1]}} : {narrow} into {wide}\n"
            );
            unpads += &format!(
                "{ind}{sorted} = vector.extract_strided_slice {sorted_padded} {{offsets = [0], \
                 sizes = [{count}], strides = [1]}} : {wide} to {narrow}\n"
            );
        }
        for (list, word) in lists.iter_mut().zip(words) {
            list.push(word);
        }
    }
    let [to, from, types] = lists.map(|list| list.join(", "));
    let (order, signedness) = (by.0.word(), by.1.signedness());
    format!(
        "{pads}{ind}{to} = sortnet.apply {from} {{network = #network{inputs}, order = {order}, \
         signedness = {signedness}}} : {types}\n{unpads}"
    )
}

/// `emit_signature` returns the opening lines of the function of a stage-1 file: the `func.func`
/// line that names the function and the arguments of the function, the opening brace, and the index
/// constants the function names once at the top of the function. Every form of the generic writer
/// and the stable key-value writer open a function that way.
pub(super) fn emit_signature(name: &str, arguments: &str, constants: &[(&str, u32)]) -> String {
    let mut text = format!("func.func @{name}({arguments}) {{\n");
    for (constant, value) in constants {
        let _ = writeln!(text, "  %{constant} = arith.constant {value} : index");
    }
    text
}

/// The MLIR name of the type one value has in memory, and the types built of that name.
/// A key-value sort has one name for the keys and one for the carried values (design
/// decision D18).
struct Stored(String);

impl Stored {
    /// `vector` returns the type of a vector of `count` values.
    fn vector(&self, count: u16) -> String {
        format!("vector<{count}x{}>", self.0)
    }

    /// `memref` returns the type of an array of `count` values.
    fn memref(&self, count: u16) -> String {
        format!("memref<{count}x{}>", self.0)
    }

    /// `rows` returns the type of the whole span of arrays the multi form walks, where
    /// the stride of the caller decides where each array starts.
    fn rows(&self) -> String {
        format!("memref<?x{}>", self.0)
    }

    /// `zero` returns the literal of the value zero.
    fn zero(&self) -> &'static str {
        if self.0.starts_with('i') { "0" } else { "0.0" }
    }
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
    /// The count of values of the array of the function.
    n: u16,
    /// The inputs of the network, at least `n`.
    m: u16,
    /// The lanes of the vector the function moves and sorts.
    width: u16,
    /// The type of one value of the array in memory.
    stored: Stored,
    /// The type of one carried value of a key-value sort, which the function moves
    /// beside the keys, and `None` for every other family (design decision D18). No
    /// compare reads a carried value, so the type says nothing about signedness.
    carried: Option<Stored>,
    /// The name the function in the text carries. The name is the symbol of the
    /// function at every family but the key-value family, which names the function
    /// after the feature set at which the listing of the function stands (design
    /// decision D18).
    name: &'a str,
    /// The indent of a line inside the loop of the multi form.
    ind: &'static str,
    /// Whether the read moves the whole register of the network under a mask.
    wide_move: bool,
}

impl<'a> Stage1Shape<'a> {
    /// `of` returns the shape of the stage-1 file of `function`, with the network
    /// of `variant`, the array access of `form`, and `name` as the name of the
    /// function in the text.
    fn of(function: &'a Function, variant: &'a Variant, form: Form, name: &'a str) -> Self {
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
        let wide_move = form == Form::Multi && m > n && element.needs_power_of_two_lanes();
        Stage1Shape {
            function,
            variant,
            form,
            n,
            m,
            width: if wide_move { m } else { n },
            // The masked form of a float that maps moves the mapped bits of the
            // values, because the key maps the bits (design decision D3). A float
            // the hardware compares moves as the float type in every form.
            stored: Stored(if form == Form::Pointer && element.compares_with_keys() {
                format!("i{}", element.bits())
            } else {
                element.memory_type()
            }),
            carried: function
                .carried()
                .map(|element| Stored(element.memory_type())),
            name,
            // One array sorts at the top level of the function, and the multi form
            // sorts the arrays inside the body of the loop.
            ind: if form == Form::Multi { "    " } else { "  " },
            wide_move,
        }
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
        format!("vector<{count}x{}>", self.function.element().sorted_type())
    }

    /// `parts` is the count of the values in each of the two parts of the parts form.
    fn parts(&self) -> (u16, u16) {
        let parts = self.function.front();
        parts.expect("the function has the parts form")
    }

    /// `arrays` returns the arrays that the function moves: the array of the values, and the
    /// array of the carried values behind the first array where the function has one. Every
    /// move of the file handles both arrays alike, which keeps a carried value beside the
    /// paired key (design decision D18).
    fn arrays(&self) -> Vec<Array<'_>> {
        let multi = self.form == Form::Multi;
        // The pointer form of a float that maps moves the bits of the values.
        let bits = self.form == Form::Pointer && self.function.element().compares_with_keys();
        let values = Array {
            prefix: "",
            stored: &self.stored,
            argument: if multi { "%first" } else { "%values" },
            memref: "%values",
            out: "%out",
            input: if bits { "%input_bits" } else { "%input" },
            sorted: if bits { "%sorted_bits" } else { "%sorted" },
        };
        let carried = self.carried.as_ref().map(|stored| Array {
            prefix: "carried_",
            stored,
            argument: "%carried",
            memref: if multi { "%carried_values" } else { "%carried" },
            out: "%out_carried",
            input: "%carried_input",
            sorted: "%sorted_carried",
        });
        std::iter::once(values).chain(carried).collect()
    }

    /// `join` returns the lines that read the two parts of `array` into one vector.
    fn join(&self, array: &Array<'_>) -> String {
        let Array {
            prefix,
            stored,
            input,
            ..
        } = array;
        let (front, last) = self.parts();
        let vector = stored.vector(self.width);
        let (front_memref, front_vector) = (stored.memref(front), stored.vector(front));
        let (last_memref, last_vector) = (stored.memref(last), stored.vector(last));
        format!(
            "  %{prefix}empty = arith.constant dense<{}> : {vector}\n  \
             %{prefix}front_read = vector.load %{prefix}front[%c0] : {front_memref}, {front_vector}\n  \
             %{prefix}last_read = vector.load %{prefix}last[%c0] : {last_memref}, {last_vector}\n  \
             %{prefix}half = vector.insert_strided_slice %{prefix}front_read, %{prefix}empty \
             {{offsets = [0], strides = [1]}} : {front_vector} into {vector}\n  \
             {input} = vector.insert_strided_slice %{prefix}last_read, %{prefix}half \
             {{offsets = [{front}], strides = [1]}} : {last_vector} into {vector}\n",
            stored.zero(),
        )
    }

    /// `divide` returns the lines that write the sorted vector of `array` to the two parts
    /// that [`Stage1Shape::join`] reads.
    fn divide(&self, array: &Array<'_>) -> String {
        let Array {
            prefix,
            stored,
            sorted,
            ..
        } = array;
        let (front, last) = self.parts();
        let vector = stored.vector(self.width);
        let part = |name: &str, from: u16, count: u16| {
            let (part, memref) = (stored.vector(count), stored.memref(count));
            format!(
                "  %{prefix}{name}_sorted = vector.extract_strided_slice {sorted} \
                 {{offsets = [{from}], sizes = [{count}], strides = [1]}} : {vector} to {part}\n  \
                 vector.store %{prefix}{name}_sorted, %{prefix}{name}[%c0] : {memref}, {part}\n"
            )
        };
        part("front", 0, front) + &part("last", front, last)
    }

    /// `place` returns where a whole move of the aligned form or of the multi form finds
    /// `array`: the index, the type of the memref, and the alignment that the move states.
    /// The multi form finds the array where the index of the array meets the stride of the
    /// caller. Only the aligned form promises a 64-byte start, so only a move of the aligned
    /// form says so.
    fn place(&self, array: &Array<'_>) -> (String, String, String) {
        let stored = array.stored;
        if self.form == Form::Multi {
            let offset = format!("%{}offset", array.prefix);
            (offset, stored.rows(), String::new())
        } else {
            (
                "%c0".to_string(),
                stored.memref(self.n),
                aligned_attribute(),
            )
        }
    }

    /// `read` returns the line that reads `array` into one vector. The lanes behind the mask
    /// of a masked read keep the filler, so a masked read needs no second step to reach the
    /// width of the network.
    fn read(&self, array: &Array<'_>) -> String {
        let Stage1Shape { ind, m, .. } = *self;
        let Array {
            prefix,
            memref,
            input,
            ..
        } = array;
        let (at, from, aligned) = self.place(array);
        let vector = array.stored.vector(self.width);
        if self.wide_move {
            format!(
                "{ind}{input} = vector.maskedload {memref}[{at}], %mask, %{prefix}filler : \
                 {from}, vector<{m}xi1>, {vector} into {vector}\n"
            )
        } else {
            format!("{ind}{input} = vector.load {memref}[{at}]{aligned} : {from}, {vector}\n")
        }
    }

    /// `write` returns the line that writes the sorted vector of `array`, the counterpart of
    /// [`Stage1Shape::read`]. A masked write leaves the padding behind the values unwritten.
    fn write(&self, array: &Array<'_>) -> String {
        let Stage1Shape { ind, m, .. } = *self;
        let sorted = array.sorted;
        // The merged values of a merge function leave through the answer array of the
        // caller. The answer array stands at a 64-byte boundary beside the two input arrays,
        // which the type of the array guarantees, so the whole answer leaves in aligned moves
        // (design decision D6).
        let memref = match self.merge() {
            Some(_) => array.out,
            None => array.memref,
        };
        let (at, to, aligned) = self.place(array);
        let vector = array.stored.vector(self.width);
        if self.wide_move {
            format!(
                "{ind}vector.maskedstore {memref}[{at}], %mask, {sorted} : \
                 {to}, vector<{m}xi1>, {vector}\n"
            )
        } else {
            format!("{ind}vector.store {sorted}, {memref}[{at}]{aligned} : {to}, {vector}\n")
        }
    }

    /// `answer` returns the lines that hand the last `count` values of the sorted vector of
    /// `array` to the caller: the kept values, and the store of the kept values to
    /// `destination`, which names an array, the index and the type of the array. `between`
    /// holds the lines that stand between the two.
    fn answer(&self, array: &Array<'_>, count: u16, between: &str, destination: &str) -> String {
        let Array {
            prefix,
            stored,
            sorted,
            ..
        } = array;
        let (ind, first) = (self.ind, self.n - count);
        let (vector, kept) = (stored.vector(self.width), stored.vector(count));
        format!(
            "{ind}%{prefix}answer = vector.extract_strided_slice {sorted} {{offsets = [{first}], \
             sizes = [{count}], strides = [1]}} : {vector} to {kept}\n{between}{ind}vector.store \
             %{prefix}answer, {destination}, {kept}\n"
        )
    }

    /// `arguments` returns the arguments of the function in the syntax of `func.func`.
    ///
    /// The arrays that the function reads stand first. The two sorted arrays of a merge
    /// function form the whole input, each half the length that the network merges. The
    /// answers of a top-k function leave through arrays of the caller, one per array that the
    /// function reads, and nothing of the read arrays reaches memory (design decision D24).
    /// The multi form walks the arrays of keys, the carried arrays and the answers at separate
    /// strides, because one distance in values cannot answer for two element types (design
    /// decisions D17 and D18).
    fn arguments(&self) -> String {
        let arrays = self.arrays();
        let each = |argument: &dyn Fn(&Array<'_>) -> String| arrays.iter().map(argument).collect();
        let whole = each(&|array| format!("{}: {}", array.argument, array.stored.memref(self.n)));
        let out: Vec<String> = self.out().map_or(Vec::new(), |kept| {
            each(&|array| format!("{}: {}", array.out, array.stored.memref(kept)))
        });
        let index = |name: &str| vec![format!("%{name}: index")];
        let list: Vec<Vec<String>> = match (self.form, self.merge()) {
            (Form::Parts, _) => {
                let (front, last) = self.parts();
                vec![each(&|Array { prefix, stored, .. }| {
                    let (front, last) = (stored.memref(front), stored.memref(last));
                    format!("%{prefix}front: {front}, %{prefix}last: {last}")
                })]
            }
            (Form::Aligned | Form::Pointer | Form::Multi, Some(half)) => {
                let (part, whole) = (self.stored.memref(half), self.stored.memref(self.n));
                vec![vec![format!(
                    "%first: {part}, %second: {part}, %out: {whole}"
                )]]
            }
            (Form::Aligned, None) => vec![whole, out],
            (Form::Pointer, None) => vec![whole, index("length"), out],
            (Form::Multi, None) => {
                let strides = each(&|array| format!("%{}stride: index", array.prefix));
                let mut list = vec![whole, index("count"), strides];
                if !out.is_empty() {
                    list.extend([out, index("out_stride")]);
                }
                list
            }
        };
        list.concat().join(", ")
    }

    /// `prologue` returns the comment on the float order, the alias of the
    /// network, the signature, and the constants the form needs before the first
    /// read of the array.
    fn prologue(&self) -> String {
        let Stage1Shape { n, m, .. } = *self;
        let element = self.function.element();
        let float = element.compares_with_keys();
        let mut text = String::new();
        if float {
            text += FLOAT_ORDER;
        }
        // The three lists of a selection are on offer only where the store
        // lets the pass leave a position behind.
        let kept = self.variant.tail(self.form, n);
        let network = network_attribute(self.variant, kept.map(|(selection, _)| selection));
        text += &format!("\n#network{m} = {network}\n\n");
        let constants: &[(&str, u32)] = if self.form == Form::Multi {
            &[("c0", 0), ("c1", 1)]
        } else {
            &[("c0", 0)]
        };
        text += &emit_signature(self.name, &self.arguments(), constants);
        if float {
            let key = self.keys(self.width);
            text += &format!(
                "  %sign_shift = arith.constant dense<{}> : {key}\n  \
                 %one = arith.constant dense<1> : {key}\n",
                element.bits() - 1
            );
        }
        if m > n {
            // The padding, of the type the network sorts, so that the padding
            // stays behind the values of the array.
            text += &format!(
                "  %filler = arith.constant dense<{}> : {}\n",
                element.filler(self.function.order),
                self.keys(m)
            );
            if let Some(carried) = &self.carried {
                // The carried values of the padding lanes hold no value the
                // function stores: the keys of the padding lanes sort last, so
                // the padding lanes and the carried values of the padding lanes
                // both stay behind the values of the array.
                let vector = carried.vector(m);
                text += &format!("  %carried_filler = arith.constant dense<0> : {vector}\n");
            }
        }
        if self.wide_move {
            // The mask of the read and of the write: the lanes of the array,
            // and none of the padding beside the lanes.
            text += &format!(
                "  %c{n} = arith.constant {n} : index\n  \
                 %mask = vector.create_mask %c{n} : vector<{m}xi1>\n"
            );
        }
        if self.form == Form::Multi {
            text += &self.open_loop();
        }
        text
    }

    /// `open_loop` returns the lines of the multi form from the first cast to the offsets
    /// at the top of the loop (design decision D17). A pointer arrives as the static memref
    /// of the first array, because the bare-pointer calling convention passes only a
    /// pointer. Each cast widens a memref to the `count * stride` values the arrays span,
    /// and an unaligned move reads each array there, so no stride of the caller needs an
    /// alignment. The carried arrays of a key-value sort and the answers of a top-k function
    /// (design decision D24) each span an equal count of arrays at a separate stride.
    fn open_loop(&self) -> String {
        let widen = |span: &str, stride: &str, rows: &str, array: &str, count, stored: &Stored| {
            format!(
                "  {span} = arith.muli %count, {stride} : index\n  \
                 {rows} = memref.reinterpret_cast {array} to offset: [0], \
                 sizes: [{span}], strides: [1] : {} to {}\n",
                stored.memref(count),
                stored.rows(),
            )
        };
        let (mut text, mut offsets) = (String::new(), String::new());
        for array in self.arrays() {
            let prefix = array.prefix;
            let (span, stride) = (format!("%{prefix}span"), format!("%{prefix}stride"));
            let (rows, argument) = (array.memref, array.argument);
            text += &widen(&span, &stride, rows, argument, self.n, array.stored);
            offsets += &format!("    %{prefix}offset = arith.muli %array, {stride} : index\n");
        }
        if let Some(kept) = self.out() {
            let (span, stride) = ("%answer_span", "%out_stride");
            text += &widen(span, stride, "%answers", "%out", kept, &self.stored);
        }
        text + "  scf.for %array = %c0 to %count step %c1 {\n" + &offsets
    }

    /// `load` returns the lines that move one array into the vector the network
    /// sorts, and the carried array of a key-value sort beside the keys. The two reads move
    /// matching lanes, which is what keeps a carried value beside the paired key (design
    /// decision D18).
    fn load(&self) -> String {
        if let Some(half) = self.merge() {
            return self.load_halves(half);
        }
        let arrays = self.arrays();
        let read = arrays.iter().map(|array| match self.form {
            Form::Parts => self.join(array),
            Form::Aligned | Form::Multi => self.read(array),
            Form::Pointer => self.read_masked(array),
        });
        read.collect()
    }

    /// `load_halves` returns the lines that read the two sorted arrays of a merge function,
    /// each of `half` values, one behind the other into `%input`. The value the empty vector
    /// starts at never survives: the two reads write every lane of the vector. The lowering
    /// of the two reads and the two inserts is one aligned move per array and one insert of
    /// the second into the register of the first, so the merge costs nothing beside what
    /// the sort of the values already costs.
    fn load_halves(&self, half: u16) -> String {
        let Stage1Shape { ind, stored, .. } = self;
        let (part, memref) = (stored.vector(half), stored.memref(half));
        let (value, aligned) = (stored.vector(self.width), aligned_attribute());
        format!(
            "{ind}%empty = arith.constant dense<{}> : {value}\n\
             {ind}%input_first = vector.load %first[%c0]{aligned} : {memref}, {part}\n\
             {ind}%input_second = vector.load %second[%c0]{aligned} : {memref}, {part}\n\
             {ind}%lower = vector.insert_strided_slice %input_first, %empty \
             {{offsets = [0], strides = [1]}} : {part} into {value}\n\
             {ind}%input = vector.insert_strided_slice %input_second, %lower \
             {{offsets = [{half}], strides = [1]}} : {part} into {value}\n",
            stored.zero(),
        )
    }

    /// `read_masked` returns the lines of the pointer form that read the first `%length`
    /// values of `array`. One mask moves the keys and the carried values, so no lane
    /// beside the pairs of the caller enters the network (design decisions D4, D18 and
    /// D21).
    fn read_masked(&self, array: &Array<'_>) -> String {
        let function = self.function;
        // The padding sits in the bits domain, where the read of a float stays until the key
        // map turns the padding (design decision D3). A sort hands the padded lanes to the far
        // end of the sorted array, so the lanes take the value that sorts last. A top-k
        // function picks the answer from one end of the order alone, so the lanes behind the
        // mask have to sit at the other end, at the opposite value of the order (design
        // decisions D24 and D21). Nothing reads the carried padding back: the key beside the
        // lane sorts last, so any value of the type would do.
        let (pad, mask) = match function.carried().filter(|_| !array.prefix.is_empty()) {
            Some(carried) => (carried.pad(Order::Ascending), String::new()),
            None => {
                let behind = match (function.family(), function.order) {
                    (Kind::TopK, Order::Ascending) => Order::Descending,
                    (Kind::TopK, Order::Descending) => Order::Ascending,
                    (Kind::Sort | Kind::KeyValue | Kind::TopKKeyValue | Kind::GpuSort, order) => {
                        order
                    }
                    (Kind::Merge | Kind::StableKeyValue, _) => {
                        unreachable!("{}: the family has no masked form", function.symbol)
                    }
                };
                let lanes = self.width;
                let mask = format!("  %mask = vector.create_mask %length : vector<{lanes}xi1>\n");
                (function.element().pad(behind), mask)
            }
        };
        let Array {
            prefix,
            stored,
            memref,
            input,
            ..
        } = array;
        let (from, vector) = (stored.memref(self.n), stored.vector(self.width));
        format!(
            "  %{prefix}pad = arith.constant {pad} : {}\n{mask}  \
             {input} = vector.transfer_read {memref}[%c0], %{prefix}pad, %mask \
             {{in_bounds = [true]}} : {from}, {vector}\n",
            stored.0
        )
    }

    /// `write_masked` returns the line of the pointer form that writes the sorted vector of
    /// `array`, the counterpart of [`Stage1Shape::read_masked`]. The write touches no byte
    /// beyond the values of the caller.
    fn write_masked(&self, array: &Array<'_>) -> String {
        let Array {
            stored,
            memref,
            sorted,
            ..
        } = array;
        let (vector, to) = (stored.vector(self.width), stored.memref(self.n));
        format!(
            "  vector.transfer_write {sorted}, {memref}[%c0], %mask {{in_bounds = [true]}} : \
             {vector}, {to}\n"
        )
    }

    /// `write_whole` is [`Stage1Shape::write_masked`] in whole stores, for a slice of more than
    /// `above` values. Each register in front of the last register goes out as the register
    /// stands. The last store ends at the last value of the slice: one permute picks the lanes
    /// of that store from the last two registers, or from the one register of a short function.
    fn write_whole(&self, array: &Array<'_>) -> String {
        let Array {
            prefix,
            stored,
            memref,
            sorted,
            ..
        } = array;
        let (kind, bits) = stored.0.split_at(1);
        let bits: u16 = bits
            .parse()
            .expect("the type of a value ends in the count of bits");
        let lanes = families::MASKED_BITS / bits;
        let (store, before) = families::whole_stores(bits, self.n);
        let (from, to) = (stored.vector(self.width), stored.memref(self.n));
        let (register, part) = (stored.vector(lanes), stored.vector(store));
        let picks = format!("vector<{lanes}xi{bits}>");
        let places: Vec<String> = (0..lanes).map(|place| place.to_string()).collect();
        let mut text = String::new();
        let slice = |name: &str, of: &str, first: u16, count: u16, ty: &str| {
            format!(
                "  %{prefix}{name} = vector.extract_strided_slice {of} {{offsets = [{first}], sizes = [{count}], \
                 strides = [1]}} : {ty} to {}\n",
                stored.vector(count)
            )
        };
        // The whole stores in front of the last store.
        for first in (0..before).step_by(store.into()) {
            text += &slice(&format!("whole_{first}"), sorted, first, store, &from);
            text += &format!(
                "  %{prefix}at_{first} = arith.constant {first} : index\n  \
                 vector.store %{prefix}whole_{first}, {memref}[%{prefix}at_{first}] : {to}, {part}\n"
            );
        }
        // The register that ends with the last lanes of the vector, with any value behind the
        // lanes.
        let (last, count) = if self.n > lanes {
            (before, self.n - before)
        } else {
            (0, self.n)
        };
        text += &slice("last_lanes", sorted, last, count, &from);
        text += &format!(
            "  %{prefix}behind = arith.constant dense<{}> : {register}\n  \
             %{prefix}last_register = vector.insert_strided_slice %{prefix}last_lanes, %{prefix}behind \
             {{offsets = [0], strides = [1]}} : {} into {register}\n  \
             %{prefix}before = arith.constant {before} : index\n  \
             %{prefix}skipped = arith.subi %length, %{prefix}before : index\n  \
             %{prefix}skipped_lanes = arith.index_cast %{prefix}skipped : index to i{bits}\n  \
             %{prefix}first_pick = vector.broadcast %{prefix}skipped_lanes : i{bits} to {picks}\n  \
             %{prefix}places = arith.constant dense<[{}]> : {picks}\n  \
             %{prefix}picks = arith.addi %{prefix}first_pick, %{prefix}places : {picks}\n",
            stored.zero(),
            stored.vector(count),
            places.join(", "),
        );
        let float = kind == "f";
        let picked = if self.n > lanes {
            text += &slice("second_last", sorted, before - lanes, lanes, &from);
            let name = match (bits, float) {
                (8, _) => "qi",
                (16, _) => "hi",
                (32, false) => "d",
                (32, true) => "ps",
                (_, false) => "q",
                (_, true) => "pd",
            };
            text += &format!(
                "  %{prefix}tail = llvm.call_intrinsic \"llvm.x86.avx512.vpermi2var.{name}.512\"\
                 (%{prefix}second_last, %{prefix}picks, %{prefix}last_register) : \
                 ({register}, {picks}, {register}) -> {register}\n"
            );
            format!("%{prefix}tail")
        } else {
            let name = match (bits, float) {
                (8, _) => "qi",
                (16, _) => "hi",
                (32, false) => "si",
                (32, true) => "sf",
                (_, false) => "di",
                (_, true) => "df",
            };
            text += &format!(
                "  %{prefix}tail = llvm.call_intrinsic \"llvm.x86.avx512.permvar.{name}.512\"\
                 (%{prefix}last_register, %{prefix}picks) : ({register}, {picks}) -> {register}\n"
            );
            text += &slice("tail_lanes", &format!("%{prefix}tail"), 0, store, &register);
            format!("%{prefix}tail_lanes")
        };
        text + &format!(
            "  %{prefix}store = arith.constant {store} : index\n  \
             %{prefix}tail_at = arith.subi %length, %{prefix}store : index\n  \
             vector.store {picked}, {memref}[%{prefix}tail_at] : {to}, {part}\n"
        )
    }

    /// `store` returns the lines that write the sorted vector back to memory and
    /// close the function and the loop of the multi form.
    fn store(&self) -> String {
        let (n, arrays) = (self.n, self.arrays());
        let each =
            |write: &dyn Fn(&Array<'_>) -> String| -> String { arrays.iter().map(write).collect() };
        let text = match (self.form, self.out()) {
            (Form::Parts, _) => each(&|array| self.divide(array)),
            // The kept values of a top-k function leave through the arrays the caller owns.
            // Nothing of the arrays the function read reaches memory, so no position but the
            // kept ones is written. The moves of the keys and of the carried values read
            // matching lanes, so a pair reaches the caller as the pair that entered together
            // (design decisions D18, D21 and D24).
            (Form::Aligned | Form::Pointer, Some(out)) => each(&|array| {
                let to = format!("{}[%c0] : {}", array.out, array.stored.memref(out));
                self.answer(array, out, "", &to)
            }),
            (Form::Multi, Some(out)) => {
                let offset = "    %out_offset = arith.muli %array, %out_stride : index\n";
                let to = format!("%answers[%out_offset] : {}", self.stored.rows());
                self.answer(&arrays[0], out, offset, &to)
            }
            (Form::Pointer, None) => each(&|array| match self.function.above() {
                Some(_) => self.write_whole(array),
                None => self.write_masked(array),
            }),
            (Form::Aligned | Form::Multi, None) => match self.variant.tail(self.form, n) {
                // A selection promises the kept positions alone. When the kept
                // positions are the last of the array, the function moves the kept
                // values and leaves the rest of the array where the caller left the
                // rest: the whole-array store would write back values the network
                // never ordered, and costs a move per register (design decision D26).
                Some((_, kept)) => {
                    let first = n - kept;
                    let to = format!("%values[%c{first}] : {}", self.stored.memref(n));
                    format!("  %c{first} = arith.constant {first} : index\n")
                        + &self.answer(&arrays[0], kept, "", &to)
                }
                None => each(&|array| self.write(array)),
            },
        };
        let end = if self.form == Form::Multi {
            "  }\n"
        } else {
            ""
        };
        text + end + "  return\n}\n"
    }
}

/// One array that a function moves, with the names that the moves of the array use.
struct Array<'a> {
    /// The start of the names of the constants, the offsets and the parts of the array.
    prefix: &'static str,
    /// The type of one value in memory.
    stored: &'a Stored,
    /// The argument of the function.
    argument: &'static str,
    /// The memref that the moves read and write: the argument, or the rows of the multi form.
    memref: &'static str,
    /// The array of the caller that takes the answers.
    out: &'static str,
    /// The vector that a read makes.
    input: &'static str,
    /// The vector that a write takes.
    sorted: &'static str,
}

#[cfg(test)]
mod tests;
