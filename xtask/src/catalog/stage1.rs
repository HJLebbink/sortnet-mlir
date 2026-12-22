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
        let mut text = self.banner(variant, form);
        text.push_str(&shape.prologue());
        text.push_str(&shape.load());
        let element = self.element();
        let (m, width, ind) = (shape.m, shape.width, shape.ind);
        let (key, value) = (shape.keys(width), shape.stored.vector(width));
        // The masked move of the pointer form carries the bits of a float already, so
        // the form needs no bitcast at either end of the key map.
        let bitcast = form != Form::Pointer;
        if element.compares_with_keys() {
            text.push_str(&emit_keys_of_floats(ind, bitcast, &value, &key));
        }
        let attributes = format!(
            "{{network = #network{m}, order = {}, signedness = {}}}",
            self.order.word(),
            element.signedness(),
        );
        let (plain, padded, sorted_padded, sorted) = if element.compares_with_keys() {
            (
                "%keys",
                "%padded_keys",
                "%sorted_padded_keys",
                "%sorted_keys",
            )
        } else {
            ("%input", "%padded", "%sorted_padded", "%sorted")
        };
        let keys = Lanes {
            plain,
            filler: "%filler",
            padded,
            sorted_padded,
            sorted,
            narrow: key.clone(),
            wide: shape.keys(m),
        };
        // The carried vector of a key-value sort enters the op beside the keys and
        // leaves the op paired with the keys: the second result holds, at every
        // position, the carried value that entered beside the key of the first result
        // there (design decision D18).
        let carried = shape.carried.as_ref().map(|carried| Lanes {
            plain: "%carried_input",
            filler: "%carried_filler",
            padded: "%padded_carried",
            sorted_padded: "%sorted_padded_carried",
            sorted: "%sorted_carried",
            narrow: carried.vector(width),
            wide: carried.vector(m),
        });
        text.push_str(&emit_apply(
            ind,
            &attributes,
            (width, m),
            &keys,
            carried.as_ref(),
        ));
        if element.compares_with_keys() {
            text.push_str(&emit_floats_of_keys(
                ind,
                bitcast,
                &value,
                &key,
                "%sorted_bits",
                "%sorted",
            ));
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
pub(super) struct Lanes<'a> {
    /// The vector the read made.
    pub(super) plain: &'a str,
    /// The constant the lanes beside the values take.
    pub(super) filler: &'a str,
    /// The vector that `plain` and `filler` form, which a wider network reads.
    pub(super) padded: &'a str,
    /// The vector a wider network writes.
    pub(super) sorted_padded: &'a str,
    /// The sorted values.
    pub(super) sorted: &'a str,
    /// The type of `plain` and `sorted`.
    pub(super) narrow: String,
    /// The type of `filler`, `padded` and `sorted_padded`.
    pub(super) wide: String,
}

/// `emit_apply` returns the lines that send the vectors `keys` and `carried` through the
/// `sortnet.apply` of design decision D2. `sizes` holds the count of values of each vector
/// and the count of inputs of the network. When the network is wider, the inserts that pad
/// stand in front of the apply and the extracts that unpad behind the apply.
pub(super) fn emit_apply(
    ind: &str,
    attributes: &str,
    sizes: (u16, u16),
    keys: &Lanes<'_>,
    carried: Option<&Lanes<'_>>,
) -> String {
    let (count, inputs) = sizes;
    let widened = inputs > count;
    let vectors = || std::iter::once(keys).chain(carried);
    let list =
        |part: &dyn Fn(&Lanes<'_>) -> String| vectors().map(part).collect::<Vec<_>>().join(", ");
    let mut text = String::new();
    if widened {
        for lanes in vectors() {
            let _ = writeln!(
                text,
                "{ind}{} = vector.insert_strided_slice {}, {} {{offsets = [0], \
                 strides = [1]}} : {} into {}",
                lanes.padded, lanes.plain, lanes.filler, lanes.narrow, lanes.wide,
            );
        }
    }
    let _ = writeln!(
        text,
        "{ind}{} = sortnet.apply {} {attributes} : {}",
        list(&|lanes| (if widened {
            lanes.sorted_padded
        } else {
            lanes.sorted
        })
        .to_string()),
        list(&|lanes| (if widened { lanes.padded } else { lanes.plain }).to_string()),
        list(&|lanes| (if widened { &lanes.wide } else { &lanes.narrow }).clone()),
    );
    if widened {
        for lanes in vectors() {
            let _ = writeln!(
                text,
                "{ind}{} = vector.extract_strided_slice {} {{offsets = [0], \
                 sizes = [{count}], strides = [1]}} : {} to {}",
                lanes.sorted, lanes.sorted_padded, lanes.wide, lanes.narrow,
            );
        }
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
        let wide_move = form == Form::Multi && m > n && element.hardware().is_some();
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

    /// `sorted` is the name of the vector of sorted values that leaves the function: the
    /// bits of the values in the pointer form of a float that maps.
    fn sorted(&self) -> &'static str {
        if self.form == Form::Pointer && self.function.element().compares_with_keys() {
            "%sorted_bits"
        } else {
            "%sorted"
        }
    }

    /// `parts` is the count of the values in each of the two parts of the parts form.
    fn parts(&self) -> (u16, u16) {
        self.function
            .front()
            .expect("the function has the parts form")
    }

    /// `join` returns the lines that read the two parts of an array of `stored` values into
    /// the vector `result`. `array` stands in front of the names of the two arguments.
    fn join(&self, result: &str, array: &str, stored: &Stored) -> String {
        let (front, last) = self.parts();
        let vector = stored.vector(self.width);
        let (front_memref, front_vector) = (stored.memref(front), stored.vector(front));
        let (last_memref, last_vector) = (stored.memref(last), stored.vector(last));
        format!(
            "  %{array}empty = arith.constant dense<{}> : {vector}\n  \
             %{array}front_read = vector.load %{array}front[%c0] : {front_memref}, {front_vector}\n  \
             %{array}last_read = vector.load %{array}last[%c0] : {last_memref}, {last_vector}\n  \
             %{array}half = vector.insert_strided_slice %{array}front_read, %{array}empty \
             {{offsets = [0], strides = [1]}} : {front_vector} into {vector}\n  \
             {result} = vector.insert_strided_slice %{array}last_read, %{array}half \
             {{offsets = [{front}], strides = [1]}} : {last_vector} into {vector}\n",
            stored.zero(),
        )
    }

    /// `divide` returns the lines that write the vector `sorted` to the two parts that
    /// [`Stage1Shape::join`] reads.
    fn divide(&self, sorted: &str, array: &str, stored: &Stored) -> String {
        let (front, last) = self.parts();
        let vector = stored.vector(self.width);
        let part = |name: &str, from: u16, count: u16| {
            let (part, memref) = (stored.vector(count), stored.memref(count));
            format!(
                "  %{array}{name}_sorted = vector.extract_strided_slice {sorted} \
                 {{offsets = [{from}], sizes = [{count}], strides = [1]}} : {vector} to {part}\n  \
                 vector.store %{array}{name}_sorted, %{array}{name}[%c0] : {memref}, {part}\n"
            )
        };
        part("front", 0, front) + &part("last", front, last)
    }

    /// `place` returns where a whole move of the aligned form or of the multi form finds
    /// one array of `stored` values: the index, the type of the memref, and the alignment
    /// that the move states. The multi form finds the array at `offset`, where the
    /// index of the array meets the stride of the caller. Only the aligned form promises a
    /// 64-byte start, so only a move of the aligned form says so.
    fn place<'b>(&self, offset: &'b str, stored: &Stored) -> (&'b str, String, String) {
        if self.form == Form::Multi {
            (offset, stored.rows(), String::new())
        } else {
            ("%c0", stored.memref(self.n), aligned_attribute())
        }
    }

    /// `read` returns the line that reads one array of `stored` values into the vector
    /// `result`. The lanes behind the mask of a masked read keep `filler`, so a masked read
    /// needs no second step to reach the width of the network.
    fn read(
        &self,
        result: &str,
        array: &str,
        offset: &str,
        filler: &str,
        stored: &Stored,
    ) -> String {
        let Stage1Shape { ind, m, .. } = *self;
        let (at, from, aligned) = self.place(offset, stored);
        let vector = stored.vector(self.width);
        if self.wide_move {
            format!(
                "{ind}{result} = vector.maskedload {array}[{at}], %mask, {filler} : \
                 {from}, vector<{m}xi1>, {vector} into {vector}\n"
            )
        } else {
            format!("{ind}{result} = vector.load {array}[{at}]{aligned} : {from}, {vector}\n")
        }
    }

    /// `write` returns the line that writes the vector `sorted` to one array of `stored`
    /// values, the counterpart of [`Stage1Shape::read`]. A masked write leaves the padding
    /// behind the values unwritten.
    fn write(&self, sorted: &str, array: &str, offset: &str, stored: &Stored) -> String {
        let Stage1Shape { ind, m, .. } = *self;
        let (at, to, aligned) = self.place(offset, stored);
        let vector = stored.vector(self.width);
        if self.wide_move {
            format!(
                "{ind}vector.maskedstore {array}[{at}], %mask, {sorted} : \
                 {to}, vector<{m}xi1>, {vector}\n"
            )
        } else {
            format!("{ind}vector.store {sorted}, {array}[{at}]{aligned} : {to}, {vector}\n")
        }
    }

    /// `answer` returns the lines that hand the last `count` values of the vector `sorted`
    /// to the caller: `result`, the kept values, and the store of `result` to
    /// `destination`, which names an array, the index and the type of the array. `between`
    /// holds the lines that stand between the two.
    fn answer(
        &self,
        result: &str,
        sorted: &str,
        count: u16,
        between: &str,
        destination: &str,
        stored: &Stored,
    ) -> String {
        let (ind, first) = (self.ind, self.n - count);
        let (vector, kept) = (stored.vector(self.width), stored.vector(count));
        format!(
            "{ind}{result} = vector.extract_strided_slice {sorted} {{offsets = [{first}], sizes = \
             [{count}], strides = [1]}} : {vector} to {kept}\n{between}{ind}vector.store {result}, \
             {destination}, {kept}\n"
        )
    }

    /// `arguments` returns the arguments of the function in the syntax of `func.func`.
    fn arguments(&self) -> String {
        let n = self.n;
        let stored = &self.stored;
        let memref = stored.memref(n);
        match self.form {
            // The second array of a top-k function holds the values the network
            // keeps, which the caller owns: nothing of the array the function reads
            // reaches memory (design decision D24). The second array of a key-value
            // function holds the values the function carries beside the keys
            // (design decision D18). A function of both families takes both input
            // arrays and hands back both answer arrays.
            Form::Aligned => match (self.out(), &self.carried) {
                (Some(kept), Some(carried)) => format!(
                    "%values: {memref}, %carried: {}, %out: {}, %out_carried: {}",
                    carried.memref(n),
                    stored.memref(kept),
                    carried.memref(kept),
                ),
                (Some(kept), None) => {
                    format!("%values: {memref}, %out: {}", stored.memref(kept))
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
                        let part = stored.memref(half);
                        format!("%first: {part}, %second: {part}, %out: {memref}")
                    }
                    None => format!("%values: {memref}"),
                },
            },
            // The pointer form of a key-value sort takes the two slices of one
            // pair, the key slice and the value slice, and reads the first
            // `length` places of each (design decision D21). The answers of a
            // top-k function leave through an array of the caller's own; a
            // value sort writes the answer back into the read array (design
            // decision D24).
            Form::Pointer => {
                let carried = self.carried.as_ref().map_or(String::new(), |carried| {
                    format!("%carried: {}, ", carried.memref(n))
                });
                let out = self.out().map_or(String::new(), |kept| {
                    format!(", %out: {}", stored.memref(kept))
                });
                format!("%values: {memref}, {carried}%length: index{out}")
            }
            // The multi form of a key-value sort walks the arrays of keys and
            // the carried arrays at two strides: the two element types differ,
            // so one distance in values cannot answer for both types (design
            // decisions D17 and D18). The multi form of a top-k function answers
            // through an array of the caller's own, at a stride of the answers
            // beside the strides of the read arrays (design decisions D17 and
            // D24).
            Form::Multi => {
                let (carried, carried_stride) =
                    self.carried
                        .as_ref()
                        .map_or((String::new(), ""), |carried| {
                            (
                                format!("%carried: {}, ", carried.memref(n)),
                                ", %carried_stride: index",
                            )
                        });
                let out = self.out().map_or(String::new(), |kept| {
                    format!(", %out: {}, %out_stride: index", stored.memref(kept))
                });
                format!(
                    "%first: {memref}, {carried}%count: index, %stride: \
                     index{carried_stride}{out}"
                )
            }
            Form::Parts => {
                let (front, last) = self.parts();
                let mut arguments = format!(
                    "%front: {}, %last: {}",
                    stored.memref(front),
                    stored.memref(last)
                );
                if let Some(carried) = &self.carried {
                    let (front, last) = (carried.memref(front), carried.memref(last));
                    // Writing to a String cannot fail.
                    let _ = write!(
                        arguments,
                        ", %carried_front: {front}, %carried_last: {last}"
                    );
                }
                arguments
            }
        }
    }

    /// `prologue` returns the comment on the float order, the alias of the
    /// network, the signature, and the constants the form needs before the first
    /// read of the array.
    fn prologue(&self) -> String {
        let Stage1Shape { n, m, .. } = *self;
        let element = self.function.element();
        let mut text = String::new();
        if element.compares_with_keys() {
            text.push_str(FLOAT_ORDER);
        }
        let _ = write!(
            text,
            "\n#network{m} = {}\n\n",
            // The three lists of a selection are on offer only where the store
            // lets the pass leave a position behind.
            network_attribute(
                self.variant,
                self.variant
                    .tail(self.form, n)
                    .map(|(selection, _)| selection)
            ),
        );
        let constants: &[(&str, u32)] = if self.form == Form::Multi {
            &[("c0", 0), ("c1", 1)]
        } else {
            &[("c0", 0)]
        };
        text.push_str(&emit_signature(self.name, &self.arguments(), constants));
        if element.compares_with_keys() {
            let key = self.keys(self.width);
            let _ = write!(
                text,
                "  %sign_shift = arith.constant dense<{}> : {key}\n  \
                 %one = arith.constant dense<1> : {key}\n",
                element.bits() - 1
            );
        }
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
        if self.wide_move {
            // The mask of the read and of the write: the lanes of the array,
            // and none of the padding beside the lanes.
            let _ = writeln!(text, "  %c{n} = arith.constant {n} : index");
            let _ = writeln!(text, "  %mask = vector.create_mask %c{n} : vector<{m}xi1>");
        }
        if self.form == Form::Multi {
            text.push_str(&self.open_loop());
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
        let (n, ind) = (self.n, self.ind);
        let widen = |span: &str, stride: &str, rows: &str, array: &str, count, stored: &Stored| {
            format!(
                "  {span} = arith.muli %count, {stride} : index\n  \
                 {rows} = memref.reinterpret_cast {array} to offset: [0], \
                 sizes: [{span}], strides: [1] : {} to {}\n",
                stored.memref(count),
                stored.rows(),
            )
        };
        let mut text = widen("%span", "%stride", "%values", "%first", n, &self.stored);
        if let Some(carried) = &self.carried {
            text.push_str(&widen(
                "%carried_span",
                "%carried_stride",
                "%carried_values",
                "%carried",
                n,
                carried,
            ));
        }
        if let Some(kept) = self.out() {
            text.push_str(&widen(
                "%answer_span",
                "%out_stride",
                "%answers",
                "%out",
                kept,
                &self.stored,
            ));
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
        text
    }

    /// `load` returns the lines that move one array into the vector the network
    /// sorts, and the carried array of a key-value sort beside the keys. The two reads move
    /// matching lanes, which is what keeps a carried value beside the paired key (design
    /// decision D18).
    fn load(&self) -> String {
        match self.form {
            Form::Parts => {
                let mut text = self.join("%input", "", &self.stored);
                if let Some(carried) = &self.carried {
                    text.push_str(&self.join("%carried_input", "carried_", carried));
                }
                text
            }
            Form::Aligned | Form::Multi => {
                if let Some(half) = self.merge() {
                    return self.load_halves(half);
                }
                let mut text = self.read("%input", "%values", "%offset", "%filler", &self.stored);
                if let Some(carried) = &self.carried {
                    let array = if self.form == Form::Multi {
                        "%carried_values"
                    } else {
                        "%carried"
                    };
                    text.push_str(&self.read(
                        "%carried_input",
                        array,
                        "%carried_offset",
                        "%carried_filler",
                        carried,
                    ));
                }
                text
            }
            Form::Pointer => self.load_masked(),
        }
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

    /// `load_masked` returns the lines of the pointer form that read the first `%length`
    /// values of the slice. One mask moves the keys and the carried values, so no lane
    /// beside the pairs of the caller enters the network (design decisions D4, D18 and
    /// D21).
    fn load_masked(&self) -> String {
        let function = self.function;
        let element = function.element();
        // The padding sits in the bits domain, where the read of a
        // float stays until the key map turns the padding (design decision D3).
        // A sort hands the padded lanes to the far end of the sorted array, so
        // the lanes take the value that sorts last; a function of the top-k
        // family picks the answer of the function from one end of the order
        // alone, so the lanes behind the mask of the function have to sit at
        // the other end, at the opposite value of that order (design decisions
        // D24 and D21).
        let behind = match function.family() {
            Kind::TopK => match function.order {
                Order::Ascending => Order::Descending,
                Order::Descending => Order::Ascending,
            },
            Kind::Sort | Kind::KeyValue | Kind::TopKKeyValue | Kind::GpuSort => function.order,
            // A merge function is read by two whole aligned arrays and
            // answers through a third array, so the family has no masked form
            // whose lanes would need a padding value at all. The stable
            // key-value family holds no masked form either, so no masked read
            // stands in the listing of the family.
            Kind::Merge | Kind::StableKeyValue => {
                unreachable!("{}: its family builds no masked form", function.symbol)
            }
        };
        let loaded = if element.compares_with_keys() {
            "%input_bits"
        } else {
            "%input"
        };
        let read = |result: &str, array: &str, pad: &str, stored: &Stored| {
            format!(
                "  {result} = vector.transfer_read {array}[%c0], {pad}, %mask \
                 {{in_bounds = [true]}} : {}, {}\n",
                stored.memref(self.n),
                stored.vector(self.width),
            )
        };
        let mut text = format!(
            "  %pad = arith.constant {} : {}\n  \
             %mask = vector.create_mask %length : vector<{}xi1>\n{}",
            element.pad(behind),
            self.stored.0,
            self.width,
            read(loaded, "%values", "%pad", &self.stored),
        );
        if let Some(carried) = &self.carried {
            // Nothing reads the carried padding back: the key beside the lane sorts
            // last, so no move writes the lane out. Any value of the type would do.
            let _ = write!(
                text,
                "  %carried_pad = arith.constant {} : {}\n{}",
                function.carried_type().pad(Order::Ascending),
                carried.0,
                read("%carried_input", "%carried", "%carried_pad", carried),
            );
        }
        text
    }

    /// `store` returns the lines that write the sorted vector back to memory and
    /// close the function and the loop of the multi form.
    fn store(&self) -> String {
        let mut text = match self.form {
            Form::Aligned => self.store_aligned(),
            Form::Pointer => self.store_masked(),
            Form::Parts => {
                let mut text = self.divide("%sorted", "", &self.stored);
                if let Some(carried) = &self.carried {
                    text.push_str(&self.divide("%sorted_carried", "carried_", carried));
                }
                text
            }
            Form::Multi => self.store_row() + "  }\n",
        };
        text.push_str("  return\n}\n");
        text
    }

    /// `store_aligned` returns the lines of the aligned form that write the answer.
    fn store_aligned(&self) -> String {
        let (n, stored) = (self.n, &self.stored);
        // A selection promises the kept positions alone. When the kept
        // positions are the last of the array, the function moves the kept
        // values and leaves the rest of the array where the caller left the
        // rest: the whole-array store would write back values the network
        // never ordered, and costs a move per register (design decision D26).
        if let Some((_, kept)) = self.variant.tail(self.form, n) {
            let answer = |destination: &str| {
                self.answer("%answer", "%sorted", kept, "", destination, stored)
            };
            let Some(out) = self.out() else {
                let first = n - kept;
                return format!(
                    "  %c{first} = arith.constant {first} : index\n{}",
                    answer(&format!("%values[%c{first}] : {}", stored.memref(n))),
                );
            };
            // The kept values leave through the array the caller owns.
            // Nothing of the array the function read reaches memory, so no
            // position but the kept ones is written (design decision D24).
            let mut text = answer(&format!("%out[%c0] : {}", stored.memref(out)));
            if let Some(carried) = &self.carried {
                // The kept values leave beside the kept keys: the two
                // moves read matching lanes of the two reordered vectors,
                // so a pair reaches the caller as the pair that entered
                // together (design decision D18).
                text.push_str(&self.answer(
                    "%carried_answer",
                    "%sorted_carried",
                    kept,
                    "",
                    &format!("%out_carried[%c0] : {}", carried.memref(kept)),
                    carried,
                ));
            }
            return text;
        }
        // The merged values of a merge function leave through the answer
        // array the caller holds. The answer array stands at a 64-byte
        // boundary beside the two input arrays, which the type of the
        // caller's array guarantees, so the move of the answer says so and
        // the whole answer leaves in aligned moves (design decision D6).
        let array = if self.merge().is_some() {
            "%out"
        } else {
            "%values"
        };
        // A key-value sort writes the sorted keys back to the key
        // array and the carried values back to the carried array, the
        // array each value came from. The two moves together keep
        // every value paired with the key the value entered with
        // (design decision D18).
        let mut text = self.write("%sorted", array, "%offset", stored);
        if let Some(carried) = &self.carried {
            text.push_str(&self.write("%sorted_carried", "%carried", "%carried_offset", carried));
        }
        text
    }

    /// `store_masked` returns the lines of the pointer form that write the answer.
    fn store_masked(&self) -> String {
        if let Some(out) = self.out() {
            // The pointer form of a top-k function hands the values the
            // network keeps to the array of the caller's own and writes
            // nothing else: the lanes the mask left out of the read hold the
            // value that sorts last and reach neither the answer nor the
            // array the function reads (design decisions D21 and D24).
            let destination = format!("%out[%c0] : {}", self.stored.memref(out));
            return self.answer(
                "%answer",
                self.sorted(),
                out,
                "",
                &destination,
                &self.stored,
            );
        }
        // One mask writes both arrays of a key-value sort, so the pairs the caller owns
        // leave as the pairs that entered, and the write touches no
        // byte beyond the pairs (design decisions D4, D18 and D21).
        let write = |sorted: &str, array: &str, stored: &Stored| {
            format!(
                "  vector.transfer_write {sorted}, {array}[%c0], %mask \
                 {{in_bounds = [true]}} : {}, {}\n",
                stored.vector(self.width),
                stored.memref(self.n),
            )
        };
        let mut text = write(self.sorted(), "%values", &self.stored);
        if let Some(carried) = &self.carried {
            text.push_str(&write("%sorted_carried", "%carried", carried));
        }
        text
    }

    /// `store_row` returns the lines of the multi form that write the answer of one array.
    fn store_row(&self) -> String {
        let (ind, stored) = (self.ind, &self.stored);
        let mut text = match self.out() {
            // The answers of a top-k function leave through the array of the
            // caller's own, `out_stride` values apart, while the read arrays
            // hold the values the caller put there (design decisions D17 and
            // D24).
            Some(out) => self.answer(
                "%answer",
                "%sorted",
                out,
                &format!("{ind}%out_offset = arith.muli %array, %out_stride : index\n"),
                &format!("%answers[%out_offset] : {}", stored.rows()),
                stored,
            ),
            None => self.write("%sorted", "%values", "%offset", stored),
        };
        if let Some(carried) = &self.carried {
            text.push_str(&self.write(
                "%sorted_carried",
                "%carried_values",
                "%carried_offset",
                carried,
            ));
        }
        text
    }
}

#[cfg(test)]
mod tests;
