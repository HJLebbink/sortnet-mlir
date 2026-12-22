//! The stage-1 MLIR text of the stable key-value sort of design decision D18: the
//! pack of each key and the position of the key into one wider word, the sort of the
//! words, and the final move that brings the values of the second array to the
//! positions that the sorted words carry.

use super::*;

/// `Permute` names the registers one level of the tree of [`Move::Tree`] reads a
/// permute of: the register alone, or that register and its neighbour.
#[derive(Clone, Copy)]
enum Permute {
    /// The permute reads one register.
    Single,
    /// The permute reads the register and the neighbour of the register.
    Pair,
}

/// `permute_intrinsic` returns the name of the x86 permute that picks the `lanes`
/// values of one register out of that register, or, when `permute` names the pair,
/// out of the pair of registers that the register shares with the neighbour of the
/// register. The two permutes are the two steps that the tree of [`Move::Tree`] is
/// built of. The suffix of the name holds the element and the width of the register
/// that the instruction reads, so the function is where the two are pinned:
/// `llvm.call_intrinsic` takes the name as an opaque string and verifies nothing
/// about the operand types, and `llc` then assembles a permute of another element or
/// a narrower register (`docs/mlir-manual.md`, the pitfall of the permute).
fn permute_intrinsic(carried: Element, lanes: u16, permute: Permute) -> String {
    assert!(
        carried.bits() <= 32,
        "the tree of the stable move holds no {} value, whose register count always \
         reaches the gather",
        carried.name(),
    );
    let element = match (carried.bits(), permute) {
        (8, _) => "qi",
        (16, _) => "hi",
        (_, Permute::Single) => "si",
        (_, Permute::Pair) => "d",
    };
    let name = match permute {
        Permute::Single => "permvar",
        Permute::Pair => "vpermi2var",
    };
    let width = carried.bits() * lanes;
    assert!(
        width.is_power_of_two() && (128..=512).contains(&width),
        "{} values of {} reach no register of the tree",
        lanes,
        carried.name(),
    );
    format!("llvm.x86.avx512.{name}.{element}.{width}")
}

/// The parts one level of the tree of [`Move::Tree`] writes with, shared by every
/// level of one listing.
struct Tree<'a> {
    /// The text the lines go into.
    text: &'a mut String,
    /// The indentation of one line.
    ind: &'a str,
    /// The permute of a pair of registers.
    permute: &'a str,
    /// The vector of one register of values, and the vector of one mask over the
    /// vector.
    one: &'a str,
    flags: &'a str,
    /// The values of the array, one vector per register.
    values: &'a [String],
}

impl Tree<'_> {
    /// `level` appends the lines that move one register of the answer out of the
    /// `width` registers that begin at `lo`, and returns the vector that the lines
    /// name. `chunk` numbers the register of the answer, and `index` names the masked
    /// position of every lane of the register. A pair of registers answers with one
    /// permute, whose index picks between the two registers by the high bit of the
    /// index. A wider span takes the answer of the two halves of the span and picks
    /// between the two halves by the position, which is where the tree reaches beyond
    /// the pair one instruction covers.
    fn level(&mut self, chunk: u16, lo: u16, width: u16, index: &str) -> String {
        let ind = self.ind;
        let one = self.one;
        if width == 2 {
            let lower = &self.values[usize::from(lo)];
            let upper = &self.values[usize::from(lo) + 1];
            let picked = format!("%p{chunk}_{lo}");
            let _ = writeln!(
                self.text,
                "{ind}{picked} = llvm.call_intrinsic \"{}\"({lower}, {index}, {upper}) : \
                 ({one}, {one}, {one}) -> {one}",
                self.permute,
            );
            return picked;
        }
        let half = width / 2;
        let lower = self.level(chunk, lo, half, index);
        let upper = self.level(chunk, lo + half, half, index);
        let branch = lo + half;
        let mask = format!("%m{chunk}_{branch}");
        let _ = writeln!(
            self.text,
            "{ind}{mask} = arith.cmpi uge, {index}, %c{branch} : {one}"
        );
        let picked = format!("%s{chunk}_{lo}_{width}");
        let _ = writeln!(
            self.text,
            "{ind}{picked} = arith.select {mask}, {upper}, {lower} : {}, {one}",
            self.flags,
        );
        picked
    }
}

impl Function {
    /// `packed_stages` returns the MLIR of one stable key-value function of design
    /// decision D18, which [`Function::stages`] does not write: the family sorts no
    /// vector of keys. One word holds the key of a pair in the high half of the word
    /// and the position of that pair in the low half, the plain network of that size
    /// sorts the words, and one move takes the carried values to the positions the
    /// words carry. A compare that exchanges two words exchanges the paired positions
    /// too, and two equal keys are ranked by the position of each key, which is what
    /// keeps the promise the family makes.
    ///
    /// The word is of [`packed_key`], twice the width of the key, so the key and the
    /// position each have a half of the word and never overlap. The position a lane
    /// counts with follows the direction in which the network ranks the compares of
    /// the network, so that a tie between two equal keys always breaks the way the
    /// family promises, and the padding of a network wider than the array counts at
    /// the far end of that field: a padding word then sorts behind every word of the
    /// array even where the array holds the key that sorts last, which a plain sort
    /// may leave free because the padding value of a word equals the value the
    /// padding replaces.
    pub(super) fn packed_stages(&self, variant: &Variant, name: &str) -> String {
        let n = self.length();
        let m = variant.network.inputs();
        let key = self.element();
        let carried = self.carried_type();
        let packed = packed_key(key);
        // The position field has to count every lane the network sorts, and the mask
        // of the move is `m - 1`, which is the field's whole width only for a network
        // whose inputs are a power of two.
        assert!(
            m.is_power_of_two() && u64::from(m) <= (1_u64 << key.bits()),
            "{}: the position half of a {} word counts no {m} lanes",
            self.symbol,
            key.name(),
        );
        let ind = "  ";
        let aligned = aligned_attribute();
        let half = key.bits();
        let memory = format!("vector<{n}x{}>", key.memory_type());
        let key_mem = format!("memref<{n}x{}>", key.memory_type());
        let keys = format!("vector<{n}x{}>", key.sorted_type());
        let words = format!("vector<{n}x{}>", packed.memory_type());
        let wide_words = format!("vector<{m}x{}>", packed.memory_type());
        let values = format!("vector<{n}x{}>", carried.memory_type());
        let value_mem = format!("memref<{n}x{}>", carried.memory_type());
        let movement = self.packed_move(name);
        // The position a lane counts with. An ascending sort ranks the larger word
        // behind, so lane `i` counts up from zero; a descending sort ranks the larger
        // word first, so lane `i` counts down from `m - 1`. Either way the lanes
        // beside the array, which hold the key that sorts last, count at the other
        // end of the field from the lanes of the array, so a lane beside the array
        // cannot share a position with a lane of the array.
        let position = |lane: u16| -> u16 {
            match self.order {
                Order::Ascending => lane,
                Order::Descending if lane < n => m - 1 - lane,
                Order::Descending => lane - n,
            }
        };
        let mut text = self.packed_banner(variant, movement);
        if key.compares_with_keys() {
            text.push_str(
                "// The floats sort in the order of Rust's total_cmp: each value maps to an\n\
                 // integer key, the keys sort as signed integers, and the same mapping\n\
                 // turns them back (design decision D3).\n",
            );
        }
        let _ = write!(
            text,
            "\n#network{m} = {}\n\n",
            network_attribute(variant, None),
        );
        text.push_str(&emit_signature(
            name,
            &format!("%values: {key_mem}, %carried: {value_mem}"),
            &[("c0", 0)],
        ));
        // Every constant of the function, named once at the top of the function.
        if key.compares_with_keys() {
            let _ = writeln!(text, "{ind}%one = arith.constant dense<1> : {keys}");
            let _ = writeln!(
                text,
                "{ind}%sign_shift = arith.constant dense<{}> : {keys}",
                key.bits() - 1,
            );
        }
        let _ = writeln!(text, "{ind}%shift = arith.constant dense<{half}> : {words}");
        let lanes = (0..n)
            .map(|lane| position(lane).to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(
            text,
            "{ind}%low = arith.constant dense<[{lanes}]> : {words}"
        );
        let _ = writeln!(
            text,
            "{ind}%posmask = arith.constant dense<{}> : {words}",
            m - 1,
        );
        if movement == Move::Gather {
            // The two constants hold the gather in place: the vector the gather
            // overwrites, and the mask that reads every lane of the array. The
            // tree needs neither.
            let _ = writeln!(text, "{ind}%zeros = arith.constant dense<0> : {values}");
            let _ = writeln!(
                text,
                "{ind}%every_lane = arith.constant dense<true> : vector<{n}xi1>"
            );
        }
        if m > n {
            // The padding word of one lane beside the array: the key that sorts last
            // in the high half, and a position the sort ranks behind every position of
            // the array in the low half.
            let last = packed.last_key(self.order) << half;
            let filler = (0..m)
                .map(|lane| (last | i128::from(position(lane))).to_string())
                .collect::<Vec<_>>()
                .join(", ");
            let _ = writeln!(
                text,
                "{ind}%filler = arith.constant dense<[{filler}]> : {wide_words}"
            );
        }
        let _ = writeln!(
            text,
            "{ind}%input = vector.load %values[%c0]{aligned} : {key_mem}, {memory}"
        );
        let mut source = "%input";
        let mut source_type = memory.clone();
        if key.compares_with_keys() {
            text.push_str(&emit_float_map(&FloatMap {
                end: End::ToKeys,
                ind,
                bitcast: true,
                values: &memory,
                keys: &keys,
                stem: "input",
                from: "%input",
                bits: "%input_bits",
                to: "%keys",
            }));
            source = "%keys";
            source_type = keys.clone();
        }
        // The key of a pair reaches the high half of the packed word through the wider
        // type of the word, widened the way the plain sort of that type reads the key: a
        // key that compares as signed stays signed, which is what leaves the pack in
        // the order the plain sort of the word orders the values of the word in.
        let extend = if key.is_unsigned() { "extui" } else { "extsi" };
        let _ = writeln!(
            text,
            "{ind}%keys_wide = arith.{extend} {source} : {source_type} to {words}"
        );
        let _ = writeln!(
            text,
            "{ind}%keys_high = arith.shli %keys_wide, %shift : {words}"
        );
        let _ = writeln!(text, "{ind}%packed = arith.ori %keys_high, %low : {words}");
        let attributes = format!(
            "{{network = #network{m}, order = {}, signedness = {}}}",
            self.order.word(),
            packed.signedness(),
        );
        let (operand, operand_type) = if m == n {
            ("%packed", words.clone())
        } else {
            ("%padded", wide_words.clone())
        };
        text.push_str(&emit_apply(&Apply {
            ind,
            results: "%sorted_packed",
            operand,
            payload: "",
            attributes: &attributes,
            operand_type: &operand_type,
            payload_types: "",
            keys: (m > n).then(|| Widen {
                values: "%packed",
                filler: "%filler",
                padded: "%padded",
                sorted_padded: "%sorted_packed",
                sorted: "%sorted_words",
                narrow: &words,
                wide: &wide_words,
                count: n,
            }),
            carried: None,
        }));
        let sorted = if m == n {
            "%sorted_packed"
        } else {
            "%sorted_words"
        };
        // The keys leave through the high half, and the positions through the low one.
        let shift_back = if packed.is_unsigned() {
            "shrui"
        } else {
            "shrsi"
        };
        let _ = writeln!(
            text,
            "{ind}%keys_back = arith.{shift_back} {sorted}, %shift : {words}"
        );
        let _ = writeln!(
            text,
            "{ind}%sorted_keys = arith.trunci %keys_back : {words} to {keys}"
        );
        let mut sorted_keys = "%sorted_keys";
        if key.compares_with_keys() {
            text.push_str(&emit_float_map(&FloatMap {
                end: End::FromKeys,
                ind,
                bitcast: true,
                values: &memory,
                keys: &keys,
                stem: "sorted",
                from: "%sorted_keys",
                bits: "%sorted_map",
                to: "%sorted_out",
            }));
            sorted_keys = "%sorted_out";
        }
        let _ = writeln!(
            text,
            "{ind}vector.store {sorted_keys}, %values[%c0]{aligned} : \
             {key_mem}, {memory}"
        );
        // The mask is the invariant of the whole move: without the mask the move
        // would read at the address the key sits at, and the array holds no such
        // byte.
        let _ = writeln!(
            text,
            "{ind}%low_masked = arith.andi {sorted}, %posmask : {words}"
        );
        let mut masked = "%low_masked".to_string();
        let mut masked_type = words.clone();
        if self.order == Order::Descending {
            // A descending sort ranks the larger word first, so the pack counts the
            // positions back to front. `m - 1` is the field's whole width, so the xor
            // with the mask reads the position of the lane that entered the pack.
            let _ = writeln!(
                text,
                "{ind}%low_flip = arith.xori %low_masked, %posmask : {words}"
            );
            masked = "%low_flip".to_string();
        }
        if packed.bits() > 32 {
            // The count of an index is the width a move of one register indexes at, so
            // the cast keeps the low half of the packed word.
            let _ = writeln!(
                text,
                "{ind}%low_int = arith.trunci {masked} : {masked_type} to vector<{n}xi32>"
            );
            masked = "%low_int".to_string();
            masked_type = format!("vector<{n}xi32>");
        }
        let _ = writeln!(
            text,
            "{ind}%low_sorted = arith.index_cast {masked} : {masked_type} to \
             vector<{n}xindex>"
        );
        match movement {
            Move::Gather => {
                let _ = writeln!(
                    text,
                    "{ind}%moved = \"vector.gather\"(%carried, %c0, %low_sorted, %every_lane, \
                     %zeros) <{{operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>}}> : \
                     ({value_mem}, index, vector<{n}xindex>, vector<{n}xi1>, {values}) -> {values}"
                );
                let _ = writeln!(
                    text,
                    "{ind}vector.store %moved, %carried[%c0]{aligned} : \
                     {value_mem}, {values}"
                );
            }
            Move::Tree => self.packed_tree(&mut text, ind, carried),
        }
        text.push_str("  return\n}\n");
        text
    }

    /// `packed_move` returns the final move of the stable key-value listing that the
    /// file named `name` holds. Only the feature set of 512-bit registers reaches for
    /// the tree, and the aligned name of the family carries the choice of move
    /// ([`Function::name_at`]): the gather is one operation over the whole array, so
    /// every other feature set keeps the gather, and the tree, whose permutes read a
    /// register at a time, belongs to no listing of a narrower feature set. Where the
    /// feature set holds the choice, [`stable_move`] answers the question.
    fn packed_move(&self, name: &str) -> Move {
        let carried = self.carried_type();
        if !name.ends_with(&format!("_{}", top_avx512().name)) {
            return Move::Gather;
        }
        let bits = carried.bits();
        let registers = self.length().div_ceil(top_avx512().register_bits / bits);
        stable_move(self.element(), carried, registers, self.order)
    }

    /// `packed_tree` appends the lines of the move of [`Move::Tree`] to `text`: the
    /// values of the second array, one register at a time, and for every register of
    /// the answer the tree of [`Tree::level`] that picks the value of the register out
    /// of the values. The masked position of a lane is the index of every permute and
    /// every branch, so one index vector serves the whole move.
    fn packed_tree(&self, text: &mut String, ind: &str, carried: Element) {
        let n = self.length();
        let bits = carried.bits();
        // The values of one register of the machine, and the count of registers the
        // array needs. The counts of the family are powers of two, so the array fills
        // the last register of the array exactly.
        let whole = top_avx512().register_bits / bits;
        let lanes = n.min(whole);
        let registers = n / lanes;
        let one = format!("vector<{lanes}x{}>", carried.memory_type());
        let flags = format!("vector<{lanes}xi1>");
        let pair = permute_intrinsic(carried, whole, Permute::Pair);
        let single = permute_intrinsic(carried, lanes, Permute::Single);
        let value_mem = format!("memref<{n}x{}>", carried.memory_type());
        let aligned = aligned_attribute();
        // Every register of the array stands in a separate vector, which the tree
        // reads as many times as the answer has registers.
        let mut values = Vec::new();
        for register in 0..registers {
            let at = if register == 0 {
                "%c0".to_string()
            } else {
                let at = format!("%k{register}");
                let _ = writeln!(
                    text,
                    "{ind}{at} = arith.constant {} : index",
                    register * lanes,
                );
                at
            };
            let vector = format!("%v{register}");
            let _ = writeln!(
                text,
                "{ind}{vector} = vector.load %carried[{at}]{aligned} : \
                 {value_mem}, {one}"
            );
            values.push(vector);
        }
        // The count each branch of the tree compares a position with: the position of
        // the first register of the upper half of the tree, from which a lane at or
        // above the position reads. The constants of the whole move are named once,
        // before the first use of a constant.
        let mut width = 4;
        while width <= registers {
            let mut lo = 0;
            while lo < registers {
                let branch = lo + width / 2;
                let _ = writeln!(
                    text,
                    "{ind}%c{branch} = arith.constant dense<{}> : {one}",
                    branch * lanes,
                );
                lo += width;
            }
            width *= 2;
        }
        for chunk in 0..registers {
            let source = if registers == 1 {
                "%low_sorted".to_string()
            } else {
                let part = format!("%pos{chunk}");
                let _ = writeln!(
                    text,
                    "{ind}{part} = vector.extract_strided_slice %low_sorted \
                     {{offsets = [{}], sizes = [{lanes}], strides = [1]}} : \
                     vector<{n}xindex> to vector<{lanes}xindex>",
                    chunk * lanes,
                );
                part
            };
            let index = format!("%ix{chunk}");
            let _ = writeln!(
                text,
                "{ind}{index} = arith.index_cast {source} : vector<{lanes}xindex> to {one}"
            );
            let answer = if registers == 1 {
                let _ = writeln!(
                    text,
                    "{ind}%p0_0 = llvm.call_intrinsic \"{single}\"(%v0, {index}) : \
                     ({one}, {one}) -> {one}"
                );
                "%p0_0".to_string()
            } else {
                let mut tree = Tree {
                    text,
                    ind,
                    permute: &pair,
                    one: &one,
                    flags: &flags,
                    values: &values,
                };
                tree.level(chunk, 0, registers, &index)
            };
            let at = if chunk == 0 {
                "%c0".to_string()
            } else {
                format!("%k{chunk}")
            };
            let _ = writeln!(
                text,
                "{ind}vector.store {answer}, %carried[{at}]{aligned} : \
                 {value_mem}, {one}"
            );
        }
    }
}

#[cfg(test)]
mod tests;
