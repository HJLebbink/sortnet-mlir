//! The stage-1 MLIR text of the stable key-value sort of design decision D18: the
//! pack of each key and the position of the key into one wider word, the sort of the
//! words, and the final move that brings the values of the second array to the
//! positions that the sorted words carry.

use super::*;

/// `Permute` names the registers one level of the tree of [`Move::Tree`] reads a
/// permute of: the register alone, or that register and the neighbour of the register.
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
    /// The permute of a pair of registers.
    permute: &'a str,
    /// The vector of one register of values.
    one: &'a str,
    /// The vector of one mask over a register of values.
    flags: &'a str,
    /// The number of the register of the answer.
    chunk: u16,
}

impl Tree<'_> {
    /// `level` appends the lines that move the register of the answer out of the `width`
    /// registers `%v<lo>` and up to `text`, and returns the vector that the lines name.
    /// `%ix<chunk>` names the masked position of every lane of the register. A pair of
    /// registers answers with one permute, whose index picks between the two registers by
    /// the high bit of the index. A wider span takes the answer of the two halves of the
    /// span and picks between the two halves by the position, which is where the tree
    /// reaches beyond the pair one instruction covers.
    fn level(&self, text: &mut String, lo: u16, width: u16) -> String {
        let Tree {
            permute,
            one,
            flags,
            chunk,
        } = self;
        let half = width / 2;
        let branch = lo + half;
        if width == 2 {
            let picked = format!("%p{chunk}_{lo}");
            *text += &format!(
                "  {picked} = llvm.call_intrinsic \"{permute}\"(%v{lo}, %ix{chunk}, %v{branch}) : \
                 ({one}, {one}, {one}) -> {one}\n"
            );
            return picked;
        }
        let lower = self.level(text, lo, half);
        let upper = self.level(text, branch, half);
        let (mask, picked) = (
            format!("%m{chunk}_{branch}"),
            format!("%s{chunk}_{lo}_{width}"),
        );
        *text += &format!(
            "  {mask} = arith.cmpi uge, %ix{chunk}, %c{branch} : {one}\n  \
             {picked} = arith.select {mask}, {upper}, {lower} : {flags}, {one}\n"
        );
        picked
    }
}

impl Function {
    /// `packed_stages` returns the MLIR of one stable key-value function of design
    /// decision D18, which [`Function::stage1_named`] does not write: the family sorts no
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
        let half = key.bits();
        let aligned = aligned_attribute();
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
        let position = |lane: u16| match self.order {
            Order::Ascending => lane,
            Order::Descending if lane < n => m - 1 - lane,
            Order::Descending => lane - n,
        };
        // The dense list of the first `count` positions, each beside the key `high`.
        let list = |count: u16, high: i128| {
            let words = (0..count).map(|lane| (high | i128::from(position(lane))).to_string());
            words.collect::<Vec<_>>().join(", ")
        };
        let mut text = self.packed_banner(variant, movement);
        let float = key.compares_with_keys();
        if float {
            text += FLOAT_ORDER;
        }
        text += &format!("\n#network{m} = {}\n\n", network_attribute(variant, None));
        text += &emit_signature(
            name,
            &format!("%values: {key_mem}, %carried: {value_mem}"),
            &[("c0", 0)],
        );
        // Every constant of the function, named once at the top of the function.
        if float {
            text += &format!(
                "  %one = arith.constant dense<1> : {keys}\n  \
                 %sign_shift = arith.constant dense<{}> : {keys}\n",
                half - 1
            );
        }
        text += &format!(
            "  %shift = arith.constant dense<{half}> : {words}\n  \
             %low = arith.constant dense<[{}]> : {words}\n  \
             %posmask = arith.constant dense<{}> : {words}\n",
            list(n, 0),
            m - 1
        );
        if movement == Move::Gather {
            // The two constants hold the gather in place: the vector the gather
            // overwrites, and the mask that reads every lane of the array. The
            // tree needs neither.
            text += &format!(
                "  %zeros = arith.constant dense<0> : {values}\n  \
                 %every_lane = arith.constant dense<true> : vector<{n}xi1>\n"
            );
        }
        if m > n {
            // The padding word of one lane beside the array: the key that sorts last
            // in the high half, and a position the sort ranks behind every position of
            // the array in the low half.
            let filler = list(m, packed.last_key(self.order) << half);
            text += &format!("  %filler = arith.constant dense<[{filler}]> : {wide_words}\n");
        }
        text += &format!("  %input = vector.load %values[%c0]{aligned} : {key_mem}, {memory}\n");
        let (source, source_type) = if float {
            text += &emit_keys_of_floats("  ", true, &memory, &keys);
            ("%keys", &keys)
        } else {
            ("%input", &memory)
        };
        // The key of a pair reaches the high half of the packed word through the wider
        // type of the word, widened the way the plain sort of that type reads the key: a
        // key that compares as signed stays signed, which is what leaves the pack in
        // the order the plain sort of the word orders the values of the word in.
        let (extend, shift_back) = if key.is_unsigned() {
            ("extui", "shrui")
        } else {
            ("extsi", "shrsi")
        };
        text += &format!(
            "  %keys_wide = arith.{extend} {source} : {source_type} to {words}\n  \
             %keys_high = arith.shli %keys_wide, %shift : {words}\n  \
             %packed = arith.ori %keys_high, %low : {words}\n"
        );
        let sorted = if m == n {
            "%sorted_packed"
        } else {
            "%sorted_words"
        };
        let lanes = Lanes {
            plain: "%packed".to_string(),
            filler: "%filler".to_string(),
            padded: "%padded".to_string(),
            sorted_padded: "%sorted_packed".to_string(),
            sorted: sorted.to_string(),
            narrow: words.clone(),
            wide: wide_words,
        };
        text += &emit_apply("  ", (self.order, packed), (n, m), &[lanes]);
        // The keys leave through the high half, and the positions through the low one.
        text += &format!(
            "  %keys_back = arith.{shift_back} {sorted}, %shift : {words}\n  \
             %sorted_keys = arith.trunci %keys_back : {words} to {keys}\n"
        );
        let mut sorted_keys = "%sorted_keys";
        if float {
            let (bits, to) = ("%sorted_map", "%sorted_out");
            text += &emit_floats_of_keys("  ", true, &memory, &keys, bits, to);
            sorted_keys = to;
        }
        // The mask is the invariant of the whole move: without the mask the move
        // would read at the address the key sits at, and the array holds no such
        // byte.
        text += &format!(
            "  vector.store {sorted_keys}, %values[%c0]{aligned} : {key_mem}, {memory}\n  \
             %low_masked = arith.andi {sorted}, %posmask : {words}\n"
        );
        let (mut masked, mut masked_type) = ("%low_masked", words.clone());
        if self.order == Order::Descending {
            // A descending sort ranks the larger word first, so the pack counts the
            // positions back to front. `m - 1` is the field's whole width, so the xor
            // with the mask reads the position of the lane that entered the pack.
            text += &format!("  %low_flip = arith.xori %low_masked, %posmask : {words}\n");
            masked = "%low_flip";
        }
        if packed.bits() > 32 {
            // The count of an index is the width a move of one register indexes at, so
            // the cast keeps the low half of the packed word.
            let int = format!("vector<{n}xi32>");
            text += &format!("  %low_int = arith.trunci {masked} : {masked_type} to {int}\n");
            (masked, masked_type) = ("%low_int", int);
        }
        text += &format!(
            "  %low_sorted = arith.index_cast {masked} : {masked_type} to vector<{n}xindex>\n"
        );
        match movement {
            Move::Gather => {
                text += &format!(
                    "  %moved = \"vector.gather\"(%carried, %c0, %low_sorted, %every_lane, \
                     %zeros) <{{operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>}}> : \
                     ({value_mem}, index, vector<{n}xindex>, vector<{n}xi1>, {values}) -> {values}\n  \
                     vector.store %moved, %carried[%c0]{aligned} : {value_mem}, {values}\n"
                );
            }
            Move::Tree => self.packed_tree(&mut text, carried),
        }
        text + "  return\n}\n"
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
    fn packed_tree(&self, text: &mut String, carried: Element) {
        let n = self.length();
        // The values of one register of the machine, and the count of registers the
        // array needs. The counts of the family are powers of two, so the array fills
        // the last register of the array exactly.
        let whole = top_avx512().register_bits / carried.bits();
        let lanes = n.min(whole);
        let registers = n / lanes;
        let one = format!("vector<{lanes}x{}>", carried.memory_type());
        let place = |register: u16| match register {
            0 => "%carried[%c0]".to_string(),
            _ => format!("%carried[%k{register}]"),
        };
        let memory = format!(
            "{} : memref<{n}x{}>, {one}",
            aligned_attribute(),
            carried.memory_type()
        );
        // Every register of the array stands in a separate vector, which the tree
        // reads as many times as the answer has registers.
        for register in 0..registers {
            if register > 0 {
                let at = register * lanes;
                *text += &format!("  %k{register} = arith.constant {at} : index\n");
            }
            let from = place(register);
            *text += &format!("  %v{register} = vector.load {from}{memory}\n");
        }
        // The count each branch of the tree compares a position with: the position of
        // the first register of the upper half of the tree, from which a lane at or
        // above the position reads. The constants of the whole move are named once,
        // before the first use of a constant.
        let mut width = 4;
        while width <= registers {
            for branch in (width / 2..registers).step_by(usize::from(width)) {
                let at = branch * lanes;
                *text += &format!("  %c{branch} = arith.constant dense<{at}> : {one}\n");
            }
            width *= 2;
        }
        let pair = permute_intrinsic(carried, whole, Permute::Pair);
        let single = permute_intrinsic(carried, lanes, Permute::Single);
        for chunk in 0..registers {
            let mut source = "%low_sorted".to_string();
            if registers > 1 {
                source = format!("%pos{chunk}");
                *text += &format!(
                    "  {source} = vector.extract_strided_slice %low_sorted \
                     {{offsets = [{}], sizes = [{lanes}], strides = [1]}} : \
                     vector<{n}xindex> to vector<{lanes}xindex>\n",
                    chunk * lanes
                );
            }
            *text += &format!(
                "  %ix{chunk} = arith.index_cast {source} : vector<{lanes}xindex> to {one}\n"
            );
            let answer = if registers == 1 {
                *text += &format!(
                    "  %p0_0 = llvm.call_intrinsic \"{single}\"(%v0, %ix0) : \
                     ({one}, {one}) -> {one}\n"
                );
                "%p0_0".to_string()
            } else {
                let tree = Tree {
                    permute: &pair,
                    one: &one,
                    flags: &format!("vector<{lanes}xi1>"),
                    chunk,
                };
                tree.level(text, 0, registers)
            };
            let to = place(chunk);
            *text += &format!("  vector.store {answer}, {to}{memory}\n");
        }
    }
}

#[cfg(test)]
mod tests;
