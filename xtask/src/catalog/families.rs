//! The functions of the catalog, family by family: the plain sorts, the top-k
//! selections, the merges, the key-value sorts, the stable key-value sorts and the GPU
//! kernels. The tables of each family decide the lengths, the types and the CPU
//! feature sets that the family builds. The module writes no MLIR.

use super::*;

/// `sorted_by_symbol` returns `functions` in the order of the symbols of the
/// functions. Every family builder ends with the sort, so every list of functions
/// that a run, a test or a binding reads carries one order, which no read of a
/// folder decides (`docs/design-rules.md` rule 8).
pub(crate) fn sorted_by_symbol(mut functions: Vec<Function>) -> Vec<Function> {
    functions.sort_by(|a, b| a.symbol.cmp(&b.symbol));
    functions
}

/// The bytes of the widest register of a CPU feature set without a masked move. The parts form
/// reads and writes whole registers of that width.
const PART_BYTES: u16 = 32;

/// The shortest slice that the drop-in sort hands to a generated function at a CPU feature set
/// without a masked move. Fewer values go to networks in registers.
const SHORTEST_PADDED: u16 = 9;

/// `register_of` returns the count of the values of `element` in [`PART_BYTES`] bytes.
fn register_of(element: Element) -> u16 {
    PART_BYTES / (element.bits() / 8)
}

/// `padded_form` returns the form of a sort of `length` values of `element` that the drop-in
/// sort calls at a CPU feature set without a masked move, and nothing for a size that the
/// drop-in sort passes over (design decision D21). One register goes through an aligned array,
/// and more registers go in whole registers through the parts form.
pub(crate) fn padded_form(element: Element, length: u16) -> Option<Form> {
    let register = register_of(element);
    if length <= register {
        return Some(Form::Aligned);
    }
    let whole = length >= SHORTEST_PADDED && length.is_multiple_of(register);
    whole.then_some(Form::Parts)
}

/// `front_of` returns the count of the values that the parts form of a sort of `length` values
/// of `element` reads from the slice of a caller, and nothing for a function without the form.
/// The drop-in sort takes the smallest size that holds a slice, so every slice of the function
/// is longer than the next smaller size of `lengths`. The front is the whole registers that the
/// shortest of the slices fills.
fn front_of(element: Element, length: u16, lengths: impl Iterator<Item = u16>) -> Option<u16> {
    if element.needs_power_of_two_lanes() || padded_form(element, length) != Some(Form::Parts) {
        return None;
    }
    let smaller = lengths.filter(|&size| size < length && padded_form(element, size).is_some());
    let shortest = smaller.map(|size| size + 1).fold(SHORTEST_PADDED, u16::max);
    let register = register_of(element);
    Some(shortest / register * register).filter(|front| (1..length).contains(front))
}

/// `functions` returns every sort function, sorted by symbol: one for each
/// length the catalog covers, element type and order.
pub(crate) fn functions(inputs: &mut Inputs) -> Result<Vec<Function>, String> {
    let every_length = lengths(&inputs.sorters);
    let mut functions = Vec::new();
    for &length in &every_length {
        for element in Element::ALL {
            // The matrix network of such a type has a power of two of registers, so a size
            // between two powers of two sorts as many registers as the next power of two.
            let between = LENGTHS_WITHOUT_A_NETWORK.contains(&length) && !length.is_power_of_two();
            if between && element.needs_power_of_two_lanes() {
                continue;
            }
            // A CPU feature set builds a type only when the type and the feature
            // set pair, so a function carries the feature sets that build the
            // function, and the function indexes the candidate lists of the
            // function by the feature sets of the function (see
            // [`FeatureSet::builds`]).
            let feature_sets = feature_sets_of(element);
            if feature_sets.is_empty() {
                return Err(format!(
                    "no CPU feature set builds {}: no feature set's llc flags turn on the feature \
                     the type's hardware compare needs, so Element::hardware names a \
                     feature no feature_set asks for",
                    element.name()
                ));
            }
            let candidates = inputs.candidate_lists(length, element, &feature_sets)?;
            for order in Order::ALL {
                functions.push(Function {
                    front: front_of(element, length, every_length.iter().copied()),
                    ..Function::base(
                        ListingKind::Sort { element, length },
                        order,
                        true,
                        feature_sets.clone(),
                        candidates.clone(),
                    )
                });
            }
        }
    }
    Ok(sorted_by_symbol(functions))
}

/// One row of the top-k family table (design decision D24): the count `k` of the
/// values that a function answers with, and the register counts of the sizes that
/// the family holds for `k`. The size in values is the register count times the
/// lanes that one register of the feature set holds of the type. At the AVX-512
/// feature set one row therefore gives the size lists of the family: 32 to 512
/// values of a 32-bit type and 16 to 256 values of a 64-bit type. A narrower
/// register gives the row the smaller sizes of the row. A shape that the builder of
/// design decision D24 cannot prove is no function of the family, which is what
/// fixes a row: a selection network needs a power of two of the registers and of
/// the lanes, and one group of the selection network holds one lane per kept value
/// (`SortingNetwork::selection`). Another `k` of the family is one new row.
///
/// The row of `k = 8` holds every register count of the family. The row of another
/// `k` holds the register counts of the row that are at least `2 k`, so an array
/// always holds at least twice as many values as the function of the array answers
/// with: a selection of half an array answers no better than a sort of the array.
const TOPK_ROWS: [(u16, &[u16]); 3] = [(4, &[8, 16, 32]), (8, &[2, 4, 8, 16, 32]), (16, &[32])];
/// The element types of the family: every type of design decision D3 whose width
/// the AVX-512 feature set compares, from 8 to 64 bits. The two 16-bit floats are
/// absent, because only the two feature sets that offer the hardware compare of the
/// two floats build the two floats (design decision D6). The merge family keeps a
/// copy of the ten types in [`MERGE_ELEMENTS`], whose comment gives the reason that
/// holds for the merge family.
const TOP_ELEMENTS: [Element; 10] = [
    Element::U8,
    Element::I8,
    Element::U16,
    Element::I16,
    Element::U32,
    Element::I32,
    Element::F32,
    Element::U64,
    Element::I64,
    Element::F64,
];
/// `top_avx512` returns the CPU feature set that the family was built at: the row
/// of [`FEATURE_SETS`] named `avx512`, whose token `Avx512` proves and whose
/// instructions compare every type of [`TOP_ELEMENTS`] (design decision D6). The
/// family that carries a value beside every key stays at the AVX-512 feature set:
/// design decision D24 measured the carried route of the family at the AVX-512
/// feature set alone.
pub(super) fn top_avx512() -> &'static FeatureSet {
    FeatureSet::row("avx512")
}
/// The register counts of [`TOPK_ROWS`] that the AVX-512 feature set builds. The row
/// of a CPU feature set names the register counts of the feature set in
/// [`FeatureSet::topk_registers`]. A row without a count holds no function of the
/// two top-k families: the two feature sets of the hardware compare of a 16-bit
/// float compare none of the types of the families (design decision D6). A listing
/// holds one register of the feature set of the listing per part of the array and
/// reads the whole array every round, so the register count is what a feature set
/// runs out of. Where the register allocator has no register left, the register
/// allocator leaves a value on the stack, and a listing that spilled costs more per
/// call than the instruction count of the listing says. Each list below the AVX-512
/// feature set holds the register counts whose listing keeps every register that
/// the listing asks for, plus the single count beside the register counts where the
/// model of design decision D22 still makes the selection cheaper than the plain
/// sort of the values. The list of the AVX-512 feature set is the family as design
/// decision D24 built the family, and a row of the family that spilled stays in the
/// list.
///
/// The counts are read off the stack column of `generated/instruction-counts.md`.
pub(crate) const TOPK_AVX512_REGISTERS: [u16; 5] = [2, 4, 8, 16, 32];
/// The register counts of [`TOPK_ROWS`] at the AVX2 and SSE4.2 feature sets. A
/// listing of two registers already leaves two values of an 8-bit type on the stack
/// and nothing beside the two values, and a listing of four registers spills between
/// six and fourteen values; the model still answers each listing cheaper than the
/// plain sort of the keys, and a listing of eight spills between forty and fifty
/// values.
pub(crate) const TOPK_NARROW_X86_REGISTERS: [u16; 2] = [2, 4];
/// The register counts of [`TOPK_ROWS`] at the two Arm feature sets. The first stack
/// access stands in a listing of eight registers, and only of an 8-bit type: four
/// values, again cheaper than the plain sort. The two Arm feature sets hold equal
/// counts, because the SVE2 listing of a shape equals the NEON listing of the shape
/// wherever design decision D23 keeps only the NEON listing.
pub(crate) const TOPK_ARM_REGISTERS: [u16; 3] = [2, 4, 8];
/// The shapes that the parameter check builds: `k`, the element type, and the count
/// of values of the array.
/// `crates/sort-functions/sortnet-mlir/tests/topk.rs` calls the two methods and
/// compares each answer with the `k` largest values of a plain sort of one input,
/// which is what shows that `k` reaches the network builder, the listing and the
/// binding by the path that a row of the family table takes. The two shapes are no
/// rows of the family table: the checks of the family name the two shapes alone,
/// and no dispatcher names the two shapes (design decision D24).
const TOPK_CHECKS: [(u16, Element, u16); 2] = [(4, Element::U32, 64), (16, Element::U32, 64)];

/// `topk_groups` returns the groups of CPU feature sets that one function of the
/// family holds, in the order of [`FEATURE_SETS`]. The two Arm
/// feature sets of one shape share a function, because the choice of design
/// decision D23 compares the NEON listing of a form with the SVE2 listing of the
/// form and writes only the cheaper listing, which needs both listings in hand. The
/// two Arm feature sets hold one register width, so the shape of one Arm feature
/// set is the shape of the other Arm feature set. Every other feature set is a
/// group of one, whose symbol names the feature set, the way design decision D24
/// named the family.
fn topk_groups() -> Vec<Vec<&'static FeatureSet>> {
    let sets: Vec<&'static FeatureSet> = FEATURE_SETS
        .iter()
        .filter(|feature_set| topk_at(feature_set))
        .collect();
    let mut groups: Vec<Vec<&'static FeatureSet>> = Vec::new();
    for candidate in &sets {
        if delegate_row(candidate).is_some() {
            continue;
        }
        let mut group = vec![*candidate];
        group.extend(
            sets.iter()
                .filter(|other| shares_one_listing(candidate, other))
                .copied(),
        );
        groups.push(group);
    }
    groups
}

/// `shares_one_listing` tells whether the family holds the shape of `other` beside
/// the shape of `candidate`, because the listing of `other` stands in for the
/// listing of `candidate`. `other` runs the listing of `candidate` in place of the
/// listing of `other`, so the choice between the two listings of a form reads the
/// two listings (design decision D23).
fn shares_one_listing(candidate: &FeatureSet, other: &FeatureSet) -> bool {
    delegate_row(other).is_some_and(|listing| std::ptr::eq(listing, candidate))
}

/// `topk_holds` tells whether the family builds a listing of `registers` registers
/// at `feature_set`, which the register allocator of the feature set still pays for
/// without leaving a value on the stack. A feature set outside the family holds no
/// count.
fn topk_holds(feature_set: &FeatureSet, registers: u16) -> bool {
    feature_set.topk_registers.contains(&registers)
}

/// `topk_at` tells whether the top-k families of design decision D24 build the
/// functions of the families at `feature_set`, which is a feature set whose row
/// holds a register count in [`FeatureSet::topk_registers`].
pub(crate) fn topk_at(feature_set: &FeatureSet) -> bool {
    !feature_set.topk_registers.is_empty()
}

/// `topk_lanes` returns how many values of `element` one register of the family's
/// feature set holds. Every lane of every register of a function takes part in the
/// network of the function, and one lane of the last register holds one kept value.
fn topk_lanes(feature_set: &FeatureSet, element: Element) -> u16 {
    let bits = element.bits();
    feature_set.register_bits / bits
}

/// One shape of the top-k families, as [`topk_shapes`] hands the shape to a family:
/// the count of values that the function keeps, the count of registers of the array
/// of the function, the lanes that one register of the feature set of the function
/// holds, the width that the function sorts, the feature sets at which the function
/// stands, and the order of the answers of the function.
struct TopkShape<'a, W> {
    /// The count of values the function keeps.
    k: u16,
    /// The count of registers of the array of the function.
    registers: u16,
    /// The lanes that one register of the feature set holds.
    lanes: u16,
    /// The width that the function sorts: one element type, or the key and the
    /// carried type of a function that moves a value beside every key.
    width: &'a W,
    /// The feature sets that the function stands at, which hold the listing of the
    /// function.
    feature_sets: &'a [&'static FeatureSet],
}

/// `topk_shapes` walks the shapes that the two top-k families share and hands each
/// shape to `keep`. For every `k` and register row of [`TOPK_ROWS`], every width of
/// `widths` whose key type the register of `feature_sets` holds in at least `k`
/// lanes, and every register count of the row that every feature set pays for, the
/// walk builds the network that moves the `k` largest values onto the last `k`
/// channels of the array and calls `keep` once for each order. `key` names the type
/// of one key of a width, and `answers` tells whether a width answers anything for
/// an array of `length` values. The [`Inputs`] of the run hold every network that
/// the walk made, so the walk builds each network once.
fn topk_shapes<W>(
    inputs: &mut Inputs,
    feature_sets: &[&'static FeatureSet],
    widths: &[W],
    key: impl Fn(&W) -> Element,
    answers: impl Fn(&W, u16) -> bool,
    mut keep: impl FnMut(&TopkShape<'_, W>, &SelectionNetwork, Order),
) -> Result<(), String> {
    for (k, registers) in TOPK_ROWS {
        let sorter = inputs.group_sorter(k)?;
        for width in widths {
            let lanes = topk_lanes(feature_sets[0], key(width));
            if lanes < k {
                continue;
            }
            for &registers in registers {
                if !feature_sets.iter().all(|held| topk_holds(held, registers)) {
                    continue;
                }
                if !answers(width, registers * lanes) {
                    continue;
                }
                let selection =
                    selection_network(&sorter, k, registers, lanes, &mut inputs.selections)?;
                let shape = TopkShape {
                    k,
                    registers,
                    lanes,
                    width,
                    feature_sets,
                };
                for order in Order::ALL {
                    keep(&shape, &selection, order);
                }
            }
        }
    }
    Ok(())
}

/// `topk_functions` returns the functions of the top-k family (design decision
/// D24): one for each `k` and register count of [`TOPK_ROWS`] that a group of
/// [`topk_groups`] holds, each element type of [`TOP_ELEMENTS`] and each order. The
/// ascending form of a shape moves the `k` largest values of the array onto the
/// last `k` positions of the array. The descending form applies the network of the
/// ascending form with every compare taken the other way round, which keeps the
/// `k` smallest values on the `k` positions: a compare that sends the larger value of
/// a pair to the higher position becomes one that sends the smaller value there.
/// Both forms hand the kept positions to the caller through an array that the
/// caller owns.
///
/// The answers come out in any order, so neither form is a sort: the order that a
/// function carries says which end of the array the answers of the function come
/// from, and how a float of the type of the function maps to a key (design
/// decision D3).
///
/// The array holds a whole number of the registers of the feature set, so every
/// lane of every register takes part in the network. How many values one register
/// holds decides the sizes: at AVX-512 a register holds 64 of an 8-bit type, 32 of
/// a 16-bit type, 16 of a 32-bit type and 8 of a 64-bit type, so one list of
/// register counts gives the lists of sizes of the four widths, and a narrower
/// register gives one row the smaller sizes of the row. A type whose register
/// holds fewer lanes than `k` holds no function of that `k`, because one group of a
/// selection network keeps one value per lane of the last register.
/// [`topk_holds`] drops the register counts whose listing a feature set cannot pay
/// for.
pub(crate) fn topk_functions(inputs: &mut Inputs) -> Result<Vec<Function>, String> {
    let mut functions = Vec::new();
    for group in topk_groups() {
        topk_shapes(
            inputs,
            &group,
            &TOP_ELEMENTS,
            |element| *element,
            |_, _| true,
            |shape, selection, order| {
                functions.push(Function::topk(
                    selection,
                    shape.k,
                    *shape.width,
                    shape.feature_sets,
                    shape.registers,
                    shape.lanes,
                    order,
                ));
            },
        )?;
    }
    Ok(sorted_by_symbol(functions))
}

/// `topk_check_functions` returns the top-k functions of [`TOPK_CHECKS`], which
/// `cargo xtask gen` lowers and binds like a row of the family table and which only
/// the parameter check of `crates/sort-functions/sortnet-mlir/tests/topk.rs` calls.
/// A shape of the check that the builder cannot prove is an error rather than
/// nothing at all: the check names the two methods of a shape, and a missing method
/// has to say why.
pub(crate) fn topk_check_functions(inputs: &mut Inputs) -> Result<Vec<Function>, String> {
    let mut functions = Vec::new();
    for (k, element, length) in TOPK_CHECKS {
        let sorter = inputs.group_sorter(k)?;
        let lanes = topk_lanes(top_avx512(), element);
        let name = element.name();
        if lanes < k {
            return Err(format!(
                "the check of the {k} largest of {length} {name} needs a register of {k} lanes, \
                 and {} holds {lanes} of {name}",
                top_avx512().name
            ));
        }
        let registers = length.checked_div(lanes).filter(|&registers| {
            length % lanes == 0 && registers != 0 && registers.is_power_of_two()
        });
        let Some(registers) = registers else {
            return Err(format!(
                "the check of the {k} largest of {length} {name} names a size that is no power \
                 of two of the {lanes} lanes of {}",
                top_avx512().name
            ));
        };
        let selection = selection_network(&sorter, k, registers, lanes, &mut inputs.selections)?;
        // The parameter check builds a shape to prove the contract of the shape, at
        // the aligned listing alone: nothing dispatches the two extra forms of a
        // shape that no caller names, and every gen run would pay to lower the two
        // extra forms.
        let mut function = Function::topk(
            &selection,
            k,
            element,
            &[top_avx512()],
            registers,
            lanes,
            Order::Ascending,
        );
        function.extra_forms = false;
        functions.push(function);
    }
    Ok(sorted_by_symbol(functions))
}

/// The sizes of the merge family: the count `n` of values of each of the two sorted
/// arrays that a function reads, so that the network of the function takes `2n` and
/// the answer array of the function holds `2n`. The family stops where the sorts
/// stop, which is what "the limit of the sorts" means for a merge: the merge of `n`
/// and `n` is the merge of the two halves of an array of the size that a sort
/// already reaches, and every type and feature set that builds a sort of `2n` builds
/// the merge beside the sort. Each size is a power of two, as every size of the
/// catalog is, because both the lanes of a register and the registers of a listing
/// count in powers of two.
const MERGE_SIZES: [u16; 7] = [4, 8, 16, 32, 64, 128, 256];

/// The element types of the merge family: the ten of [`TOP_ELEMENTS`], which are the
/// types of design decision D3 that the five feature sets of the catalog compare. The
/// two 16-bit floats stand out of both families for a shared reason and a separate
/// one: design decision D24 keeps the two floats closed because the masked padding of
/// the feature set of the two floats would need two fillers, and the merge family
/// keeps the two floats closed because no listing of either float has ever run on
/// hardware.
const MERGE_ELEMENTS: [Element; 10] = TOP_ELEMENTS;

/// `merge_functions` returns the functions of the merge family: one per size of
/// [`MERGE_SIZES`], per type of [`MERGE_ELEMENTS`] and per end of the order. The
/// network of a size is built once for the twenty functions of that size, because
/// building a merge means proving the merge: `(n + 1)²` zero-one inputs, 66049
/// inputs at the widest size of the family.
pub(crate) fn merge_functions() -> Result<Vec<Function>, String> {
    let mut functions = Vec::new();
    for half in MERGE_SIZES {
        let merge = merge_network(half)?;
        for element in MERGE_ELEMENTS {
            for order in Order::ALL {
                functions.push(Function::merge(half, element, order, &merge));
            }
        }
    }
    Ok(sorted_by_symbol(functions))
}

/// `merge_network` returns Batcher's odd-even merge of two sorted parts of `part`
/// values each, the network behind
/// `cargo xtask network batcher --left part --right part`.
///
/// [`MergeNetwork::batcher`] is that routine, and [`MergeNetwork::batcher`] proves
/// what the routine builds over every pair of sorted halves of 0s and 1s,
/// `(part + 1)` squared inputs. A value of the `MergeNetwork` type is therefore the
/// proof that the catalog needs before the catalog hands a network to a listing
/// (`docs/design-rules.md` rule 1).
fn merge_network(part: u16) -> Result<MergeNetwork, String> {
    let half = NonZeroU16::new(part).ok_or("a part of a merge holds at least one value")?;
    MergeNetwork::batcher(half, half)
        .map_err(|e| format!("the merge of two sorted parts of {part} values: {e}"))
}

/// `topk_check_shape` tells whether `function` is one of the shapes of
/// [`TOPK_CHECKS`], which the parameter check of
/// `crates/sort-functions/sortnet-mlir/tests/topk.rs` builds. The two shapes are no
/// rows of the family table, so the bindings list of the family leaves the two
/// shapes out while the listings and methods of the two shapes are written like any
/// other. The check names a shape by the `k` of the shape, the type of the shape and
/// the size of the shape alone, so a row of the family at another feature set that
/// reads one count of one type is a row and not a check: only the AVX-512 function
/// of such a shape is the check, which the parameter check builds at the AVX-512
/// feature set alone.
pub(crate) fn topk_check_shape(function: &Function) -> bool {
    function.family() == Kind::TopK
        && function.order == Order::Ascending
        && function.feature_sets.len() == 1
        && std::ptr::eq(function.feature_sets[0], top_avx512())
        && TOPK_CHECKS.iter().any(|(k, element, length)| {
            function.k() == Some(*k)
                && function.element() == *element
                && function.length() == *length
        })
}

/// The key and value types of the top-k family that answers with the values beside
/// the keys of the family (design decisions D24 and D18). The `u32` value beside a
/// `u32` key and the `u32` value beside a `u64` key are the two pairs whose carried
/// vector design decision D24 measured cheapest, and a `u32` value stands beside
/// every key of the family. Beside the `u32` value the family takes the value of the
/// width of the key, wherever the key-value sort of design decision D18 has that
/// pair: `u64` beside a 64-bit key, `u16` beside a 16-bit key and `u8` beside
/// an 8-bit key. No other combination: a value of another width names no position
/// that the two families answer with.
///
/// A key of either 16-bit float type stays out, because the two 16-bit float types
/// build at the two feature sets that offer the hardware compare of the two floats
/// alone (design decision D6), and the family stands at one feature set. A float of
/// the other two widths reaches the op as the integer key of design decision D3,
/// because the stage-1 text maps the keys before the apply and maps the keys back
/// after the apply. The carried vector takes no part in the mapping: the pass decides
/// a move with an integer compare of the keys, which the hardware minimum and maximum
/// of a float cannot answer for a pair that holds a NaN (design decisions D3 and
/// D18).
const TOPK_KV_PAIRS: [(Element, Element); 17] = [
    (Element::U8, Element::U32),
    (Element::U8, Element::U8),
    (Element::I8, Element::U32),
    (Element::I8, Element::U8),
    (Element::U16, Element::U32),
    (Element::U16, Element::U16),
    (Element::I16, Element::U32),
    (Element::I16, Element::U16),
    (Element::U32, Element::U32),
    (Element::I32, Element::U32),
    (Element::F32, Element::U32),
    (Element::U64, Element::U32),
    (Element::U64, Element::U64),
    (Element::I64, Element::U32),
    (Element::I64, Element::U64),
    (Element::F64, Element::U32),
    (Element::F64, Element::U64),
];

/// `carried_counts_positions` tells whether a value of type `value` counts every
/// position of an array of `length` keys. The family carries the source of a key: the
/// argsort input hands the values array the positions `0 .. length - 1`, and a value
/// that cannot reach the last position names no pair of the array (design decision
/// D18). The checks of the family hand the positions in for the reason that the
/// argsort has the positions, so a pair that cannot count the positions is no
/// function of the family.
fn carried_counts_positions(value: Element, length: u16) -> bool {
    // The length of an array is a `u16`, so a value of 32 bits or more already
    // counts every position that the caller could hand to the value.
    value.bits() >= 32 || u64::from(length) <= (1_u64 << value.bits())
}

/// `topk_kv_functions` returns the functions of the top-k family that carries a
/// value beside every key: one for each `k` and register count of [`TOPK_ROWS`] that
/// [`topk_holds`] keeps at the AVX-512 feature set, each pair of [`TOPK_KV_PAIRS`]
/// and each order (design decisions D24 and D18). Each function reads the array of
/// keys and the array beside the array of keys, and answers with the `k` keys that
/// one end of the order names, in an array that the caller owns, beside the values
/// that entered at the positions of the keys. The ascending form keeps the `k`
/// largest keys, and the descending form runs the network of the ascending form with
/// every compare taken the other way round and keeps the `k` smallest keys, the way
/// the plain top-k family answers at both ends of the order. The two answers come out
/// in any order, and neither input array is written.
///
/// The sizes are the sizes of the plain top-k family at one `k` and feature set,
/// because the two families share one network: a register of the feature set holds
/// 64 values of an 8-bit type, 32 of a 16-bit type, 16 of a 32-bit type and 8 of a
/// 64-bit type, so one list of register counts gives the lists of sizes of the four
/// widths.
/// A type whose register holds fewer lanes than `k` holds no function of that `k`,
/// because one group of a selection network keeps one value per lane of the last
/// register, and [`carried_counts_positions`] drops the shapes whose value type
/// counts no position of so long an array.
///
/// The family stays at the AVX-512 feature set, where design decision D24 measured
/// the family and where the key-value sort of design decision D18 stands for a
/// matching reason: a carried value moves under a single decision per pair of design
/// decision D18, and only the instructions of the AVX-512 feature set write a permute
/// with such a mask, so a lower feature set pays a whole extra select per layer for
/// every carried vector (see [`kv_family_at`]). The list
/// of the family names one network per function besides the two arrays, and the check
/// of the family rebuilds exactly that network to follow the values, so a second
/// feature set of one shape would need a second network of the shape on one line.
pub(crate) fn topk_kv_functions(inputs: &mut Inputs) -> Result<Vec<Function>, String> {
    let mut functions = Vec::new();
    topk_shapes(
        inputs,
        &[top_avx512()],
        &TOPK_KV_PAIRS,
        |(element, _)| *element,
        |(_, carried), length| carried_counts_positions(*carried, length),
        |shape, selection, order| {
            functions.push(Function::topk_key_value(
                selection,
                shape.k,
                *shape.width,
                shape.feature_sets,
                shape.registers,
                shape.lanes,
                order,
            ));
        },
    )?;
    Ok(sorted_by_symbol(functions))
}

/// `topk_sorter_file` returns the file of the network that sorts one group of `k`
/// lanes, which is the base that every selection network of the family copies onto
/// the groups of the selection network.
pub(crate) fn topk_sorter_file(k: u16) -> String {
    format!("data/sort-{k:03}.txt")
}

/// `topk_sorter` returns the network of [`topk_sorter_file`], which sorts one
/// group of `k` lanes.
pub(crate) fn topk_sorter(root: &Path, k: u16) -> Result<SortingNetwork, String> {
    let file = topk_sorter_file(k);
    let path = root.join(&file);
    let read = data::read(&path).map_err(|e| format!("{file}: {e}"))?;
    let DataNetwork::Sorting(sorting) = read.network else {
        return Err(format!("{file} is not a sorting network"));
    };
    Ok(sorting)
}

/// `selection_network` returns the network that moves the `k` largest of
/// `registers` registers of `lanes` lanes onto the last `k` channels of the array,
/// where `sorter` sorts one group of `k` lanes. `built` holds every shape built so
/// far, so that the builder builds each shape once. The construction proves every
/// round as the construction appends the round (`SortingNetwork::selection`,
/// `docs/design-rules.md` rule 1).
pub(crate) fn selection_network(
    sorter: &SortingNetwork,
    k: u16,
    registers: u16,
    lanes: u16,
    built: &mut BTreeMap<(u16, u16, u16), SelectionNetwork>,
) -> Result<SelectionNetwork, String> {
    cached(built, (k, registers, lanes), || {
        let (registers, lanes) = (
            NonZeroU16::new(registers).ok_or("a selection network takes no register")?,
            NonZeroU16::new(lanes).ok_or("a register of a selection network holds no lane")?,
        );
        sorter
            .selection(registers, lanes)
            .map_err(|e| format!("{}: {e}", topk_sorter_file(k)))
    })
}

/// The key and carried types of the key-value family of design decision D18, with
/// the carried type each key was measured with. The pass compares keys with
/// `arith.cmpi`, and the hardware minimum and maximum of a float answer a pair
/// that holds a NaN with either value of the pair, so a key is never a float that
/// the hardware compares: a float key reaches the op as the integer key of design
/// decision D3, because the stage-1 text maps the keys before the apply and maps
/// the keys back after the apply. The carried vector takes no part in the mapping,
/// so the type of the carried value is an integer in every pair. The four float
/// pairs are the twins, at the key width of the matching integer pair, of the pairs
/// `u32`/`u32`, `u32`/`u8`, `u64`/`u32` and `u64`/`u64`; a 16-bit float key stays
/// out, because the 16-bit float key builds at two feature sets alone. The four
/// 8-bit pairs carry a `u8` or a `u16`, the two widths that name a position of an
/// array that the family sorts: a `u8` names one position of up to 256 keys, and a
/// `u16` names one position of an array too wide for a `u8` to count.
const KV_PAIRS: [(Element, Element); 18] = [
    (Element::U8, Element::U8),
    (Element::I8, Element::U8),
    (Element::U8, Element::U16),
    (Element::I8, Element::U16),
    (Element::U16, Element::U16),
    (Element::I16, Element::U16),
    (Element::U32, Element::U32),
    (Element::I32, Element::U32),
    (Element::U32, Element::U8),
    (Element::I32, Element::U8),
    (Element::U64, Element::U32),
    (Element::I64, Element::U32),
    (Element::U64, Element::U64),
    (Element::I64, Element::U64),
    (Element::F32, Element::U32),
    (Element::F32, Element::U8),
    (Element::F64, Element::U32),
    (Element::F64, Element::U64),
];
/// The key counts of the family at the AVX-512 feature set. Every count is a power
/// of two, so no network needs a padding lane, and one list of counts serves every
/// key width: at 256 `u8` keys the array is four 512-bit registers of 64 keys each.
/// None is above 256: at 512 `u64` keys the keys and the carried values together
/// need 64 registers, and D18 measured what that costs the stack.
pub(crate) const KV_LENGTHS: [u16; 5] = [16, 32, 64, 128, 256];

/// `kv_largest_lengths` returns the two largest key counts of [`KV_LENGTHS`]: the second
/// largest first, then the largest. The key-value drop-in sort of design decision D21
/// declines every count above the largest.
pub(crate) fn kv_largest_lengths() -> (u16, u16) {
    let [.., second_largest, largest] = KV_LENGTHS;
    (second_largest, largest)
}

/// The key counts of the family at every feature set below AVX-512. Design decision
/// D18 measured that every pair of the family spills from eight keys up on a machine
/// of 16 registers. A 128- or 256-key array of the narrow feature sets is 16 or 32
/// registers of keys beside the count of registers of carried values: the counts
/// above one register of the widest key type are slow code, so the family stops at 64
/// keys at the narrow feature sets.
pub(crate) const KV_NARROW_LENGTHS: [u16; 3] = [16, 32, 64];
/// The pairs that AVX2 also sorts at [`KV_AVX2_LENGTH`] keys. The keys and the values of such a
/// pair fill 32 registers, and the function takes less time than two functions of 64 pairs and
/// a split (design decision D21). Pairs of two 64-bit fields fill 64 registers and take more
/// time.
const KV_AVX2_PAIRS: [(Element, Element); 2] =
    [(Element::U32, Element::U32), (Element::I32, Element::U32)];
/// The largest key count of the family at AVX2.
const KV_AVX2_LENGTH: u16 = 128;

/// `kv_avx2` returns the AVX2 feature set, the only feature set that holds [`KV_AVX2_LENGTH`]
/// keys for the pairs of [`KV_AVX2_PAIRS`]. [`FeatureSet::row`] stops the run on a name that
/// names no row, so a misspelled name cannot move the count to no feature set.
fn kv_avx2() -> &'static FeatureSet {
    FeatureSet::row("avx2")
}
/// The key counts that a pair of the family holds below the shortest count of every
/// pair, keyed by the pair. The key-value drop-in sort of design decision D21 gives a
/// call the smallest generated size that holds the pairs of the call, and the
/// shortest size of the family holds 16 pairs, so a call of eight pairs runs the
/// whole network of 16. A pair joins the table here when the short listing of the
/// pair sorts the counts of the pair over five per cent faster than the network of
/// 16, which is the range that the drop-in sort reaches: a caller of the family names
/// a size and can name the short size too. A pair that gains nothing keeps no row.
const KV_SHORT_LENGTHS: [((Element, Element), &[u16]); 6] = [
    ((Element::U32, Element::U32), &KV_SHORT_4_8),
    ((Element::I32, Element::U32), &KV_SHORT_4_8),
    ((Element::F32, Element::U32), &KV_SHORT_4_8),
    ((Element::U64, Element::U64), &KV_SHORT_4_8),
    ((Element::I64, Element::U64), &KV_SHORT_4_8),
    ((Element::F64, Element::U64), &KV_SHORT_4_8),
];
/// The two short counts of the pairs above. Eight pairs of the widest key of the
/// family fill one register, and four pairs fill half of the register.
const KV_SHORT_4_8: [u16; 2] = [4, 8];

/// `kv_short_lengths` returns the key counts `pair` has below the shortest count of the
/// family, and nothing for a pair that has none.
fn kv_short_lengths(pair: (Element, Element)) -> &'static [u16] {
    KV_SHORT_LENGTHS
        .iter()
        .find(|(short_pair, _)| *short_pair == pair)
        .map_or(&[], |(_, lengths)| *lengths)
}

/// `kv_family_at` tells whether the key-value family of design decision D18 builds the
/// functions of the family at `feature_set`, which is a feature set whose row holds a
/// key count in [`FeatureSet::kv_lengths`].
fn kv_family_at(feature_set: &FeatureSet) -> bool {
    !feature_set.kv_lengths.is_empty()
}

/// `kv_at` tells whether the family has a function of `length` keys at `feature_set`
/// for `pair`, a key type and the type that the key carries: the feature set has to
/// be one of the family, build the key type, and hold the count. AVX2 holds one count
/// more for the pairs of [`KV_AVX2_PAIRS`]. The short counts of
/// `pair` stand at the AVX-512 feature set alone. The key-value drop-in sort of
/// design decision D21 reaches a generated listing only at the AVX-512 feature set,
/// and the counts below 16 pairs are the counts that the drop-in sort brings.
fn kv_at(feature_set: &FeatureSet, pair: (Element, Element), length: u16) -> bool {
    kv_family_at(feature_set)
        && feature_set.builds(pair.0)
        && (feature_set.kv_lengths.contains(&length)
            || (std::ptr::eq(feature_set, kv_avx2())
                && length == KV_AVX2_LENGTH
                && KV_AVX2_PAIRS.contains(&pair))
            || (std::ptr::eq(feature_set, top_avx512())
                && kv_short_lengths(pair).contains(&length)))
}

/// `kv_functions` returns the key-value functions of the family: one for each pair
/// of [`KV_PAIRS`], each count of [`KV_LENGTHS`] and each order, beside the short
/// counts of [`KV_SHORT_LENGTHS`] of the pairs that hold the short counts. Each
/// function sorts the keys of the function and moves the carried values beside the
/// keys.
///
/// One function stands at every feature set that builds the key type of the function
/// and holds the count of the function, the way a value sort does, so that the picker
/// of design decision D6 has one listing of the function to choose among. The two
/// orders of one pair and count keep one copy of the candidate networks of the plain
/// sort of the keys of the pair at each feature set, and the model of a feature set
/// keeps the cheaper of the two carried listings of the feature set, because the
/// carried vector adds a compare and a permute to every layer and so changes what the
/// two networks cost (design decisions D1 and D22). The two Arm feature sets share one
/// function for the reason that the plain sorts give: the choice between the two
/// listings of the function reads the two listings (design decision D23).
pub(crate) fn kv_functions(inputs: &mut Inputs) -> Result<Vec<Function>, String> {
    let mut functions = Vec::new();
    for (element, carried) in KV_PAIRS {
        let pair = (element, carried);
        let short = kv_short_lengths(pair);
        for length in KV_LENGTHS.iter().copied().chain(short.iter().copied()) {
            let feature_sets: Vec<&'static FeatureSet> = FEATURE_SETS
                .iter()
                .filter(|candidate| kv_at(candidate, pair, length))
                .collect();
            if feature_sets.is_empty() {
                continue;
            }
            let candidates = inputs.candidate_lists(length, element, &feature_sets)?;
            for order in Order::ALL {
                // The splits sort the parts of every pair of slices in ascending order, so the
                // drop-in sort calls no descending function. Keys and values of one width share
                // the counts of the parts.
                let calls = order == Order::Ascending && element.bits() == carried.bits();
                let lengths = KV_LENGTHS.into_iter();
                functions.push(Function {
                    front: calls.then(|| front_of(element, length, lengths)).flatten(),
                    ..Function::key_value(
                        candidates.clone(),
                        feature_sets.clone(),
                        element,
                        carried,
                        length,
                        order,
                    )
                });
            }
        }
    }
    Ok(sorted_by_symbol(functions))
}

/// The key and carried types of the stable key-value family of design decision D18: the
/// 12 pairs whose key fills at most half a machine word, so the key of a pair and
/// position fit in one word of 64 bits. No pair has a 64-bit key: the position would
/// leave the key no half to live in. A key is never a float the hardware compares, for
/// the reason [`KV_PAIRS`] gives, and the carried type is an integer of the width that
/// counts a position of the array, as [`carried_counts_positions`] checks.
const STABLE_KV_PAIRS: [(Element, Element); 12] = [
    (Element::U8, Element::U8),
    (Element::U8, Element::U16),
    (Element::I8, Element::U8),
    (Element::I8, Element::U16),
    (Element::U16, Element::U16),
    (Element::I16, Element::U16),
    (Element::U32, Element::U8),
    (Element::U32, Element::U32),
    (Element::I32, Element::U8),
    (Element::I32, Element::U32),
    (Element::F32, Element::U8),
    (Element::F32, Element::U32),
];

/// `packed_key` returns the type that a stable key-value sort orders the keys of the
/// sort in: the key type of twice the width, unsigned where the key compares as
/// unsigned and signed where the key compares as signed. A word of that type that
/// holds the key of [`Element`] in the high half of the word and a position in the
/// low half of the word then orders as the plain sort of that type orders the keys,
/// which is what lets the stable function apply the plain network of the size
/// (design decision D18).
pub(super) fn packed_key(key: Element) -> Element {
    match key {
        Element::U8 => Element::U16,
        Element::I8 => Element::I16,
        Element::U16 => Element::U32,
        Element::I16 => Element::I32,
        Element::U32 => Element::U64,
        Element::I32 => Element::I64,
        // A float key reaches the network through the integer key of design decision D3,
        // which compares as signed, so the half of the word carries that key.
        Element::F32 => Element::I64,
        // A 64-bit key has no stable form, and the two 16-bit floats build at the two
        // feature sets that offer the hardware compare of the two floats alone
        // (design decisions D6 and D18). The table above holds no such key.
        Element::U64 | Element::I64 | Element::F64 | Element::F16 | Element::BF16 => {
            unreachable!("the stable key-value family holds no {} key", key.name())
        }
    }
}

/// The final move of a stable key-value listing of design decision D18: the way the
/// values of the second array reach the positions the sorted words carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Move {
    /// One `vector.gather` reads every value at the position of the value. The gather
    /// is the only move that the stage text holds without an operation of a backend
    /// dialect.
    Gather,
    /// A tree of permutes of two registers each, with one `arith.select` at every
    /// branch of the tree. `vector.shuffle` takes no dynamic mask in the MLIR of the
    /// pass, so the permutes are `llvm` dialect operations. The tree stands at the
    /// feature set of 512-bit registers alone, where `llvm-mca` models the tree
    /// cheaper than the gather (`docs/stable-move-cost.md`).
    Tree,
}

/// `stable_move` returns the move that `llvm-mca` models in fewer cycles for a stable
/// key-value listing of `key` keys whose values of `carried` fill `registers` of the
/// machine, sorted `order`, measured over both moves at the AVX-512 feature set
/// (`docs/stable-move-cost.md`, "Both moves at AVX-512").
///
/// The gather reads one value per instruction, so the gather falls behind as soon as
/// a value is wide enough to spill the array over four registers: at four, eight or
/// sixteen registers of 32-bit values, and at four, eight, sixteen or thirty-two
/// registers of 64-bit values. A narrower value fills a register so thickly that the
/// tree wins at every count.
///
/// Two measurements break that shape. The mapping of design decision D3 changes what
/// the two moves cost each other for `f32` keys of `u32` values, and there the gather
/// is cheaper at two registers and the tree at four. The descending sort of `u32`
/// values at two registers ranks the two moves the other way round from the ascending
/// sort of one cell, which is why the order is an argument.
pub(super) fn stable_move(key: Element, carried: Element, registers: u16, order: Order) -> Move {
    match carried.bits() {
        32 => {
            // The mapping of design decision D3 is worth a register of permutes.
            if key == Element::F32 && carried == Element::U32 {
                return match registers {
                    1 | 4 => Move::Tree,
                    _ => Move::Gather,
                };
            }
            // At two registers the descending sort measured 141.64 cycles for the
            // gather and 145.25 for the tree, and the ascending sort reverses the two
            // results.
            if registers >= 4 || (registers == 2 && order == Order::Descending) {
                Move::Gather
            } else {
                Move::Tree
            }
        }
        64 => {
            if registers >= 4 {
                Move::Gather
            } else {
                Move::Tree
            }
        }
        _ => Move::Tree,
    }
}

/// `stable_kv_at` tells whether the family has a function of `length` keys of `key`
/// at `feature_set`: the feature set has to stand at the family, build both the key
/// type and the wider type that the pack needs, and hold the count. The counts and
/// the feature sets are the counts and the feature sets of the plain key-value
/// family ([`FeatureSet::kv_lengths`] and [`kv_family_at`]), because
/// the pack sorts with the plain network of the size of the pack at the feature sets
/// of the plain key-value family (design decision D18).
fn stable_kv_at(feature_set: &FeatureSet, key: Element, length: u16) -> bool {
    kv_family_at(feature_set)
        && feature_set.builds(key)
        && feature_set.builds(packed_key(key))
        && feature_set.kv_lengths.contains(&length)
}

/// `stable_kv_functions` returns the stable key-value functions of the family: one for
/// each pair of [`STABLE_KV_PAIRS`], each count of [`KV_LENGTHS`] and each order (design
/// decision D18). Each function packs the key and the position of every pair into one
/// wider word, sorts the words with the plain network of the size, and moves the
/// carried values to the positions that the words take. Two equal keys therefore
/// leave with the values of the keys in the order that the keys entered in, a promise
/// that the carried form of [`kv_functions`] leaves free.
///
/// The candidates are the candidates of the plain sort of the packed type at the
/// count and feature set of the function: the network orders words of the packed
/// type, so the network is the network that the feature set would run on an array of
/// the words, and the model of the feature set keeps the cheaper of the two
/// candidates, the way the model does for every other family (design decision D22).
/// One function stands at every feature set that builds both types of the function
/// and holds the count, and the two Arm feature sets share one function for the
/// reason that the plain sorts give: the choice between the two listings of the
/// function reads the two listings (design decision D23).
/// The family holds the aligned form alone: what a slice of keys, or many arrays at a
/// stride, leaves the position field of is an open question the checks have to see
/// answered for one array first.
pub(crate) fn stable_kv_functions(inputs: &mut Inputs) -> Result<Vec<Function>, String> {
    let mut functions = Vec::new();
    for (key, carried) in STABLE_KV_PAIRS {
        for &length in &KV_LENGTHS {
            let feature_sets: Vec<&'static FeatureSet> = FEATURE_SETS
                .iter()
                .filter(|candidate| stable_kv_at(candidate, key, length))
                .collect();
            if feature_sets.is_empty() {
                continue;
            }
            let candidates = inputs.candidate_lists(length, packed_key(key), &feature_sets)?;
            for order in Order::ALL {
                functions.push(Function::stable_key_value(
                    candidates.clone(),
                    feature_sets.clone(),
                    key,
                    carried,
                    length,
                    order,
                ));
            }
        }
    }
    Ok(sorted_by_symbol(functions))
}

/// The widest thread of the GPU layout: the 16 keys a single thread holds in the
/// registers of the thread, which is the register file that won the trials of
/// `docs/research-cuda.md` at 32 and at 64 keys.
const GPU_WIDEST_THREAD: u16 = 16;

/// The GPU architecture that the kernel family is built for, in the name of a kernel
/// and in the name of the PTX file of the kernel. An NVIDIA GeForce GTX 1630 is
/// compute capability 7.5, and design decision D12 names the card as the GPU for
/// development and timing.
pub(crate) const GPU_ARCH: &str = "sm75";

/// The version tag a GPU kernel name carries, the way the symbol of a CPU listing
/// carries the part of the crate version that semver compares.
pub(crate) const GPU_VERSION: &str = "v0_1";

/// The key type of a GPU kernel and the array sizes that the kernel answers. A
/// 32-bit key runs at each of the three sizes whose winning mapping the trials
/// timed; a 64-bit key runs at 64 keys alone, which is the single 64-bit size the
/// trials ran. Both orders of every row are a case.
const GPU_TYPES: [(Element, &[u16]); 4] = [
    (Element::U32, &[16, 32, 64]),
    (Element::I32, &[16, 32, 64]),
    (Element::U64, &[64]),
    (Element::I64, &[64]),
];

/// `gpu_keys_per_thread` returns how many keys one thread holds for an array of
/// `keys` keys: the widest thread that the trials won with, or half the array where
/// the array is too small to fill one widest thread, which is the case of 16 keys.
/// The pass derives the two numbers from the size and keeps no table of the two
/// numbers per case (`dialect/lib/GpuKernelLowering.h`).
pub(crate) fn gpu_keys_per_thread(keys: u16) -> u16 {
    (keys / 2).min(GPU_WIDEST_THREAD)
}

/// `gpu_threads_per_array` returns how many neighbouring threads hold one array of
/// `keys` keys.
pub(crate) fn gpu_threads_per_array(keys: u16) -> u16 {
    keys / gpu_keys_per_thread(keys)
}

/// `gpu_functions` returns the GPU kernel family: one function per case the pass
/// `--sortnet-to-gpu` answers. The pass rejects everything outside the cases of the
/// table, with the rule that the pass breaks in the message of the pass
/// (`dialect/lib/SortnetToGpuPass.cpp`), so the table and the pass hold one scope,
/// and a row here that the pass refuses would stop the run.
///
/// The network of a case is the matrix construction of design decision D1 that the
/// layout asks for: `gpu_keys_per_thread` registers of as many lanes, whose
/// columns the network of `data/` for that many keys sorts. Position
/// `register * lanes + lane` is one register of the thread named by `lane`, which is
/// how the kernel reads the keys of the kernel.
pub(crate) fn gpu_functions(root: &Path) -> Result<Vec<Function>, String> {
    let sorters = sorters(root)?;
    let mut matrices = BTreeMap::new();
    let mut functions = Vec::new();
    for (element, sizes) in GPU_TYPES {
        for &length in sizes {
            for order in Order::ALL {
                let registers = gpu_keys_per_thread(length);
                let lanes = gpu_threads_per_array(length);
                let (columns, base) = sorters.get(&registers).ok_or_else(|| {
                    format!(
                        "the GPU kernel of {length} {} keys needs a network of {registers} \
                         inputs in data/ to sort its columns",
                        element.name()
                    )
                })?;
                let network =
                    matrix_network(registers, lanes, columns, &base.phrase(), &mut matrices)?;
                let variant = Variant {
                    network,
                    source: Source::Matrix {
                        columns: base.clone(),
                        registers,
                        lanes,
                    },
                    selection: None,
                };
                functions.push(Function::gpu_sort(element, length, order, variant));
            }
        }
    }
    Ok(sorted_by_symbol(functions))
}

/// `feature_sets_of` returns the CPU feature sets that build `element`, in the order of
/// [`FEATURE_SETS`]. A function indexes the candidate lists of the function by the
/// feature sets, so both constructors of [`Function`] get the feature sets in one way.
pub(super) fn feature_sets_of(element: Element) -> Vec<&'static FeatureSet> {
    FEATURE_SETS
        .iter()
        .filter(|feature_set| feature_set.builds(element))
        .collect()
}

impl Function {
    /// `topk` returns the top-k function of `element` that answers with the `k`
    /// values `order` names of the input array, over `registers` registers of
    /// `lanes` lanes, so the input array holds `registers * lanes` values (design
    /// decision D24). The whole input array takes part in the network, so every
    /// lane of every register is a network position, and the network's promise
    /// holds the `k` values on the last `k` positions: the ascending form keeps
    /// the `k` largest there, and the descending form runs that network with every
    /// compare the other way round, which keeps the `k` smallest.
    ///
    /// The symbol names the CPU feature set whose listing the function has, because
    /// the family was built at the single feature set whose instructions compare the
    /// type, and that feature set is the only feature set most of the function has
    /// (design decision D6). The `k` answers come out in any order, and the function
    /// writes only the answers: the input array keeps every value the caller left there,
    /// and the caller reads the answers from a separate answer array.
    ///
    /// The two forms that design decision D21 and D17 name stand at the AVX-512
    /// feature set alone, which is the single one whose masked move the pointer
    /// form needs, and [`Function::forms`] is what keeps both there. The only
    /// caller that builds a shape to prove a parameter contract clears the flag
    /// after building the shape, because nothing dispatches the forms of a shape no
    /// caller names.
    fn topk(
        selection: &SelectionNetwork,
        k: u16,
        element: Element,
        feature_sets: &[&'static FeatureSet],
        registers: u16,
        lanes: u16,
        order: Order,
    ) -> Function {
        let length = registers * lanes;
        let count = feature_sets.len();
        Function::base(
            ListingKind::TopK { element, length, k },
            order,
            true,
            feature_sets.to_vec(),
            Function::single_candidate(
                Function::selection_variant(selection, k, registers, lanes),
                count,
            ),
        )
    }

    /// `topk_key_value` returns the top-k function of `k`, `pair` and `order`:
    /// `pair` names the type of the keys and the type of the values that stand
    /// beside the keys, and the network moves the `k` keys `order` names, the
    /// largest or the smallest, over `registers` registers of `lanes` lanes, beside
    /// the values that entered beside the keys (design decisions D24 and D18). The
    /// keys and the values arrive in two arrays the function only reads, and the two
    /// answers leave through arrays the caller owns.
    ///
    /// A carried value moves with the key beside which the value stands: every
    /// compare that moves a key moves the paired value too, under the single
    /// decision per pair that design decision D18 records, which is what keeps a
    /// value from being copied over a value of the pair. The symbol names the CPU
    /// feature set whose listing the function has, as [`Function::symbol_of`] words
    /// the name.
    fn topk_key_value(
        selection: &SelectionNetwork,
        k: u16,
        pair: (Element, Element),
        feature_sets: &[&'static FeatureSet],
        registers: u16,
        lanes: u16,
        order: Order,
    ) -> Function {
        let (element, carried) = pair;
        let length = registers * lanes;
        let count = feature_sets.len();
        Function::base(
            ListingKind::TopKKeyValue {
                key: element,
                carried,
                length,
                k,
            },
            order,
            false,
            feature_sets.to_vec(),
            Function::single_candidate(
                Function::selection_variant(selection, k, registers, lanes),
                count,
            ),
        )
    }

    /// `selection_variant` returns the single candidate of a top-k function: the
    /// selection network of [`topk_sorter_file`] over `registers` registers of
    /// `lanes` lanes, with the three lists of design decision D24 that say which
    /// positions the network keeps.
    fn selection_variant(
        selection: &SelectionNetwork,
        k: u16,
        registers: u16,
        lanes: u16,
    ) -> Variant {
        Variant {
            network: selection.network().clone(),
            source: Source::Selection {
                path: topk_sorter_file(k),
                registers,
                lanes,
            },
            selection: Some(Selection::of(selection)),
        }
    }

    /// `merge` returns the function that merges two sorted arrays of `half` values
    /// of `element` each with `network`, in `order`: the two arrays come in
    /// read-only, each at a 64-byte boundary, and the `2 * half` merged values
    /// answer through an array of the caller's own.
    ///
    /// The function has no `k` and carries no array beside the sorted values, so no
    /// row of either family above matches: the merge family is the third shape. The
    /// single candidate of the function is the merge network the caller proved,
    /// because a merge network is what makes the function cheaper than the sort of
    /// `2 * half` values, and the network of a sorting network would answer right at
    /// the cost of that sort (`docs/design-rules.md` rule 1).
    ///
    /// The two ends of the order stand alike: the ascending function asks for two
    /// ascending arrays and answers with the ascending merge of the pair, the
    /// descending function asks for two descending arrays and answers with the
    /// descending merge, which is that network with every compare taken the other
    /// way round (design decision D3). The function has neither the drop-in form of
    /// design decision D21 nor the multi form of design decision D17: the first
    /// would need a count per array, which is still an open question, and the second
    /// is a loop over a shape the checks of the family have to see unlooped first.
    fn merge(half: u16, element: Element, order: Order, network: &MergeNetwork) -> Function {
        assert!(
            half >= 4 && half.is_power_of_two(),
            "the merge family holds no part of {half} values",
        );
        assert!(
            element.hardware().is_none(),
            "the merge family holds no type of {element:?} that the hardware compares",
        );
        let length = half * 2;
        let network = network.network();
        assert_eq!(
            usize::from(network.inputs()),
            usize::from(length),
            "the merge of two sorted parts of {half} values is a network of {} inputs",
            network.inputs(),
        );
        let variant = Variant {
            network: network.clone(),
            source: Source::Batcher { parts: half },
            selection: None,
        };
        let feature_sets = feature_sets_of(element);
        let count = feature_sets.len();
        Function::base(
            ListingKind::Merge {
                element,
                part: half,
            },
            order,
            false,
            feature_sets,
            Function::single_candidate(variant, count),
        )
    }

    /// `key_value` returns the key-value function of `element` keys and `carried`
    /// carried values, `length` of each, over `candidates` at `feature_sets`, in
    /// `order` (design decision D18). The function sorts one array of keys and moves
    /// the array beside the keys, so the family has neither the drop-in form nor the
    /// multi form: a caller that hands a slice, or many arrays at a stride, has said
    /// nothing about where the carried values of each array start.
    ///
    /// The two extra forms of the family answer the question the array form leaves
    /// open, where the carried values of each array start: the pointer form takes the
    /// first place of two slices and the length of the arrays, and the multi form
    /// takes the first array of each pair, a count, and the distance from one array
    /// to the next in values of that array. Both stand at the single feature set with
    /// a [`FeatureSet::masked_move`], where the mask of the pointer form exists and
    /// where the family holds the widest arrays (design decisions D17, D18 and D21).
    ///
    /// `feature_sets` and `candidates` follow the order of [`FEATURE_SETS`], one
    /// candidate list per feature set, the way a value sort names the feature sets
    /// that build the sort. The name of a listing adds the feature set after the
    /// symbol (see [`crate::generation::listing_name`]), so the symbol of the family
    /// stays the symbol design decision D18 writes. The method names the
    /// order only when the sort is descending: the plain name of a pair and a count
    /// is the ascending sort of the pair.
    fn key_value(
        candidates: Vec<Arc<[Variant]>>,
        feature_sets: Vec<&'static FeatureSet>,
        element: Element,
        carried: Element,
        length: u16,
        order: Order,
    ) -> Function {
        // The ascending sort of a pair and a count answers with the plain name;
        // the descending one answers with the smallest end, whose marker
        // `Order::selection_suffix` holds.
        let marked = order.selection_suffix();
        Function {
            method: format!(
                "sort_kv_{}_{}_{}{marked}",
                element.name(),
                carried.name(),
                length,
            ),
            ..Function::base(
                ListingKind::KeyValue {
                    key: element,
                    carried,
                    length,
                },
                order,
                true,
                feature_sets,
                candidates,
            )
        }
    }

    /// `stable_key_value` returns the stable key-value function of `key` keys and
    /// `carried` carried values, `length` of each, over `candidates` at
    /// `feature_sets`, in `order` (design decision D18). The function sorts the keys
    /// and moves each carried value to the position the paired key takes, so two
    /// equal keys leave with the carried values in the order the values entered in.
    ///
    /// The family holds the aligned form alone: the pointer form would have to say
    /// what the position field of a slice counts, and the multi form what the
    /// position field of the last array of a batch counts, and neither question is
    /// answered for a single array yet. `feature_sets` and `candidates` follow the
    /// order of [`FEATURE_SETS`], one candidate list per feature set, as a value sort
    /// names the feature sets that build the sort. The name of a listing adds the
    /// feature set after the symbol (see [`crate::generation::listing_name`]). The
    /// method names the order only when the sort is descending.
    fn stable_key_value(
        candidates: Vec<Arc<[Variant]>>,
        feature_sets: Vec<&'static FeatureSet>,
        key: Element,
        carried: Element,
        length: u16,
        order: Order,
    ) -> Function {
        // The low half of the packed word counts the positions, and the pack of a
        // descending sort counts the positions back to front, which needs the count
        // to be the width of that half.
        assert!(
            length.is_power_of_two(),
            "the stable key-value family holds no array of {length} keys",
        );
        assert!(
            carried_counts_positions(carried, length),
            "a {} value counts no position of an array of {length} keys",
            carried.name(),
        );
        // The ascending sort of a pair and a count answers with the plain name;
        // the descending one answers with the smallest end, whose marker
        // `Order::selection_suffix` holds.
        let marked = order.selection_suffix();
        Function {
            method: format!(
                "sort_kvs_{}_{}_{}{marked}",
                key.name(),
                carried.name(),
                length,
            ),
            ..Function::base(
                ListingKind::StableKeyValue {
                    key,
                    carried,
                    length,
                },
                order,
                false,
                feature_sets,
                candidates,
            )
        }
    }

    /// `gpu_sort` returns the GPU kernel function of `element` keys, `length` of the
    /// keys in `order`, which applies `variant` (design decision D11, option B).
    ///
    /// The function holds no CPU feature set. `cargo xtask gen` walks the function
    /// through the GPU route of [`crate::gpu`] to one PTX file, and no crate holds a
    /// listing of the function (design decision D25). The candidate list holds the
    /// network of the kernel alone, which [`Function::gpu_variant`] returns: the
    /// layout of a case follows from the size of the case, so the list holds no
    /// candidate to choose among.
    fn gpu_sort(element: Element, length: u16, order: Order, variant: Variant) -> Function {
        Function::base(
            ListingKind::GpuSort {
                key: element,
                length,
                arch: GPU_ARCH,
                version: GPU_VERSION,
            },
            order,
            false,
            Vec::new(),
            Function::single_candidate(variant, 1),
        )
    }
}

#[cfg(test)]
mod tests;
