//! The catalog holds the exported functions that `cargo xtask gen` writes
//! (design decision D15), and the stage-1 MLIR of each function: a function
//! that loads the array, applies `sortnet.apply`, and stores the result.
//!
//! The CPU feature set picks the network (design decision D1). When the values
//! fit in one register, the `data/` network of the length is the first
//! candidate and the bitonic sorter of the register is the second. Otherwise
//! the matrix network of `registers × lanes` values is the first candidate.
//! When `data/` also holds a network for the length, the `data/` network is
//! the second. Each candidate pads the array up to the width of the candidate
//! network. The generator keeps the candidate that the model of the feature
//! set calls fastest (design decision D22).
//!
//! The catalog holds a function for every length that `data/` has a sorting
//! network for, and for the sizes of [`LENGTHS_WITHOUT_A_NETWORK`], which hold no
//! sorting network in `data/` (design decision D21). No register of any CPU feature set
//! holds so many values, so every variant of such a size is a matrix network.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::num::NonZeroU16;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use sortnet_network::data::{self, DataNetwork};
use sortnet_network::{MergeNetwork, Needs, Network, SelectionNetwork, SortingNetwork};

use crate::generation::{FEATURE_SETS, FeatureSet, delegate_row};

/// The networks of `data/` and the candidate networks of a length.
mod networks;

/// The functions of each family, with the tables that decide what each family builds.
mod families;

/// The stage-1 MLIR text of a function.
mod stage1;

/// The stage-1 MLIR text of the stable key-value sort.
mod packed;

/// The comments that open the stage-1 file of a function.
mod banners;

#[cfg(test)]
mod stage1_snapshot;

#[cfg(test)]
mod tests;

pub(crate) use crate::catalog::families::*;
pub(crate) use crate::catalog::networks::*;
use crate::catalog::stage1::*;

/// The hardware minimum and maximum that an element type has, for a type that
/// compares with an instruction of the type instead of the integer keys of
/// design decision D3.
pub(crate) struct HardwareCompare {
    /// The feature that offers the minimum and the maximum of the type, as
    /// `llc` and the processor feature bits name the feature. The `llc` flags
    /// of a feature set must turn the feature on, and the capability token of
    /// the feature set must test for the feature.
    pub(crate) feature: &'static str,
    /// The bits of positive infinity of the type, as an unsigned integer of the
    /// width of the type. The padding of a padded or a masked array is the
    /// value that sorts last: `+inf` for an ascending sort, and `-inf` for a
    /// descending sort, where `-inf` is `+inf` with the sign bit set. The two
    /// 16-bit formats share a width and differ in the exponent field, so the
    /// bits are a fact per type and not a formula.
    pub(crate) infinity: u16,
}

/// `vminph` and `vmaxph`: the hardware minimum and maximum of `f16`. The
/// feature set `avx512fp16` offers the two instructions, and `llvm-mca` models
/// the pair on Sapphire Rapids.
static F16_COMPARE: HardwareCompare = HardwareCompare {
    feature: "avx512fp16",
    infinity: 0x7C00,
};

/// `vminbf16` and `vmaxbf16`: the hardware minimum and maximum of `bf16`. The
/// two instructions need AVX10.2, which no processor that the project runs has.
static BF16_COMPARE: HardwareCompare = HardwareCompare {
    feature: "avx10.2",
    infinity: 0x7F80,
};

/// The element types of the sort functions.
///
/// A type either compares with the hardware minimum and maximum of the type, or
/// with the integer keys of design decision D3. [`Element::hardware`] is the single
/// table that says which types do, and gives the facts that a feature set and an
/// emitter need for the types that do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Element {
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F16,
    BF16,
    F32,
    F64,
}

impl Element {
    /// `ALL` holds every element type that the project knows.
    pub(crate) const ALL: [Element; 12] = [
        Element::I8,
        Element::I16,
        Element::I32,
        Element::I64,
        Element::U8,
        Element::U16,
        Element::U32,
        Element::U64,
        Element::F16,
        Element::BF16,
        Element::F32,
        Element::F64,
    ];

    /// `hardware` returns what the hardware offers an element type that has a
    /// minimum and a maximum instruction of the type, or `None` when the type
    /// has neither and the values map to the integer keys of design decision D3.
    ///
    /// The answer pairs one CPU feature set with one element type, and no other
    /// place writes the pairing. A feature set builds a type when the `llc`
    /// flags of the feature set turn on the feature the answer names. A feature
    /// set that turns on such a feature builds nothing else, because the feature
    /// set exists for that instruction. See [`FeatureSet::builds`].
    pub(crate) fn hardware(self) -> Option<&'static HardwareCompare> {
        match self {
            Element::F16 => Some(&F16_COMPARE),
            Element::BF16 => Some(&BF16_COMPARE),
            // The ten types without a hardware compare follow a rule per type
            // group: an integer compares as the signedness of the integer says,
            // and a plain float compares through the integer keys of design
            // decision D3. Naming each type here, rather than answering `None`
            // for a type that no arm handles, is what makes a new element type a
            // decision instead of a default (`docs/design-rules.md` rule 5).
            Element::I8
            | Element::I16
            | Element::I32
            | Element::I64
            | Element::U8
            | Element::U16
            | Element::U32
            | Element::U64
            | Element::F32
            | Element::F64 => None,
        }
    }

    /// `compares_with_keys` says whether the values of a type map to the integer
    /// keys of design decision D3 before a compare. Only a float maps, and only a
    /// float that the hardware cannot compare: a type with a hardware compare
    /// keeps the type of the value through the whole network.
    fn compares_with_keys(self) -> bool {
        self.is_float() && self.hardware().is_none()
    }

    /// `name` returns the name of the type in a function name and in the MLIR,
    /// such as `u16` or `bf16`. Rust calls the two 16-bit floats by another
    /// name, so a signature takes [`Element::rust_type`] and a symbol name takes
    /// [`Element::name`].
    pub(crate) fn name(self) -> &'static str {
        match self {
            Element::I8 => "i8",
            Element::I16 => "i16",
            Element::I32 => "i32",
            Element::I64 => "i64",
            Element::U8 => "u8",
            Element::U16 => "u16",
            Element::U32 => "u32",
            Element::U64 => "u64",
            Element::F16 => "f16",
            Element::BF16 => "bf16",
            Element::F32 => "f32",
            Element::F64 => "f64",
        }
    }

    /// `rust_type` returns the name of the Rust type whose values a method
    /// sorts, which is what a binding writes into a signature. The name equals
    /// [`Element::name`] for every type that Rust has. For the two 16-bit
    /// floats, which Rust lacks, the name is the newtype of
    /// `sortnet-mlir-core`: `F16` and `BF16`, each a wrapper over the bits of a
    /// value.
    pub(crate) fn rust_type(self) -> &'static str {
        match self {
            Element::F16 => "F16",
            Element::BF16 => "BF16",
            Element::I8
            | Element::I16
            | Element::I32
            | Element::I64
            | Element::U8
            | Element::U16
            | Element::U32
            | Element::U64
            | Element::F32
            | Element::F64 => self.name(),
        }
    }

    pub(crate) fn bits(self) -> u16 {
        match self {
            Element::I8 | Element::U8 => 8,
            Element::I16 | Element::U16 | Element::F16 | Element::BF16 => 16,
            Element::I32 | Element::U32 | Element::F32 => 32,
            Element::I64 | Element::U64 | Element::F64 => 64,
        }
    }

    pub(crate) fn is_float(self) -> bool {
        match self {
            Element::F16 | Element::BF16 | Element::F32 | Element::F64 => true,
            Element::I8
            | Element::I16
            | Element::I32
            | Element::I64
            | Element::U8
            | Element::U16
            | Element::U32
            | Element::U64 => false,
        }
    }

    /// `is_unsigned` tells whether the integers compare as unsigned. Float keys
    /// compare as signed integers (design decision D3), and a float that compares
    /// with hardware instructions has no signedness to answer with.
    fn is_unsigned(self) -> bool {
        match self {
            Element::U8 | Element::U16 | Element::U32 | Element::U64 => true,
            Element::I8
            | Element::I16
            | Element::I32
            | Element::I64
            | Element::F16
            | Element::BF16
            | Element::F32
            | Element::F64 => false,
        }
    }

    /// `signedness` returns how the integers, or the float keys, compare.
    fn signedness(self) -> &'static str {
        if self.is_unsigned() {
            "unsigned"
        } else {
            "signed"
        }
    }

    /// `last_key` returns the key that sorts last in `order`, as an MLIR
    /// integer literal: the largest key for an ascending sort, and the
    /// smallest for a descending one. An unsigned key of all ones is written
    /// as -1.
    fn last_key(self, order: Order) -> i128 {
        let half = 1_i128 << (self.bits() - 1);
        match (self.is_unsigned(), order) {
            (true, Order::Ascending) => -1,
            (true, Order::Descending) => 0,
            (false, Order::Ascending) => half - 1,
            (false, Order::Descending) => -half,
        }
    }

    /// `filler` returns the MLIR literal of the padding of a padded array, of the
    /// type the network sorts, so that the padding stays behind the values of the
    /// array: the last key for an integer or a key, and `+inf`, or `-inf` for a
    /// descending sort, for a float the hardware compares.
    fn filler(self, order: Order) -> String {
        match self.hardware() {
            Some(hardware) => self.inf_literal(hardware.infinity, order),
            None => self.last_key(order).to_string(),
        }
    }

    /// `pad` returns the literal of the padding of a masked read, of the type the
    /// read moves. A float that maps is read in the bits domain, before the
    /// mapping of design decision D3 turns the value into the key of the value, so
    /// the padding of such a read is the bits of the last-sorting value and not
    /// the key.
    fn pad(self, order: Order) -> String {
        match self.hardware() {
            Some(hardware) => self.inf_literal(hardware.infinity, order),
            None => self.last_bits(order).to_string(),
        }
    }

    /// `inf_literal` writes the MLIR literal of the float whose bits are
    /// `infinity`, with the sign bit set for a descending sort, which is the
    /// value that sorts last. A float literal takes the bits of the float in
    /// hex, of as many digits as the type has bits divided by four, because
    /// infinity has no decimal form that a literal holds exactly.
    fn inf_literal(self, infinity: u16, order: Order) -> String {
        let sign = 1_u16 << (self.bits() - 1);
        let bits = match order {
            Order::Ascending => infinity,
            Order::Descending => infinity | sign,
        };
        format!("0x{:0width$X}", bits, width = (self.bits() / 4) as usize)
    }

    /// `memory_type` returns the MLIR type of one value in memory. The two
    /// 16-bit floats are two types of one width: a hardware minimum of `f16`
    /// reads the bits of a `bf16` value as a half-precision number, so a
    /// `bf16` keeps the `bf16` type and reaches `vminbf16`.
    fn memory_type(self) -> String {
        match self {
            Element::BF16 => "bf16",
            Element::F16 => "f16",
            Element::F32 => "f32",
            Element::F64 => "f64",
            Element::I8 | Element::U8 => "i8",
            Element::I16 | Element::U16 => "i16",
            Element::I32 | Element::U32 => "i32",
            Element::I64 | Element::U64 => "i64",
        }
        .to_string()
    }

    /// `needs_power_of_two_lanes` tells whether every network that sorts an
    /// element type has a power-of-two input count. The two floats that the
    /// hardware compares need a power of two: a move of an odd number of
    /// half-precision values reaches no machine instruction, so `llc` breaks the
    /// vector into single values, finds no instruction for the compare of such
    /// values, and aborts. Every other element type reaches a form that the back
    /// end accepts at any width, because the move and the compare of the type
    /// exist for an odd count too.
    fn needs_power_of_two_lanes(self) -> bool {
        match self {
            Element::BF16 | Element::F16 => true,
            Element::F32
            | Element::F64
            | Element::I8
            | Element::U8
            | Element::I16
            | Element::U16
            | Element::I32
            | Element::U32
            | Element::I64
            | Element::U64 => false,
        }
    }

    /// `sorted_type` returns the MLIR type of one value of the vector the network
    /// sorts: the type of the value for an integer and for a float that the
    /// hardware compares, and the integer key of the width of the value for a
    /// float that maps (design decision D3).
    fn sorted_type(self) -> String {
        if self.compares_with_keys() {
            format!("i{}", self.bits())
        } else {
            self.memory_type()
        }
    }

    /// `key_of` returns the key that the mapping of design decision D3 gives the
    /// bits of a value: the bits of the value for an integer, and for a float the
    /// bits with the bits below the sign flipped when the sign is set.
    fn key_of(self, bits: i128) -> i128 {
        if !self.is_float() {
            return bits;
        }
        let half = 1_i128 << (self.bits() - 1);
        if bits & half == 0 {
            bits
        } else {
            bits ^ (half - 1)
        }
    }

    /// `last_bits` returns the bits of the value whose key is `last_key`, which
    /// for an integer are the key of the value. A masked read pads in the bits
    /// domain, before the mapping of design decision D3 turns the value into the
    /// key of the value, so the padding has to be the bits and not the key.
    pub(crate) fn last_bits(self, order: Order) -> i128 {
        // The mapping of design decision D3 undoes a pass of the mapping: the
        // mapping flips the bits below the sign when the sign is set, so applying
        // the mapping twice returns the bits that the mapping started from.
        self.key_of(self.last_key(order))
    }
}

/// The byte boundary that design decision D6 puts the array of a generated
/// function at, which is what lets a listing read and write the array in whole
/// aligned moves. Every move of a listing is a whole number of blocks of 64
/// bytes, and an `Aligned` object is padded to a whole number of blocks too.
pub(crate) const ARRAY_BYTES: usize = 64;

/// `aligned_attribute` returns what a whole aligned move of design decision D6 says
/// on a `vector.load` or a `vector.store`, with the space that keeps the attribute
/// behind the bracketed index.
fn aligned_attribute() -> String {
    format!(" {{alignment = {ARRAY_BYTES}}}")
}

/// `Form` is how a generated function reaches the arrays that the function sorts,
/// the dimension that design decision D25 names as one of the six dimensions of a
/// listing. The family decides the name of a form: the pointer form of a value
/// sort is the masked listing that the `drop-in` module holds, and the pointer
/// form of the two selection families and of the key-value family is a method of
/// the token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Form {
    /// The array holds exactly the values of the function's length and starts
    /// at a 64-byte boundary, so whole aligned moves carry the array
    /// (design decision D6).
    Aligned,
    /// The array holds the first values of a caller's slice of any length and
    /// any alignment. A mask of the first `length` lanes moves only what the
    /// caller owns (design decisions D4 and D21).
    Pointer,
    /// The function sorts `count` arrays of the function's length, one after
    /// another, each array `stride` values past the last. The caller chooses the
    /// stride, so only the first array can start at a 64-byte boundary: the moves
    /// are unaligned, and the listing reads and writes exactly the `n` values of
    /// each array (design decision D17).
    Multi,
    /// The first values stand in a caller's slice at any alignment, and the last values in
    /// a separate array ([`Function::front`]). The drop-in sort copies the last values of a
    /// slice and the padding behind the slice into that array, and sorts the other values in
    /// place (design decision D21).
    Parts,
}

impl Form {
    /// The four forms, in the order a run lowers and times the forms of a function.
    pub(crate) const ALL: [Form; 4] = [Form::Aligned, Form::Pointer, Form::Multi, Form::Parts];

    /// `word` returns the word a symbol carries for the form, and `None` for the
    /// plain form, whose listing carries the name of the function alone.
    fn word(self) -> Option<&'static str> {
        match self {
            Form::Aligned => None,
            Form::Pointer => Some("ptr"),
            Form::Multi => Some("multi"),
            Form::Parts => Some("parts"),
        }
    }

    /// `name` is the word that names the form in the `form` column of a search file,
    /// where the aligned form needs a word of its own because the column names every
    /// form of a function, one winner each.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Form::Aligned => "aligned",
            Form::Pointer => "ptr",
            Form::Multi => "multi",
            Form::Parts => "parts",
        }
    }

    /// `from_name` returns the form that `name` names, for a search file that is read
    /// back. An unknown word is an error at the edge of the run (rule 2).
    pub(crate) fn from_name(name: &str) -> Result<Form, String> {
        Form::ALL
            .into_iter()
            .find(|form| form.name() == name)
            .ok_or_else(|| format!("no form of a function is named {name}"))
    }

    /// `modelled` tells whether `llvm-mca` models the listing. The cycles of one
    /// call say nothing about a loop, so the table of instruction counts holds no
    /// row of a multi listing (design decision D17).
    pub(crate) fn modelled(self) -> bool {
        match self {
            Form::Aligned | Form::Pointer => true,
            // The parts form holds the network and the instructions of the aligned form beside two
            // moves per array, so the choice of the aligned form serves both forms.
            Form::Multi | Form::Parts => false,
        }
    }
}

/// The order of a sort function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Order {
    Ascending,
    Descending,
}

impl Order {
    pub(crate) const ALL: [Order; 2] = [Order::Ascending, Order::Descending];

    /// `suffix` returns the end of the function name.
    pub(crate) fn suffix(self) -> &'static str {
        match self {
            Order::Ascending => "asc",
            Order::Descending => "desc",
        }
    }

    /// `selection_suffix` returns the end of the name of a selection (design decision D24):
    /// nothing for an ascending function, which answers with the largest values and is the
    /// plain form of the family, and `_desc` for a descending function, which answers with
    /// the smallest values.
    pub(crate) fn selection_suffix(self) -> &'static str {
        match self {
            Order::Ascending => "",
            Order::Descending => "_desc",
        }
    }

    pub(crate) fn word(self) -> &'static str {
        match self {
            Order::Ascending => "ascending",
            Order::Descending => "descending",
        }
    }

    /// `variant` returns the name of the variant of the `Order` enum of the
    /// generated code, which is what a line of a bindings list names.
    pub(crate) fn variant(self) -> &'static str {
        match self {
            Order::Ascending => "Ascending",
            Order::Descending => "Descending",
        }
    }

    /// `topk_word` returns the word naming the end of an array that a top-k
    /// function answers with: the largest values of the array when the order is
    /// ascending, the smallest values of the array when the order is descending.
    pub(crate) fn topk_word(self) -> &'static str {
        match self {
            Order::Ascending => "largest",
            Order::Descending => "smallest",
        }
    }
}

/// What a function does with the values that the function receives, the first
/// dimension of design decision D25.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// A value sort of design decision D6: one array comes in and goes out again
    /// ordered, and every position of the array is an answer.
    Sort,

    /// A top-k selection of design decision D24: one array comes in read-only and
    /// the `k` largest values go out through a separate output array, in any
    /// order. [`ListingKind::TopK`] says how many values a function of the family
    /// answers with.
    TopK,

    /// A key-value sort of design decision D18: an array of keys and a carried
    /// array, where every compare that exchanges two keys exchanges the two
    /// carried values beside the keys too. The argsort is the main case of the
    /// family: the carried array starts as the positions, and comes out naming the
    /// source of every sorted key. [`ListingKind::KeyValue`] names the type of a
    /// carried value.
    KeyValue,

    /// A top-k selection that carries a value beside every key, the meeting of
    /// design decisions D24 and D18: two read-only arrays go in, and the `k` keys
    /// that one end of the order names go out through a separate output array
    /// beside the values of the keys. [`ListingKind::TopKKeyValue`] says how many
    /// answers there are and the type of a value.
    TopKKeyValue,

    /// The stable key-value sort of design decision D18: an array of keys and an
    /// array of values, where two equal keys leave with the values of the keys in
    /// the order that the keys entered in. The packed route holds the promise: one
    /// wider word carries the key and the position of every pair, the plain network
    /// of the wider size sorts the words, and one move takes the values to the
    /// sorted positions. [`ListingKind::StableKeyValue`] names the type of a
    /// carried value.
    StableKeyValue,

    /// The merge family: two sorted arrays go in read-only and the merged values
    /// answer through an array that the caller owns. The network is a merge network
    /// of two sorted parts rather than a sorting network of all `2n` values, which
    /// is what makes the merge family separate and not a narrower row of the sorts.
    /// [`ListingKind::Merge`] says how many values each of the two arrays holds.
    Merge,

    /// A GPU kernel of design decision D11: the multi form of one case the pass
    /// `--sortnet-to-gpu` answers, which `cargo xtask gen` walks to PTX instead
    /// of to a CPU listing. The family has no CPU feature set
    /// and no candidate to choose among: one case is one kernel, and the family
    /// is not released (design decision D25).
    GpuSort,
}

/// What a listing is, with the data of the family attached, so that a listing of a
/// family that holds no data for one dimension of the listing cannot be built. A
/// sort that keeps eight positions of the array is no value of [`ListingKind`]: the
/// kept count belongs to a selection alone, and a selection names the end of the
/// order that the selection answers with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ListingKind {
    /// Design decision D6: one array of values, ordered, of `length` values.
    Sort { element: Element, length: u16 },

    /// The single network that a `cargo xtask lower` run writes to a listing: a sort of
    /// `length` values of `element` whose name carries `name`, the name that the
    /// command line gave the network that the sort applies.
    Experiment {
        element: Element,
        length: u16,
        name: String,
    },

    /// Design decision D24: the `k` values that [`Order::selection_suffix`] names for the
    /// order, kept on the last `k` positions of an array of `length` the function
    /// only reads.
    TopK {
        element: Element,
        length: u16,
        k: u16,
    },

    /// Design decision D18: `length` keys of `key`, with a value of `carried` that
    /// moves beside each key.
    KeyValue {
        key: Element,
        carried: Element,
        length: u16,
    },

    /// Design decisions D24 and D18: the `k` keys that [`Order::selection_suffix`] names out of
    /// `length` keys, each key beside the `carried` value of the key.
    TopKKeyValue {
        key: Element,
        carried: Element,
        length: u16,
        k: u16,
    },

    /// Design decision D18, the stable form: `length` keys of `key`, each key with
    /// the `carried` value that moves to the position of the key. Two equal keys
    /// leave with the values of the keys in the order that the keys entered in, a
    /// promise that the carried form of [`ListingKind::KeyValue`] does not make.
    StableKeyValue {
        key: Element,
        carried: Element,
        length: u16,
    },

    /// The merge family: two sorted arrays of `part` values each go in read-only,
    /// and the `2 * part` merged values answer through an array that the caller
    /// owns.
    Merge { element: Element, part: u16 },

    /// Design decision D11: one case the pass `--sortnet-to-gpu` answers, `length` keys
    /// of `key` in one array, walked to PTX for the architecture `arch` at the kernel
    /// version `version`.
    GpuSort {
        key: Element,
        length: u16,
        arch: &'static str,
        version: &'static str,
    },
}

impl ListingKind {
    /// `family` returns the family of design decision D25 the kind belongs to.
    pub(crate) fn family(&self) -> Kind {
        match self {
            ListingKind::Sort { .. } | ListingKind::Experiment { .. } => Kind::Sort,
            ListingKind::TopK { .. } => Kind::TopK,
            ListingKind::KeyValue { .. } => Kind::KeyValue,
            ListingKind::StableKeyValue { .. } => Kind::StableKeyValue,
            ListingKind::TopKKeyValue { .. } => Kind::TopKKeyValue,
            ListingKind::Merge { .. } => Kind::Merge,
            ListingKind::GpuSort { .. } => Kind::GpuSort,
        }
    }

    /// `element` returns the type of one key of the listing.
    pub(crate) fn element(&self) -> Element {
        match self {
            ListingKind::Sort { element, .. }
            | ListingKind::Experiment { element, .. }
            | ListingKind::TopK { element, .. }
            | ListingKind::Merge { element, .. } => *element,
            ListingKind::KeyValue { key, .. }
            | ListingKind::StableKeyValue { key, .. }
            | ListingKind::TopKKeyValue { key, .. }
            | ListingKind::GpuSort { key, .. } => *key,
        }
    }

    /// `length` returns the count of values of the array the function reads.
    pub(crate) fn length(&self) -> u16 {
        match self {
            ListingKind::Sort { length, .. }
            | ListingKind::Experiment { length, .. }
            | ListingKind::TopK { length, .. }
            | ListingKind::KeyValue { length, .. }
            | ListingKind::StableKeyValue { length, .. }
            | ListingKind::TopKKeyValue { length, .. }
            | ListingKind::GpuSort { length, .. } => *length,
            ListingKind::Merge { part, .. } => part * 2,
        }
    }

    /// `k` returns the count of values a selection hands back through an array of the
    /// caller's own, and `None` for every other family. The table [`TOPK_ROWS`] holds
    /// one row per `k` of the two families (design decision D24).
    pub(crate) fn k(&self) -> Option<u16> {
        match *self {
            ListingKind::TopK { k, .. } | ListingKind::TopKKeyValue { k, .. } => Some(k),
            ListingKind::Sort { .. }
            | ListingKind::Experiment { .. }
            | ListingKind::KeyValue { .. }
            | ListingKind::StableKeyValue { .. }
            | ListingKind::Merge { .. }
            | ListingKind::GpuSort { .. } => None,
        }
    }

    /// `carried` returns the type of the array that moves beside the keys, and `None`
    /// for every family that carries nothing. The pass never reads a carried value,
    /// so the type of the carried value needs no signedness (design decision D18).
    pub(crate) fn carried(&self) -> Option<Element> {
        match *self {
            ListingKind::KeyValue { carried, .. }
            | ListingKind::StableKeyValue { carried, .. }
            | ListingKind::TopKKeyValue { carried, .. } => Some(carried),
            ListingKind::Sort { .. }
            | ListingKind::Experiment { .. }
            | ListingKind::TopK { .. }
            | ListingKind::Merge { .. }
            | ListingKind::GpuSort { .. } => None,
        }
    }

    /// `part` returns the count of values of each of the two sorted arrays a merge
    /// function reads, and `None` for every other family.
    pub(crate) fn part(&self) -> Option<u16> {
        match *self {
            ListingKind::Merge { part, .. } => Some(part),
            ListingKind::Sort { .. }
            | ListingKind::Experiment { .. }
            | ListingKind::TopK { .. }
            | ListingKind::KeyValue { .. }
            | ListingKind::StableKeyValue { .. }
            | ListingKind::TopKKeyValue { .. }
            | ListingKind::GpuSort { .. } => None,
        }
    }

    /// `words` returns the whole name of one listing of the kind but for the CPU
    /// feature set of the listing: the family word, the types, the size, the order
    /// `order` and the word of `form`. [`ListingId::stem`] adds the feature set, and
    /// [`Function::named`] builds the symbol of a function from the words of one
    /// listing too.
    fn words(&self, order: Order, form: Form) -> String {
        let element = self.element().name();
        let body = match self {
            ListingKind::Sort { length, .. } => {
                format!("sortnet_sort_{element}_{length}_{}", order.suffix())
            }
            ListingKind::Experiment { name, .. } => {
                format!("sortnet_lower_{name}_{element}_{}", order.suffix())
            }
            ListingKind::TopK { length, k, .. } => format!(
                "sortnet_topk_{element}_{length}_k{k}{}",
                order.selection_suffix()
            ),
            ListingKind::KeyValue {
                carried, length, ..
            } => format!(
                "sortnet_kv_{element}_{}_{}_{}",
                carried.name(),
                length,
                order.suffix()
            ),
            ListingKind::StableKeyValue {
                carried, length, ..
            } => format!(
                "sortnet_kvs_{element}_{}_{}_{}",
                carried.name(),
                length,
                order.suffix()
            ),
            ListingKind::TopKKeyValue {
                carried, length, k, ..
            } => format!(
                "sortnet_topk_kv_{element}_{}_{}_k{k}{}",
                carried.name(),
                length,
                order.selection_suffix()
            ),
            ListingKind::Merge { part, .. } => {
                format!("sortnet_merge_{element}_{part}x{part}_{}", order.suffix())
            }
            ListingKind::GpuSort {
                length,
                arch,
                version,
                ..
            } => format!(
                "sortnet_gpu_sort_{element}_{length}_{}_{}_{}",
                order.suffix(),
                arch,
                version
            ),
        };
        match form.word() {
            Some(word) => format!("{body}_{word}"),
            None => body,
        }
    }
}

/// One listing of one CPU feature set: the kind, the order, the form and the
/// feature set, the fields that hold the six dimensions of design decision D25. The
/// two name builders of the catalog, [`catalog::listing_name`] and
/// [`catalog::link_name`], stand behind [`ListingId::stem`] and
/// [`ListingId::link_name`], so no second route names a file of `generated/`.
///
/// [`catalog::listing_name`]: crate::generation::listing_name
/// [`catalog::link_name`]: crate::generation::link_name
#[derive(Clone)]
pub(crate) struct ListingId {
    pub(crate) kind: ListingKind,
    pub(crate) order: Order,
    pub(crate) form: Form,
    pub(crate) feature_set: &'static FeatureSet,
}

impl std::fmt::Debug for ListingId {
    /// A listing prints as the name of the listing: the symbol of the listing and the
    /// CPU feature set of the listing are all that the type holds.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} at {}", self.symbol(), self.feature_set.name)
    }
}

impl ListingId {
    /// `of_function` returns the listing of `form` of `function` at `feature_set`,
    /// and nothing when the function holds no such form there. [`Function::forms`]
    /// gives the answer about the forms of the function.
    pub(crate) fn of_function(
        function: &Function,
        form: Form,
        feature_set: &'static FeatureSet,
    ) -> Option<ListingId> {
        if !function.forms(feature_set).contains(&form) {
            return None;
        }
        Some(ListingId::of_form(function, form, feature_set))
    }

    /// `of_form` returns the listing of `form` of `function` at `feature_set`,
    /// whether or not the feature set holds the form. The generator lowers every
    /// build that the generator is given, and a build of a form stands for the
    /// listing of the form. [`Function::forms`] answers which forms a feature set
    /// holds, and [`ListingId::of_function`] reads the answer.
    pub(crate) fn of_form(
        function: &Function,
        form: Form,
        feature_set: &'static FeatureSet,
    ) -> ListingId {
        ListingId {
            kind: function.kind.clone(),
            order: function.order,
            form,
            feature_set,
        }
    }

    /// `values` returns how many values the listing moves, the answer of
    /// [`ListingKind::length`]. The release rule of design decision D25 reads the
    /// form and the family of a listing alone, so only the checks of the release
    /// rule ask a listing how many values the listing moves. A check names the size
    /// that the check expected the release rule to keep.
    #[cfg(test)]
    pub(crate) fn values(&self) -> u16 {
        self.kind.length()
    }

    /// `element` returns the type of one key of the listing.
    pub(crate) fn element(&self) -> Element {
        self.kind.element()
    }

    /// `symbol` returns the name the listing answers to, such as
    /// `sortnet_sort_u32_16_asc`: the family word, the types, the size, the order and
    /// the word of the form. The two selection families stand at one CPU feature set
    /// at a time (design decision D24), so the name of the feature set stands among
    /// the words of the symbol.
    pub(crate) fn symbol(&self) -> String {
        Function::symbol_of(&self.kind, self.order, self.form, &[self.feature_set])
    }

    /// `stem` returns the name of the listing file without the suffix of the file:
    /// the symbol of the listing with the CPU feature set of the listing after the
    /// symbol, once. The name of the listing of the family of design decision D24
    /// already ends with the feature set that the function names, and a name has no
    /// reason to say one fact twice.
    pub(crate) fn stem(&self) -> String {
        crate::generation::listing_name(&self.symbol(), self.feature_set)
    }

    /// `link_name` returns the symbol that the listing defines and the bindings call:
    /// the stem of the listing with the compatible version of the crate after the
    /// stem.
    pub(crate) fn link_name(&self) -> String {
        crate::generation::link_name(&self.symbol(), self.feature_set)
    }
}

/// `listing_map` returns every CPU listing of `functions`, keyed by the stem of the
/// file that holds the listing. The map leaves out the listing of a GPU kernel:
/// `cargo xtask gen` walks such a function to one PTX file named by the symbol of
/// the function, and no crate assembles a listing of a GPU kernel (design decisions
/// D11 and D25). A name that no function of the catalog has is no listing, which is
/// the answer that the package step gives a file whose name the package step cannot
/// read.
pub(crate) fn listing_map(functions: &[Function]) -> BTreeMap<String, ListingId> {
    let mut listings = BTreeMap::new();
    for function in functions {
        if function.family() == Kind::GpuSort {
            continue;
        }
        for feature_set in function.feature_sets() {
            for form in function.forms(feature_set) {
                if let Some(listing) = function.listing(form, feature_set) {
                    listings.insert(listing.stem(), listing);
                }
            }
        }
    }
    listings
}

/// One exported function of the catalog.
#[derive(Clone)]
pub(crate) struct Function {
    /// The symbol, such as `sortnet_sort_i32_16_asc`. The symbol of a top-k
    /// function names the CPU feature set of the function, because the family
    /// exists at the single feature set whose instructions compare the values of the
    /// element type.
    pub(crate) symbol: String,
    /// The Rust method, such as `sort_i32_16_asc`.
    pub(crate) method: String,
    pub(crate) order: Order,
    /// What the listing of the function is, with the family's own data attached: the
    /// count of values, the `k` of a selection, the type of a carried array and the
    /// part of a merge all stand here alone.
    pub(crate) kind: ListingKind,
    /// Whether the function holds the pointer form of design decision D21 and the
    /// multi form of design decision D17 beside the aligned form of the function. A
    /// family says yes; the experiment functions of `cargo xtask lower` and the two
    /// shapes of the parameter check say no. [`Function::forms`] adds the rules of
    /// design decisions D17, D18, D21 and D24 to the answer.
    pub(crate) extra_forms: bool,
    /// The CPU feature sets that build the function, in the order of
    /// [`FEATURE_SETS`], and the indexes of [`Function::candidates`]. A feature set
    /// builds a type only when the type and the feature set pair. The two 16-bit
    /// floats therefore carry the feature sets whose flags offer the hardware
    /// compare of the type, and every other type carries the feature sets that need
    /// no extra instruction (see [`FeatureSet::builds`]).
    feature_sets: Vec<&'static FeatureSet>,
    /// The count of the values that the parts form reads from the slice of a caller, and
    /// `None` for a function without that form ([`front_of`]).
    front: Option<u16>,
    /// The candidate networks of each of [`Function::feature_sets`], in that order.
    /// The first candidate of a feature set is the network of the rule of design
    /// decision D1. The ascending and the descending function of one length and
    /// element share one copy of each list, because the two functions differ only in
    /// the `order` field of the function. The generator reads the functions from
    /// several threads, so the list counts the references of the list atomically.
    candidates: Vec<Arc<[Variant]>>,
    /// The forms of the function whose listing the run wrote at the CPU feature set
    /// that runs the listing of a different feature set instead of the listing of
    /// the first (design decision D23). `None` until a run answers the question:
    /// `cargo xtask gen` answers from the files that the run wrote, and
    /// `cargo xtask package` answers from the folder that the package step staged.
    own_forms: Option<Vec<Form>>,
}

impl Function {
    /// `element` returns the type of the values the function sorts or selects by.
    pub(crate) fn element(&self) -> Element {
        self.kind.element()
    }

    /// `base` returns the function that `kind` and `order` describe: the function is
    /// built at `feature_sets` and answers from `candidates`. The flag says whether
    /// the function holds the two extra forms of design decisions D21 and D17.
    /// [`Function::named`] words the symbol and the Rust method of the function from
    /// the kind, so every family names the listings of the family in one way.
    fn base(
        kind: ListingKind,
        order: Order,
        extra_forms: bool,
        feature_sets: Vec<&'static FeatureSet>,
        candidates: Vec<Arc<[Variant]>>,
    ) -> Function {
        let (symbol, method) = Function::named(&kind, order, &feature_sets);
        Function {
            symbol,
            method,
            order,
            kind,
            extra_forms,
            feature_sets,
            front: None,
            candidates,
            own_forms: None,
        }
    }

    /// `named` returns the symbol and the Rust method of a function of `kind` and
    /// `order` whose listings stand at `feature_sets`. Both are the words of
    /// [`ListingKind::words`] for the aligned form, with the CPU feature set after the
    /// words for the two selection families whose function holds the listing of the
    /// function at one feature set alone. Design decision D24 named the family that
    /// way, because every function of the family holds one feature set. A function of
    /// the two Arm feature sets holds one shape at the two Arm feature sets, so the
    /// symbol of the function names neither Arm feature set, and
    /// [`crate::generation::listing_name`] adds the feature set that each of the two
    /// listings of the function stands at.
    fn named(
        kind: &ListingKind,
        order: Order,
        feature_sets: &[&'static FeatureSet],
    ) -> (String, String) {
        let method = kind
            .words(order, Form::Aligned)
            .strip_prefix("sortnet_")
            .expect("every listing name starts with the project's prefix")
            .to_string();
        (
            Function::symbol_of(kind, order, Form::Aligned, feature_sets),
            method,
        )
    }

    /// `symbol_of` returns the name the listing of `form` of a function of `kind` and
    /// `order` answers to, which is the file name of that listing but for the CPU
    /// feature set [`crate::generation::listing_name`] adds. The words come from
    /// [`ListingKind::words`]. The two selection families put the feature set at
    /// which the function holds the listing inside the symbol, the way design
    /// decision D24 names the selection family whose function holds a single feature
    /// set. A function of the two Arm feature sets holds a single shape at both
    /// feature sets, so the symbol names neither feature set and
    /// [`crate::generation::listing_name`] adds the feature set at which the listing
    /// sits.
    fn symbol_of(
        kind: &ListingKind,
        order: Order,
        form: Form,
        feature_sets: &[&'static FeatureSet],
    ) -> String {
        let words = kind.words(order, form);
        match kind {
            ListingKind::TopK { .. } | ListingKind::TopKKeyValue { .. } => match feature_sets {
                [only] => format!("{words}_{}", only.name),
                _ => words,
            },
            ListingKind::Sort { .. }
            | ListingKind::Experiment { .. }
            | ListingKind::KeyValue { .. }
            | ListingKind::StableKeyValue { .. }
            | ListingKind::Merge { .. }
            | ListingKind::GpuSort { .. } => words,
        }
    }

    /// `family` returns the family of design decision D25 the function belongs to, the
    /// answer of [`ListingKind::family`].
    pub(crate) fn family(&self) -> Kind {
        self.kind.family()
    }

    /// `length` returns the count of values of the function's array, the answer of
    /// [`ListingKind::length`].
    pub(crate) fn length(&self) -> u16 {
        self.kind.length()
    }

    /// `k` returns the count of values a selection hands back through an array of the
    /// caller's own, and `None` for every other family.
    pub(crate) fn k(&self) -> Option<u16> {
        self.kind.k()
    }

    /// `carried` returns the type of the array a key-value function moves beside the
    /// keys of the function, and `None` for every other family.
    pub(crate) fn carried(&self) -> Option<Element> {
        self.kind.carried()
    }

    /// `carried_type` returns the type of the array that a stable key-value function
    /// moves beside the keys of the function, which every writer of a listing of that
    /// family needs. The constructor of the family is the only thing that fills the
    /// type in, so the answer of [`Function::carried`] is never empty for a function
    /// built there.
    fn carried_type(&self) -> Element {
        self.carried()
            .expect("a stable key-value function names the type of its values")
    }

    /// `part` returns the count of values of each of the two sorted arrays a merge
    /// function reads, and `None` for every other family.
    pub(crate) fn part(&self) -> Option<u16> {
        self.kind.part()
    }

    /// `single_candidate` returns the candidate lists of a function that holds a
    /// single network and chooses among none: `lists` copies of `variant`, one for
    /// each feature set that builds the function, in the order the feature sets
    /// stand in the list. Every family that holds a single network per function
    /// answers from the copies, since design decision D22 leaves nothing for the
    /// timer to choose.
    fn single_candidate(variant: Variant, lists: usize) -> Vec<Arc<[Variant]>> {
        vec![Arc::from(vec![variant]); lists]
    }

    /// `experiment` returns a function that applies `network`, of any kind,
    /// for `cargo xtask lower`. `name` becomes part of the symbol, such as
    /// `sortnet_lower_parallel_u32_asc` for the name `parallel`, and `source`
    /// names the file in the stage-1 comment.
    pub(crate) fn experiment(
        network: DataNetwork,
        element: Element,
        order: Order,
        name: &str,
        source: String,
    ) -> Function {
        let name: String = name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let selection = match &network {
            DataNetwork::Selecting(selection) => Some(Selection::of(selection)),
            DataNetwork::Sorting(_) | DataNetwork::Merging(_) | DataNetwork::Plain(_) => None,
        };
        let variant = Variant {
            network: network.network().clone(),
            source: Source::File { path: source },
            selection,
        };
        let feature_sets = feature_sets_of(element);
        // The candidate list has one entry per feature set that builds the type.
        let count = feature_sets.len();
        let length = variant.network.inputs();
        Function::base(
            ListingKind::Experiment {
                element,
                length,
                name,
            },
            order,
            false,
            feature_sets,
            Function::single_candidate(variant, count),
        )
    }

    /// `gpu_variant` returns the single network a GPU kernel function applies, and
    /// nothing for a function of another family. The GPU route writes the network
    /// into the stage 1 that `--sortnet-to-gpu` reads.
    pub(crate) fn gpu_variant(&self) -> Option<&Variant> {
        if self.family() != Kind::GpuSort {
            return None;
        }
        let [one] = self.candidates.as_slice() else {
            return None;
        };
        let [variant] = &one[..] else {
            return None;
        };
        Some(variant)
    }

    /// `listing` returns the listing of `form` of the function at `feature_set`, and
    /// nothing when the function holds no such listing there. The answer holds the
    /// name the run writes the file under, the symbol the file defines and the count
    /// of values the listing moves; see [`ListingId`].
    pub(crate) fn listing(
        &self,
        form: Form,
        feature_set: &'static FeatureSet,
    ) -> Option<ListingId> {
        ListingId::of_function(self, form, feature_set)
    }

    /// `drop_in_symbol` returns the symbol of the pointer form of the function: the
    /// masked form of design decision D21, which the dispatcher of the drop-in sort
    /// calls with a slice, and a top-k function calls with the first `n` values of a
    /// slice plus an answer array of the caller's own.
    pub(crate) fn drop_in_symbol(&self) -> String {
        Function::symbol_of(&self.kind, self.order, Form::Pointer, &self.feature_sets)
    }
    /// `drop_in_method` returns the Rust method of the drop-in form.
    pub(crate) fn drop_in_method(&self) -> String {
        format!("{}_ptr", self.method)
    }

    /// `multi_symbol` returns the symbol of the multi form of the function,
    /// which sorts `count` arrays of the length of the function in one call
    /// (design decision D17).
    pub(crate) fn multi_symbol(&self) -> String {
        Function::symbol_of(&self.kind, self.order, Form::Multi, &self.feature_sets)
    }

    /// `form_symbol` returns the symbol that `form` of the function defines: the plain
    /// symbol of the array form, [`Function::drop_in_symbol`] of the masked form of
    /// design decision D21, and [`Function::multi_symbol`] of the multi form of design
    /// decision D17. The CPU feature set that [`crate::generation::listing_name`] adds
    /// to the symbol belongs to the listing, not to the function.
    pub(crate) fn form_symbol(&self, form: Form) -> String {
        match form {
            Form::Aligned => self.symbol.clone(),
            Form::Pointer => self.drop_in_symbol(),
            Form::Multi => self.multi_symbol(),
            Form::Parts => Function::symbol_of(&self.kind, self.order, form, &self.feature_sets),
        }
    }

    /// `front` returns the count of the values that the parts form of the function reads from
    /// the slice of a caller and the count of the values in the separate array, and nothing
    /// for a function without that form.
    pub(crate) fn front(&self) -> Option<(u16, u16)> {
        self.front.map(|front| (front, self.length() - front))
    }

    /// `parts_method` returns the Rust method of the parts form.
    pub(crate) fn parts_method(&self) -> String {
        format!("{}_parts", self.method)
    }

    /// `multi_method` returns the Rust method of the multi form that takes the
    /// arrays back to back. The other two multi methods add a suffix to the plain
    /// multi name (design decision D17).
    pub(crate) fn multi_method(&self) -> String {
        format!("{}_multi", self.method)
    }

    /// `multi_method_aligned` returns the Rust method of the multi form that takes a
    /// slice of arrays that each start at a 64-byte boundary (design decision D17).
    pub(crate) fn multi_method_aligned(&self) -> String {
        format!("{}_aligned", self.multi_method())
    }

    /// `multi_method_strided` returns the Rust method of the multi form that takes one
    /// flat slice and the distance between two arrays in values (design decision D17).
    pub(crate) fn multi_method_strided(&self) -> String {
        format!("{}_strided", self.multi_method())
    }

    /// `forms` returns every form the run writes for the function at `feature_set`,
    /// in the order the listings and the tables name the forms: the aligned form, the
    /// pointer form of design decision D21 and the multi form of design decision D17. A
    /// function that `feature_set` does not build has no form there. Every consumer
    /// that asks how many listings one candidate makes, which bindings to declare, or
    /// which listings a package holds reads the single answer given here.
    pub(crate) fn forms(&self, feature_set: &FeatureSet) -> Vec<Form> {
        if !self.builds_at(feature_set) {
            return Vec::new();
        }
        let mut forms = vec![Form::Aligned];
        if !self.extra_forms {
            return forms;
        }
        // The masked move that the pointer form of either family reads stands at one
        // feature set alone, so a type that feature set does not build, such as the
        // two 16-bit floats of design decision D3, holds no pointer form anywhere
        // (design decisions D21 and D6).
        if feature_set.masked_move {
            forms.push(Form::Pointer);
        } else if self.front.is_some() {
            forms.push(Form::Parts);
        }
        // The multi form of the key-value family stands at the single feature set
        // that holds the widest arrays of the family, which is the feature set with
        // the masked move, so the four narrower rows keep the array form alone. The
        // multi form of the top-k family stands there too: a function of that family
        // is built at a single feature set at a time, and the two extra forms answer
        // at that feature set, as the array form does (design decisions D17, D18, D21
        // and D24).
        match self.kind.family() {
            Kind::Sort => forms.push(Form::Multi),
            Kind::TopK | Kind::KeyValue => {
                if feature_set.masked_move {
                    forms.push(Form::Multi);
                }
            }
            // The merge family has no multi form: the two input arrays and the answer
            // name three strides a caller would have to keep straight, and the checks
            // of the family have to see one merge unlooped first. The stable key-value
            // family holds the aligned form alone, as the constructor says, and so
            // does the top-k family that carries values: the constructor of that
            // family clears the extra forms, so `extra_forms` above already answers
            // for the family. A GPU kernel builds no CPU listing at all
            // (`docs/gpu-lowering.md`).
            Kind::Merge | Kind::StableKeyValue | Kind::TopKKeyValue | Kind::GpuSort => {}
        }
        forms
    }

    /// `holds_form` tells whether the function has `form` at any of the CPU feature
    /// sets that build the function. The lists of the bindings name one line per
    /// function that holds a form, wherever the form of that family stands.
    pub(crate) fn holds_form(&self, form: Form) -> bool {
        self.feature_sets
            .iter()
            .any(|feature_set| self.forms(feature_set).contains(&form))
    }

    /// `own_listing_forms` returns the forms whose listing the run wrote at the CPU
    /// feature set that runs another feature set's listing in place of the feature
    /// set's own, or `None` when no run recorded the answer for the function yet. A
    /// run records the answer before any binding names a listing, which is why the
    /// absence of an answer is a mistake in the run and not a form that ships no
    /// listing.
    pub(crate) fn own_listing_forms(&self) -> Option<&[Form]> {
        self.own_forms.as_deref()
    }

    /// `record_own_listing_forms` stores the forms whose listing a run wrote at the
    /// CPU feature set that runs another feature set's listing in place of the
    /// feature set's own (design decision D23), which is what
    /// [`crate::generation::listing_row`] reads.
    pub(crate) fn record_own_listing_forms(&mut self, forms: Vec<Form>) {
        self.own_forms = Some(forms);
    }

    /// `builds_at` tells whether the function has a listing at `feature_set`, which a
    /// binding of that feature set may therefore declare and call.
    pub(crate) fn builds_at(&self, feature_set: &FeatureSet) -> bool {
        self.feature_sets
            .iter()
            .any(|built| built.name == feature_set.name)
    }

    /// `feature_set_names` returns the names of the CPU feature sets that build the
    /// function, in the order of [`FEATURE_SETS`]. The list of functions names the
    /// feature sets so that a test and the benchmark ask each function at the feature
    /// sets of the function, which differ by element type: only two feature sets
    /// compare the two 16-bit floats, and only the AVX-512 feature set offers the
    /// masked listing of the drop-in sort.
    pub(crate) fn feature_set_names(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.feature_sets.iter().map(|feature_set| feature_set.name)
    }

    /// `feature_sets` returns the CPU feature sets that build the function, in the
    /// order of [`FEATURE_SETS`]. A position of the answer is an index of
    /// [`Function::candidates`].
    pub(crate) fn feature_sets(&self) -> &[&'static FeatureSet] {
        &self.feature_sets
    }

    /// `candidates` returns the candidate networks of each of [`Function::feature_sets`],
    /// in that order, the network of the rule of design decision D1 first at each
    /// feature set.
    pub(crate) fn candidates(&self) -> &[Arc<[Variant]>] {
        &self.candidates
    }

    /// `name_at` returns the name the generated files of the function carry at
    /// `feature_set`: the symbol of the function for every family, and the symbol
    /// with the feature set after the symbol for the two key-value families (design
    /// decision D18), whose listings name the feature set inside the file the way
    /// the file names do. The other families name the function once and let the
    /// file name carry the feature set.
    pub(crate) fn name_at(&self, feature_set: &FeatureSet) -> String {
        if matches!(self.family(), Kind::KeyValue | Kind::StableKeyValue) {
            crate::generation::listing_name(&self.symbol, feature_set)
        } else {
            self.symbol.clone()
        }
    }
}

/// `two` returns the function of the tests that need a function of the catalog and
/// nothing more: two `u32` values in `order`, whose network is the single compare of
/// a 2-input sorter.
#[cfg(test)]
pub(crate) fn two(order: Order) -> Function {
    let network = Network::new(2, vec![vec![sortnet_network::Pair::new(0, 1).unwrap()]]).unwrap();
    Function::experiment(
        DataNetwork::Plain(network),
        Element::U32,
        order,
        "two",
        "test".into(),
    )
}
