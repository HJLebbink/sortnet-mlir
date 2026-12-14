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
//! network for, and for the two sizes of design decision D21 that hold no
//! sorting network in `data/`: 256 and 512. No register of any CPU feature set holds
//! the 256 or 512 values of any element type, so every variant of the two
//! sizes is a matrix network.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::num::NonZeroU16;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use sortnet_network::data::{self, DataNetwork};
use sortnet_network::{MergeNetwork, Needs, Network, SelectionNetwork, SortingNetwork};

use crate::generation::{
    FAMILY_ROWS, FEATURE_SETS, FeatureSet, StandsIn, delegate_row, family_row,
};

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
            Element::I8 => "i8",
            Element::I16 => "i16",
            Element::I32 => "i32",
            Element::I64 => "i64",
            Element::U8 => "u8",
            Element::U16 => "u16",
            Element::U32 => "u32",
            Element::U64 => "u64",
            Element::F16 => "F16",
            Element::BF16 => "BF16",
            Element::F32 => "f32",
            Element::F64 => "f64",
        }
    }

    pub(crate) fn bits(self) -> u32 {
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
}

impl Form {
    /// `word` returns the word a symbol carries for the form, and `None` for the
    /// plain form, whose listing carries the name of the function alone.
    fn word(self) -> Option<&'static str> {
        match self {
            Form::Aligned => None,
            Form::Pointer => Some("ptr"),
            Form::Multi => Some("multi"),
        }
    }

    /// `to_llvm` returns the passes from the upstream dialects to the LLVM
    /// dialect. The multi form alone holds the `scf.for` that walks the arrays of
    /// the listing, so the multi form alone needs the two passes that turn the
    /// loop into branches.
    pub(crate) fn to_llvm(self) -> &'static [&'static str] {
        match self {
            Form::Aligned | Form::Pointer => &crate::generation::MLIR_TO_LLVM,
            Form::Multi => &crate::generation::MLIR_TO_LLVM_MULTI,
        }
    }

    /// `modelled` tells whether `llvm-mca` models the listing. The cycles of one
    /// call say nothing about a loop, so the table of instruction counts holds no
    /// row of a multi listing (design decision D17).
    pub(crate) fn modelled(self) -> bool {
        match self {
            Form::Aligned | Form::Pointer => true,
            Form::Multi => false,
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

/// Which end of the order a selection answers with. The largest values are the
/// plain form of the family and carry no order word in the name of the variant,
/// and the smallest values carry the word that a value sort carries (design
/// decision D24).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Answers {
    /// The `k` largest values of the array, the answer of an ascending function.
    Largest,
    /// The `k` smallest values of the array, the answer of a descending function.
    Smallest,
}

impl Answers {
    /// `of_order` returns the end of `order` that a selection of the family
    /// answers with: the largest values of an ascending array and the smallest
    /// values of a descending array.
    pub(crate) fn of_order(order: Order) -> Answers {
        match order {
            Order::Ascending => Answers::Largest,
            Order::Descending => Answers::Smallest,
        }
    }

    /// `suffix` returns the end of a name that the answer carries: nothing for the
    /// largest values, which are the plain form that a family names without a
    /// marker, and `_desc` for the smallest values. The two ends of one family then
    /// differ by one word alone.
    fn suffix(self) -> &'static str {
        match self {
            Answers::Largest => "",
            Answers::Smallest => "_desc",
        }
    }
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

    /// Design decision D24: the `k` values `answers` names, kept on the last `k`
    /// positions of an array of `length` the function only reads.
    TopK {
        element: Element,
        length: u16,
        k: u16,
        answers: Answers,
    },

    /// Design decision D18: `length` keys of `key`, with a value of `carried` that
    /// moves beside each key.
    KeyValue {
        key: Element,
        carried: Element,
        length: u16,
    },

    /// Design decisions D24 and D18: the `k` keys that `answers` names out of
    /// `length` keys, each key beside the `carried` value of the key.
    TopKKeyValue {
        key: Element,
        carried: Element,
        length: u16,
        k: u16,
        answers: Answers,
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
            ListingKind::TopK {
                length, k, answers, ..
            } => format!("sortnet_topk_{element}_{length}_k{k}{}", answers.suffix()),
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
                carried,
                length,
                k,
                answers,
                ..
            } => format!(
                "sortnet_topk_kv_{element}_{}_{}_k{k}{}",
                carried.name(),
                length,
                answers.suffix()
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
    pub(crate) element: Element,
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

/// The network of one function at one CPU feature set.
#[derive(Clone)]
pub(crate) struct Variant {
    /// The network. The network has at least as many inputs as the function has
    /// values; the inputs beyond the values of the function are padding.
    network: Network,
    /// Where the network comes from: which of the four shapes built the network, and
    /// the network or construction behind the shape.
    source: Source,
    /// What the network keeps when the network selects rather than sorts, and which
    /// layers of the network may write one position of a pair only. Nothing for a
    /// sort, because the caller reads every position of the result. A selection that
    /// writes the whole array of the caller also carries nothing, because the three
    /// lists tell the pass which positions the pass may leave behind. See
    /// [`Variant::tail`].
    selection: Option<Selection>,
}

/// What a candidate network keeps, and what the layers of the network still have to
/// deliver to one another (design decision D26).
///
/// The network library owns both facts: the kept positions are the promise of a
/// `SelectionNetwork`, and the layers that need one end of each pair are the census
/// of [`SelectionNetwork::needs`]. The generated function writes the two facts into
/// the network attribute, where the pass reads the two facts.
#[derive(Clone)]
pub(crate) struct Selection {
    /// The positions of the array the caller reads, in increasing order.
    keeps: Vec<u16>,
    /// The indices of the layers that need the upper position of a pair only.
    upper_only: Vec<u32>,
    /// The indices of the layers that need the lower position of a pair only.
    lower_only: Vec<u32>,
}

impl Selection {
    /// `of` returns the promise of `selection` and the layers that the census of
    /// `selection` calls one-sided.
    fn of(selection: &SelectionNetwork) -> Selection {
        let layers = |need: Needs| {
            selection
                .needs()
                .iter()
                .enumerate()
                .filter(|(_, found)| **found == need)
                .map(|(at, _)| {
                    u32::try_from(at).expect("a network has fewer than four billion layers")
                })
                .collect()
        };
        Selection {
            keeps: selection.outputs().to_vec(),
            upper_only: layers(Needs::Upper),
            lower_only: layers(Needs::Lower),
        }
    }

    /// `attribute` returns the three lists in the syntax of the network
    /// attribute, each list with the comma that sets the list off.
    fn attribute(&self) -> String {
        format!(
            "{}{}{}",
            list("keeps", &self.keeps),
            list("upper_only", &self.upper_only),
            list("lower_only", &self.lower_only)
        )
    }

    /// `tail` returns how many values the function can store as the end of the
    /// array, or nothing when the kept positions are not the last of the array.
    /// Every selection that the network library builds keeps the highest channels
    /// of the last register of the selection, which is the shape that lets the
    /// function store the answer alone and leave the rest of the array to the
    /// caller.
    fn tail(&self, inputs: u16) -> Option<u16> {
        let count = u16::try_from(self.keeps.len()).ok()?;
        let first = inputs.checked_sub(count)?;
        self.keeps
            .iter()
            .enumerate()
            .all(|(at, &position)| {
                position == first + u16::try_from(at).expect("fewer keeps than a u16 holds")
            })
            .then_some(count)
    }
}

/// `list` returns `, name=[a,b,c]`, or nothing when `entries` is empty, so that
/// a sort carries none of the three lists of a selection.
fn list<T: std::fmt::Display>(name: &str, entries: &[T]) -> String {
    if entries.is_empty() {
        return String::new();
    }
    let entries: Vec<String> = entries.iter().map(T::to_string).collect();
    format!(", {name}=[{}]", entries.join(","))
}

/// `count_word` returns how English writes the count of answers that a top-k
/// function hands the caller, which is how the banner of the family names the
/// count. The table holds a word for the counts that the family and the checks of
/// the family use, and nothing for another count, whose banner prints the digits.
fn count_word(kept: usize) -> Option<&'static str> {
    match kept {
        2 => Some("two"),
        4 => Some("four"),
        8 => Some("eight"),
        16 => Some("sixteen"),
        32 => Some("thirty-two"),
        _ => None,
    }
}

/// Where the network of a built function comes from: one of the four shapes the
/// catalog builds. Each shape holds the network behind the shape and carries a path
/// only where a file of `data/` stands behind the network
/// (`docs/design-rules.md` rule 6).
#[derive(Clone, Debug, PartialEq, Eq)]
enum Source {
    /// The network of the file `path` of `data/`, as the file has the network.
    File { path: String },

    /// The matrix construction of design decision D1: `registers` registers of
    /// `lanes` values, whose columns [`Columns`] sorts. At one register the shape
    /// is the bitonic sorter: the column sorter of one value is a network of one
    /// input and no compare, so the bitonic merges are all that is left of the
    /// construction.
    Matrix {
        columns: Columns,
        registers: u16,
        lanes: u16,
    },

    /// The selection construction of design decision D24 over `registers`
    /// registers of `lanes` values, whose groups the network of `path` sorts. The
    /// construction keeps the `k` largest values on the last `k` positions and
    /// leaves the order of the `k` values free.
    Selection {
        path: String,
        registers: u16,
        lanes: u16,
    },

    /// Batcher's odd-even merge of two sorted parts of `parts` values each, which
    /// the network library builds and proves over `(parts + 1)²` zero-one inputs
    /// (`MergeNetwork::batcher`, `crates/tools/sortnet-network/src/batcher.rs`). No
    /// file stands behind the merge, so the shape carries no path:
    /// [`Variant::phrase`] is what names the merge.
    Batcher { parts: u16 },
}

impl Source {
    /// `path` returns the file of `data/` the network comes from, and nothing for
    /// a network the network library builds in code, which no file holds.
    fn path(&self) -> Option<&str> {
        match self {
            Source::File { path } | Source::Selection { path, .. } => Some(path),
            Source::Matrix { columns, .. } => columns.path(),
            Source::Batcher { .. } => None,
        }
    }

    /// `phrase` returns the network in words: the construction of the network and
    /// the network behind the construction. The stage-1 comment, the banner of a
    /// listing that names the construction, and [`Variant::describe`] share the
    /// words, so the three cannot drift apart.
    fn phrase(&self) -> String {
        match self {
            Source::File { path } => format!("the network of {path}"),
            Source::Matrix {
                columns,
                registers,
                lanes,
            } => format!(
                "the matrix network of {registers} registers of {lanes} values from {} (plan \
                 decision D1)",
                columns.phrase()
            ),
            Source::Selection {
                path,
                registers,
                lanes,
            } => format!(
                "the selection network of {path} over {registers} registers of {lanes} lanes"
            ),
            Source::Batcher { parts } => batcher_phrase(*parts),
        }
    }

    /// `provenance` returns the shortest words that name the network behind the
    /// construction, for the banner that opens a generated file: the file of
    /// `data/` where a file stands behind the network, and the name of the
    /// construction where no file stands behind the network. A matrix network names
    /// the column sorter of the matrix network, and the words of the column sorter
    /// say whether a file stands behind the column sorter.
    fn provenance(&self) -> String {
        match self {
            Source::File { path } | Source::Selection { path, .. } => path.clone(),
            Source::Matrix { columns, .. } => columns.phrase(),
            Source::Batcher { parts } => batcher_phrase(*parts),
        }
    }

    /// `spec` returns the network in the single-line form that the execution checks
    /// read: `file(data/sort-016.txt)` for the network of a file,
    /// `matrix(data/sort-008.txt,2,8)` for the matrix construction of design
    /// decision D1 over `registers` registers of `lanes` values, whose columns
    /// the named file sorts, and `select(data/sort-008.txt,2,8)` for the
    /// selection construction of design decision D24 over the shape of `registers`
    /// registers of `lanes` values.
    /// `bitonic` stands for the column sorter that has no compare. The checks
    /// rebuild the network from the form and carry a value beside every key with
    /// the rebuilt network. The construction travels and the compares of the
    /// network do not, because the matrix network of 256 values names thousands of
    /// compares. A merge network answers with the name `batcher(16)`, the
    /// construction behind `cargo xtask network batcher --left 16 --right 16`; no
    /// check of the family rebuilds a merge network from the name, because the
    /// merge has no carried vector to rebuild.
    fn spec(&self) -> String {
        match self {
            Source::File { path } => format!("file({path})"),
            Source::Matrix {
                columns,
                registers,
                lanes,
            } => {
                let columns = match columns {
                    Columns::Bitonic => "bitonic".to_string(),
                    columns @ (Columns::File { .. } | Columns::Copied { .. }) => columns.phrase(),
                };
                format!("matrix({columns},{registers},{lanes})")
            }
            Source::Selection {
                path,
                registers,
                lanes,
            } => format!("select({path},{registers},{lanes})"),
            Source::Batcher { parts } => format!("batcher({parts})"),
        }
    }
}

/// The network that sorts the columns of one register of a matrix network. A matrix
/// network has a file of `data/` behind the column sorter, except when the column
/// sorter is the bitonic sorter of one register: the bitonic sorter holds no
/// compare, so no file holds the bitonic sorter either.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Columns {
    /// The network of the file `path` of `data/`, used as the file has the network.
    File { path: String },

    /// The matrix network of `lanes` lanes whose columns the network of `path`
    /// sorts, which is the column sorter above the reach of `data/`: the widest
    /// network of the folder is the base that the copy uses (`column_sorter`).
    Copied { path: String, lanes: u16 },

    /// The bitonic construction over the lanes alone, which is the column sorter
    /// of one register and holds no compare at all.
    Bitonic,
}

impl Columns {
    /// `path` returns the file of `data/` behind the column sorter, and nothing
    /// for the bitonic construction, which no file holds.
    fn path(&self) -> Option<&str> {
        match self {
            Columns::File { path } | Columns::Copied { path, .. } => Some(path),
            Columns::Bitonic => None,
        }
    }

    /// `phrase` returns the words that say where the column sorter comes from, as
    /// the phrase of a matrix network names the column sorter: the file of `data/`,
    /// the file of the network that a wider sorter copies with the lanes after the
    /// name of the file, or the bitonic construction.
    fn phrase(&self) -> String {
        match self {
            Columns::File { path } => path.clone(),
            Columns::Copied { path, lanes } => format!("{path} over {lanes} lanes"),
            Columns::Bitonic => BITONIC.to_string(),
        }
    }
}

impl Variant {
    /// `path` returns the file of `data/` the network comes from, and nothing for
    /// a network the network library builds in code, such as a merge.
    pub(crate) fn path(&self) -> Option<&str> {
        self.source.path()
    }

    /// `inputs` returns the count of values the network takes: the values of the
    /// function and the padding that the rules of the network need beside the
    /// values.
    pub(crate) fn inputs(&self) -> u16 {
        self.network.inputs()
    }

    /// `tail` returns how many of the last positions of the array the function
    /// stores alone, together with what the network keeps, or nothing when the
    /// function stores the whole array. Only the aligned form of a selection whose
    /// kept positions are the last positions of the array does. A store that leaves
    /// the other positions to the caller is also the only case in which the pass
    /// may leave a position behind (design decision D26).
    pub(crate) fn tail(&self, form: Form, length: u16) -> Option<(&Selection, u16)> {
        if form != Form::Aligned {
            return None;
        }
        let selection = self.selection.as_ref()?;
        let kept = selection.tail(length)?;
        Some((selection, kept))
    }

    /// `phrase` returns the network in words: the construction of the network and
    /// the network behind the construction. The stage-1 comment, the banner of the
    /// family that names the construction, and [`Variant::describe`] share
    /// [`Source::phrase`], so the three cannot drift apart.
    pub(crate) fn phrase(&self) -> String {
        self.source.phrase()
    }

    /// `provenance` returns the shortest words that name the network behind the
    /// construction, for the banner that opens a generated file: the file of
    /// `data/` where a file stands behind the network, and the name of the
    /// construction where no file stands behind the network.
    pub(crate) fn provenance(&self) -> String {
        self.source.provenance()
    }

    /// `describe` returns the network in words, for the table of choices and
    /// the selection files (design decision D22). The name of the file names the
    /// network of a file, and the name of the construction names a network that a
    /// construction builds.
    pub(crate) fn describe(&self) -> String {
        match &self.source {
            Source::File { path } => path.clone(),
            source
            @ (Source::Matrix { .. } | Source::Selection { .. } | Source::Batcher { .. }) => {
                source.phrase()
            }
        }
    }

    /// `spec` returns the network in the single-line form that the execution checks
    /// read, which is [`Source::spec`].
    pub(crate) fn spec(&self) -> String {
        self.source.spec()
    }
}

/// The phrase that names the merge network of two sorted parts of `parts` values
/// each, which the banner of a merge listing, the row of the choice table and the
/// comment of stage 1 all share: Batcher's odd-even merge, the construction
/// `MergeNetwork::batcher` builds and proves
/// (`crates/tools/sortnet-network/src/batcher.rs`).
fn batcher_phrase(parts: u16) -> String {
    format!("Batcher's odd-even merge of two sorted parts of {parts} values")
}

/// `registers_for` returns how many registers of `lanes` values a sort of
/// `length` values uses. The count is a power of two, because the matrix
/// construction needs a power of two, and the count is one when the values fit in
/// a single register, where the network of one register is the bitonic sorter.
fn registers_for(length: u16, lanes: u16) -> u16 {
    length.div_ceil(lanes).next_power_of_two()
}

/// A network that sorts the columns of a matrix, with the [`Columns`] that says
/// where the network comes from. For a network of `data/` the [`Columns`] value
/// names the file of the network; for a column sorter above the reach of `data/`
/// the [`Columns`] value names the file of the network that the copy uses and the
/// lanes after the name of the file, and the bitonic sorter of one register names
/// the construction that builds the bitonic sorter.
type Sorter = (SortingNetwork, Columns);

/// The lengths that need a sort function without a sorting network in `data/`
/// (design decision D21). The widest register holds 64 `u8` values, so both sizes
/// need more than one register at every CPU feature set and for every element
/// type, and every variant of the two sizes is a matrix network.
const LENGTHS_WITHOUT_A_NETWORK: [u16; 2] = [256, 512];

/// `largest_length` returns the largest length a sort function covers: the last of
/// [`LENGTHS_WITHOUT_A_NETWORK`], which lies above every network of `data/`. The drop-in
/// sort of design decision D21 declines every longer slice.
pub(crate) fn largest_length() -> u16 {
    let [.., largest] = LENGTHS_WITHOUT_A_NETWORK;
    largest
}

/// `lengths` returns every length a sort function covers: each count that `data/`
/// holds a sorting network for, and the sizes that need a sort function without a
/// network in `data/`.
fn lengths(sorters: &BTreeMap<u16, Sorter>) -> BTreeSet<u16> {
    sorters
        .keys()
        .copied()
        .chain(LENGTHS_WITHOUT_A_NETWORK)
        .collect()
}

/// The phrase that names where the column sorter of a matrix network comes from
/// when the column sorter has no compare at all: the column sorter of one value is
/// the bitonic construction over the lanes alone.
const BITONIC: &str = "the bitonic construction";

/// `cached` returns what `cache` holds for `key`, or what `build` makes for the
/// key, which the cache keeps so that the second lookup of one key never builds
/// the value again. Every cache of the module stands in front of a network that a
/// construction has to prove (`docs/design-rules.md` rule 1).
fn cached<K, V>(
    cache: &mut BTreeMap<K, V>,
    key: K,
    build: impl FnOnce() -> Result<V, String>,
) -> Result<V, String>
where
    K: Ord + Clone,
    V: Clone,
{
    if let Some(value) = cache.get(&key) {
        return Ok(value.clone());
    }
    let value = build()?;
    cache.insert(key, value.clone());
    Ok(value)
}

/// `column_sorter` returns the network that sorts the columns of a matrix of
/// `registers` registers, with the phrase that names the origin of the network.
/// The network of `data/` for that many inputs sorts the columns while `data/`
/// holds such a network. Above that reach the column sorter is a matrix network
/// that `SortingNetwork::matrix` builds, and `SortingNetwork::matrix` proves every
/// merge round that the builder appends (`docs/design-rules.md` rule 1).
///
/// The widest network `data/` holds is the base of that matrix, because the column
/// sort copies the network of the base once per lane, so a wide base means fewer
/// compares overall. For 256 columns the matrix needs 3,894 compares, where the
/// 16-input network over 16 lanes needs 4,304, and the sort of 512 values above
/// the 256-column matrix spends 7% fewer instructions (`cargo xtask lower`).
/// `built` keeps each column sorter built so far, so that the builder builds each
/// column sorter once.
fn column_sorter(
    length: u16,
    element: Element,
    feature_set: &FeatureSet,
    registers: u16,
    sorters: &BTreeMap<u16, Sorter>,
    built: &mut BTreeMap<u16, Sorter>,
) -> Result<Sorter, String> {
    // The column sorter of one value is a network of one input and no compare,
    // so nothing is left of the matrix construction but the bitonic merges.
    // `data/` holds no network of one input, and the bitonic sorter needs none, so
    // the check of one register comes before the lookups below.
    if registers == 1 {
        return cached(built, registers, || {
            Ok((one_value_sorter(), Columns::Bitonic))
        });
    }
    if let Some(sorter) = sorters.get(&registers) {
        return Ok(sorter.clone());
    }
    // The widest network of `data/` whose input count divides the columns. The
    // matrix construction needs a power of two of registers and of lanes, and
    // `registers` is a power of two, so the lanes come out a power of two too.
    cached(built, registers, || {
        let widest = sorters
            .iter()
            .rev()
            .find(|&(inputs, _)| inputs.is_power_of_two() && registers.is_multiple_of(*inputs));
        let Some((inputs, (columns, file))) = widest else {
            return Err(format!(
                "{length} values of {} at {} need {registers} registers, and data/ holds no \
                 sorting network to build a column sorter from",
                element.name(),
                feature_set.title
            ));
        };
        let lanes = registers / *inputs;
        let lane_count = NonZeroU16::new(lanes).expect("the column sorter has a lane to sort");
        let network = columns
            .matrix(lane_count)
            .map_err(|e| format!("the column sorter of {registers} inputs: {e}"))?;
        let file = file.path().ok_or_else(|| {
            format!(
                "the widest network of data/ that divides {registers} registers builds its \
                 columns by a construction, which names no file to copy"
            )
        })?;
        Ok((
            network,
            Columns::Copied {
                path: file.to_string(),
                lanes,
            },
        ))
    })
}

/// `one_value_sorter` returns the sorting network of one input and no layers. The
/// network of one input is the column sorter of a matrix of one register: one
/// column of one value is sorted already, so the bitonic merges are all that is
/// left of the construction. `SortingNetwork::prove` is what makes the network of
/// one input a sorter (`docs/design-rules.md` rule 1).
fn one_value_sorter() -> SortingNetwork {
    let network = Network::new(1, Vec::new()).expect("a network of one input names no position");
    SortingNetwork::prove(network).expect("a network without a compare sorts every input")
}

/// `matrix_network` returns the matrix network of `registers` registers of
/// `lanes` values whose columns `columns` sorts, and keeps the network in
/// `matrices` so that the builder builds each matrix once. The `lanes` of a sort
/// that does not fill a register are the length of the sort rounded up to a power
/// of two, which is the width that the sort pads to, and one register of that many
/// lanes is the bitonic sorter.
fn matrix_network(
    registers: u16,
    lanes: u16,
    columns: &SortingNetwork,
    file: &str,
    matrices: &mut BTreeMap<(u16, u16), Network>,
) -> Result<Network, String> {
    cached(matrices, (registers, lanes), || {
        let lane_count = NonZeroU16::new(lanes).ok_or("a register holds no value")?;
        let matrix = columns.matrix(lane_count).map_err(|e| {
            format!(
                "the matrix network of {registers} registers of {lanes} values from {file}: {e}"
            )
        })?;
        Ok(matrix.network().clone())
    })
}

/// The files of `data/` that hold a network that a function may use beside the
/// network of the length of the function, so that the model has two networks of
/// that length to choose between (design decision D22).
///
/// A file of the list carries a word after the digits of the length of the file,
/// and the word says what the network of the file optimizes, as
/// `sort-006-masks.txt` does. The file of
/// three digits alone is the network of the rule of design decision D1, which
/// [`sorters`] reads as the single network of the length: [`sorters`] skips every file
/// with a word, so a second network never takes the place of the first. Every file
/// of the list joins the candidates of a function under the rule of the file, which
/// [`candidates_at`] holds, and a file with no rule there is an error rather than a
/// network offered everywhere.
const SECOND_CANDIDATES: [Second; 2] = [Second::Masks, Second::Layers];

/// The second network that a function may be handed beside the network of the
/// length of the function: one file of `data/` each, with the rule that decides
/// where the file joins the candidates of a function ([`candidates_at`],
/// `docs/design-rules.md` rule 5).
///
/// A file of `data/` carries a word after the digits of the length of the file, and
/// the word says what the network of the file optimizes, as `sort-006-masks.txt` does.
/// The file of three digits alone is the network of the rule of design decision D1,
/// which [`sorters`] reads as the single network of the length: [`sorters`] skips
/// every file with a word, so a second network never takes the place of the first.
/// Every arm of the enum joins the candidates of a function under a separate rule,
/// which [`candidates_at`] holds, so an arm that no rule answers is a compile error
/// rather than a network offered at every function of the length of the arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Second {
    /// The second network of 6 inputs, which has more compares and fewer select
    /// masks than the network of `data/sort-006.txt`.
    Masks,

    /// The second network of 56 inputs, which has fewer layers and more compares
    /// than the network of `data/sort-056.txt`.
    Layers,
}

impl Second {
    /// `path` returns the file of `data/` that holds the network.
    fn path(self) -> &'static str {
        match self {
            Second::Masks => MASK_CANDIDATE,
            Second::Layers => LAYERS_CANDIDATE,
        }
    }
}

/// The second network of 6 inputs, which has more compares and fewer select
/// masks than `data/sort-006.txt`.
const MASK_CANDIDATE: &str = "data/sort-006-masks.txt";

/// The second network of 56 inputs, which has fewer layers and more compares
/// than the network of `data/sort-056.txt`.
const LAYERS_CANDIDATE: &str = "data/sort-056-layers.txt";

/// A second candidate network of one length, with the [`Second`] that says which
/// file the network came from, as [`Sorter`] holds the single network of a length.
type SecondNetwork = BTreeMap<u16, (Second, Variant)>;

/// `second_candidates` returns every network of [`SECOND_CANDIDATES`] by input
/// count. [`sorters`] never reads the files of [`SECOND_CANDIDATES`], so the
/// promise of each second network is checked here, where the catalog decides to
/// sort with the second network (`docs/design-rules.md` rule 1).
fn second_candidates(root: &Path) -> Result<SecondNetwork, String> {
    let mut candidates = BTreeMap::new();
    for second in SECOND_CANDIDATES {
        let file = second.path();
        let read = data::read(&root.join(file)).map_err(|e| e.to_string())?;
        let DataNetwork::Sorting(sorting) = read.network else {
            return Err(format!("{file} is not a sorting network"));
        };
        let network = sorting.network().clone();
        let inputs = network.inputs();
        // A proof tests every input of 0s and 1s, which reaches 32 inputs
        // (`sortnet_network::check::MAX_PROOF_INPUTS`). A wider second network
        // keeps the promise that the file of the network states, the way
        // [`sorters`] takes every file of `data/`, and rests on the random checks
        // of `crates/tools/sortnet-network/tests/data_files.rs`, which read the
        // whole folder.
        if inputs <= sortnet_network::check::MAX_PROOF_INPUTS {
            SortingNetwork::prove(network.clone())
                .map_err(|e| format!("{file} does not sort every input: {e}"))?;
        }
        let previous = candidates.insert(
            inputs,
            (
                second,
                Variant {
                    network,
                    source: Source::File {
                        path: file.to_string(),
                    },
                    selection: None,
                },
            ),
        );
        if previous.is_some() {
            return Err(format!("{file} is a second network of {inputs} inputs"));
        }
    }
    Ok(candidates)
}

/// The networks that every family builder of one run shares, read from `data/`
/// once, with the caches of the networks that a builder builds and proves beside
/// the networks of `data/`.
///
/// A run builds the value once and hands the value to every builder, so that the
/// builders read the folder once and build and prove each network once. The caches
/// hold what an earlier builder of one run already made, and a builder never
/// writes an entry that no lookup reads (`docs/design-rules.md` rule 8). The
/// builders run one after another, so no two builders hold a cache at once.
pub(crate) struct Inputs {
    /// The repository, which holds the `data/` folder a cache miss reads.
    root: PathBuf,
    /// The sorting network of each length `data/` holds, by input count.
    sorters: BTreeMap<u16, Sorter>,
    /// The second network of each length that has one.
    second: SecondNetwork,
    /// The column sorters built so far, by the count of columns of each sorter.
    columns: BTreeMap<u16, Sorter>,
    /// The matrix networks built so far, by registers and lanes.
    matrices: BTreeMap<(u16, u16), Network>,
    /// The selection networks built so far, by `k`, registers and lanes.
    selections: BTreeMap<(u16, u16, u16), SelectionNetwork>,
    /// The top-k group sorter of each `k` read so far.
    groups: BTreeMap<u16, SortingNetwork>,
}

impl Inputs {
    /// `new` reads the networks of `data/` that the builders share and starts every
    /// cache empty, because the builders build nothing until a builder asks for a
    /// network.
    pub(crate) fn new(root: &Path) -> Result<Inputs, String> {
        Ok(Inputs {
            root: root.to_path_buf(),
            sorters: sorters(root)?,
            second: second_candidates(root)?,
            columns: BTreeMap::new(),
            matrices: BTreeMap::new(),
            selections: BTreeMap::new(),
            groups: BTreeMap::new(),
        })
    }

    /// `group_sorter` returns the network that sorts one group of `k` lanes, the
    /// answer of [`topk_sorter`], which the run reads the first time a builder asks
    /// for the group sorter.
    fn group_sorter(&mut self, k: u16) -> Result<SortingNetwork, String> {
        let root = &self.root;
        cached(&mut self.groups, k, || topk_sorter(root, k))
    }

    /// `candidate_lists` returns the candidate networks of `length` values of
    /// `element`, one list per feature set of `feature_sets` in the order of
    /// `feature_sets`, as [`Function::candidates`] holds the lists: the network of
    /// the rule of design decision D1 first, and beside the first network every
    /// second network of design decision D22 that joins under the rule of the
    /// second network. The caches of `self` stand behind every answer, so the
    /// family builder that asks for a shape again reads what an earlier builder of
    /// one run already made.
    fn candidate_lists(
        &mut self,
        length: u16,
        element: Element,
        feature_sets: &[&'static FeatureSet],
    ) -> Result<Vec<Arc<[Variant]>>, String> {
        let (sorters, second, columns, matrices) = (
            &self.sorters,
            &self.second,
            &mut self.columns,
            &mut self.matrices,
        );
        feature_sets
            .iter()
            .map(|&feature_set| {
                candidates_at(
                    length,
                    element,
                    feature_set,
                    sorters,
                    second,
                    columns,
                    matrices,
                )
                .map(Arc::from)
            })
            .collect()
    }
}

/// `candidates_at` returns the networks that a sort of `length` values of
/// `element` at `feature_set` may use, the network of the rule first. Each
/// candidate is the matrix construction of design decision D1 over the smallest
/// power of two of registers that holds the values, padded to the width of the
/// network of the candidate. At one register the construction leaves the bitonic
/// sorter, whose layers stay inside 128-bit blocks, where `llvm-mca` models
/// one-cycle shuffles and whose select masks repeat. When `data/` holds a network
/// for `length` too, the network of `data/` is a candidate as well, because just
/// above one register the padding of the matrix can cost more than the matrix
/// saves. A network of [`SECOND_CANDIDATES`] of the length joins the candidates
/// last, so that the network of the rule gives way only to a modelled gain. The
/// model of the feature set keeps one of the candidates (design decision D22).
/// `matrices` keeps each matrix network built so far, by registers and lanes, so
/// that the builder builds each matrix once.
fn candidates_at(
    length: u16,
    element: Element,
    feature_set: &FeatureSet,
    sorters: &BTreeMap<u16, Sorter>,
    second: &SecondNetwork,
    built: &mut BTreeMap<u16, Sorter>,
    matrices: &mut BTreeMap<(u16, u16), Network>,
) -> Result<Vec<Variant>, String> {
    let element_bits = u16::try_from(element.bits()).expect("an element has at most 64 bits");
    let lanes = feature_set.register_bits / element_bits;
    let own = sorters
        .get(&length)
        // The network of `length` inputs sorts at `length` lanes. The two floats
        // the hardware compares reach no instruction at a width that is not a
        // power of two (see [`Element::needs_power_of_two_lanes`]), so for the two
        // floats only the padded network below, of the next power of two, is a
        // candidate, and the network of `data/` is not.
        .filter(|_| length.is_power_of_two() || !element.needs_power_of_two_lanes())
        .map(|(sorter, columns)| -> Result<Variant, String> {
            // The single network of a length is the file of `data/` that holds the
            // network, which is what the table of choices names the network by
            // (design decision D22).
            let path = columns.path().ok_or(format!(
                "the network of {length} inputs names no file of data/ to offer it by"
            ))?;
            Ok(Variant {
                network: sorter.network().clone(),
                source: Source::File {
                    path: path.to_string(),
                },
                selection: None,
            })
        })
        .transpose()?;
    let registers = registers_for(length, lanes);
    // The lanes of the network: a sort that does not fill one register pads to the
    // next power of two of the length of the sort, which is the width that the sort
    // sorts, and a sort of whole registers uses the register of the feature set.
    let width = if registers == 1 {
        length.next_power_of_two()
    } else {
        lanes
    };
    let (columns, base) = column_sorter(length, element, feature_set, registers, sorters, built)?;
    let network = matrix_network(registers, width, &columns, &base.phrase(), matrices)?;
    let matrix = Variant {
        network,
        source: Source::Matrix {
            columns: base,
            registers,
            lanes: width,
        },
        selection: None,
    };
    // The first candidate is the network of the rule of design decision D1: the
    // file in `data/` for values that fit in one register, the matrix network
    // for more.
    let mut candidates = match own {
        Some(own) if registers == 1 => vec![own, matrix],
        own => std::iter::once(matrix).chain(own).collect(),
    };
    // Each second network joins under the rule of the arm of the second network,
    // so that a new arm of [`SECOND_CANDIDATES`] is a decision here rather than a
    // network offered at every function of the length of the arm
    // (`docs/design-rules.md` rule 5).
    if let Some((second, network)) = second.get(&length) {
        let joins = match second {
            // The masks network joins a sort of 64-bit values at a 512-bit register
            // alone. At that shape the port that runs the vector work receives 19
            // operations for a call of six values, and two operations of the 19 are
            // writes to a mask register. Five layers that share two masks give both mask
            // writes away: `llvm-mca` models 17.38 cycles against 19.34 for
            // six `u64`, and 17.45 against 19.41 for six `f64`. Six `u32` write five
            // mask registers whichever of the two networks the call holds, and a
            // 64-bit compare at one of the 128-bit feature sets is a blend and two
            // `xor`s rather than a minimum and a maximum, so the rule offers the
            // masks network only where the two mask writes are.
            Second::Masks => element.bits() == 64 && feature_set.mask_registers,
            // The network of fewer layers competes at every sort of 56 values that
            // holds the network of the file, so that the two networks meet at one
            // function and the model keeps the cheaper of the two (design decision
            // D22). The two 16-bit floats are the only types of 56 values without the
            // candidate: a network of 56 half-precision values reaches no machine
            // instruction.
            Second::Layers => {
                let plain = format!("data/sort-{length:03}.txt");
                candidates
                    .iter()
                    .any(|variant| variant.path() == Some(plain.as_str()))
            }
        };
        if joins {
            candidates.push(network.clone());
        }
    }
    Ok(candidates)
}

/// `sorters` returns the sorting network of each length in `data/`, by input
/// count: the files named `sort-NNN.txt`. A file with a word after the digits of
/// the length of the file is a second network of the length
/// ([`SECOND_CANDIDATES`]) and is not read here.
fn sorters(root: &Path) -> Result<BTreeMap<u16, Sorter>, String> {
    let dir = root.join("data");
    let mut paths: Vec<_> = std::fs::read_dir(&dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .and_then(|name| name.strip_prefix("sort-")?.strip_suffix(".txt"))
                .is_some_and(|digits| {
                    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
                })
        })
        .collect();
    paths.sort();
    let mut sorters = BTreeMap::new();
    for path in paths {
        let file = data::read(&path).map_err(|e| e.to_string())?;
        let DataNetwork::Sorting(sorting) = file.network else {
            return Err(format!("{} is not a sorting network", path.display()));
        };
        let name = format!(
            "data/{}",
            path.file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("")
        );
        sorters.insert(
            sorting.network().inputs(),
            (sorting, Columns::File { path: name }),
        );
    }
    Ok(sorters)
}

/// `sorted_by_symbol` returns `functions` in the order of the symbols of the
/// functions. Every family builder ends with the sort, so every list of functions
/// that a run, a test or a binding reads carries one order, which no read of a
/// folder decides (`docs/design-rules.md` rule 8).
pub(crate) fn sorted_by_symbol(mut functions: Vec<Function>) -> Vec<Function> {
    functions.sort_by(|a, b| a.symbol.cmp(&b.symbol));
    functions
}

/// `functions` returns every sort function, sorted by symbol: one for each
/// length the catalog covers, element type and order.
pub(crate) fn functions(inputs: &mut Inputs) -> Result<Vec<Function>, String> {
    let every_length = lengths(&inputs.sorters);
    let mut functions = Vec::new();
    for length in every_length {
        for element in Element::ALL {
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
                functions.push(Function::base(
                    ListingKind::Sort { element, length },
                    order,
                    true,
                    feature_sets.clone(),
                    candidates.clone(),
                ));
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
fn top_avx512() -> &'static FeatureSet {
    FeatureSet::row("avx512")
}
/// The register counts of [`TOPK_ROWS`] that a CPU feature set builds, keyed by the
/// [`FeatureSet::name`] of the feature set. The keys are the five feature sets
/// whose [`crate::generation::FamilyRow::topk`] says true, in the order of the row
/// table. A listing holds one register of the feature set of the listing per part
/// of the array and reads the whole array every round, so the register count is
/// what a feature set runs out of. Where the register allocator has no register
/// left, the register allocator leaves a value on the stack, and a listing that
/// spilled costs more per call than the instruction count of the listing says.
/// Each entry below the AVX-512 feature set holds the register counts whose listing
/// keeps every register that the listing asks for, plus the single count beside the
/// register counts where the model of design decision D22 still makes the selection
/// cheaper than the plain sort of the values. The entry of the AVX-512 feature set
/// is the family as design decision D24 built the family, and a row of the family
/// that spilled stays in the entry.
///
/// The counts are read off the stack column of `generated/instruction-counts.md`.
/// At the AVX2 and SSE4.2 feature sets a listing of two registers already leaves
/// two values of an 8-bit type on the stack and nothing beside the two values, and
/// a listing of four registers spills between six and fourteen values; the model
/// still answers each listing cheaper than the plain sort of the keys,
/// and a listing of eight spills between forty and fifty values. At the two Arm
/// feature sets the first stack access stands in a listing of eight registers, and
/// only of an 8-bit type: four values, again cheaper than the plain sort. The two
/// Arm entries are equal, because the SVE2 listing of a shape equals the NEON
/// listing of the shape wherever design decision D23 keeps only the NEON listing.
const TOPK_REGISTERS: [(&str, &[u16]); 5] = [
    ("avx512", &[2, 4, 8, 16, 32]),
    ("avx2", &[2, 4]),
    ("sse42", &[2, 4]),
    ("neon", &[2, 4, 8]),
    ("sve2", &[2, 4, 8]),
];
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
/// family holds, in the order of [`crate::generation::FAMILY_ROWS`]. The two Arm
/// feature sets of one shape share a function, because the choice of design
/// decision D23 compares the NEON listing of a form with the SVE2 listing of the
/// form and writes only the cheaper listing, which needs both listings in hand. The
/// two Arm feature sets hold one register width, so the shape of one Arm feature
/// set is the shape of the other Arm feature set. Every other feature set is a
/// group of one, whose symbol names the feature set, the way design decision D24
/// named the family.
fn topk_groups() -> Vec<Vec<&'static FeatureSet>> {
    let sets: Vec<&'static FeatureSet> = FAMILY_ROWS
        .iter()
        .filter(|row| row.topk)
        .map(|row| FeatureSet::row(row.feature_set))
        .collect();
    let mut groups: Vec<Vec<&'static FeatureSet>> = Vec::new();
    for candidate in &sets {
        if delegate_row(candidate, StandsIn::Call).is_some() {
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
    delegate_row(other, StandsIn::Call).is_some_and(|listing| std::ptr::eq(listing, candidate))
}

/// `topk_holds` tells whether the family builds a listing of `registers` registers
/// at `feature_set`, which the register allocator of the feature set still pays for
/// without leaving a value on the stack. A feature set outside the family holds no
/// entry and no count.
fn topk_holds(feature_set: &FeatureSet, registers: u16) -> bool {
    TOPK_REGISTERS
        .iter()
        .find(|(name, _)| *name == feature_set.name)
        .is_some_and(|(_, held)| held.contains(&registers))
}

/// `topk_lanes` returns how many values of `element` one register of the family's
/// feature set holds. Every lane of every register of a function takes part in the
/// network of the function, and one lane of the last register holds one kept value.
fn topk_lanes(feature_set: &FeatureSet, element: Element) -> u16 {
    let bits = u16::try_from(element.bits()).expect("an element has at most 64 bits");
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
            function.k() == Some(*k) && function.element == *element && function.length() == *length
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
/// every carried vector (see [`crate::generation::FamilyRow::key_value`]). The list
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
const KV_LENGTHS: [u16; 5] = [16, 32, 64, 128, 256];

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
const KV_NARROW_LENGTHS: [u16; 3] = [16, 32, 64];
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
/// The key counts of the family at each CPU feature set of the family, keyed by the
/// [`FeatureSet::name`] of the feature set. The keys are the five feature sets whose
/// [`crate::generation::FamilyRow::key_value`] says true, in the order of the row
/// table. The row of the AVX-512 feature set holds every count of [`KV_LENGTHS`]; the
/// four rows below the AVX-512 row hold [`KV_NARROW_LENGTHS`] (design decisions D17,
/// D18 and D21).
const KV_COUNTS: [(&str, &[u16]); 5] = [
    ("avx512", &KV_LENGTHS),
    ("avx2", &KV_NARROW_LENGTHS),
    ("sse42", &KV_NARROW_LENGTHS),
    ("neon", &KV_NARROW_LENGTHS),
    ("sve2", &KV_NARROW_LENGTHS),
];

/// `kv_lengths` returns the key counts of the family at `feature_set`, and no count
/// at a feature set the family does not stand at.
fn kv_lengths(feature_set: &FeatureSet) -> &'static [u16] {
    KV_COUNTS
        .iter()
        .find(|(name, _)| *name == feature_set.name)
        .map_or(&[], |(_, counts)| *counts)
}

/// `kv_at` tells whether the family has a function of `length` keys at `feature_set`
/// for `pair`, a key type and the type that the key carries: the feature set has to
/// be one of the family, build the key type, and hold the count. The short counts of
/// `pair` stand at the AVX-512 feature set alone. The key-value drop-in sort of
/// design decision D21 reaches a generated listing only at the AVX-512 feature set,
/// and the counts below 16 pairs are the counts that the drop-in sort brings.
fn kv_at(feature_set: &FeatureSet, pair: (Element, Element), length: u16) -> bool {
    family_row(feature_set).key_value
        && feature_set.builds(pair.0)
        && (kv_lengths(feature_set).contains(&length)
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
                functions.push(Function::key_value(
                    candidates.clone(),
                    feature_sets.clone(),
                    element,
                    carried,
                    length,
                    order,
                ));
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
fn packed_key(key: Element) -> Element {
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
fn stable_move(key: Element, carried: Element, registers: u16, order: Order) -> Move {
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

/// `permute_intrinsic` returns the name of the x86 permute that picks the `lanes`
/// values of one register out of that register, or, when `pair` asks for the pair,
/// out of the pair of registers that the register shares with the neighbour of the
/// register. The two permutes are the two steps that the tree of [`Move::Tree`] is
/// built of. The suffix of the name holds the element and the width of the register
/// that the instruction reads, so the function is where the two are pinned:
/// `llvm.call_intrinsic` takes the name as an opaque string and verifies nothing
/// about the operand types, and `llc` then assembles a permute of another element or
/// a narrower register (`docs/mlir-manual.md`, the pitfall of the permute).
fn permute_intrinsic(carried: Element, lanes: u16, pair: bool) -> String {
    assert!(
        carried.bits() <= 32,
        "the tree of the stable move holds no {} value, whose register count always \
         reaches the gather",
        carried.name(),
    );
    let element = match (carried.bits(), pair) {
        (8, _) => "qi",
        (16, _) => "hi",
        (_, false) => "si",
        (_, true) => "d",
    };
    let name = if pair { "vpermi2var" } else { "permvar" };
    let width = u16::try_from(carried.bits()).expect("an element has at most 64 bits") * lanes;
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

/// `stable_kv_at` tells whether the family has a function of `length` keys of `key`
/// at `feature_set`: the feature set has to stand at the family, build both the key
/// type and the wider type that the pack needs, and hold the count. The counts and
/// the feature sets are the counts and the feature sets of the plain key-value
/// family ([`kv_lengths`] and [`crate::generation::FamilyRow::key_value`]), because
/// the pack sorts with the plain network of the size of the pack at the feature sets
/// of the plain key-value family (design decision D18).
fn stable_kv_at(feature_set: &FeatureSet, key: Element, length: u16) -> bool {
    family_row(feature_set).key_value
        && feature_set.builds(key)
        && feature_set.builds(packed_key(key))
        && kv_lengths(feature_set).contains(&length)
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
fn feature_sets_of(element: Element) -> Vec<&'static FeatureSet> {
    FEATURE_SETS
        .iter()
        .filter(|feature_set| feature_set.builds(element))
        .collect()
}

/// `network_attribute` returns the network in the syntax of
/// `#sortnet.network`: the input count, then one list of pairs per layer. The
/// three lists a selection carries (design decision D26) come only when
/// `selection` says the function stores the kept values alone. The three lists are
/// permission for the pass to leave a position behind, so a function that
/// writes the whole array must carry no list: the function needs every position of
/// every layer.
fn network_attribute(variant: &Variant, selection: Option<&Selection>) -> String {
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
            element: kind.element(),
            order,
            kind,
            extra_forms,
            feature_sets,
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
            ListingKind::TopK {
                element,
                length,
                k,
                answers: Answers::of_order(order),
            },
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
                answers: Answers::of_order(order),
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
        // `Answers::suffix` holds.
        let marked = Answers::of_order(order).suffix();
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
        // `Answers::suffix` holds.
        let marked = Answers::of_order(order).suffix();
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
        }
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
    /// the two names have to be one name (design decision D11). The multi form names
    /// the function once, in a single line; a form that names no function is an error
    /// of the generator, not a kernel with the wrong name.
    pub(crate) fn stage1_kernel(&self, variant: &Variant) -> Result<String, String> {
        let multi_name = self.multi_symbol();
        let multi = self.stages(variant, Form::Multi, &multi_name);
        let named = format!("@{}(", self.multi_symbol());
        let symbol = format!("@{}(", self.symbol);
        multi
            .contains(&named)
            .then(|| multi.replace(&named, &symbol))
            .ok_or_else(|| format!("{}: its multi form names no function", self.symbol))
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
        let element = self.element;
        let (n, m) = (shape.n(), shape.m);
        let (key, value) = (shape.key(), shape.value());
        let (ind, key, value) = (shape.ind, key.as_str(), value.as_str());
        let wide_move = shape.wide_move;
        // `map` returns the three lines of the mapping of design decision D3 that
        // turn `from` into `to`, which the stable key-value family writes too, so both
        // draw on [`key_map`].
        let map = |stem: &str, from: &str, to: &str| key_map(ind, key, stem, from, to);
        // The names of the vector the network sorts: before and after the
        // sort, each without and with the padding.
        let (unsorted, padded, sorted, sorted_padded) = if element.compares_with_keys() {
            if form != Form::Pointer {
                let _ = writeln!(
                    text,
                    "{ind}%input_bits = arith.bitcast %input : {value} to {key}"
                );
            }
            text.push_str(&map("input", "%input_bits", "%keys"));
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
        if simple {
            let _ = writeln!(
                text,
                "{ind}{results} = sortnet.apply {apply_keys}{payload} {attributes} : {key}{payload_types}"
            );
        } else {
            let padded_type = shape.keys(m);
            let _ = writeln!(
                text,
                "{ind}{padded} = vector.insert_strided_slice {unsorted}, %filler {{offsets = [0], strides = [1]}} : {key} into {padded_type}"
            );
            if let Some(carried) = &shape.carried {
                let _ = writeln!(
                    text,
                    "{ind}%padded_carried = vector.insert_strided_slice %carried_input, %carried_filler {{offsets = [0], strides = [1]}} : {} into {}",
                    carried.vector(n),
                    carried.vector(m),
                );
            }
            let _ = writeln!(
                text,
                "{ind}{results} = sortnet.apply {apply_keys}{payload} {attributes} : {padded_type}{payload_types}"
            );
            let _ = writeln!(
                text,
                "{ind}{sorted} = vector.extract_strided_slice {sorted_padded} {{offsets = [0], sizes = [{n}], strides = [1]}} : {padded_type} to {key}"
            );
            if let Some(carried) = &shape.carried {
                let _ = writeln!(
                    text,
                    "{ind}%sorted_carried = vector.extract_strided_slice %sorted_padded_carried {{offsets = [0], sizes = [{n}], strides = [1]}} : {} to {}",
                    carried.vector(m),
                    carried.vector(n),
                );
            }
        }
        if element.compares_with_keys() {
            text.push_str(&map("sorted", "%sorted_keys", "%sorted_bits"));
            if form != Form::Pointer {
                let _ = writeln!(
                    text,
                    "{ind}%sorted = arith.bitcast %sorted_bits : {key} to {value}"
                );
            }
        }
        text.push_str(&shape.store());
        text
    }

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
    fn packed_stages(&self, variant: &Variant, name: &str) -> String {
        let n = self.length();
        let m = variant.network.inputs();
        let key = self.element;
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
        let _ = writeln!(
            text,
            "func.func @{name}(%values: {key_mem}, %carried: {value_mem}) {{"
        );
        // Every constant of the function, named once at the top of the function.
        let _ = writeln!(text, "{ind}%c0 = arith.constant 0 : index");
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
            let _ = writeln!(
                text,
                "{ind}%input_bits = arith.bitcast %input : {memory} to {keys}"
            );
            text.push_str(&key_map(ind, &keys, "input", "%input_bits", "%keys"));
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
            let _ = writeln!(
                text,
                "{ind}%padded = vector.insert_strided_slice %packed, %filler \
                 {{offsets = [0], strides = [1]}} : {words} into {wide_words}"
            );
            ("%padded", wide_words.clone())
        };
        let _ = writeln!(
            text,
            "{ind}%sorted_packed = sortnet.apply {operand} {attributes} : {operand_type}"
        );
        let sorted = if m == n {
            "%sorted_packed"
        } else {
            let _ = writeln!(
                text,
                "{ind}%sorted_words = vector.extract_strided_slice %sorted_packed \
                 {{offsets = [0], sizes = [{n}], strides = [1]}} : {wide_words} to {words}"
            );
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
            text.push_str(&key_map(
                ind,
                &keys,
                "sorted",
                "%sorted_keys",
                "%sorted_map",
            ));
            let _ = writeln!(
                text,
                "{ind}%sorted_out = arith.bitcast %sorted_map : {keys} to {memory}"
            );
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
        let bits = u16::try_from(carried.bits()).expect("a value has at most 64 bits");
        let registers = self.length().div_ceil(top_avx512().register_bits / bits);
        stable_move(self.element, carried, registers, self.order)
    }

    /// `packed_tree` appends the lines of the move of [`Move::Tree`] to `text`: the
    /// values of the second array, one register at a time, and for every register of
    /// the answer the tree of [`Tree::level`] that picks the value of the register out
    /// of the values. The masked position of a lane is the index of every permute and
    /// every branch, so one index vector serves the whole move.
    fn packed_tree(&self, text: &mut String, ind: &str, carried: Element) {
        let n = self.length();
        let bits = u16::try_from(carried.bits()).expect("a value has at most 64 bits");
        // The values of one register of the machine, and the count of registers the
        // array needs. The counts of the family are powers of two, so the array fills
        // the last register of the array exactly.
        let whole = top_avx512().register_bits / bits;
        let lanes = n.min(whole);
        let registers = n / lanes;
        let one = format!("vector<{lanes}x{}>", carried.memory_type());
        let flags = format!("vector<{lanes}xi1>");
        let pair = permute_intrinsic(carried, whole, true);
        let single = permute_intrinsic(carried, lanes, false);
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

    /// `packed_banner` returns the comments that open the stage-1 file of one
    /// stable key-value function, which say what the function promises, how the pack
    /// holds that promise, how the values reach the positions the pack carries, and
    /// how the two arrays reach memory.
    fn packed_banner(&self, variant: &Variant, movement: Move) -> String {
        let n = self.length();
        let m = variant.network.inputs();
        let name = self.element.name();
        let carried = self.carried_type().name();
        let order = self.order.word();
        let phrase = variant.phrase();
        let mut text = format!(
            "Sorts {n} keys of type {name} in place, in {order} order, with {phrase}, and \
             moves the {n} values of type {carried} that the second array holds: a value \
             leaves beside the key that entered beside it, and two equal keys leave with \
             their values in the order they entered in."
        );
        text.push('\n');
        let move_words = match movement {
            Move::Gather => "one gather moves",
            Move::Tree => "a tree of permutes of two registers each moves",
        };
        text.push_str(&format!(
            "The word the network sorts holds the key of one pair in its high half and the \
             position of that pair in its low half, so the plain network of {m} inputs ranks \
             two equal keys by their positions. One mask takes those positions out of the \
             sorted words, and {move_words} the values of the second array to them."
        ));
        if m > n {
            text.push('\n');
            text.push_str(&format!(
                "The network sorts {m} words. The {} words after the array hold the key that \
                 sorts last, each in a position the sort ranks behind every position of the \
                 array, so the padding pairs end up behind the pairs of the array and only the \
                 first {n} of each array are stored.",
                m - n,
            ));
        }
        text.push('\n');
        text.push_str("Both arrays start at a 64-byte boundary (design decisions D18 and D6).");
        comment(&text)
    }

    /// `banner` returns the comments that open the stage-1 file of one form. Each
    /// family writes a banner of the family, because the families promise different
    /// things about the memory a listing touches, so a family that answers nothing here
    /// fails the build rather than speak with the words of the sort.
    fn banner(&self, variant: &Variant, form: Form) -> String {
        match self.family() {
            // The single network a `cargo xtask lower` run applies can be a selection
            // network, which keeps positions of the array the network reads.
            Kind::Sort if variant.selection.is_some() => self.in_array_banner(variant, form),
            Kind::Sort => self.sort_banner(variant, form),
            Kind::TopK => self.topk_banner(variant, form),
            Kind::KeyValue => self.key_value_banner(variant, form),
            Kind::TopKKeyValue => self.topk_kv_banner(variant),
            Kind::Merge => self.merge_banner(variant),
            Kind::GpuSort => self.gpu_banner(variant),
            // The family sorts no vector of keys: [`Function::packed_stages`] writes
            // the stage 1 of the family, and [`Function::packed_banner`] opens the file.
            Kind::StableKeyValue => {
                unreachable!("the stable key-value family writes its own stage 1")
            }
        }
    }

    /// `merge_banner` returns the comments that open the stage-1 file of a merge
    /// function.
    fn merge_banner(&self, variant: &Variant) -> String {
        // The contract of the family is the merge contract: the two input arrays are
        // sorted on arrival and stay untouched, and the answer holds the
        // values of both arrays and nothing else.
        let n = self.length();
        let half = self
            .part()
            .expect("a merge function names the count of values of each of its two arrays");
        let name = self.element.name();
        let order = self.order.word();
        let phrase = variant.phrase();
        let all_arrays = boundary_words("All three arrays start", "design decision D6");
        comment(&format!(
            "Merges the two sorted arrays of {half} values of type {name} each that the \
             function reads into the {n} values of the array its caller hands for them, in \
             {order} order.\n\
             The network is {phrase}, which merges two sorted parts; it does not sort the \
             {n} values it is handed.\n\
             Both arrays it reads keep every value their caller left there, and the answer \
             array holds exactly the {n} merged values: a value stands in the answer as \
             often as it stands in the two inputs. The move is not stable, so two equal \
             values may leave in either order.\n\
             {all_arrays}: the two it reads and the answer it writes."
        ))
    }

    /// `topk_kv_banner` returns the comments that open the stage-1 file of a top-k
    /// function that carries a value beside every key.
    fn topk_kv_banner(&self, variant: &Variant) -> String {
        let selection = variant
            .selection
            .as_ref()
            .expect("a top-k key-value function names the positions its network keeps");
        let kept = selection.keeps.len();
        let name = self.element.name();
        let which = self.order.topk_word();
        let carried = self
            .carried()
            .expect("a top-k key-value function names the type of its values")
            .name();
        let phrase = variant.phrase();
        let both_inputs = boundary_words("Both input arrays start", "design decisions D18 and D6");
        comment(&format!(
            "Moves the {kept} {which} values of type {name} out of the array the function \
             reads and into the array its caller hands for them, in any order, beside the \
             {kept} values of type {carried} that stood beside those keys in the array \
             beside it. A value leaves with the key that entered beside it, so the two \
             answer arrays name pairs that entered at one position.\n\
             The network is {phrase}.\n\
             The function writes the answers and nothing else: both arrays it reads keep \
             every value their caller left there.\n\
             {both_inputs}. \
             Neither answer array needs one: the listing writes each of them with one \
             unaligned move."
        ))
    }

    /// `topk_banner` returns the comments that open the stage-1 file of a top-k
    /// function of `form`. The two ways a selection can be written to memory differ
    /// in what the caller may read afterwards, so the banner names the form of the
    /// function. That decision also decides the network attribute
    /// (design decision D26).
    fn topk_banner(&self, variant: &Variant, form: Form) -> String {
        let selection = variant
            .selection
            .as_ref()
            .expect("a top-k function names the positions its network keeps");
        let kept = selection.keeps.len();
        let name = self.element.name();
        let phrase = variant.phrase();
        let which = self.order.topk_word();
        let digits = kept.to_string();
        let answers = count_word(kept).unwrap_or(&digits);
        let behind = match self.order {
            Order::Ascending => "the smallest value of the type",
            Order::Descending => "the largest value of the type",
        };
        match form {
            // The pointer form of design decision D21: the mask is the whole
            // promise about where the listing reads, and the padding of the
            // lanes behind the mask keeps the padding out of the answer.
            Form::Pointer => comment(&format!(
                "Moves the {kept} {which} values of type {name} out of the first \
                 `length` values of the array the function reads and into the \
                 array its caller hands for them, in any order. The lanes behind \
                 the mask hold {behind}, so none of them enters the answer, and \
                 the mask reads no byte beside the `length` values the caller \
                 owns (design decision D4). Neither array needs a 64-byte boundary: \
                 the listing reads the values under the mask and writes its \
                 {answers} answers with one unaligned move. The network is {phrase}."
            )),
            // The multi form of design decision D17 over the selection network.
            Form::Multi => {
                let none_assumed =
                    boundary_words("no array can be assumed to start", "design decision D17");
                comment(&format!(
                    "Moves the {kept} {which} values of type {name} out of each of \
                     the `count` arrays the function reads and into the array its \
                     caller hands for their answers, in any order. The first array \
                     starts at the input pointer and each next one starts `stride` \
                     values further; the first answer starts at the output pointer \
                     and each next one starts `out_stride` values further, so {none_assumed}. \
                     An array holds a whole number of the \
                     64-byte blocks of one register of the feature set, so the \
                     listing reads no byte beside it. The network is {phrase}."
                ))
            }
            Form::Aligned => {
                let values_array = boundary_words("The values array starts", "design decision D6");
                format!(
                    "// Moves the {kept} {which} values of type {name} out of the array the \
                     function\n\
                     // reads and into the array its caller hands for them, in any order.\n\
                     // The network is {phrase}.\n\
                     // The function writes the {kept} answers and nothing else: the array it \
                     reads\n\
                     // keeps every value its caller left there.\n\
                     // {values_array}. The\n\
                     // answer array needs none: the listing writes its {answers} values with \
                     one\n\
                     // unaligned move.\n",
                )
            }
        }
    }

    /// `in_array_banner` returns the comments that open the stage-1 file of a
    /// function that keeps the positions of a selection network in the array the
    /// function reads, the shape a `cargo xtask lower` run applies.
    fn in_array_banner(&self, variant: &Variant, form: Form) -> String {
        let n = self.length();
        let selection = variant
            .selection
            .as_ref()
            .expect("a selection function names the positions its network keeps");
        let kept = selection.keeps.len();
        let name = self.element.name();
        let order = self.order.word();
        // The network that keeps the positions inside the read array is the network
        // a `cargo xtask lower` run applies, and that run names the read file.
        let file = variant
            .path()
            .expect("the network a lower run applies names the file it came from");
        let which = self.order.topk_word();
        let promise = match variant.tail(form, n) {
            Some((_, tail)) => format!(
                "// The store holds the {tail} values it keeps. The network promises\n\
                 // nothing about the other positions, and the function leaves them\n\
                 // where its caller left them.\n"
            ),
            None => "// The store holds every position. The network promises nothing\n\
                     // about the positions it does not keep, and the function writes\n\
                     // them as the compares left them.\n"
                .to_string(),
        };
        let array_boundary = boundary_words("The array starts", "design decision D6");
        format!(
            "// Moves the {kept} {which} values of type {name} onto the last {kept}\n\
             // positions of the array, in {order} order, with the selection network\n\
             // of {file}.\n\
             // {promise}\
             // {array_boundary}.\n",
        )
    }

    /// `gpu_banner` returns the comments that open the stage-1 file of a kernel of
    /// design decision D11, which the `--sortnet-to-gpu` pass turns into one warp
    /// kernel for a whole batch of arrays.
    fn gpu_banner(&self, variant: &Variant) -> String {
        let n = self.length();
        let name = self.element.name();
        let order = self.order.word();
        let phrase = variant.phrase();
        let keys = gpu_keys_per_thread(n);
        let lanes = gpu_threads_per_array(n);
        comment(&format!(
            "Sorts `count` arrays of {n} keys of type {name} in place, in {order} order, \
             with {phrase}. The pass `--sortnet-to-gpu` turns this function into one kernel \
             that sorts the arrays of one launch: {lanes} neighbouring threads hold one \
             array, each in {keys} of its own registers, position `r * {lanes} + lane` being \
             register `r` of thread `lane`. The kernel takes the keys of the whole batch and \
             the count of the arrays in it, and reads the size of a block from the launch \
             (design decision D11, option B, and docs/gpu-lowering.md).",
        ))
    }

    /// `key_value_banner` returns the comments that open the stage-1 file of a
    /// key-value function of `form`, which moves a value beside every key the
    /// function sorts.
    fn key_value_banner(&self, variant: &Variant, form: Form) -> String {
        let n = self.length();
        let m = variant.network.inputs();
        let carried = self
            .carried()
            .expect("a key-value function names the type of its values")
            .name();
        // One head per way of reaching the array, one phrase per origin, one
        // tail per way of reaching the array: the three say what the function does,
        // which network the function holds, and how the array reaches memory.
        let name = self.element.name();
        let order = self.order.word();
        let phrase = variant.phrase();
        let both_arrays = boundary_words("Both arrays start", "design decisions D18 and D6");
        let mut text = match form {
            Form::Aligned => format!(
                "Sorts {n} keys of type {name} in place, in {order} order, with {phrase}, \
                 and moves the {n} values of type {carried} that the second array holds: a \
                 value leaves beside the key that entered beside it. The sort is not stable, \
                 so the values of two equal keys may leave in either order. {both_arrays}."
            ),
            Form::Pointer => format!(
                "Sorts the first `length` of at most {n} keys of type {name} in place, in \
                 {order} order, with {phrase}, and moves the values of type {carried} that \
                 stood beside those keys in the array beside them. The mask of the first \
                 `length` lanes moves only what the caller owns of either array, so a pair \
                 of slices needs no copy into an aligned array (design decisions D4 and D21)."
            ),
            Form::Multi => {
                let none_assumed = boundary_words(
                    "No array of either kind but the first can be assumed to start",
                    "design decisions D17 and D18",
                );
                format!(
                    "Sorts `count` arrays of {n} keys of type {name} in place, one after \
                     another, in {order} order, with {phrase}, and moves the {n} values of type \
                     {carried} that stood beside the keys of each array. The first array of keys \
                     starts at the first pointer and each next one starts `stride` keys further; \
                     the carried arrays follow their own `carried_stride`, because a carried \
                     value and a key need not be the same width. {none_assumed}."
                )
            }
        };
        if m > n {
            text.push('\n');
            text.push_str(&match form {
                Form::Aligned | Form::Multi => format!(
                    "The network sorts {m} values. The {} values after the array hold the \
                     key that sorts last, and the carried lanes beside them hold a value \
                     nothing reads, so the padding pairs end up behind the pairs of the \
                     array and only the first {n} of each array are stored.",
                    m - n
                ),
                Form::Pointer => format!(
                    "The network sorts {m} values. The masked reads move the lanes of the \
                     caller's slices, and the {} lanes behind them come from the filler, \
                     which holds the key that sorts last beside a carried value nothing \
                     reads, so the padding pairs end up behind the pairs of the caller and \
                     neither move reaches past the slices.",
                    m - n
                ),
            });
        }
        comment(&text)
    }

    /// `sort_banner` returns the comments that open the stage-1 file of a sort of
    /// `form`, which promises the order of the array and nothing else.
    fn sort_banner(&self, variant: &Variant, form: Form) -> String {
        let n = self.length();
        let m = variant.network.inputs();
        let name = self.element.name();
        let order = self.order.word();
        let phrase = variant.phrase();
        let aligned_array = boundary_words("The array starts", "design decision D6");
        let none_assumed = boundary_words(
            "so no array but the first can be assumed to start",
            "design decision D17",
        );
        let mut text = match form {
            Form::Aligned => format!(
                "Sorts {n} values of type {name} in place, in {order} order, with {phrase}. \
                 {aligned_array}."
            ),
            Form::Pointer => format!(
                "Sorts the values of a slice of at most {n} of type {name} in place, in {order} \
                 order, with {phrase}. The mask of the first `length` lanes moves only what the \
                 slice owns, so the values need no copy into an aligned array (design decisions D4 \
                 and D21)."
            ),
            Form::Multi => format!(
                "Sorts `count` arrays of {n} values of type {name} in place, one after another, \
                 in {order} order, with {phrase}. The first array starts at the pointer, and \
                 each next one starts `stride` values further, {none_assumed}."
            ),
        };
        if m > n {
            let padding = match form {
                Form::Aligned | Form::Multi => format!(
                    "The network sorts {m} values. The {} values after the array hold the key \
                     that sorts last, so they end up behind it, and only the first {n} are \
                     stored.",
                    m - n
                ),
                Form::Pointer => format!(
                    "The network sorts {m} values. The masked read moves the lanes of the \
                     slice, and the {} lanes behind them come from the filler, which holds \
                     the key that sorts last, so they end up behind the values and neither \
                     move reaches past the slice.",
                    m - n
                ),
            };
            text.push('\n');
            text.push_str(&padding);
        }
        comment(&text)
    }
}

/// The words a banner uses about where an array stands in memory. `subject` names
/// the arrays and what the arrays do in memory, and `decisions` names the design
/// decisions that ask for the boundary, which a reader can look up. A banner that
/// denies the boundary puts the denial into `subject`.
fn boundary_words(subject: &str, decisions: &str) -> String {
    format!("{subject} at a 64-byte boundary ({decisions})")
}

/// `comment` returns `text` as assembler comments, one line of at most 80
/// columns each, so that a generated file reads as the hand-written MLIR does.
/// A new line in `text` starts a new comment paragraph.
fn comment(text: &str) -> String {
    const WIDTH: usize = 80;
    let mut out = String::new();
    for paragraph in text.lines() {
        let mut line = String::from("//");
        for word in paragraph.split_whitespace() {
            if line.len() + word.len() + 1 > WIDTH {
                out.push_str(&line);
                out.push('\n');
                line = String::from("//");
            }
            line.push(' ');
            line.push_str(word);
        }
        out.push_str(&line);
        out.push('\n');
    }
    out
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
        let element = function.element;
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
            Form::Pointer | Form::Aligned => n,
            Form::Multi if wide_move => m,
            Form::Multi => n,
        };
        let stored = match form {
            // The masked form of a float that maps moves the mapped bits of the
            // values, because the key maps the bits (design decision D3). A float
            // the hardware compares moves as the float type in every form.
            Form::Pointer if element.compares_with_keys() => format!("i{}", element.bits()),
            Form::Pointer | Form::Aligned | Form::Multi => element.memory_type(),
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
        self.function.element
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
                    (None, None) if self.merge().is_some() => {
                        let half = self.merge().expect("the arm above holds a merge");
                        let part = format!("memref<{half}x{stored}>");
                        format!("%first: {part}, %second: {part}, %out: {memref}")
                    }
                    (None, None) => format!("%values: {memref}"),
                };
                let _ = write!(
                    text,
                    "func.func @{}({arguments}) {{\n  \
                     %c0 = arith.constant 0 : index\n",
                    self.name,
                );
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
                let _ = write!(
                    text,
                    "func.func @{}(%values: {memref}, {carried}%length: index{out}) {{\n  \
                     %c0 = arith.constant 0 : index\n",
                    self.name,
                );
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
                let _ = write!(
                    text,
                    "func.func @{}(%first: {memref}, {carried}%count: index, %stride: index{carried_stride}{out}) {{\n  \
                     %c0 = arith.constant 0 : index\n  \
                     %c1 = arith.constant 1 : index\n",
                    self.name,
                );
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
            Form::Aligned | Form::Multi | Form::Pointer => {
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
                        let answer = format!("vector<{kept}x{stored}>");
                        let keys = format!(
                            "  %answer = vector.extract_strided_slice %sorted {{offsets = [{first}], \
                             sizes = [{kept}], strides = [1]}} : {value} to {answer}\n  \
                             vector.store %answer, %out[%c0] : memref<{out}x{stored}>, {answer}\n"
                        );
                        // The kept values leave beside the kept keys: the two
                        // moves read matching lanes of the two reordered vectors,
                        // so a pair reaches the caller as the pair that entered
                        // together (design decision D18).
                        match &self.carried {
                            Some(carried) => format!(
                                "{keys}  %carried_answer = vector.extract_strided_slice \
                                 %sorted_carried {{offsets = [{first}], sizes = [{kept}], \
                                 strides = [1]}} : {} to {}\n  \
                                 vector.store %carried_answer, %out_carried[%c0] : {}, {}\n  ",
                                carried.vector(n),
                                carried.vector(kept),
                                carried.memref(kept),
                                carried.vector(kept),
                            ),
                            None => format!("{keys}  "),
                        }
                    }
                    (Some((_, kept)), None) => {
                        let first = n - kept;
                        let answer = format!("vector<{kept}x{stored}>");
                        format!(
                            "  %c{first} = arith.constant {first} : index\n  \
                             %answer = vector.extract_strided_slice %sorted {{offsets = [{first}], \
                              sizes = [{kept}], strides = [1]}} : {value} to {answer}\n  \
                             vector.store %answer, %values[%c{first}] : {memref}, {answer}\n  "
                        )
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
                    let answer = format!("vector<{out}x{stored}>");
                    let _ = write!(
                        text,
                        "  %answer = vector.extract_strided_slice {kept} {{offsets = [{first}], \
                         sizes = [{out}], strides = [1]}} : {value} to {answer}\n  \
                         vector.store %answer, %out[%c0] : memref<{out}x{stored}>, {answer}\n  \
                         return\n\
                         }}\n"
                    );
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
            Form::Multi => {
                let moved = match self.out() {
                    // The answers of a top-k function leave through the array of the
                    // caller's own, `out_stride` values apart, while the read arrays
                    // hold the values the caller put there (design decisions D17 and
                    // D24).
                    Some(out) => {
                        let first = n - out;
                        let answer = format!("vector<{out}x{stored}>");
                        format!(
                            "%answer = vector.extract_strided_slice {kept} {{offsets = \
                             [{first}], sizes = [{out}], strides = [1]}} : {value} to \
                             {answer}\n\
                             {ind}%out_offset = arith.muli %array, %out_stride : index\n\
                             {ind}vector.store %answer, %answers[%out_offset] : {rows}, \
                             {answer}"
                        )
                    }
                    None if wide_move => {
                        // One masked move writes the values of the array and leaves the
                        // padding behind the values unread and unwritten.
                        format!(
                            "vector.maskedstore %values[%offset], %mask, %sorted : \
                             {rows}, vector<{m}xi1>, {value}"
                        )
                    }
                    None => {
                        format!(
                            "vector.store %sorted, %values[%offset] : \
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
                    "{ind}{moved}\n{carried}  \
                     }}\n  \
                     return\n\
                     }}\n"
                );
            }
        }
        text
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;
    use crate::generation::{NEON_SET, SVE2_SET};
    use sortnet_network::Pair;

    /// Every sort uses the matrix construction over the smallest power of two of
    /// registers that holds the values of the sort, because the construction needs a
    /// power of two. A sort of one register is the bitonic sorter.
    #[test]
    fn registers_round_up_to_a_power_of_two() {
        assert_eq!(registers_for(16, 16), 1);
        assert_eq!(registers_for(2, 2), 1);
        assert_eq!(registers_for(17, 16), 2);
        assert_eq!(registers_for(48, 32), 2);
        assert_eq!(registers_for(48, 16), 4);
        assert_eq!(registers_for(52, 16), 4);
        assert_eq!(registers_for(128, 2), 64);
        assert_eq!(registers_for(512, 2), 256);
    }

    /// The merge family holds one function per size of the table of the family, per
    /// type that the instructions compare and per end of the order, each with a single
    /// candidate: the network of Batcher's odd-even merge of two sorted parts, which is
    /// the routine of `cargo xtask network batcher --left n --right n`.
    #[test]
    fn the_merge_family_holds_every_size_type_and_end_of_its_table() {
        let functions = fixtures::merges();
        assert_eq!(
            MERGE_SIZES.len() * MERGE_ELEMENTS.len() * Order::ALL.len(),
            functions.len(),
            "the merge family holds another count of functions",
        );
        let mut symbols = BTreeSet::new();
        for function in functions {
            let half = function
                .part()
                .expect("a merge function names the count of values of each of its arrays");
            assert_eq!(function.family(), Kind::Merge, "{}", function.symbol);
            assert!(
                MERGE_SIZES.contains(&half),
                "{} merges two arrays of {half} values, which its table does not hold",
                function.symbol,
            );
            assert!(
                MERGE_ELEMENTS.contains(&function.element),
                "{} merges {}, which its table does not hold",
                function.symbol,
                function.element.name(),
            );
            assert_eq!(function.length(), half * 2, "{}", function.symbol);
            assert!(
                function.k().is_none() && function.carried().is_none(),
                "{} carries nothing",
                function.symbol,
            );
            assert!(
                !function.extra_forms,
                "{} has a form the family has not",
                function.symbol,
            );
            assert_eq!(
                function.symbol,
                format!("sortnet_{}", function.method),
                "{} names its symbol beside its method",
                function.symbol,
            );
            assert_eq!(
                function.method,
                format!(
                    "merge_{}_{half}x{half}_{}",
                    function.element.name(),
                    function.order.suffix()
                ),
                "{} names its type, both of its sizes and its end of the order",
                function.symbol,
            );
            assert_eq!(
                function.candidates.len(),
                function.feature_sets.len(),
                "{} holds a candidate at another count of feature sets",
                function.symbol,
            );
            for candidates in &function.candidates {
                assert_eq!(
                    candidates.len(),
                    1,
                    "{} offers another network beside its merge",
                    function.symbol,
                );
                let variant = &candidates[0];
                assert_eq!(
                    variant.network.inputs(),
                    function.length(),
                    "{} applies a network of another width",
                    function.symbol,
                );
                assert_eq!(
                    variant.source,
                    Source::Batcher { parts: half },
                    "{} applies a network that is no odd-even merge of two parts",
                    function.symbol,
                );
            }
            assert!(
                symbols.insert(function.symbol.clone()),
                "{} stands twice",
                function.symbol,
            );
        }
    }

    /// The network of the merge family merges two sorted parts and sorts nothing else: on
    /// every pair of sorted halves of 0s and 1s the network answers with the sorted
    /// whole, and the network is no sorting network, which is the whole cheapness of the
    /// family. A network that sorted the values handed in would cost the sort beside the
    /// merge (`docs/design-rules.md` rule 1).
    #[test]
    fn a_merge_network_merges_two_sorted_parts_and_is_no_sorting_network() {
        for half in [4_u16, 8] {
            let length = half * 2;
            let merge = merge_network(half).expect("the merge of two sorted parts builds");
            let network = merge.network();
            assert_eq!(network.inputs(), length, "a merge of two parts of {half}");
            for left in 0..=half {
                for right in 0..=half {
                    // A sorted part of 0s and 1s holds the 0s of the part followed
                    // by the 1s of the part.
                    let part = |ones: u16, size: u16| -> Vec<bool> {
                        (0..size).map(|place| place >= size - ones).collect()
                    };
                    let mut values = part(left, half);
                    values.extend(part(right, half));
                    network.apply(&mut values);
                    assert!(
                        values.windows(2).all(|pair| pair[0] <= pair[1]),
                        "the merge of two parts of {half} values leaves {left} 1s in the \
                         first array and {right} in the second unsorted: {values:?}",
                    );
                }
            }
            assert!(
                SortingNetwork::prove(network.clone()).is_err(),
                "the merge of two parts of {half} values sorts every input, which makes it \
                 the sort of {} values it is handed",
                length,
            );
        }
    }

    /// The padding key sorts after every value: the largest key for an
    /// ascending sort, the smallest for a descending one, with float keys
    /// compared as signed integers.
    #[test]
    fn the_padding_key_sorts_last() {
        assert_eq!(Element::U32.last_key(Order::Ascending), -1);
        assert_eq!(Element::U32.last_key(Order::Descending), 0);
        assert_eq!(Element::I8.last_key(Order::Ascending), 127);
        assert_eq!(Element::I8.last_key(Order::Descending), -128);
        assert_eq!(
            Element::F64.last_key(Order::Ascending),
            i128::from(i64::MAX)
        );
        assert_eq!(
            Element::F32.last_key(Order::Descending),
            i128::from(i32::MIN)
        );
    }

    /// A function of 3 values with a network of 4 pads the keys of the function to 4,
    /// sorts the padded keys, and stores only the 3 values of the function.
    fn padded_function(element: Element) -> (Function, Variant) {
        let pairs = |list: &[(u16, u16)]| -> Vec<Pair> {
            list.iter()
                .map(|&(lo, hi)| Pair::new(lo, hi).unwrap())
                .collect()
        };
        let network = Network::new(
            4,
            vec![
                pairs(&[(0, 2), (1, 3)]),
                pairs(&[(0, 1), (2, 3)]),
                pairs(&[(1, 2)]),
            ],
        )
        .unwrap();
        let variant = Variant {
            network,
            source: Source::Matrix {
                columns: Columns::File {
                    path: "data/sort-002.txt".to_string(),
                },
                registers: 2,
                lanes: 2,
            },
            selection: None,
        };
        let feature_sets = feature_sets_of(element);
        let count = feature_sets.len();
        let function = Function::base(
            ListingKind::Sort { element, length: 3 },
            Order::Ascending,
            true,
            feature_sets,
            Function::single_candidate(variant.clone(), count),
        );
        (function, variant)
    }

    /// The drop-in form pads a masked read in the bits domain, where the read
    /// of a float stays before the key map of design decision D3. Applying the map
    /// twice gives the key back, so the padding of the read is the key flipped back
    /// into bits, not the plain key.
    #[test]
    fn the_padding_bits_of_a_masked_read_map_to_the_key_that_sorts_last() {
        for element in Element::ALL {
            for order in Order::ALL {
                let bits = element.last_bits(order);
                assert_eq!(
                    element.key_of(bits),
                    element.last_key(order),
                    "{} in {} order pads a masked read with the bits {bits}",
                    element.name(),
                    order.word(),
                );
            }
        }
    }

    /// The drop-in form of a padded function reads and writes at the width of the
    /// slice, under a mask of the length, and pads the read values up to the width of
    /// the network, so the network never sees a lane the caller does not own (design
    /// decisions D4 and D21).
    #[test]
    fn the_drop_in_form_moves_only_the_values_of_the_slice() {
        let (function, variant) = padded_function(Element::U32);
        let text = function.stage1_masked(&variant);
        assert!(text.contains(
            "func.func @sortnet_sort_u32_3_asc_ptr(%values: memref<3xi32>, %length: index) {"
        ));
        assert!(text.contains("  %mask = vector.create_mask %length : vector<3xi1>\n"));
        assert!(text.contains("  %pad = arith.constant -1 : i32\n"));
        assert!(text.contains("  %input = vector.transfer_read %values[%c0], %pad, %mask {in_bounds = [true]} : memref<3xi32>, vector<3xi32>\n"));
        assert!(text.contains("  %padded = vector.insert_strided_slice %input, %filler {offsets = [0], strides = [1]} : vector<3xi32> into vector<4xi32>\n"));
        assert!(text.contains("  %sorted_padded = sortnet.apply %padded {network = #network4, order = ascending, signedness = unsigned} : vector<4xi32>\n"));
        assert!(text.contains("  %sorted = vector.extract_strided_slice %sorted_padded {offsets = [0], sizes = [3], strides = [1]} : vector<4xi32> to vector<3xi32>\n"));
        assert!(text.contains("  vector.transfer_write %sorted, %values[%c0], %mask {in_bounds = [true]} : vector<3xi32>, memref<3xi32>\n"));
    }

    /// The drop-in form of a float reads the bits of the values of the float, which
    /// is what the key map of design decision D3 maps, so the form needs no bitcast at
    /// either end.
    #[test]
    fn the_drop_in_form_of_a_float_sorts_the_bits_it_reads() {
        let (function, variant) = padded_function(Element::F32);
        let text = function.stage1_masked(&variant);
        assert!(text.contains("  %input_bits = vector.transfer_read %values[%c0], %pad, %mask {in_bounds = [true]} : memref<3xi32>, vector<3xi32>\n"));
        assert!(text.contains("  %pad = arith.constant 2147483647 : i32\n"));
        assert!(text.contains("  %padded_keys = vector.insert_strided_slice %keys, %filler {offsets = [0], strides = [1]} : vector<3xi32> into vector<4xi32>\n"));
        assert!(text.contains(
            "  %sorted_keys = vector.extract_strided_slice %sorted_padded_keys {offsets = [0], \
             sizes = [3], strides = [1]} : vector<4xi32> to vector<3xi32>\n"
        ));
        assert!(text.contains("  vector.transfer_write %sorted_bits, %values[%c0], %mask {in_bounds = [true]} : vector<3xi32>, memref<3xi32>\n"));
        assert!(
            !text.contains("arith.bitcast"),
            "the drop-in form reads the bits of a float, so nothing bitcasts\n{text}"
        );
    }

    /// The multi form of design decision D17 sorts every array inside the body of
    /// one loop. The pointer arrives as the static memref of the first array,
    /// because the bare-pointer calling convention passes a pointer and nothing
    /// else, and the cast widens the memref to the `count * stride` values the multi
    /// spans. Each array is read and written unaligned at the offset of the array,
    /// always exactly the `n` values the array owns (design decision D4).
    #[test]
    fn the_multi_form_sorts_every_array_of_its_loop() {
        let (function, variant) = padded_function(Element::U32);
        let text = function.stage1_multi(&variant);
        assert!(
            text.contains(
                "func.func @sortnet_sort_u32_3_asc_multi(%first: memref<3xi32>, %count: index, \
                 %stride: index) {\n"
            ),
            "{text}"
        );
        assert!(
            text.contains("  %span = arith.muli %count, %stride : index\n"),
            "{text}"
        );
        assert!(
            text.contains(
                "  %values = memref.reinterpret_cast %first to offset: [0], sizes: [%span], \
                 strides: [1] : memref<3xi32> to memref<?xi32>\n"
            ),
            "{text}"
        );
        assert!(
            text.contains(
                "  scf.for %array = %c0 to %count step %c1 {\n    \
                 %offset = arith.muli %array, %stride : index\n"
            ),
            "{text}"
        );
        assert!(
            text.contains(
                "    %input = vector.load %values[%offset] : memref<?xi32>, vector<3xi32>\n"
            ),
            "{text}"
        );
        assert!(
            text.contains(
                "    %padded = vector.insert_strided_slice %input, %filler {offsets = [0], \
                 strides = [1]} : vector<3xi32> into vector<4xi32>\n"
            ),
            "{text}"
        );
        assert!(
            text.contains(
                "    %sorted = vector.extract_strided_slice %sorted_padded {offsets = [0], \
                 sizes = [3], strides = [1]} : vector<4xi32> to vector<3xi32>\n"
            ),
            "{text}"
        );
        assert!(
            text.contains(
                "    vector.store %sorted, %values[%offset] : memref<?xi32>, vector<3xi32>\n  \
                 }\n  return\n}\n"
            ),
            "{text}"
        );
    }

    /// What the loop moves stays outside the loop: the constants of the network are
    /// loop invariants, so the loop holds the load, the network, and the store
    /// of one array and nothing else that the aligned form does not hold too.
    #[test]
    fn the_multi_form_keeps_the_constants_out_of_its_loop() {
        let (function, variant) = padded_function(Element::U32);
        let text = function.stage1_multi(&variant);
        let (_, loop_body) = text
            .split_once("scf.for %array")
            .expect("the multi form holds a loop");
        let body = loop_body
            .split_once('{')
            .unwrap()
            .1
            .split_once('}')
            .unwrap()
            .0;
        for invariant in ["%c0 = ", "%c1 = ", "%filler = ", "#network4 = "] {
            assert!(
                !body.contains(invariant),
                "the loop of the multi form recomputes {invariant}:\n{text}"
            );
        }
    }

    /// The multi form reads the values of an array and bitcasts the values to the
    /// paired keys, the way the aligned form does: unlike the drop-in form, the multi
    /// form moves exactly the values of one array rather than a masked register of
    /// bits.
    #[test]
    fn the_multi_form_of_a_float_bitcasts_the_values_it_reads() {
        let (function, variant) = padded_function(Element::F32);
        let text = function.stage1_multi(&variant);
        assert!(
            text.contains(
                "    %input = vector.load %values[%offset] : memref<?xf32>, vector<3xf32>\n    \
                 %input_bits = arith.bitcast %input : vector<3xf32> to vector<3xi32>\n"
            ),
            "{text}"
        );
        assert!(
            text.contains(
                "    %sorted = arith.bitcast %sorted_bits : vector<3xi32> to vector<3xf32>\n    \
                 vector.store %sorted, %values[%offset] : memref<?xf32>, vector<3xf32>\n"
            ),
            "{text}"
        );
    }

    #[test]
    fn a_padded_integer_sort_stores_only_its_own_values() {
        let (function, variant) = padded_function(Element::I32);
        let text = function.stage1(&variant, &function.symbol);
        assert!(text.contains("  %filler = arith.constant dense<2147483647> : vector<4xi32>\n"));
        assert!(text.contains(
            "  %padded = vector.insert_strided_slice %input, %filler {offsets = [0], strides = [1]} : vector<3xi32> into vector<4xi32>\n"
        ));
        assert!(text.contains("  %sorted_padded = sortnet.apply %padded {network = #network4, order = ascending, signedness = signed} : vector<4xi32>\n"));
        assert!(text.contains(
            "  %sorted = vector.extract_strided_slice %sorted_padded {offsets = [0], sizes = [3], strides = [1]} : vector<4xi32> to vector<3xi32>\n"
        ));
        assert!(text.contains(
            "vector.store %sorted, %values[%c0] {alignment = 64} : memref<3xi32>, vector<3xi32>"
        ));
    }

    #[test]
    fn a_padded_float_sort_pads_its_keys() {
        let (function, variant) = padded_function(Element::F32);
        let text = function.stage1(&variant, &function.symbol);
        assert!(text.contains(
            "  %padded_keys = vector.insert_strided_slice %keys, %filler {offsets = [0], strides = [1]} : vector<3xi32> into vector<4xi32>\n"
        ));
        assert!(text.contains("  %sorted_keys = vector.extract_strided_slice %sorted_padded_keys"));
        assert!(
            text.contains(
                "  %sorted = arith.bitcast %sorted_bits : vector<3xi32> to vector<3xf32>\n"
            )
        );
    }

    /// The catalog of the repository picks the network of `data/` for values
    /// in one register, and a padded matrix network for more values.
    #[test]
    fn the_catalog_picks_the_matrix_network_beyond_one_register() {
        let functions = fixtures::sorts();
        let u32_16 = find(functions, "sortnet_sort_u32_16_asc");
        assert!(matches!(
            first_at(u32_16, "avx512").source,
            Source::File { .. }
        ));
        assert!(matches!(
            first_at(u32_16, "avx2").source,
            Source::Matrix {
                registers: 2,
                lanes: 8,
                ..
            }
        ));
        let u32_17 = find(functions, "sortnet_sort_u32_17_asc");
        assert_eq!(first_at(u32_17, "avx512").network.inputs(), 32);
        assert_eq!(first_at(u32_17, "avx512").path(), Some("data/sort-002.txt"));
        let u64_128 = find(functions, "sortnet_sort_u64_128_desc");
        assert!(matches!(
            first_at(u64_128, "sse42").source,
            Source::Matrix {
                registers: 64,
                lanes: 2,
                ..
            }
        ));
        let u8_64 = find(functions, "sortnet_sort_u8_64_asc");
        assert_eq!(first_at(u8_64, "avx512").path(), Some("data/sort-064.txt"));
        assert!(matches!(
            first_at(u8_64, "avx512").source,
            Source::File { .. }
        ));
    }

    /// A sort of more values than a register holds has the matrix network
    /// first and the network of `data/` for the length of the sort second, so that
    /// the generator can keep the faster network (design decision D22).
    #[test]
    fn beyond_one_register_the_network_of_data_is_the_second_candidate() {
        let functions = fixtures::sorts();
        // Index 0 is AVX-512 (`FEATURE_SETS`).
        let u32_17 = &find(functions, "sortnet_sort_u32_17_asc").candidates[0];
        assert_eq!(u32_17.len(), 2, "the matrix network and the file");
        assert!(matches!(
            u32_17[0].source,
            Source::Matrix {
                registers: 2,
                lanes: 16,
                ..
            }
        ));
        assert!(matches!(u32_17[1].source, Source::File { .. }));
        assert_eq!(u32_17[1].path(), Some("data/sort-017.txt"));
        assert_eq!(
            u32_17[1].network.inputs(),
            17,
            "the second candidate pads nothing"
        );
        assert_eq!(
            u32_17[0].describe(),
            "the matrix network of 2 registers of 16 values from data/sort-002.txt (plan \
             decision D1)"
        );
        assert_eq!(u32_17[1].describe(), "data/sort-017.txt");
    }

    /// A sort whose values fit in one register keeps the network of `data/` and offers
    /// the bitonic sorter of the register beside the network of `data/`, so that the
    /// model of the feature set can keep either (design decision D22). The matrix
    /// construction proves every round the construction appends, which makes the
    /// bitonic sorter of 16 values a sorting network of 16 inputs
    /// (`docs/design-rules.md` rule 1).
    #[test]
    fn a_one_register_sort_offers_the_bitonic_sorter_as_its_second_candidate() {
        let functions = fixtures::sorts();
        // Index 0 is AVX-512 (`FEATURE_SETS`), where one register holds 16 `u32`.
        let candidates = &find(functions, "sortnet_sort_u32_16_asc").candidates[0];
        assert_eq!(
            candidates.len(),
            2,
            "the network of the file and the bitonic sorter"
        );
        assert!(matches!(candidates[0].source, Source::File { .. }));
        assert!(matches!(
            candidates[1].source,
            Source::Matrix {
                columns: Columns::Bitonic,
                registers: 1,
                lanes: 16
            }
        ));
        assert_eq!(candidates[0].describe(), "data/sort-016.txt");
        assert_eq!(
            candidates[1].describe(),
            "the matrix network of 1 registers of 16 values from the bitonic construction (plan \
             decision D1)"
        );
        assert_eq!(
            candidates[1].network.inputs(),
            16,
            "the bitonic candidate is of one register of 16 values"
        );
        SortingNetwork::prove(candidates[1].network.clone())
            .expect("the bitonic sorter of 16 values sorts every input");
    }

    /// `data/` holds two networks of 56 inputs: the network of the rule of design
    /// decision D1 and the network of fewer layers. The second joins every sort
    /// of 56 values that holds the first, and no function of another length, so
    /// that the two compete at one set of functions and the model keeps the cheaper
    /// of the two (design decision D22). The second joins last, so that a tie keeps the
    /// rule. The network has 56 inputs, past the reach of a proof, so the random checks
    /// of `crates/tools/sortnet-network/tests/data_files.rs` are what show that the
    /// network sorts.
    #[test]
    fn the_second_network_of_56_inputs_joins_where_the_network_of_the_file_joins() {
        let functions = fixtures::sorts();
        for function in functions {
            for (feature_set, variants) in function.feature_sets().iter().zip(&function.candidates)
            {
                let files: Vec<&str> = variants
                    .iter()
                    .filter_map(|variant| variant.path())
                    .collect();
                let plain = variants
                    .iter()
                    .any(|variant| variant.path() == Some("data/sort-056.txt"));
                let offered = variants
                    .iter()
                    .any(|variant| variant.path() == Some("data/sort-056-layers.txt"));
                assert_eq!(
                    offered, plain,
                    "{} at {} offers the second network of 56 inputs beside the first: {files:?}",
                    function.symbol, feature_set.title,
                );
                assert_eq!(
                    offered,
                    function.length() == 56 && !function.element.needs_power_of_two_lanes(),
                    "{} at {} offers the second network of 56 inputs: {offered}",
                    function.symbol,
                    feature_set.title,
                );
                if offered {
                    let last = variants.last().expect("a candidate list is never empty");
                    assert_eq!(
                        last.path(),
                        Some("data/sort-056-layers.txt"),
                        "{} at {} offers the second network of 56 inputs last: {files:?}",
                        function.symbol,
                        feature_set.title,
                    );
                    assert_eq!(
                        last.network.inputs(),
                        56,
                        "{}: the second network of 56 inputs pads nothing",
                        function.symbol
                    );
                }
            }
        }
    }

    /// Each of the four lengths holds a network of the length in `data/`, so every sort
    /// of one of the four lengths has that network among the candidates of the sort at
    /// every feature set that reaches an instruction at 56 lanes of the type. The two
    /// 16-bit floats are the exception the rule of design decision D1 already makes: a
    /// network of a count of float lanes that is not a power of two reaches no machine
    /// instruction, so only the padded matrix network is the candidate of the floats.
    #[test]
    fn a_new_length_offers_the_network_of_its_own_length_as_a_candidate() {
        let functions = fixtures::sorts();
        for length in [28, 34, 40, 44] {
            let file = format!("data/sort-{length:03}.txt");
            for element in Element::ALL {
                for order in Order::ALL {
                    let name = format!(
                        "sortnet_sort_{}_{length}_{}",
                        element.name(),
                        order.suffix()
                    );
                    let function = find(functions, &name);
                    for (feature_set, variants) in
                        function.feature_sets().iter().zip(&function.candidates)
                    {
                        let files: Vec<&str> = variants
                            .iter()
                            .filter_map(|variant| variant.path())
                            .collect();
                        let offered = variants
                            .iter()
                            .any(|variant| variant.path() == Some(file.as_str()));
                        assert_eq!(
                            offered,
                            !element.needs_power_of_two_lanes(),
                            "{} at {} offers {file}: {files:?}",
                            function.symbol,
                            feature_set.title,
                        );
                        if offered {
                            let own = variants
                                .iter()
                                .find(|variant| variant.path() == Some(file.as_str()))
                                .expect("the check above found the network of the length");
                            assert_eq!(
                                own.network.inputs(),
                                length,
                                "{}: the network of {length} inputs pads nothing",
                                function.symbol
                            );
                            assert!(
                                matches!(own.source, Source::File { .. }),
                                "{}",
                                function.symbol
                            );
                        }
                    }
                }
            }
        }
    }

    /// The network of 52 inputs is the network of that length with the fewest layers
    /// that the source list gives: 19 layers at 407 compares.
    #[test]
    fn the_network_of_52_inputs_holds_407_compares_in_19_layers() {
        let root = fixtures::root();
        for (file, compares, layers) in [
            ("data/sort-052.txt", 407, 19),
            ("data/sort-056.txt", 438, 20),
            ("data/sort-056-layers.txt", 455, 19),
            ("data/sort-028.txt", 159, 13),
            ("data/sort-034.txt", 213, 15),
            ("data/sort-040.txt", 269, 16),
            ("data/sort-044.txt", 311, 17),
        ] {
            let read = data::read(&root.join(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
            let DataNetwork::Sorting(sorting) = read.network else {
                panic!("{file} holds a sorting network");
            };
            let network = sorting.network();
            assert_eq!(network.compare_count(), compares, "{file}");
            assert_eq!(network.layers().len(), layers, "{file}");
        }
    }

    /// `data/` holds two networks of six inputs: the network of the rule of design
    /// decision D1 and the second candidate of a sort of six 64-bit values. The
    /// rule keeps the file of the rule, which [`sorters`] reads as the single network
    /// of the length, and the second network joins the list last, so that a tie keeps
    /// the rule. The second network joins the sorts of a 64-bit type at a 512-bit
    /// register alone, where a layer of a network costs one write to a mask register.
    #[test]
    fn the_second_six_value_network_joins_the_64_bit_sorts_of_one_register_only() {
        let functions = fixtures::sorts();
        for function in functions {
            for (feature_set, variants) in function.feature_sets().iter().zip(&function.candidates)
            {
                let offered = variants
                    .iter()
                    .any(|variant| variant.path() == Some("data/sort-006-masks.txt"));
                assert_eq!(
                    offered,
                    function.length() == 6
                        && function.element.bits() == 64
                        && feature_set.mask_registers,
                    "{} at {} offers the second six-value network: {offered}",
                    function.symbol,
                    feature_set.title,
                );
            }
        }
        let u64_6 = find(functions, "sortnet_sort_u64_6_asc");
        let candidates = &u64_6.candidates[0];
        assert_eq!(
            candidates[0].path(),
            Some("data/sort-006.txt"),
            "the network of the rule is still the first candidate"
        );
        assert_eq!(candidates[2].path(), Some("data/sort-006-masks.txt"));
        assert_eq!(
            candidates[2].network.inputs(),
            6,
            "the second network pads nothing"
        );
        SortingNetwork::prove(candidates[2].network.clone())
            .expect("the second network of six values sorts every input");
    }

    /// A sort of one register whose length is no power of two pads the bitonic
    /// sorter of the sort to the next power of two, the way the matrix network of
    /// several registers pads, because the construction takes a power of two of
    /// lanes.
    #[test]
    fn a_one_register_sort_pads_the_bitonic_sorter_to_a_power_of_two() {
        let functions = fixtures::sorts();
        // Index 0 is AVX-512 (`FEATURE_SETS`), where one register holds 16 `u32`.
        for (length, width) in [(6, 8), (12, 16), (16, 16)] {
            let name = format!("sortnet_sort_u32_{length}_asc");
            let bitonic = &find(functions, &name).candidates[0][1];
            assert_eq!(
                bitonic.source,
                Source::Matrix {
                    columns: Columns::Bitonic,
                    registers: 1,
                    lanes: width,
                },
                "{length} values fit in one register of 16 lanes"
            );
            assert_eq!(bitonic.network.inputs(), width, "{name} pads to {width}");
        }
    }

    /// The two sizes with no network of the sizes of `data/` get a matrix network at
    /// every feature set and for every element type: the values fill `registers`
    /// registers of `lanes` values, and the network has exactly that many
    /// inputs, so the sort pads nothing. The network of `data/` of that input
    /// count sorts the columns where `data/` holds a network of that count. Above the
    /// reach of a network of `data/`, the widest network of `data/` sorts the columns,
    /// over as many lanes as needed.
    #[test]
    fn the_two_sizes_without_a_network_of_their_own_are_matrix_networks() {
        let functions = fixtures::sorts();
        const WIDEST_NETWORK_IN_DATA: u16 = 128;
        for &length in LENGTHS_WITHOUT_A_NETWORK.iter() {
            for element in Element::ALL {
                for order in Order::ALL {
                    let name = format!(
                        "sortnet_sort_{}_{length}_{}",
                        element.name(),
                        order.suffix()
                    );
                    let function = find(functions, &name);
                    for (feature_set, variants) in
                        function.feature_sets().iter().zip(&function.candidates)
                    {
                        let bits = u16::try_from(element.bits()).unwrap();
                        let lanes = feature_set.register_bits / bits;
                        let registers = length / lanes;
                        assert_eq!(
                            variants.len(),
                            1,
                            "{name} at {} has no network of data/ to choose instead",
                            feature_set.title
                        );
                        let variant = &variants[0];
                        assert!(
                            matches!(
                                variant.source,
                                Source::Matrix {
                                    registers: built_registers,
                                    lanes: built_lanes,
                                    ..
                                } if built_registers == registers && built_lanes == lanes
                            ),
                            "{name} at {}",
                            feature_set.title
                        );
                        assert_eq!(variant.network.inputs(), length, "{name} pads nothing");
                        let file = if registers > WIDEST_NETWORK_IN_DATA {
                            let lanes = registers / WIDEST_NETWORK_IN_DATA;
                            format!("data/sort-{WIDEST_NETWORK_IN_DATA:03}.txt over {lanes} lanes")
                        } else {
                            format!("data/sort-{registers:03}.txt")
                        };
                        assert_eq!(
                            variant.provenance(),
                            file,
                            "{name} at {}",
                            feature_set.title
                        );
                    }
                }
            }
        }
    }

    /// 512 values of 64 bits at SSE4.2 fill 256 registers of 2 values, which
    /// is the widest array the catalog holds and above the reach of `data/`.
    /// The columns of the array are sorted by the 128-input network of `data/` built
    /// as a matrix of 2 lanes.
    #[test]
    fn the_widest_sort_builds_its_column_sorter_from_the_widest_network() {
        let functions = fixtures::sorts();
        let u64_512 = find(functions, "sortnet_sort_u64_512_asc");
        assert!(matches!(
            first_at(u64_512, "sse42").source,
            Source::Matrix {
                columns: Columns::Copied { .. },
                registers: 256,
                lanes: 2
            }
        ));
        assert_eq!(
            first_at(u64_512, "sse42").provenance(),
            "data/sort-128.txt over 2 lanes"
        );
    }

    /// The three lists of a selection are permission for the pass to leave a
    /// position behind (design decision D26). A list may reach a listing only with the
    /// store that writes the kept positions alone: a store of the whole array
    /// needs every position of every layer. `cargo xtask gen` makes both store
    /// forms of one selection network, so the test checks both store forms.
    #[test]
    fn the_lists_of_a_selection_travel_with_the_store_of_its_kept_values() {
        let root = fixtures::root();
        let file = data::read(&root.join("data/sort-004.txt")).unwrap();
        let DataNetwork::Sorting(kept) = file.network else {
            panic!("data/sort-004.txt holds a sorting network");
        };
        let selection = kept
            .selection(NonZeroU16::new(4).unwrap(), NonZeroU16::new(4).unwrap())
            .unwrap();
        let text = |network: DataNetwork| {
            let function = Function::experiment(
                network,
                Element::U32,
                Order::Ascending,
                "select-16",
                "data/sort-004.txt".into(),
            );
            function.stage1(&function.candidates[0][0], &function.symbol)
        };
        let whole = text(DataNetwork::Plain(selection.network().clone()));
        assert!(!whole.contains("keeps="), "{whole}");
        assert!(
            whole.contains(
                "  vector.store %sorted, %values[%c0] {alignment = 64} : memref<16xi32>, vector<16xi32>\n"
            ),
            "{whole}"
        );
        let kept = text(DataNetwork::Selecting(selection));
        assert!(
            kept.contains("keeps=[12,13,14,15], upper_only=[3,6]>"),
            "{kept}"
        );
        assert!(
            kept.contains(
                "  %answer = vector.extract_strided_slice %sorted {offsets = [12], sizes = [4], strides = [1]} : vector<16xi32> to vector<4xi32>\n"
            ),
            "{kept}"
        );
        assert!(
            kept.contains(
                "  vector.store %answer, %values[%c12] : memref<16xi32>, vector<4xi32>\n"
            ),
            "{kept}"
        );
    }

    /// The family of the `k` largest and the `k` smallest (design decision D24) holds
    /// one function per row of [`TOPK_ROWS`], element type, register count, group of
    /// [`topk_groups`] and order, at every feature set whose
    /// [`crate::generation::FamilyRow::topk`] row is true and that compares the type
    /// and pays for the registers, and every function keeps the `k` answers of the
    /// function for a store of the function's own. The test reads the whole family: a
    /// shape whose network the builder of D24 cannot prove is no function at all, and
    /// that is the rule that decides which sizes the family has.
    #[test]
    fn the_top_k_family_holds_the_shapes_whose_network_is_proved() {
        let functions = fixtures::topks();
        let groups = topk_groups();
        let row = |k: u16| -> &'static [u16] {
            TOPK_ROWS
                .iter()
                .find(|(row_k, _)| *row_k == k)
                .map(|(_, registers)| *registers)
                .expect("the family table holds no such k")
        };
        // A type whose register holds fewer lanes than `k` holds no function of
        // that row, because one group of the network keeps one value per lane.
        let mut shapes = 0;
        for (k, registers) in TOPK_ROWS {
            for element in TOP_ELEMENTS {
                for group in &groups {
                    if topk_lanes(group[0], element) < k {
                        continue;
                    }
                    shapes += registers
                        .iter()
                        .filter(|&&registers| group.iter().all(|set| topk_holds(set, registers)))
                        .count();
                }
            }
        }
        shapes *= Order::ALL.len();
        assert_eq!(
            functions.len(),
            shapes,
            "the family holds one function of every row at every type, register count, \
             feature set and order"
        );
        for function in functions {
            assert_eq!(function.family(), Kind::TopK, "{}", function.symbol);
            // The two Arm feature sets of a shape share one function, because the
            // choice of design decision D23 compares the two listings of the pair and
            // writes the cheaper alone. Every other feature set holds a function of the
            // feature set, and the symbol of the function names that feature set.
            match function.feature_sets.as_slice() {
                [only] => assert!(
                    only.name != NEON_SET && only.name != SVE2_SET,
                    "{}: an Arm listing of a shape travels with the listing of the other \
                     Arm feature set",
                    function.symbol
                ),
                [neon, sve2] => assert!(
                    neon.name == NEON_SET && sve2.name == SVE2_SET,
                    "{}: only the two Arm feature sets share a function",
                    function.symbol
                ),
                _ => panic!(
                    "{}: a function of the family holds one feature set, or the two Arm ones",
                    function.symbol
                ),
            }
            if let [neon, sve2] = function.feature_sets.as_slice() {
                assert_eq!(
                    topk_lanes(neon, function.element),
                    topk_lanes(sve2, function.element),
                    "{}: the two Arm listings of one shape hold the same lanes, which the \
                     check of the family reads from either of them",
                    function.symbol
                );
            }
            let k = function.k().expect("a top-k function names its k");
            assert_eq!(
                function.symbol,
                match function.feature_sets.as_slice() {
                    [only] => format!("sortnet_{}_{}", function.method, only.name),
                    _ => format!("sortnet_{}", function.method),
                },
                "the symbol names the method and, for one listing, the feature set"
            );
            // The largest form of a shape carries no order marker in the name of the
            // form and the smallest form carries the word `Order` writes in a name.
            let marker = match function.order {
                Order::Ascending => "",
                Order::Descending => "_desc",
            };
            assert_eq!(
                function.method,
                format!(
                    "topk_{}_{length}_k{k}{marker}",
                    function.element.name(),
                    length = function.length()
                ),
                "{}: the method names the type, the number of values, the k and the \
                 order of the smallest form",
                function.symbol
            );
            assert_eq!(function.k(), Some(k), "{}", function.symbol);
            assert_eq!(
                function.candidates.len(),
                function.feature_sets.len(),
                "{}: every feature set of the function has its own candidate list",
                function.symbol
            );
            assert_eq!(function.candidates[0].len(), 1, "{}", function.symbol);
            let variant = &function.candidates[0][0];
            assert_eq!(
                variant.network.inputs(),
                function.length(),
                "{}: the array holds its registers whole",
                function.symbol
            );
            assert_eq!(
                variant
                    .tail(Form::Aligned, function.length())
                    .map(|(_, kept)| kept),
                Some(k),
                "{} stores the {k} it keeps at the end of the array",
                function.symbol
            );
            // A row of the family table has the pointer form of design decision D21
            // and the multi form of design decision D17; the two shapes of the
            // parameter check are no row of the table and have neither. Which feature
            // set the two forms stand at is the decision of the generator, not the
            // decision of the catalog (`Function::forms`, design decisions D17 and
            // D21).
            assert_eq!(
                function.extra_forms,
                !topk_check_shape(function),
                "{}: the two extra forms of the family stand beside a row of its table",
                function.symbol,
            );
            let banner = function.banner(variant, Form::Aligned);
            let which = match function.order {
                Order::Ascending => "largest",
                Order::Descending => "smallest",
            };
            assert!(
                banner.contains(&format!(
                    "Moves the {k} {which} values of type {}",
                    function.element.name()
                )),
                "{}: {banner}",
                function.symbol
            );
            assert!(
                banner.contains(&format!(
                    "the selection network of {} over",
                    topk_sorter_file(k)
                )),
                "{}: the banner names the sorter of {k} lanes: {banner}",
                function.symbol
            );
            for held in &function.feature_sets {
                let lanes = topk_lanes(held, function.element);
                assert!(
                    lanes >= k,
                    "{}: a register of {lanes} {} values holds fewer than the {k} it keeps",
                    function.symbol,
                    function.element.name(),
                );
                assert_eq!(
                    function.length() % lanes,
                    0,
                    "{}: the array of {} does not hold its registers of {lanes} whole",
                    function.symbol,
                    held.name,
                );
                let registers = function.length() / lanes;
                assert!(
                    row(k).contains(&registers),
                    "{} stands in {registers} registers, which the row of {k} does not hold",
                    function.symbol
                );
                assert!(
                    topk_holds(held, registers),
                    "{} stands at {} in {registers} registers, which that feature set \
                     does not pay for",
                    function.symbol,
                    held.name,
                );
            }
        }
        let sizes = |element: Element| -> Vec<u16> {
            let mut sizes: Vec<u16> = functions
                .iter()
                .filter(|function| function.element == element)
                .map(|function| function.length())
                .collect();
            sizes.sort_unstable();
            sizes
        };
        // The sizes a type holds follow from the width of the type, from the rows
        // whose `k` fits one register of the type, and from the registers each feature
        // set pays for, so a new row of the table adds the sizes of the row at every
        // feature set of the family: one entry per function, which is two entries where
        // the family answers in both orders, and more where two rows hold one size or
        // two feature sets do.
        let expected = |element: Element| -> Vec<u16> {
            let mut sizes: Vec<u16> = Vec::new();
            for (k, registers) in TOPK_ROWS {
                for group in &groups {
                    let lanes = topk_lanes(group[0], element);
                    for &registers in registers {
                        if lanes >= k && group.iter().all(|set| topk_holds(set, registers)) {
                            sizes.extend(Order::ALL.iter().map(|_| registers * lanes));
                        }
                    }
                }
            }
            sizes.sort_unstable();
            sizes
        };
        for element in [Element::U8, Element::U16, Element::U32, Element::F64] {
            assert_eq!(
                sizes(element),
                expected(element),
                "a register of {} values holds {} of them",
                element.name(),
                topk_lanes(top_avx512(), element)
            );
        }
    }

    /// The top-k family that answers beside the values of the keys (design decisions
    /// D24 and D18) holds one function per pair of [`TOPK_KV_PAIRS`], per register
    /// count of [`TOPK_ROWS`] and per order, at the single feature set whose
    /// instructions compare the keys and move a carried value. Each function takes two
    /// arrays the function only reads and hands the `k` keys of the end of the order
    /// back beside the paired values, so the stage-1 file names four arrays, carries
    /// the values through the op, and stores each answer once.
    #[test]
    fn the_top_k_family_that_carries_values_takes_two_arrays_and_answers_with_two() {
        let functions = fixtures::topk_key_values();
        let mut expected: Vec<String> = Vec::new();
        for (k, registers) in TOPK_ROWS {
            for pair in TOPK_KV_PAIRS {
                let lanes = topk_lanes(top_avx512(), pair.0);
                if lanes < k {
                    continue;
                }
                for &registers in registers {
                    if !topk_holds(top_avx512(), registers) {
                        continue;
                    }
                    let length = registers * lanes;
                    if !carried_counts_positions(pair.1, length) {
                        continue;
                    }
                    for order in Order::ALL {
                        // The largest form of a shape carries no order marker, and the
                        // smallest form names the order of the function as a value
                        // sort does.
                        let marker = match order {
                            Order::Ascending => "",
                            Order::Descending => "_desc",
                        };
                        expected.push(format!(
                            "topk_kv_{}_{}_{length}_k{k}{marker}",
                            pair.0.name(),
                            pair.1.name(),
                        ));
                    }
                }
            }
        }
        expected.sort();
        let built: Vec<String> = functions
            .iter()
            .map(|function| function.method.clone())
            .collect();
        assert_eq!(
            built, expected,
            "the family holds one function of every pair at every size of every row, in \
             both forms of the order"
        );
        for function in functions {
            assert_eq!(function.family(), Kind::TopKKeyValue, "{}", function.symbol);
            // The family that carries values stays at the single feature set: design
            // decision D24 records the cost of a carried value beside the keys there,
            // and the check of design decision D24 reads one network per line of the
            // list of the decision, which the two Arm listings of one shape are not.
            assert_eq!(
                function.feature_sets.len(),
                1,
                "{}: the family that carries values holds one listing",
                function.symbol
            );
            let feature_set = function.feature_sets[0];
            assert!(
                std::ptr::eq(feature_set, top_avx512()),
                "{}: the family that carries values stands at another feature set",
                function.symbol
            );
            let k = function.k().expect("a top-k function names its k");
            let carried = function
                .carried()
                .expect("a key-value function names the type of its values");
            assert!(
                !carried.is_float(),
                "{}: a carried value takes no part in the key map of design decision D3, \
                 so its type is an integer",
                function.symbol
            );
            assert!(
                carried_counts_positions(carried, function.length()),
                "{}: the {} value type counts every position of an array of {}",
                function.symbol,
                carried.name(),
                function.length()
            );
            assert_eq!(
                function.method,
                format!(
                    "topk_kv_{}_{}_{length}_k{k}{marker}",
                    function.element.name(),
                    carried.name(),
                    length = function.length(),
                    marker = match function.order {
                        Order::Ascending => "",
                        Order::Descending => "_desc",
                    }
                ),
                "the method names both types, the number of values, k and, for the \
                 smallest form, its order"
            );
            assert_eq!(
                function.symbol,
                format!("sortnet_{}_{}", function.method, top_avx512().name),
                "the symbol names the method and the feature set"
            );
            let lanes = topk_lanes(feature_set, function.element);
            let registers = function.length() / lanes;
            let variant = &function.candidates[0][0];
            assert_eq!(
                variant.network.inputs(),
                function.length(),
                "{}: the array holds its registers whole",
                function.symbol
            );
            assert_eq!(
                variant.source,
                Source::Selection {
                    path: topk_sorter_file(k),
                    registers,
                    lanes,
                },
                "{}: the network is the selection construction of D24",
                function.symbol
            );
            assert_eq!(
                variant.spec(),
                format!("select({},{registers},{lanes})", topk_sorter_file(k)),
                "{}: the checks rebuild the very network the listing applies",
                function.symbol
            );
            assert_eq!(
                variant
                    .tail(Form::Aligned, function.length())
                    .map(|(_, kept)| kept),
                Some(k),
                "{} stores the {k} it keeps at the end of the array",
                function.symbol
            );
            assert!(
                !function.extra_forms,
                "{} has neither the multi nor the drop-in form",
                function.symbol
            );
            let stage1 = function.stage1(variant, &function.symbol);
            let (key, value) = (function.element.memory_type(), carried.memory_type());
            let (n, kept) = (function.length(), k);
            assert!(
                stage1.contains(&format!(
                    "func.func @{}(%values: memref<{n}x{key}>, %carried: memref<{n}x{value}>, \
                     %out: memref<{kept}x{key}>, %out_carried: memref<{kept}x{value}>)",
                    function.symbol
                )),
                "{}: the four arrays of the family, in and out: {stage1}",
                function.symbol
            );
            // A float key reaches the op as the integer key of design decision D3, so
            // the apply works on the mapped names there.
            let (sorted, keys) = if function.element.compares_with_keys() {
                ("%sorted_keys", "%keys")
            } else {
                ("%sorted", "%input")
            };
            assert!(
                stage1.contains(&format!(
                    "{sorted}, %sorted_carried = sortnet.apply {keys}, %carried_input \
                     {{network = #network{n}, order = {}, signedness = {}}}",
                    function.order.word(),
                    function.element.signedness(),
                )),
                "{}: the values ride beside the keys, which the op compares in the order \
                 of the function: {stage1}",
                function.symbol,
            );
            let which = match function.order {
                Order::Ascending => "largest",
                Order::Descending => "smallest",
            };
            assert!(
                stage1.contains(&format!(
                    "Moves the {kept} {which} values of type {}",
                    function.element.name()
                )),
                "{}: the banner of the {which} form: {stage1}",
                function.symbol,
            );
            assert!(
                stage1.contains(&format!(
                    "vector.store %carried_answer, %out_carried[%c0] : memref<{kept}x{value}>, \
                     vector<{kept}x{value}>"
                )),
                "{}: the values leave beside the keys: {stage1}",
                function.symbol
            );
            assert!(
                !stage1.contains("vector.store %sorted_carried, %carried["),
                "{}: the array of values the caller owns is never written: {stage1}",
                function.symbol
            );
        }
    }

    /// The check of the parameter (design decision D24) builds the two shapes of
    /// [`TOPK_CHECKS`]: the 4 largest and the 16 largest of 64 `u32`, four registers
    /// of 16 lanes apiece. Each shape keeps a separate `k`, which no row of the family
    /// table holds, so that the check runs the builder, the lowering and the binding
    /// on a count the family does not ship.
    #[test]
    fn the_parameter_check_builds_a_count_the_family_table_does_not_hold() {
        let checks = fixtures::topk_checks();
        let family = fixtures::topks();
        assert_eq!(
            checks.len(),
            TOPK_CHECKS.len(),
            "the check builds every shape of its own table"
        );
        for function in checks {
            let k = function.k().expect("a top-k function names its k");
            assert_eq!(function.family(), Kind::TopK, "{}", function.symbol);
            assert_eq!(
                function.method,
                format!(
                    "topk_{}_{length}_k{k}",
                    function.element.name(),
                    length = function.length()
                ),
                "the method names the type, the number of values and k"
            );
            let registers = function.length() / topk_lanes(top_avx512(), function.element);
            assert!(
                !TOPK_ROWS
                    .iter()
                    .any(|(row_k, row)| *row_k == k && row.contains(&registers)),
                "{} answers with the {k} largest of {}, a shape a row of the family table \
                 holds too",
                function.symbol,
                function.length(),
            );
            assert!(
                family.iter().all(|other| other.symbol != function.symbol),
                "{} stands in the family as well as in the check",
                function.symbol
            );
            let variant = &function.candidates[0][0];
            assert_eq!(
                variant.network.inputs(),
                function.length(),
                "{}: the array holds its registers whole",
                function.symbol
            );
            assert_eq!(
                variant
                    .tail(Form::Aligned, function.length())
                    .map(|(_, kept)| kept),
                Some(k),
                "{} stores the {k} it keeps at the end of the array",
                function.symbol
            );
        }
        let mut shapes: Vec<(u16, Element, u16)> = checks
            .iter()
            .map(|function| {
                (
                    function.k().expect("a top-k function names its k"),
                    function.element,
                    function.length(),
                )
            })
            .collect();
        shapes.sort_by_key(|&(k, _, _)| k);
        assert_eq!(
            shapes,
            TOPK_CHECKS.to_vec(),
            "the check builds the 4 and the 16 largest of 64 u32"
        );
    }

    /// The family of design decision D18 holds one function for each pair of
    /// [`KV_PAIRS`] at each count of [`KV_LENGTHS`] and in each order, at every CPU
    /// feature set that builds the key of the function and holds the count of the
    /// function. AVX-512 holds all five counts; the four feature sets below AVX-512
    /// hold the three counts that fit the registers of the feature set, because design
    /// decision D18 records that every pair spills from eight keys up on a machine of
    /// 16 registers. A pair the key-value drop-in sort takes holds the short counts of
    /// [`KV_SHORT_LENGTHS`] at AVX-512 beside the rest. Every key is an integer or a
    /// float the hardware cannot compare, which is the key the key map of design
    /// decision D3 turns into an integer before the apply. The catalog offers the
    /// multi form of design decision D17 and the pointer form of design decision D21
    /// with every function of the family; which feature set builds either form is the
    /// check of `crates/sort-functions/sortnet-mlir/tests/listings.rs`, and what
    /// either form owes the caller is the check of
    /// `crates/sort-functions/sortnet-mlir/tests/kv_forms.rs`. Every candidate network
    /// sorts exactly the array of the function, which is what lets a carried value
    /// move with the keys of the layer and nothing else. The two orders of one pair
    /// and count share one copy of the candidate networks, which differ by the select
    /// masks alone.
    #[test]
    fn the_key_value_family_holds_one_function_per_pair_and_size() {
        let functions = fixtures::key_values();
        let short: usize = KV_PAIRS
            .iter()
            .map(|pair| kv_short_lengths(*pair).len())
            .sum();
        assert_eq!(
            functions.len(),
            (KV_PAIRS.len() * KV_LENGTHS.len() + short) * Order::ALL.len(),
            "the family holds one function of every pair at every count and order"
        );
        for function in functions {
            let carried = function
                .carried()
                .expect("a key-value function carries a type of its own");
            assert_eq!(function.family(), Kind::KeyValue, "{}", function.symbol);
            let built: Vec<&'static str> = FEATURE_SETS
                .iter()
                .filter(|feature_set| {
                    kv_at(feature_set, (function.element, carried), function.length())
                })
                .map(|feature_set| feature_set.name)
                .collect();
            let found: Vec<&'static str> = function.feature_sets.iter().map(|fs| fs.name).collect();
            assert!(
                !found.is_empty(),
                "{} stands at no feature set",
                function.symbol
            );
            assert_eq!(
                found, built,
                "{}: the family stands at the feature sets that build its key and hold \
                 its count",
                function.symbol
            );
            assert!(
                KV_LENGTHS.contains(&function.length())
                    || kv_short_lengths((function.element, carried)).contains(&function.length()),
                "{} sorts {} keys, which the family does not hold",
                function.symbol,
                function.length(),
            );
            assert!(
                !carried.is_float(),
                "{}: a carried value never takes part in the key map of design decision D3",
                function.symbol
            );
            assert!(
                !function.element.is_float() || function.element.hardware().is_none(),
                "{}: only a float the hardware cannot compare reaches the op as an integer \
                 key, so no key here has a minimum and a maximum of its own (design decision D3)",
                function.symbol
            );
            assert!(
                function.extra_forms,
                "{} has neither the multi form of design decision D17 nor the pointer form of \
                 design decision D21, which the catalog offers with every function of the \
                 family and the AVX-512 feature set alone builds",
                function.symbol
            );
            assert_eq!(
                function.symbol,
                format!(
                    "sortnet_kv_{}_{}_{}_{}",
                    function.element.name(),
                    carried.name(),
                    function.length(),
                    function.order.suffix(),
                ),
                "the symbol names both types, the count and the order, and the name of \
                 a listing adds the feature set after it"
            );
            // The plain method of a pair and a count sorts ascending, and `_desc`
            // marks the keys of the function that sorts the other way.
            let marked = match function.order {
                Order::Ascending => "",
                Order::Descending => "_desc",
            };
            assert_eq!(
                function.method,
                format!(
                    "sort_kv_{}_{}_{}{marked}",
                    function.element.name(),
                    carried.name(),
                    function.length()
                ),
                "the method names both types, the count and a descending sort"
            );
            assert_eq!(
                function.candidates.len(),
                function.feature_sets.len(),
                "{}: one candidate list of every feature set it stands at",
                function.symbol
            );
            for candidates in &function.candidates {
                for variant in candidates.iter() {
                    assert_eq!(
                        usize::from(variant.network.inputs()),
                        usize::from(function.length()),
                        "{}: {} is a network of {} inputs, not of {}",
                        function.symbol,
                        variant.describe(),
                        variant.network.inputs(),
                        function.length(),
                    );
                }
            }
        }
        let mut pairs: Vec<(Element, Element)> = functions
            .iter()
            .map(|function| {
                (
                    function.element,
                    function
                        .carried()
                        .expect("a key-value function carries a type of its own"),
                )
            })
            .collect();
        pairs.sort_by_key(|&(element, carried)| (element.name(), carried.name()));
        pairs.dedup();
        let mut wanted = KV_PAIRS.to_vec();
        wanted.sort_by_key(|&(element, carried)| (element.name(), carried.name()));
        wanted.dedup();
        assert_eq!(
            pairs, wanted,
            "the family holds exactly the pairs that D18 measured"
        );
        // Every pair stands in the family at every count and in both orders, and the
        // two orders of one pair and count hold one copy of the candidate networks.
        for (element, carried) in KV_PAIRS {
            for &length in &KV_LENGTHS {
                let at = |order: Order| {
                    functions
                        .iter()
                        .find(|function| {
                            function.element == element
                                && function.carried() == Some(carried)
                                && function.length() == length
                                && function.order == order
                        })
                        .unwrap_or_else(|| {
                            panic!(
                                "the family holds no {} sort of {length} {} keys beside a {} \
                                 value",
                                order.word(),
                                element.name(),
                                carried.name(),
                            )
                        })
                };
                let ascending = at(Order::Ascending);
                let descending = at(Order::Descending);
                assert_eq!(
                    ascending.candidates.len(),
                    descending.candidates.len(),
                    "the two orders of {} keys beside a {} value at {length} stand at a \
                     different count of feature sets",
                    element.name(),
                    carried.name(),
                );
                for (at, _) in ascending.candidates.iter().enumerate() {
                    assert!(
                        Arc::ptr_eq(&ascending.candidates[at], &descending.candidates[at],),
                        "the two orders of {} keys beside a {} value at {length} carry \
                         their own copy of the candidate networks",
                        element.name(),
                        carried.name(),
                    );
                }
            }
        }
    }

    /// The rows of [`FAMILY_ROWS`] stand in the order of [`FEATURE_SETS`], each names
    /// the feature set for which the row answers, and the two measured tables of the
    /// families hold an entry for a feature set exactly when the row of that name says
    /// the family builds there. A table keyed by another feature set than the name of
    /// the row would move a count to that feature set without a word, so every key is
    /// read by name here. The row [`top_avx512`] names is checked too: the two
    /// families that stand at one feature set would otherwise move to another feature
    /// set.
    #[test]
    fn the_family_rows_and_the_measured_tables_name_the_same_feature_sets() {
        assert_eq!(FAMILY_ROWS.len(), FEATURE_SETS.len());
        assert_eq!(
            top_avx512().token,
            "Avx512",
            "the two families that stand at one feature set name another row than the \
             AVX-512 one"
        );
        for (row, feature_set) in FAMILY_ROWS.iter().zip(FEATURE_SETS.iter()) {
            assert_eq!(
                row.feature_set, feature_set.name,
                "the row of {} stands out of the order of FEATURE_SETS",
                feature_set.name
            );
            let holds_registers = TOPK_REGISTERS
                .iter()
                .any(|(keyed, _)| *keyed == feature_set.name);
            assert_eq!(
                holds_registers, row.topk,
                "the register counts and the top-k row of {} disagree",
                feature_set.name
            );
            let holds_keys = KV_COUNTS
                .iter()
                .any(|(keyed, _)| *keyed == feature_set.name);
            assert_eq!(
                holds_keys, row.key_value,
                "the key counts and the key-value row of {} disagree",
                feature_set.name
            );
        }
        assert_eq!(
            TOPK_REGISTERS.len(),
            FAMILY_ROWS.iter().filter(|row| row.topk).count(),
            "a feature set stands twice in the register counts"
        );
        assert_eq!(
            KV_COUNTS.len(),
            FAMILY_ROWS.iter().filter(|row| row.key_value).count(),
            "a feature set stands twice in the key counts"
        );
    }

    /// The four feature sets below AVX-512 hold the three shortest counts of the
    /// family, and AVX-512 holds all five. Design decision D18 records that every pair
    /// of the family spills from eight keys up on a machine of 16 registers, so a
    /// 128-key or 256-key array at one of the four feature sets below AVX-512 would be
    /// slow code. The two feature sets of the 16-bit floats hold none of the family,
    /// because the two feature sets build no compare for the keys of the family. A pair
    /// the key-value drop-in sort takes holds the short counts of the pair at AVX-512
    /// alone.
    #[test]
    fn the_key_value_family_stops_at_64_keys_below_the_avx512_feature_set() {
        let functions = fixtures::key_values();
        for feature_set in FEATURE_SETS.iter() {
            let holds = family_row(feature_set).key_value;
            for (element, carried) in KV_PAIRS {
                for order in Order::ALL {
                    let mut lengths: Vec<u16> = functions
                        .iter()
                        .filter(|function| {
                            function.element == element
                                && function.carried() == Some(carried)
                                && function.order == order
                                && function.builds_at(feature_set)
                        })
                        .map(|function| function.length())
                        .collect();
                    lengths.sort_unstable();
                    let mut wanted: Vec<u16> = kv_lengths(feature_set).to_vec();
                    if std::ptr::eq(feature_set, top_avx512()) {
                        wanted.extend(kv_short_lengths((element, carried)));
                    }
                    wanted.sort_unstable();
                    if !holds {
                        wanted.clear();
                    }
                    assert_eq!(
                        lengths,
                        wanted,
                        "{} holds another count of keys for the {} sort of {} keys beside \
                         a {} value",
                        feature_set.name,
                        order.word(),
                        element.name(),
                        carried.name(),
                    );
                }
            }
        }
    }

    /// The stable key-value family holds one function of every pair of
    /// [`STABLE_KV_PAIRS`], every count of the key-value family and both ends of the
    /// order, standing at the feature sets that build both the key and the word the pack
    /// writes. Every candidate network is the plain network of that word at the count of
    /// the function, which is what lets one network order the pairs (design decision D18).
    #[test]
    fn the_stable_key_value_family_holds_one_function_per_pair_size_and_order() {
        let functions = fixtures::stable_key_values();
        assert_eq!(
            functions.len(),
            STABLE_KV_PAIRS.len() * KV_LENGTHS.len() * Order::ALL.len(),
            "the family holds one function of every pair at every count and order"
        );
        for function in functions {
            let carried = function.carried_type();
            assert_eq!(
                function.family(),
                Kind::StableKeyValue,
                "{}",
                function.symbol,
            );
            let packed = packed_key(function.element);
            let built: Vec<&'static str> = FEATURE_SETS
                .iter()
                .filter(|feature_set| {
                    stable_kv_at(feature_set, function.element, function.length())
                })
                .map(|feature_set| feature_set.name)
                .collect();
            let found: Vec<&'static str> = function.feature_sets.iter().map(|fs| fs.name).collect();
            assert!(
                !found.is_empty(),
                "{} stands at no feature set",
                function.symbol
            );
            assert_eq!(
                found, built,
                "{}: the family stands at the feature sets of the key-value row that build \
                 the key and the word the pack writes and hold the count",
                function.symbol,
            );
            assert!(
                packed_counts_same_way(packed, function.element),
                "{}: a {} key reaches the network in a {} word, which does not rank \
                 its values the way the key ranks its own",
                function.symbol,
                function.element.name(),
                packed.name(),
            );
            assert!(
                carried_counts_positions(carried, function.length()),
                "{}: a {} value counts no position of an array of {} keys",
                function.symbol,
                carried.name(),
                function.length(),
            );
            assert!(
                !function.extra_forms,
                "{}: the family holds the aligned form alone, because what a slice of keys \
                 or a batch of arrays leaves the position field of is an open question",
                function.symbol,
            );
            for feature_set in function.feature_sets() {
                assert_eq!(
                    function.forms(feature_set),
                    vec![Form::Aligned],
                    "{}: only the aligned form of the family",
                    function.symbol,
                );
            }
            assert_eq!(
                function.symbol,
                format!(
                    "sortnet_kvs_{}_{}_{}_{}",
                    function.element.name(),
                    carried.name(),
                    function.length(),
                    function.order.suffix(),
                ),
                "the symbol names both types, the count and the order, and the name of \
                 a listing adds the feature set after it",
            );
            let marked = match function.order {
                Order::Ascending => "",
                Order::Descending => "_desc",
            };
            assert_eq!(
                function.method,
                format!(
                    "sort_kvs_{}_{}_{}{marked}",
                    function.element.name(),
                    carried.name(),
                    function.length(),
                ),
                "the method names both types, the count and a descending sort",
            );
            assert_eq!(
                function.candidates.len(),
                function.feature_sets.len(),
                "{}: one candidate list of every feature set it stands at",
                function.symbol,
            );
            for candidates in &function.candidates {
                for variant in candidates.iter() {
                    assert_eq!(
                        usize::from(variant.network.inputs()),
                        usize::from(function.length()),
                        "{}: {} is a network of {} inputs, not of {}",
                        function.symbol,
                        variant.describe(),
                        variant.network.inputs(),
                        function.length(),
                    );
                }
            }
        }
    }

    /// The stage text of one stable key-value function packs, sorts, masks and moves,
    /// in that order (design decision D18). The mask stands between the sort and the move
    /// of every listing of the family: an index that kept the key of the word would read
    /// at the address the key sits at, which lies beside the array the caller owns. A run
    /// of `cargo xtask gen` writes the lines for every listing of the family, so the
    /// check reads the generated file. The listings whose move is the tree of
    /// [`Move::Tree`] hold no gather line to read, and the check of the tree reads
    /// the tree listings instead.
    #[test]
    fn every_stable_key_value_listing_masks_the_index_of_its_move() {
        for function in fixtures::stable_key_values() {
            let packed = packed_key(function.element);
            let carried = function.carried_type();
            for (feature_set, candidates) in
                function.feature_sets().iter().zip(&function.candidates)
            {
                let variant = candidates
                    .first()
                    .expect("a function stands at a feature set that holds a network");
                let name = function.name_at(feature_set);
                // The tree holds no gather line, and the check of the tree listings
                // below reads the tree listings instead.
                if function.packed_move(&name) == Move::Tree {
                    continue;
                }
                let text = function.stage1(variant, &name);
                let lines: Vec<&str> = text.lines().collect();
                let position = |needle: &str| {
                    lines
                        .iter()
                        .position(|line| line.contains(needle))
                        .unwrap_or_else(|| panic!("{}: no line holds {needle}", function.symbol))
                };
                let pack = position("arith.ori %keys_high, %low");
                let apply = position("%sorted_packed = sortnet.apply");
                let mask = position("arith.andi %sorted_packed, %posmask");
                let cast = position("arith.index_cast");
                let gather = position("vector.gather");
                assert!(
                    pack < apply && apply < mask && mask < cast && cast < gather,
                    "{}: the listing packs the pairs, sorts the words, masks the positions \
                     and moves the values, in that order:\n{text}",
                    function.symbol,
                );
                assert_eq!(
                    lines
                        .iter()
                        .filter(|line| line.contains("arith.andi"))
                        .count(),
                    1,
                    "{}: one mask stands between the sort and the move",
                    function.symbol,
                );
                assert!(
                    lines[gather].contains("%low_sorted"),
                    "{}: the move reads the positions alone",
                    function.symbol,
                );
                assert!(
                    lines[apply].contains(&format!(
                        "vector<{}x{}>",
                        function.length(),
                        packed.memory_type(),
                    )),
                    "{}: the network orders {} words of the count of the array",
                    function.symbol,
                    packed.name(),
                );
                assert!(
                    lines[gather].contains(&format!(
                        "vector<{}x{}>",
                        function.length(),
                        carried.memory_type(),
                    )),
                    "{}: the move carries {} values",
                    function.symbol,
                    carried.name(),
                );
                assert_eq!(
                    lines
                        .iter()
                        .filter(|line| line.contains("vector.store"))
                        .count(),
                    2,
                    "{}: the keys leave through one array and the values through the other",
                    function.symbol,
                );
                for line in lines
                    .iter()
                    .filter(|line| line.contains("vector.store") || line.contains("vector.load"))
                {
                    assert!(
                        line.contains("{alignment = 64}"),
                        "{}: every move of the family is aligned: {line}",
                        function.symbol,
                    );
                }
                assert!(
                    text.contains("in the order they entered in"),
                    "{}: the banner states the promise the pack keeps",
                    function.symbol,
                );
            }
        }
    }

    /// The check of the listings whose move is the tree of [`Move::Tree`] in place of a
    /// gather. The mask still stands between the sort and the move, and the index of
    /// every permute descends from the mask: the masked words, the positions of the
    /// chunk, the index of the chunk, the permute. A permute that read the unmasked word
    /// would read at the address the key sits at, which lies beside the array the caller
    /// owns. The tree of one answer register has as leaves the permutes of a pair of the
    /// registers of the array, so the tree holds half the count of the registers in
    /// permutes and one fewer register in branches. An array that fills one register of
    /// the machine needs one permute of that register and no branch at all. A run of
    /// `cargo xtask gen` writes the lines for every listing of the family, so the check
    /// reads the generated file.
    #[test]
    fn every_stable_tree_listing_masks_the_index_of_its_move() {
        let mut listings = 0;
        for function in fixtures::stable_key_values() {
            let carried = function.carried_type();
            let bits = u16::try_from(carried.bits()).expect("a value has at most 64 bits");
            let whole = top_avx512().register_bits / bits;
            let lanes = function.length().min(whole);
            let registers = function.length() / lanes;
            for (feature_set, candidates) in
                function.feature_sets().iter().zip(&function.candidates)
            {
                let name = function.name_at(feature_set);
                if function.packed_move(&name) != Move::Tree {
                    continue;
                }
                listings += 1;
                let variant = candidates
                    .first()
                    .expect("a function stands at a feature set that holds a network");
                let text = function.stage1(variant, &name);
                let lines: Vec<&str> = text.lines().collect();
                let position = |needle: &str| {
                    lines
                        .iter()
                        .position(|line| line.contains(needle))
                        .unwrap_or_else(|| panic!("{}: no line holds {needle}", function.symbol))
                };
                let permutes = lines
                    .iter()
                    .filter(|line| line.contains("llvm.call_intrinsic"))
                    .count();
                let branches = lines
                    .iter()
                    .filter(|line| line.contains("arith.cmpi uge"))
                    .count();
                let pack = position("arith.ori %keys_high, %low");
                let apply = position("%sorted_packed = sortnet.apply");
                let mask = position("arith.andi %sorted_packed, %posmask");
                let first = lines
                    .iter()
                    .position(|line| line.contains("llvm.call_intrinsic"))
                    .unwrap_or_else(|| {
                        panic!(
                            "{}: the tree of the listing holds no permute",
                            function.symbol
                        )
                    });
                assert!(
                    pack < apply && apply < mask && mask < first,
                    "{}: the listing packs the pairs, sorts the words, masks the positions \
                     and permutes the values, in that order:\n{text}",
                    function.symbol,
                );
                assert_eq!(
                    lines
                        .iter()
                        .filter(|line| line.contains("arith.andi"))
                        .count(),
                    1,
                    "{}: one mask stands between the sort and the tree",
                    function.symbol,
                );
                assert!(
                    !text.contains("vector.gather"),
                    "{}: the tree replaces the gather of the listing, it does not join it",
                    function.symbol,
                );
                let cast = position("%low_sorted = arith.index_cast");
                assert!(
                    mask < cast && cast < first,
                    "{}: the tree counts its positions out of the masked words alone",
                    function.symbol,
                );
                // The words the tree counts from descend from the mask alone. Between the
                // mask and the index stand the flip of a descending position field and the
                // truncation of a pack wider than the key, and each line reads what the
                // line before produced. An index that read the sorted word instead
                // would read at the address the key sits at.
                let mut defined = vec!["%low_masked"];
                for line in &lines[mask + 1..=cast] {
                    let read = line
                        .split_whitespace()
                        .nth(3)
                        .unwrap_or_default()
                        .trim_end_matches(',')
                        .to_string();
                    assert!(
                        defined.contains(&read.as_str()),
                        "{}: the index of the tree reads {read}, which is no position the \
                         mask took out: {line}",
                        function.symbol,
                    );
                    defined.push(line.split_whitespace().next().unwrap_or_default());
                }
                for line in lines
                    .iter()
                    .filter(|line| line.contains("%ix") && line.contains("arith.index_cast"))
                {
                    let from = line.split_whitespace().nth(3).unwrap_or_default();
                    assert!(
                        from.starts_with("%pos") || from == "%low_sorted",
                        "{}: the index of a chunk of the tree counts the masked positions: \
                         {line}",
                        function.symbol,
                    );
                }
                for line in lines
                    .iter()
                    .filter(|line| line.contains("vector.extract_strided_slice"))
                {
                    assert!(
                        line.contains("%low_sorted"),
                        "{}: the positions of a chunk come out of the masked words: {line}",
                        function.symbol,
                    );
                }
                for line in lines
                    .iter()
                    .filter(|line| line.contains("llvm.call_intrinsic"))
                {
                    assert!(
                        line.contains(", %ix"),
                        "{}: a permute takes its index from an index of the tree: {line}",
                        function.symbol,
                    );
                }
                if registers == 1 {
                    assert_eq!(
                        permutes, 1,
                        "{}: an array that fills one register of the machine is one permute",
                        function.symbol,
                    );
                    assert_eq!(
                        branches, 0,
                        "{}: a tree of one register has no branch to take",
                        function.symbol,
                    );
                } else {
                    assert_eq!(
                        permutes,
                        usize::from(registers * registers / 2),
                        "{}: every register of the answer permutes half the registers of \
                         the array",
                        function.symbol,
                    );
                    assert_eq!(
                        branches,
                        usize::from(registers * registers / 2 - registers),
                        "{}: every register of the answer branches one fewer time than it \
                         permutes",
                        function.symbol,
                    );
                }
                assert_eq!(
                    branches,
                    lines
                        .iter()
                        .filter(|line| line.contains("arith.select"))
                        .count(),
                    "{}: every branch of the tree compares a position and picks a half",
                    function.symbol,
                );
                for line in lines
                    .iter()
                    .filter(|line| line.contains("vector.store") || line.contains("vector.load"))
                {
                    assert!(
                        line.contains("{alignment = 64}"),
                        "{}: every move of the family is aligned: {line}",
                        function.symbol,
                    );
                }
                assert!(
                    text.contains("a tree of permutes of two registers each"),
                    "{}: the banner names the move the listing holds",
                    function.symbol,
                );
                assert!(
                    text.contains("in the order they entered in"),
                    "{}: the banner states the promise the pack keeps",
                    function.symbol,
                );
            }
        }
        assert_eq!(
            listings, 100,
            "the tree stands in the 50 cells of the page that price it cheaper, of both orders",
        );
    }

    /// No feature set narrower than the machine of 512-bit registers takes the tree. The
    /// gather is one operation over the whole array, so the width of a register says
    /// nothing about the cost of the gather, while the tree reads a register at a time
    /// and the measured page prices the tree at the machine alone.
    #[test]
    fn no_narrower_feature_set_holds_the_tree() {
        for function in fixtures::stable_key_values() {
            for (feature_set, candidates) in
                function.feature_sets().iter().zip(&function.candidates)
            {
                let name = function.name_at(feature_set);
                let tree = function.packed_move(&name) == Move::Tree;
                if feature_set.name != top_avx512().name {
                    assert!(
                        !tree,
                        "{}: a listing of the {} feature set holds the tree, which only the \
                         machine of 512-bit registers was priced at",
                        function.symbol, feature_set.name,
                    );
                }
                let text = function.stage1(
                    candidates
                        .first()
                        .expect("a function stands at a feature set that holds a network"),
                    &name,
                );
                assert_eq!(
                    text.contains("llvm.call_intrinsic"),
                    tree,
                    "{}: of the {} feature set: the text holds the tree exactly when the \
                     move of the listing is the tree",
                    function.symbol,
                    feature_set.name,
                );
                assert_eq!(
                    text.contains("vector.gather"),
                    !tree,
                    "{}: of the {} feature set: the text holds a gather exactly when the \
                     move of the listing is the gather",
                    function.symbol,
                    feature_set.name,
                );
            }
        }
    }

    /// `llvm.call_intrinsic` takes the name of the intrinsic as an opaque string and
    /// verifies nothing about the operand types, and `llc` assembles whatever the name
    /// says, so a permute of another element or of a narrower register reaches the
    /// machine unnoticed (`docs/mlir-manual.md`, the pitfall of the permute). Every
    /// permute of the tree names the intrinsic of the type of the values of the
    /// permute and of the width of the register the permute reads, and holds one vector
    /// type for the operands of the permute and for the answer of the permute.
    #[test]
    fn every_tree_permute_names_the_intrinsic_of_its_values() {
        for function in fixtures::stable_key_values() {
            let carried = function.carried_type();
            let bits = u16::try_from(carried.bits()).expect("a value has at most 64 bits");
            let whole = top_avx512().register_bits / bits;
            let lanes = function.length().min(whole);
            let pair = permute_intrinsic(carried, whole, true);
            let single = permute_intrinsic(carried, lanes, false);
            let one = format!("vector<{lanes}x{}>", carried.memory_type());
            for (feature_set, candidates) in
                function.feature_sets().iter().zip(&function.candidates)
            {
                let name = function.name_at(feature_set);
                if function.packed_move(&name) != Move::Tree {
                    continue;
                }
                let variant = candidates
                    .first()
                    .expect("a function stands at a feature set that holds a network");
                let text = function.stage1(variant, &name);
                for line in text
                    .lines()
                    .filter(|line| line.contains("llvm.call_intrinsic"))
                {
                    let called = line.split('"').nth(1).unwrap_or_else(|| {
                        panic!("{}: a permute names no intrinsic: {line}", function.symbol)
                    });
                    let words: Vec<&str> = called.split('.').collect();
                    assert_eq!(
                        words.len(),
                        6,
                        "{}: {called} is no permute of the tree",
                        function.symbol,
                    );
                    assert_eq!(
                        words[2], "avx512",
                        "{}: {called} permutes at another instruction set",
                        function.symbol,
                    );
                    let two = words[3] == "vpermi2var";
                    assert!(
                        two || words[3] == "permvar",
                        "{}: {called} is neither permute of the tree",
                        function.symbol,
                    );
                    assert!(
                        carried.bits() <= 32,
                        "{}: the tree holds no {} value, whose register count always \
                         reaches the gather",
                        function.symbol,
                        carried.name(),
                    );
                    let element = match (carried.bits(), two) {
                        (8, _) => "qi",
                        (16, _) => "hi",
                        (_, true) => "d",
                        _ => "si",
                    };
                    assert_eq!(
                        words[4],
                        element,
                        "{}: {called} permutes values of {} bits, whose permute of the {} \
                         registers is named for {element}",
                        function.symbol,
                        carried.bits(),
                        if two { "pair of" } else { "single" },
                    );
                    let width: u16 = words[5].parse().unwrap_or_else(|_| {
                        panic!("{}: {called} reads no register width", function.symbol)
                    });
                    let want = if two { whole * bits } else { lanes * bits };
                    assert_eq!(
                        width,
                        want,
                        "{}: {called} reads a register of {width} bits, not of the {want} \
                         bits of the {} values it picks",
                        function.symbol,
                        carried.name(),
                    );
                    assert_eq!(
                        called,
                        if two { &pair } else { &single },
                        "{}: {called} is the permute of no register of the array",
                        function.symbol,
                    );
                    assert!(
                        line.matches(&one).count() >= 3
                            && line.matches("vector<").count() == line.matches(&one).count(),
                        "{}: every operand and the answer of {called} are {one}: {line}",
                        function.symbol,
                    );
                }
            }
        }
    }

    /// The rule of [`stable_move`] is the priced page
    /// (`docs/stable-move-cost.md`, the section "Both moves at AVX-512"), which
    /// names the pair and the count of keys: the function takes the tree of every cell
    /// the page prices in fewer cycles and the gather of every cell the page prices in
    /// more. The page holds 65 cells, the 60 of the pairs of the family at the machine of
    /// 512-bit registers and the 5 of `u32` keys of `u64` values, which no listing of
    /// the family stands at, and the split is 52 cells of the tree to 13 of the gather.
    ///
    /// Two cells break the plain shape of the rule, which the counts of the registers
    /// alone cannot tell apart. The gather is cheaper for `f32` keys of `u32` values at
    /// two registers and the tree at four, because the mapping of design decision D3
    /// changes what the two moves cost each other there. The descending sort of `u32`
    /// values at two registers ranks the moves the other way round from the ascending
    /// sort of that cell, which is what the order of the sort is an argument for:
    /// `u32`+`u32` at 32 keys costs 145.25 cycles with the tree and 141.64 with the
    /// gather, where the ascending sort of that cell costs 144.74 and 145.59.
    #[test]
    fn the_stable_move_follows_the_priced_table() {
        let page =
            std::fs::read_to_string(fixtures::root().join("docs/stable-move-cost.md").as_path())
                .expect(
                    "the page of the measured cost of design decision D18 stands in the repository",
                );
        let from = page
            .find("Both moves at AVX-512")
            .expect("the page prices both moves at the machine of 512-bit registers");
        let mut tree = 0;
        let mut gathered = 0;
        let mut cells = 0;
        for line in page[from..]
            .lines()
            .skip(1)
            .take_while(|line| !line.starts_with('#'))
        {
            let row: Vec<&str> = line.split('|').map(str::trim).collect();
            if row.len() < 9 || !row[1].contains('+') {
                continue;
            }
            let pair = row[1].trim_end_matches(" \\*");
            let (key, carried) = pair
                .split_once('+')
                .unwrap_or_else(|| panic!("the row {pair} of the page names no pair"));
            let keys: u16 = row[2]
                .parse()
                .unwrap_or_else(|_| panic!("the row {pair} of the page counts no keys"));
            let gather: f64 = row[5]
                .parse()
                .unwrap_or_else(|_| panic!("the row {pair} of the page prices no gather"));
            let permute: f64 = row[7]
                .parse()
                .unwrap_or_else(|_| panic!("the row {pair} of the page prices no tree"));
            let lanes = (top_avx512().register_bits
                / u16::try_from(element_named(carried).bits())
                    .expect("a value has at most 64 bits"))
            .min(keys);
            let registers = keys / lanes;
            let want = if permute < gather {
                tree += 1;
                Move::Tree
            } else {
                gathered += 1;
                Move::Gather
            };
            assert_eq!(
                stable_move(
                    element_named(key),
                    element_named(carried),
                    registers,
                    Order::Ascending
                ),
                want,
                "{pair} at {keys} keys of {registers} registers: the page prices the tree at \
                 {permute} cycles and the gather at {gather}",
            );
            cells += 1;
        }
        assert_eq!(cells, 65, "the page prices both moves at 65 cells");
        assert_eq!(tree, 52, "the page prices the tree cheaper at 52 cells");
        assert_eq!(
            gathered, 13,
            "the page prices the gather cheaper at 13 cells"
        );
        // The two cells the counts of registers cannot decide, from the measurements
        // the doc comment names.
        assert_eq!(
            stable_move(Element::F32, Element::U32, 2, Order::Ascending),
            Move::Gather,
            "the mapping of design decision D3 leaves the gather cheaper at two registers",
        );
        assert_eq!(
            stable_move(Element::F32, Element::U32, 4, Order::Ascending),
            Move::Tree,
            "the same mapping leaves the tree cheaper at four registers",
        );
        assert_eq!(
            stable_move(Element::U32, Element::U32, 2, Order::Ascending),
            Move::Tree,
            "the ascending sort of 32 keys of u32 values takes the tree",
        );
        assert_eq!(
            stable_move(Element::U32, Element::U32, 2, Order::Descending),
            Move::Gather,
            "the descending sort of the same cell leaves the gather 3.61 cycles cheaper",
        );
        assert_eq!(
            stable_move(Element::I32, Element::U32, 2, Order::Descending),
            Move::Gather,
            "the descending twin of the u32 key sorts with the gather too",
        );
    }

    /// `element_named` reads the type one half of a pair of the evidence page is worded
    /// with.
    fn element_named(name: &str) -> Element {
        match name {
            "u8" => Element::U8,
            "i8" => Element::I8,
            "u16" => Element::U16,
            "i16" => Element::I16,
            "u32" => Element::U32,
            "i32" => Element::I32,
            "f32" => Element::F32,
            "u64" => Element::U64,
            other => panic!("the stable key-value family knows no {other} type"),
        }
    }

    /// `packed_counts_same_way` tells whether a word of `packed` ranks the values of
    /// the word the way an array of `key` ranks the values of the array: of twice the
    /// width, unsigned where the key compares as unsigned and signed where the key
    /// compares as signed. The pack of a pair then orders as the plain sort of the word
    /// orders the values of the word, which is what lets the family apply the plain
    /// network (design decision D18).
    fn packed_counts_same_way(packed: Element, key: Element) -> bool {
        packed.bits() == key.bits() * 2 && packed.is_unsigned() == key.is_unsigned()
    }

    /// Every listing file the run writes is named by one listing of the catalog, and
    /// [`listing_map`] holds each name. A file carries the symbol of one form of one
    /// function, with the CPU feature set after the symbol, once: the aligned form,
    /// the pointer form of design decision D21 and the multi form of design decision
    /// D17, at every feature set that builds the function. The GPU kernels answer with
    /// a PTX file instead, and no listing of the kernels stands in the map (design
    /// decisions D11 and D25).
    #[test]
    fn the_map_holds_the_name_of_every_listing_file_the_run_writes() {
        let families: [&[Function]; 7] = [
            fixtures::sorts(),
            fixtures::key_values(),
            fixtures::topks(),
            fixtures::topk_checks(),
            fixtures::topk_key_values(),
            fixtures::merges(),
            fixtures::gpus(),
        ];
        let mut names = std::collections::BTreeSet::new();
        let mut written = 0;
        for family in families {
            for function in family {
                for feature_set in function.feature_sets() {
                    for form in function.forms(feature_set) {
                        // The name the generator words for the file of the form: the
                        // symbol of the form with the feature-set suffix after the
                        // symbol.
                        let symbol = function.form_symbol(form);
                        let file = crate::generation::listing_name(&symbol, feature_set);
                        let listing = function
                            .listing(form, feature_set)
                            .expect("a form the function holds there is a listing");
                        assert_eq!(listing.stem(), file, "{file} names another listing");
                        assert_eq!(
                            listing.link_name(),
                            crate::generation::link_name(&symbol, feature_set),
                            "{file}: the symbol the listing defines",
                        );
                        written += 1;
                    }
                }
            }
            for (name, listing) in listing_map(family) {
                assert_eq!(listing.stem(), name, "the map keys a listing wrongly");
                names.insert(name);
            }
        }
        assert_eq!(
            names.len(),
            written,
            "the map holds one name per listing file the run writes"
        );
    }

    /// `find` returns the function named `symbol`.
    fn find<'a>(functions: &'a [Function], symbol: &str) -> &'a Function {
        functions
            .iter()
            .find(|function| function.symbol == symbol)
            .unwrap_or_else(|| panic!("the catalog has no function {symbol}"))
    }

    /// `first_at` returns the first candidate network of `function` at the CPU feature
    /// set named `name`: the network of the rule of design decision D1, which the run
    /// lists before the candidate networks of design decision D22.
    fn first_at<'a>(function: &'a Function, name: &str) -> &'a Variant {
        &fixtures::at_feature_set(function, name).1[0]
    }
}
