//! The exported functions that `cargo xtask gen` writes (design decision
//! D15), and the stage-1 MLIR of each one: a function that
//! loads the array, applies `sortnet.apply`, and stores the result.
//!
//! The network depends on the CPU feature set (design decision D1). When the values
//! fit in one register, the network of `data/` for the length is the first
//! candidate and the bitonic sorter of the register the second. Otherwise the
//! matrix network of `registers × lanes` values is the first candidate, and
//! when `data/` also holds a network for the length, that network is the
//! second. Both pad the array up to the width of their network. The generator
//! keeps the candidate that the model of the feature set calls fastest
//! (design decision D22).
//!
//! The catalog holds a function for every length that `data/` has a sorting
//! network for, and for the two sizes of design decision D21 that have none of
//! their own: 256 and 512. No register of any CPU feature set holds that many
//! values of any element type, so every variant of those two is a matrix
//! network.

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

/// What the hardware offers an element type that compares with an instruction
/// of its own, instead of the integer keys of design decision D3.
pub(crate) struct HardwareCompare {
    /// The feature that offers the minimum and the maximum of the type, as
    /// `llc` and the processor's own feature bits name it. The `llc` flags of a
    /// feature set must turn it on, and the feature set's capability token must test for it.
    pub(crate) feature: &'static str,
    /// The bits of positive infinity of the type, as an unsigned integer of the
    /// width of the type. The padding of a padded or a masked array is the value
    /// that sorts last: `+inf` for an ascending sort, and `-inf`, this with its
    /// sign bit set, for a descending one. The two 16-bit formats share a width
    /// and differ in their exponent field, so this is a fact per type and not a
    /// formula.
    pub(crate) infinity: u16,
}

/// `vminph` and `vmaxph`: the hardware minimum and maximum of `f16`, which
/// Sapphire Rapids has and runs.
static F16_COMPARE: HardwareCompare = HardwareCompare {
    feature: "avx512fp16",
    infinity: 0x7C00,
};

/// `vminbf16` and `vmaxbf16`: the hardware minimum and maximum of `bf16`. These
/// are AVX10.2 instructions, which no processor this project runs has.
static BF16_COMPARE: HardwareCompare = HardwareCompare {
    feature: "avx10.2",
    infinity: 0x7F80,
};

/// The element types of the sort functions.
///
/// A type either compares with the hardware minimum and maximum of its own
/// type, or with the integer keys of design decision D3. [`Element::hardware`]
/// is the one table that says which, and gives the facts a feature set and an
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
    /// Every element type the project knows.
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

    /// `hardware` returns what the hardware offers this type when it has a
    /// minimum and a maximum instruction of its own, or `None` when it has none
    /// and the values map to the integer keys of design decision D3.
    ///
    /// The answer is the pairing of a CPU feature set and an element type, and the only
    /// place it is written: a feature set builds a type when its `llc` flags turn on
    /// the feature the answer names, and a feature set that turns on such a feature
    /// builds nothing else, because it exists for that instruction. See
    /// [`FeatureSet::builds`].
    pub(crate) fn hardware(self) -> Option<&'static HardwareCompare> {
        match self {
            Element::F16 => Some(&F16_COMPARE),
            Element::BF16 => Some(&BF16_COMPARE),
            // The ten types without a hardware compare keep their own rule: the
            // integers as their signedness says, and the two floats through the
            // integer keys of design decision D3. Naming them here, rather than
            // answering `None` for anything not already handled, is what makes a new
            // element type a decision instead of a default
            // (`docs/design-rules.md` rule 5).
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

    /// `compares_with_keys` says whether the values of this type map to the
    /// integer keys of design decision D3 before a compare. Only a float does, and
    /// only one the hardware cannot compare: a type with a hardware compare keeps
    /// its own type through the whole network.
    fn compares_with_keys(self) -> bool {
        self.is_float() && self.hardware().is_none()
    }

    /// `name` returns the name of the type in a function name and in the MLIR,
    /// such as `u16` or `bf16`. Rust calls the two 16-bit floats by another
    /// name, so a signature takes [`Element::rust_type`] and a symbol this.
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
    /// sorts, which is what a binding writes into a signature. It is the name
    /// of [`Element::name`] for every type Rust has, and the newtype of
    /// `sortnet-mlir-core` for the two 16-bit floats, which Rust has not: they
    /// are `F16` and `BF16`, each one wrapper over the bits of a value.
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
    /// mapping of design decision D3 turns a value into its key, so its padding is
    /// the bits of the last-sorting value and not the key.
    fn pad(self, order: Order) -> String {
        match self.hardware() {
            Some(hardware) => self.inf_literal(hardware.infinity, order),
            None => self.last_bits(order).to_string(),
        }
    }

    /// `inf_literal` writes the MLIR literal of the float whose bits are
    /// `infinity`, with the sign bit set for a descending sort, which is the value
    /// that sorts last. A float literal takes its bits in hex, of as many digits as
    /// the type has bits divided by four, because infinity has no decimal form a
    /// literal holds exactly.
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
    /// `bf16` keeps its own type and reaches `vminbf16`.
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

    /// `needs_power_of_two_lanes` tells whether every network that sorts this
    /// element has a power of two of its inputs. The two floats the hardware
    /// compares have this: a move of an odd count of them reaches no machine
    /// instruction, so `llc` breaks the vector into single values and then finds
    /// no instruction for the compare of such values, and aborts. Every other
    /// element reaches a form the back end accepts at any width, because its
    /// move and its compare exist for an odd count too.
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
    /// sorts: its own type for an integer and for a float the hardware compares,
    /// and the integer key of the same width for a float that maps (design decision
    /// D3).
    fn sorted_type(self) -> String {
        if self.compares_with_keys() {
            format!("i{}", self.bits())
        } else {
            self.memory_type()
        }
    }

    /// `key_of` returns the key that the mapping of design decision D3 gives the
    /// bits of a value: the bits themselves for an integer, and for a float the
    /// bits with those below the sign flipped when the sign is set.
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
    /// for an integer are that key itself. A masked read pads in the bits
    /// domain, before the mapping of design decision D3 turns a value into its
    /// key, so its padding has to be the bits and not the key.
    pub(crate) fn last_bits(self, order: Order) -> i128 {
        // The mapping of design decision D3 is its own inverse: it flips the bits
        // below the sign when the sign is set, and so does this.
        self.key_of(self.last_key(order))
    }
}

/// The byte boundary design decision D6 puts the array of a generated function at,
/// which is what lets a listing read and write it in whole aligned moves. Every move
/// of a listing is a whole number of blocks of this size, and an `Aligned` object is
/// padded to a whole number of them too.
pub(crate) const ARRAY_BYTES: usize = 64;

/// `aligned_attribute` returns what a whole aligned move of design decision D6 says
/// on a `vector.load` or a `vector.store`, with the space that keeps it behind the
/// bracketed index.
fn aligned_attribute() -> String {
    format!(" {{alignment = {ARRAY_BYTES}}}")
}

/// `Form` is how a generated function reaches the array or arrays it sorts, the
/// form that design decision D25 names as one of the six dimensions of a listing.
/// The family decides what a form is called: the pointer form of a value sort is
/// the masked listing the `drop-in` module holds, and that of the two selection
/// families and the key-value family is a method of the token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Form {
    /// The array holds exactly the values of the function's length and starts
    /// at a 64-byte boundary, so whole aligned moves carry it
    /// (design decision D6).
    Aligned,
    /// The array holds the first values of a caller's slice of any length and
    /// any alignment. A mask of the first `length` lanes moves only what the
    /// caller owns (design decisions D4 and D21).
    Pointer,
    /// The function sorts `count` arrays of the function's length, one after
    /// another, each one `stride` values past the last. The caller chooses the
    /// stride, so no array but the first can be assumed to start at a 64-byte
    /// boundary: the moves are unaligned, and exactly the `n` values of each
    /// array are read and written (design decision D17).
    Multi,
}

impl Form {
    /// `word` returns the word a symbol carries for the form, and `None` for the
    /// plain form, whose listing carries the symbol of the function itself.
    fn word(self) -> Option<&'static str> {
        match self {
            Form::Aligned => None,
            Form::Pointer => Some("ptr"),
            Form::Multi => Some("multi"),
        }
    }

    /// `to_llvm` returns the passes from the upstream dialects to the LLVM
    /// dialect. The multi form alone holds the `scf.for` that walks its arrays, so
    /// it alone needs the two passes that turn that loop into branches.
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
    /// function answers with: its largest values when the order is ascending, its
    /// smallest when the order is descending.
    pub(crate) fn topk_word(self) -> &'static str {
        match self {
            Order::Ascending => "largest",
            Order::Descending => "smallest",
        }
    }
}

/// What a function does with the values it is given, the first dimension of design
/// decision D25.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// A value sort of design decision D6: one array comes in and goes out again
    /// ordered, and every position of it is an answer.
    Sort,

    /// A top-k selection of design decision D24: one array comes in read-only and
    /// the `k` largest values go out through an array of their own, in any order.
    /// [`ListingKind::TopK`] says how many values a function of the family answers
    /// with.
    TopK,

    /// A key-value sort of design decision D18: an array of keys and a carried
    /// array, where every compare that exchanges two keys exchanges the two
    /// carried values beside them too. The argsort is its main case: the carried
    /// array starts as the positions, and comes out naming the source of every
    /// sorted key. [`ListingKind::KeyValue`] names the type of a carried value.
    KeyValue,

    /// A top-k selection that carries a value beside every key, the meeting of
    /// design decisions D24 and D18: two read-only arrays go in, and the `k` keys
    /// one end of the order names go out through an array of their own beside their
    /// values. [`ListingKind::TopKKeyValue`] says how many answers there are and
    /// the type of a value.
    TopKKeyValue,

    /// The stable key-value sort of design decision D18: an array of keys and an
    /// array of values, where two equal keys leave with their values in the order
    /// they entered in. The packed route holds that promise: one wider word carries
    /// the key and the position of every pair, the plain network of that size sorts
    /// the words, and one move takes the values to the sorted positions.
    /// [`ListingKind::StableKeyValue`] names the type of a carried value.
    StableKeyValue,

    /// The merge family: two sorted arrays go in read-only and the merged values
    /// answer through an array of the caller's own. The network is a merge network
    /// of two sorted parts rather than a sorting network of all `2n` values, which
    /// is what makes this a family of its own and not a narrower row of the sorts.
    /// [`ListingKind::Merge`] says how many values each of the two arrays holds.
    Merge,

    /// A GPU kernel of design decision D11: the multi form of one case the pass
    /// `--sortnet-to-gpu` answers, which `cargo xtask gen` walks to PTX instead
    /// of to a CPU listing. The family has no CPU feature set
    /// and no candidate to choose among: one case is one kernel, and the family
    /// is not released (design decision D25).
    GpuSort,
}

/// Which end of the order a selection answers with. The largest is the plain form of
/// the family and carries no order word in its name, and the smallest carries the word
/// a value sort carries (design decision D24).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Answers {
    /// The `k` largest values of the array, the answer of an ascending function.
    Largest,
    /// The `k` smallest values of the array, the answer of a descending one.
    Smallest,
}

impl Answers {
    /// `of_order` returns the end of `order` a selection of the family answers with:
    /// the largest values of an ascending array and the smallest of a descending one.
    pub(crate) fn of_order(order: Order) -> Answers {
        match order {
            Order::Ascending => Answers::Largest,
            Order::Descending => Answers::Smallest,
        }
    }

    /// `suffix` returns the end of a name this answer carries: nothing for the
    /// largest values, which are the plain form a family names without a marker, and
    /// `_desc` for the smallest, so that the two ends of one family differ by that
    /// one word alone.
    fn suffix(self) -> &'static str {
        match self {
            Answers::Largest => "",
            Answers::Smallest => "_desc",
        }
    }
}

/// What a listing is, with the family's own data attached, so that a listing of a
/// family that holds no data for one of its dimensions cannot be built. A sort that
/// keeps eight positions of its array is no value of this type: the count belongs to a
/// selection alone, and a selection names the end of the order it answers with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ListingKind {
    /// Design decision D6: one array of values, ordered, of `length` of them.
    Sort { element: Element, length: u16 },

    /// The one network a `cargo xtask lower` run writes to a listing: a sort of
    /// `length` values of `element` whose name carries `name`, the name the command
    /// line gave the network it applies.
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
    /// moves beside each of them.
    KeyValue {
        key: Element,
        carried: Element,
        length: u16,
    },

    /// Design decisions D24 and D18: the `k` keys `answers` names of `length` of them,
    /// each beside its value of `carried`.
    TopKKeyValue {
        key: Element,
        carried: Element,
        length: u16,
        k: u16,
        answers: Answers,
    },

    /// Design decision D18, the stable form: `length` keys of `key`, each with a value
    /// of `carried` that moves to the position its key takes. Two equal keys leave
    /// with their values in the order they entered in, which the carried form of
    /// [`ListingKind::KeyValue`] does not promise.
    StableKeyValue {
        key: Element,
        carried: Element,
        length: u16,
    },

    /// The merge family: two sorted arrays of `part` values each go in read-only, and
    /// their `2 * part` merged values answer through an array of the caller's own.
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
    /// for every family that carries nothing. The pass never reads a carried value, so
    /// its type needs no signedness (design decision D18).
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

    /// `words` returns the whole name of one listing of the kind but for its CPU
    /// feature set: the family word, the types, the size, the order `order` and the
    /// word of `form`. [`ListingId::stem`] adds the feature set, and
    /// [`Function::named`] takes the same words for the symbol of a function.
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

/// One listing of one CPU feature set: what it is, in which order, in which form and
/// at which feature set, the six dimensions of design decision D25. The two name
/// builders of the catalog, [`catalog::listing_name`] and [`catalog::link_name`], stand
/// behind [`ListingId::stem`] and [`ListingId::link_name`], so no file of `generated/`
/// is ever named by a second route.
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
    /// A listing is its name: the symbol it carries and the CPU feature set it stands
    /// under are everything the type holds.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} at {}", self.symbol(), self.feature_set.name)
    }
}

impl ListingId {
    /// `of_function` returns the listing of `form` of `function` at `feature_set`, and
    /// nothing when the function holds no such form there, which
    /// [`Function::forms`] answers for it.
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

    /// `of_form` returns the listing of `form` of `function` at `feature_set`, whether
    /// or not that feature set holds the form. The generator lowers every build it is
    /// given, and a build of a form answers for a listing of it, while
    /// [`Function::forms`] answers which forms a feature set holds and
    /// [`ListingId::of_function`] reads that answer.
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
    /// [`ListingKind::length`]. The release rule of design decision D25 reads the form
    /// and the family of a listing alone, so only its checks ask a listing how much it
    /// moves: a check names the size it expected the rule to keep.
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
    /// the word of the form. The two selection families stand at one CPU feature set at
    /// a time (design decision D24), so that feature set stands among their words.
    pub(crate) fn symbol(&self) -> String {
        Function::symbol_of(&self.kind, self.order, self.form, &[self.feature_set])
    }

    /// `stem` returns the name of the listing file without its suffix: the symbol of
    /// the listing with its CPU feature set after it, once. The listing of the family
    /// of design decision D24 already ends with the feature set its function names, and
    /// a name has no reason to say that twice.
    pub(crate) fn stem(&self) -> String {
        crate::generation::listing_name(&self.symbol(), self.feature_set)
    }

    /// `link_name` returns the symbol the listing defines and the bindings call: its
    /// stem with the compatible version of the crate after it.
    pub(crate) fn link_name(&self) -> String {
        crate::generation::link_name(&self.symbol(), self.feature_set)
    }
}

/// `listing_map` returns every CPU listing of `functions`, by the stem of the file that
/// holds it. The listing of a GPU kernel is left out: `cargo xtask gen` walks that
/// function to one PTX file named by its symbol, and no crate assembles a listing of
/// it (design decisions D11 and D25). A name that no function of the catalog has is no
/// listing, which is the answer the package step gives a file whose name it cannot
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
    /// function names the CPU feature set it sits at, because the family exists
    /// at the one feature set whose instructions compare its values.
    pub(crate) symbol: String,
    /// The Rust method, such as `sort_i32_16_asc`.
    pub(crate) method: String,
    pub(crate) element: Element,
    pub(crate) order: Order,
    /// What the listing of the function is, with the family's own data attached: the
    /// count of values, the `k` of a selection, the type of a carried array and the
    /// part of a merge all stand here alone.
    pub(crate) kind: ListingKind,
    /// Whether this function holds the pointer form of design decision D21 and the
    /// multi form of design decision D17 beside its aligned one. A family says yes;
    /// the experiment functions of `cargo xtask lower` and the two shapes of the
    /// parameter check say no. [`Function::forms`] adds the rules of design decisions
    /// D17, D18, D21 and D24 to this answer.
    pub(crate) extra_forms: bool,
    /// The CPU feature sets that build this function, in the order of [`FEATURE_SETS`], and
    /// the indexes of [`Function::candidates`]. A feature set builds a type only when
    /// the two pair, so the two 16-bit floats carry the feature sets whose flags offer
    /// their hardware compare, and every other type the feature sets that need no extra
    /// instruction (see [`FeatureSet::builds`]).
    feature_sets: Vec<&'static FeatureSet>,
    /// The candidate networks of each of [`Function::feature_sets`], in that order.
    /// The first candidate of a feature set is the network of the rule of design
    /// decision D1. The ascending and the descending function of one length and
    /// element share one copy of each list, because the two differ only in their
    /// `order` field. The generator reads the functions from several threads, so
    /// the list counts its references atomically.
    candidates: Vec<Arc<[Variant]>>,
    /// The forms of this function whose listing the run wrote at the CPU feature set
    /// that runs another feature set's listing in place of its own (design decision
    /// D23). `None` until a run answers it, which `cargo xtask gen` does from the
    /// files it wrote and `cargo xtask package` from the folder it staged.
    own_forms: Option<Vec<Form>>,
}

/// The network of one function at one CPU feature set.
#[derive(Clone)]
pub(crate) struct Variant {
    /// The network. It has at least as many inputs as the function has
    /// values; the inputs beyond them are padding.
    network: Network,
    /// Where the network comes from: which of the four shapes built it, and the
    /// network or construction that shape was built from.
    source: Source,
    /// What the network keeps, when it selects rather than sorts, and which of
    /// its layers may write one position of their pairs only. Nothing for a
    /// sort, whose every position the caller reads. A selection that writes the
    /// whole array of its caller carries nothing either, because the three
    /// lists tell the pass which positions it may leave behind. See
    /// [`Variant::tail`].
    selection: Option<Selection>,
}

/// What a candidate network keeps, and what its layers still have to deliver to
/// one another (design decision D26).
///
/// The network library owns both facts: the kept positions are the promise of a
/// `SelectionNetwork`, and the one-sided layers are the census of
/// [`SelectionNetwork::needs`]. The generated function writes them into its
/// network attribute, where the pass reads them.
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
    /// `of` returns the promise of `selection` and the layers its census calls
    /// one-sided.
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
    /// attribute, each with the comma that sets it off.
    fn attribute(&self) -> String {
        format!(
            "{}{}{}",
            list("keeps", &self.keeps),
            list("upper_only", &self.upper_only),
            list("lower_only", &self.lower_only)
        )
    }

    /// `tail` returns how many values the function can store as the end of its
    /// array, or nothing when the kept positions are not the last of the array.
    /// Every selection the network library builds keeps the highest channels of
    /// its last register, which is the shape that lets the function store the
    /// answer alone and leave the rest of the array to the caller.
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

/// `count_word` returns how English writes the count of answers a top-k function
/// hands its caller, which is how the banner of the family names them. It holds a
/// word for the counts the family and its checks use and nothing for another
/// count, whose banner prints the digits.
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
/// catalog builds, each holding the network it was built from and carrying a path
/// only where a file of `data/` stands behind that (`docs/design-rules.md` rule 6).
#[derive(Clone, Debug, PartialEq, Eq)]
enum Source {
    /// The network of the file `path` of `data/`, as the file has it.
    File { path: String },

    /// The matrix construction of design decision D1: `registers` registers of
    /// `lanes` values, whose columns [`Columns`] sorts. Of one register this is
    /// the bitonic sorter: the column sorter of one value is a network of one
    /// input and no compare, so nothing is left of the construction but the
    /// bitonic merges.
    Matrix {
        columns: Columns,
        registers: u16,
        lanes: u16,
    },

    /// The selection construction of design decision D24 over `registers`
    /// registers of `lanes` values, whose groups the network of `path` sorts. It
    /// keeps the `k` largest values on the last `k` positions and leaves their
    /// order free.
    Selection {
        path: String,
        registers: u16,
        lanes: u16,
    },

    /// Batcher's odd-even merge of two sorted parts of `parts` values each, which
    /// the network library builds and proves over `(parts + 1)²` zero-one inputs
    /// (`MergeNetwork::batcher`, `crates/tools/sortnet-network/src/batcher.rs`). No file stands
    /// behind it, so the shape carries no path: [`Variant::phrase`] is what names
    /// the merge.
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

    /// `phrase` returns the network in words: how it was made and what it was
    /// built from. The stage-1 comment, the banner of a listing that names its
    /// construction, and [`Variant::describe`] share it, so the three cannot
    /// drift apart.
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

    /// `provenance` returns the shortest words that name what the network was
    /// built from, for the banner that opens a generated file: the file behind the
    /// network where a file stands behind it, and the construction where none
    /// does. A matrix network names its column sorter, whose own words say whether
    /// that sorter has a file of its own.
    fn provenance(&self) -> String {
        match self {
            Source::File { path } | Source::Selection { path, .. } => path.clone(),
            Source::Matrix { columns, .. } => columns.phrase(),
            Source::Batcher { parts } => batcher_phrase(*parts),
        }
    }

    /// `spec` returns the network in the one-line form the execution checks read:
    /// `file(data/sort-016.txt)` for the network of a file,
    /// `matrix(data/sort-008.txt,2,8)` for the matrix construction of design
    /// decision D1 over `registers` registers of `lanes` values, whose columns
    /// the named file sorts, and `select(data/sort-008.txt,2,8)` for the
    /// selection construction of design decision D24 over the same shape.
    /// `bitonic` stands for the column sorter that has no compare. The checks
    /// rebuild the network from that form and carry a value beside every key
    /// with it, which is why the construction travels and its compares do not:
    /// the matrix network of 256 values names thousands of them. A merge network
    /// names itself `batcher(16)`, the construction behind `cargo xtask network
    /// batcher --left 16 --right 16`; no check of the family rebuilds a merge
    /// network from it, because the merge has no carried vector to rebuild.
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

/// The network that sorts the columns of one register of a matrix network, which
/// has a file of `data/` behind it except when it is the bitonic sorter of one
/// register: that sorter holds no compare, so no file holds it either.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Columns {
    /// The network of the file `path` of `data/`, used as the file has it.
    File { path: String },

    /// The matrix network of `lanes` lanes whose columns the network of `path`
    /// sorts, which is the column sorter above the reach of `data/`: the widest
    /// network of the folder is the base it copies (`column_sorter`).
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
    /// the phrase of a matrix network names it: the file of `data/`, the file of
    /// the network a wider sorter copies with the lanes after it, or the bitonic
    /// construction.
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
    /// function and the padding its rules need beside them.
    pub(crate) fn inputs(&self) -> u16 {
        self.network.inputs()
    }

    /// `tail` returns how many of the last positions of the array the function
    /// stores on its own, together with what its network keeps, or nothing when
    /// the function stores the whole array. Only the aligned form of a
    /// selection whose kept positions are the last of the array does. A store
    /// that leaves the other positions to the caller is also the only case in
    /// which the pass may leave a position behind (design decision D26).
    pub(crate) fn tail(&self, form: Form, length: u16) -> Option<(&Selection, u16)> {
        if form != Form::Aligned {
            return None;
        }
        let selection = self.selection.as_ref()?;
        let kept = selection.tail(length)?;
        Some((selection, kept))
    }

    /// `phrase` returns the network in words: how it was made and what it was
    /// built from. The stage-1 comment, the banner of the family that names its
    /// construction, and [`Variant::describe`] share [`Source::phrase`], so the
    /// three cannot drift apart.
    pub(crate) fn phrase(&self) -> String {
        self.source.phrase()
    }

    /// `provenance` returns the shortest words that name what the network was
    /// built from, for the banner that opens a generated file: the file behind the
    /// network where a file stands behind it, and the construction where none does.
    pub(crate) fn provenance(&self) -> String {
        self.source.provenance()
    }

    /// `describe` returns the network in words, for the table of choices and
    /// the selection files (design decision D22). The network of a file is named by
    /// the file, and a network built by a construction by the construction.
    pub(crate) fn describe(&self) -> String {
        match &self.source {
            Source::File { path } => path.clone(),
            source
            @ (Source::Matrix { .. } | Source::Selection { .. } | Source::Batcher { .. }) => {
                source.phrase()
            }
        }
    }

    /// `spec` returns the network in the one-line form the execution checks read,
    /// which is [`Source::spec`].
    pub(crate) fn spec(&self) -> String {
        self.source.spec()
    }
}

/// The phrase that names the merge network of two sorted parts of `parts` values
/// each, which the banner of a merge listing, its row of the choice table and the
/// comment of its stage 1 all share: Batcher's odd-even merge, the construction
/// `MergeNetwork::batcher` builds and proves (`crates/tools/sortnet-network/src/batcher.rs`).
fn batcher_phrase(parts: u16) -> String {
    format!("Batcher's odd-even merge of two sorted parts of {parts} values")
}

/// `registers_for` returns how many registers of `lanes` values a sort of
/// `length` values uses. The count is a power of two, because the matrix
/// construction needs one, and it is one when the values fit in a single
/// register, where the network of one register is the bitonic sorter.
fn registers_for(length: u16, lanes: u16) -> u16 {
    length.div_ceil(lanes).next_power_of_two()
}

/// A network that sorts the columns of a matrix, with the [`Columns`] that says
/// where it comes from. For a network of `data/` that shape names its file; for
/// a column sorter above `data/`'s reach it names the file of the network it
/// copies and the lanes after it, and the bitonic sorter of one register names
/// the construction that builds it.
type Sorter = (SortingNetwork, Columns);

/// The lengths that need a sort function without a sorting network of their
/// own (design decision D21). The widest register holds 64 `u8` values, so both
/// sizes need more than one register at every CPU feature set and for every element
/// type, and every variant of them is a matrix network.
const LENGTHS_WITHOUT_A_NETWORK: [u16; 2] = [256, 512];

/// `largest_length` returns the largest length a sort function covers: the last of
/// [`LENGTHS_WITHOUT_A_NETWORK`], which lies above every network of `data/`. The drop-in
/// sort of design decision D21 declines every longer slice.
pub(crate) fn largest_length() -> u16 {
    let [.., largest] = LENGTHS_WITHOUT_A_NETWORK;
    largest
}

/// `lengths` returns every length a sort function covers: each count `data/`
/// holds a sorting network for, and the sizes that need one without having a
/// network of their own.
fn lengths(sorters: &BTreeMap<u16, Sorter>) -> BTreeSet<u16> {
    sorters
        .keys()
        .copied()
        .chain(LENGTHS_WITHOUT_A_NETWORK)
        .collect()
}

/// The phrase that names where a matrix network's column sorter comes from when
/// it has no compare at all: the column sorter of one value is the bitonic
/// construction over the lanes alone.
const BITONIC: &str = "the bitonic construction";

/// `cached` returns what `cache` holds for `key`, or what `build` makes for it, which
/// the cache keeps so that the second lookup of a key never builds it again. Every
/// cache of this module stands in front of a network a construction has to prove
/// (`docs/design-rules.md` rule 1).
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
/// `registers` registers, with the phrase that names where it comes from. The
/// network of `data/` for that many inputs sorts them while `data/` holds
/// one. Above that reach the column sorter is itself a matrix network, built
/// by `SortingNetwork::matrix`, which proves every merge round it appends
/// (`docs/design-rules.md` rule 1).
///
/// The widest network `data/` holds is the base of that matrix, because the
/// column sort copies its network once per lane, so a wide base means fewer
/// compares overall. For 256 columns it needs 3,894 compares, where the
/// 16-input network over 16 lanes needs 4,304, and the sort of 512 values
/// above it spends 7% fewer instructions (`cargo xtask lower`). `built` keeps
/// each column sorter built so far, so that each is built once.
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
    // `data/` holds no network of one input, and the bitonic sorter needs none,
    // so this comes before the lookups below.
    if registers == 1 {
        return cached(built, registers, || {
            Ok((one_value_sorter(), Columns::Bitonic))
        });
    }
    if let Some(sorter) = sorters.get(&registers) {
        return Ok(sorter.clone());
    }
    // The widest network of `data/` whose input count divides the columns. The
    // matrix construction needs a power of two of both, and `registers` is
    // one, so the lanes come out a power of two too.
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

/// `one_value_sorter` returns the sorting network of one input and no layers.
/// It is the column sorter of a matrix of one register: one column of one
/// value is sorted already, so nothing is left of the construction but the
/// bitonic merges. `SortingNetwork::prove` is what makes it a sorter
/// (`docs/design-rules.md` rule 1).
fn one_value_sorter() -> SortingNetwork {
    let network = Network::new(1, Vec::new()).expect("a network of one input names no position");
    SortingNetwork::prove(network).expect("a network without a compare sorts every input")
}

/// `matrix_network` returns the matrix network of `registers` registers of
/// `lanes` values whose columns `columns` sorts, and keeps it in `matrices` so
/// that each is built once. The `lanes` of a sort that does not fill a
/// register are its length rounded up to a power of two, which is the width
/// the sort pads to, and one register of that many lanes is the bitonic sorter.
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

/// The files of `data/` that hold a network a function may use beside the
/// network of its own length, so that the model has two networks of that length
/// to choose between (design decision D22).
///
/// A file of the list carries the word that says what it optimizes after the
/// digits of its length, as `sort-006-masks.txt` does. The file of three digits
/// alone is the network of the rule of design decision D1, which [`sorters`] reads
/// as the one network of the length: it skips every file with a word, so a second
/// network never takes the place of the first. Every file of the list joins the
/// candidates of a function under its own rule, which [`candidates_at`] holds,
/// and a file with no rule there is an error rather than a network offered
/// everywhere.
const SECOND_CANDIDATES: [Second; 2] = [Second::Masks, Second::Layers];

/// The second network a function may be handed beside the network of its own
/// length: one file of `data/` each, with the rule that decides where it joins the
/// candidates of a function ([`candidates_at`], `docs/design-rules.md` rule 5).
///
/// A file of `data/` carries the word that says what it optimizes after the digits
/// of its length, as `sort-006-masks.txt` does. The file of three digits alone is
/// the network of the rule of design decision D1, which [`sorters`] reads as the one
/// network of the length: it skips every file with a word, so a second network
/// never takes the place of the first. Every arm of this enum joins the candidates
/// of a function under a rule of its own, which [`candidates_at`] holds, so an arm
/// that no rule answers is a compile error rather than a network offered at every
/// function of its length.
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
/// file it came from, as [`Sorter`] holds the one network of a length.
type SecondNetwork = BTreeMap<u16, (Second, Variant)>;

/// `second_candidates` returns every network of [`SECOND_CANDIDATES`] by input
/// count. [`sorters`] never reads these files, so their promise is checked here,
/// where the catalog decides to sort with them
/// (`docs/design-rules.md` rule 1).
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
        // keeps the promise its file states, the way [`sorters`] takes every
        // file of `data/`, and rests on the random checks of
        // `crates/tools/sortnet-network/tests/data_files.rs`, which read the whole folder.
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

/// The networks every family builder of one run shares, read from `data/` once, with the
/// caches of the networks a builder builds and proves beside them.
///
/// A run builds this once and hands it to every builder, so that the folder is read
/// once and each network is built and proved once: the caches hold what an earlier
/// builder of the same run already made, and a builder never writes an entry no lookup
/// reads (`docs/design-rules.md` rule 8). The builders run one after another, so no two
/// of them hold a cache at once.
pub(crate) struct Inputs {
    /// The repository, which holds the `data/` folder a cache miss reads.
    root: PathBuf,
    /// The sorting network of each length `data/` holds, by input count.
    sorters: BTreeMap<u16, Sorter>,
    /// The second network of each length that has one.
    second: SecondNetwork,
    /// The column sorters built so far, by the count of columns they sort.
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
    /// cache empty, because nothing is built until a builder asks for it.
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

    /// `group_sorter` returns the network that sorts one group of `k` lanes, the answer
    /// of [`topk_sorter`], which the run reads the first time a builder asks for it.
    fn group_sorter(&mut self, k: u16) -> Result<SortingNetwork, String> {
        let root = &self.root;
        cached(&mut self.groups, k, || topk_sorter(root, k))
    }

    /// `candidate_lists` returns the candidate networks of `length` values of
    /// `element`, one list per feature set of `feature_sets` in their order, as
    /// [`Function::candidates`] holds them: the network of the rule of design decision
    /// D1 first, and beside it every second network of design decision D22 that joins
    /// under its own rule. The caches of `self` stand behind every answer, so the
    /// family builder that asks for a shape again reads what an earlier builder of
    /// the same run already made.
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

/// `candidates_at` returns the networks a sort of `length` values of
/// `element` at `feature_set` may use, the network of the rule first. Every one of
/// them is the matrix construction of design decision D1 over the smallest power
/// of two of registers that holds the values, padded to the width of its
/// network: of one register the construction leaves the bitonic sorter, whose
/// layers stay inside 128-bit blocks, where `llvm-mca` models one-cycle
/// shuffles and whose select masks repeat. When `data/` holds a network for
/// `length` too, that network is a candidate as well, because just above one
/// register the padding of the matrix can cost more than the matrix saves. A
/// network of [`SECOND_CANDIDATES`] of the length joins them last, so that the
/// network of the rule gives way only to a modelled gain.
/// The model of the feature set keeps one of the candidates (design decision D22).
/// `matrices` keeps each matrix network built so far, by registers and lanes,
/// so that each is built once.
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
        // power of two (see [`Element::needs_power_of_two_lanes`]), so for them
        // only the padded network below, of the next power of two, is a
        // candidate, and the network of `data/` is not.
        .filter(|_| length.is_power_of_two() || !element.needs_power_of_two_lanes())
        .map(|(sorter, columns)| -> Result<Variant, String> {
            // The one network of a length is the file of `data/` that holds it,
            // which is what the table of choices names it by (design decision D22).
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
    // The lanes of the network: a sort that does not fill one register pads to
    // the next power of two of its own length, which is the width it sorts, and
    // a sort of whole registers uses the register of the feature set.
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
    // Each second network joins under a rule of its own, so that a new arm of
    // [`SECOND_CANDIDATES`] is a decision here rather than a network offered at
    // every function of its length (`docs/design-rules.md` rule 5).
    if let Some((second, network)) = second.get(&length) {
        let joins = match second {
            // The masks network joins a sort of 64-bit values at a 512-bit register
            // alone, where the port that runs the vector work is handed 19 operations a
            // call of six values and two of them are writes to a mask register. Five
            // layers that share two masks give both of those away: `llvm-mca` models
            // 17.38 cycles against 19.34 for six `u64`, and 17.45 against 19.41 for six
            // `f64`. Six `u32` write five mask registers whichever of the two networks
            // they hold, and a 64-bit compare at one of the 128-bit feature sets is a
            // blend and two `xor`s rather than a minimum and a maximum, so the network is
            // offered where the two writes are.
            Second::Masks => element.bits() == 64 && feature_set.mask_registers,
            // The network of fewer layers competes at every sort of 56 values that holds
            // the network of the file, so that the two meet at the same functions and the
            // model keeps the cheaper of them (design decision D22). The two 16-bit floats
            // are the only types of 56 values without that candidate: a network of 56 of
            // them reaches no machine instruction.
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
/// count: the files named `sort-NNN.txt`. A file with a word after its digits is
/// a second network of its length ([`SECOND_CANDIDATES`]) and is not read here.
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

/// `sorted_by_symbol` returns `functions` in the order of their symbols. Every
/// family builder ends with this, so every list of functions that a run, a test
/// or a binding reads carries one order, which no read of a folder decides
/// (`docs/design-rules.md` rule 8).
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
            // A CPU feature set builds a type only when the two pair, so a function
            // carries the feature sets that build it and indexes its candidate lists by
            // those (see [`FeatureSet::builds`]).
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
/// values a function answers with, and the register counts of the sizes the
/// family holds for that `k`. The size in values is the register count times
/// the lanes one register of the feature set holds of the type, so at the AVX-512
/// feature set one row gives the size lists of the family, 32 to 512 values of a
/// 32-bit type and 16 to 256 of a 64-bit one, and a narrower register gives the same
/// row its smaller sizes. A shape the builder of D24 cannot prove is no function of
/// it, which is what fixes a row: a selection network needs a power of two of both
/// its registers and its lanes, and one group of it holds one lane per kept value
/// (`SortingNetwork::selection`). Another `k` of the family is one new row.
///
/// The row of `k = 8` holds every register count of the family. The row of
/// another `k` holds those of them that are at least `2 k`, so an array always
/// holds at least twice as many values as its function answers with: a selection
/// of half an array answers no better than a sort of it.
const TOPK_ROWS: [(u16, &[u16]); 3] = [(4, &[8, 16, 32]), (8, &[2, 4, 8, 16, 32]), (16, &[32])];
/// The element types of the family: every type of design decision D3 whose width
/// the AVX-512 feature set compares, from 8 to 64 bits. The two 16-bit floats are
/// not in it, because only the two feature sets that offer their hardware compare
/// build them (design decision D6). The merge family reads the same ten as its own
/// [`MERGE_ELEMENTS`], whose comment gives the reason that holds there.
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
/// `top_avx512` returns the CPU feature set the family was built at: the row of
/// [`FEATURE_SETS`] named `avx512`, whose token `Avx512` proves and whose
/// instructions compare every type of [`TOP_ELEMENTS`] (design decision D6). The family
/// that carries a value beside every key stays here: D24 measured its carried route at
/// this feature set alone.
fn top_avx512() -> &'static FeatureSet {
    FeatureSet::row("avx512")
}
/// The register counts of [`TOPK_ROWS`] that a CPU feature set builds, keyed by the
/// [`FeatureSet::name`] of that feature set. The keys are the five feature sets
/// whose [`crate::generation::FamilyRow::topk`] says true, in the order of that row
/// table. A listing holds one register of its feature set per part of the array and
/// reads the whole array every round, so the register count is what a feature set
/// runs out of: where the allocator has no register left it leaves a value on the
/// stack, and a listing that spilled costs more per call than its instruction count
/// says. Each entry below the AVX-512 feature set holds the counts whose listing
/// keeps every register it asks for, plus the one count beside them where the model
/// of design decision D22 still makes the selection cheaper than the plain sort of the
/// same values. The entry of the AVX-512 feature set is the family as design decision
/// D24 built it, and a row of it that spilled stays in it.
///
/// The counts are read off the stack column of `generated/instruction-counts.md`. At
/// the AVX2 and SSE4.2 feature sets a listing of two registers already leaves two
/// values of an 8-bit type on the stack and nothing beside them, and a listing of
/// four registers spills between six and fourteen values, every one of which the
/// model still answers cheaper than the plain sort of the same keys; a listing of
/// eight spills between forty and fifty. At the two Arm feature sets the first stack
/// access stands in a listing of eight registers, and only of an 8-bit type: four
/// values, again cheaper than the plain sort. The two Arm entries are equal, because
/// the SVE2 listing of a shape is the NEON one wherever design decision D23 keeps only
/// that listing.
const TOPK_REGISTERS: [(&str, &[u16]); 5] = [
    ("avx512", &[2, 4, 8, 16, 32]),
    ("avx2", &[2, 4]),
    ("sse42", &[2, 4]),
    ("neon", &[2, 4, 8]),
    ("sve2", &[2, 4, 8]),
];
/// The shapes the parameter check builds: `k`, the element type, and the count of
/// values of the array. `crates/sort-functions/sortnet-mlir/tests/topk.rs` calls the two methods and
/// compares each answer with the `k` largest of a plain sort of the same input,
/// which is what shows that `k` reaches the network builder, the listing and the
/// binding by the same path a row of the family table takes. They are not rows of
/// that table: the checks of the family name them alone, and no dispatcher does
/// (design decision D24).
const TOPK_CHECKS: [(u16, Element, u16); 2] = [(4, Element::U32, 64), (16, Element::U32, 64)];

/// `topk_groups` returns the groups of CPU feature sets one function of the family
/// holds, in the order of [`crate::generation::FAMILY_ROWS`]. The two Arm feature
/// sets of one shape share a function, because the choice of design decision D23
/// compares the NEON listing of a form with its SVE2 listing and writes only the
/// cheaper, which needs both of them in hand; the two sets hold the same register
/// width, so a shape of one is a shape of the other. Every other feature set is a
/// group of one, whose symbol names that feature set, the way design decision D24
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

/// `shares_one_listing` tells whether the family holds the shape of `other` beside the
/// one of `candidate`, because the listing of `other` stands in for the one of
/// `candidate`: `other` runs that listing in place of its own, so the choice between
/// the two listings of a form reads both of them (design decision D23).
fn shares_one_listing(candidate: &FeatureSet, other: &FeatureSet) -> bool {
    delegate_row(other, StandsIn::Call).is_some_and(|listing| std::ptr::eq(listing, candidate))
}

/// `topk_holds` tells whether the family builds a listing of `registers` registers at
/// `feature_set`, which the register allocator of that feature set still pays for
/// without leaving a value on the stack. A feature set outside the family holds no
/// entry, so it holds no count.
fn topk_holds(feature_set: &FeatureSet, registers: u16) -> bool {
    TOPK_REGISTERS
        .iter()
        .find(|(name, _)| *name == feature_set.name)
        .is_some_and(|(_, held)| held.contains(&registers))
}

/// `topk_lanes` returns how many values of `element` one register of the family's
/// feature set holds. Every lane of every register of a function takes part in its
/// network, and one lane of the last register holds one kept value.
fn topk_lanes(feature_set: &FeatureSet, element: Element) -> u16 {
    let bits = u16::try_from(element.bits()).expect("an element has at most 64 bits");
    feature_set.register_bits / bits
}

/// One shape of the top-k families, as [`topk_shapes`] hands it to a family: the
/// count of values the function keeps, the count of registers of its array, the
/// lanes one register of its feature set holds, the width it sorts, the feature sets
/// it stands at, and the order of its answers.
struct TopkShape<'a, W> {
    /// The count of values the function keeps.
    k: u16,
    /// The count of registers of the function's array.
    registers: u16,
    /// The lanes one register of the feature set holds.
    lanes: u16,
    /// The width the function sorts: one element type, or the key and the carried
    /// type of a function that moves a value beside every key.
    width: &'a W,
    /// The feature sets the function stands at, which hold its listing.
    feature_sets: &'a [&'static FeatureSet],
}

/// `topk_shapes` walks the shapes the two top-k families share and hands each one to
/// `keep`. For every `k` and register row of [`TOPK_ROWS`], every width of `widths`
/// whose key type the register of `feature_sets` holds in at least `k` lanes, and
/// every register count of that row that every feature set pays for, it builds the
/// network that moves the `k` largest values onto the last `k` channels of the array
/// and calls `keep` once for each order. `key` names the type of one key of a width,
/// and `answers` tells whether a width answers anything for an array of `length`
/// values. The [`Inputs`] of the run hold every network the walk made, so each is
/// built once.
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
/// ascending form of a shape moves the `k` largest values of its array onto the last
/// `k` positions of it. The descending form applies the same network with every
/// compare taken the other way round, which keeps the `k` smallest values on those
/// same positions: a compare that sends the larger of its pair to the higher position
/// becomes one that sends the smaller there. Both hand the positions they keep to the
/// caller through an array of their own.
///
/// The answers come out in any order, so neither form is a sort: the order a
/// function carries says which end of the array its answers come from, and how a
/// float of its type maps to a key (design decision D3).
///
/// The array holds a whole number of the registers of the feature set, so every
/// lane of every register takes part in the network. How many values one register
/// holds decides the sizes: at AVX-512 a register holds 64 of an 8-bit type, 32 of
/// a 16-bit one, 16 of a 32-bit one and 8 of a 64-bit one, so one list of register
/// counts gives the lists of sizes of the four widths, and a narrower register gives
/// the same row its smaller sizes. A type whose register holds fewer lanes than `k`
/// holds no function of that `k`, because one group of a selection network keeps one
/// value per lane of the last register. [`topk_holds`] drops the register counts whose
/// listing a feature set cannot pay for.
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
/// `cargo xtask gen` lowers and binds like a row of the family table and which
/// only the parameter check of `crates/sort-functions/sortnet-mlir/tests/topk.rs` calls. A shape of
/// the check the builder cannot prove is an error rather than nothing at all: the
/// check names its two methods, and a missing one has to say why.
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
        // The parameter check builds a shape to prove its contract, at the aligned
        // listing alone: nothing dispatches the two extra forms of a shape no caller
        // names, and every gen run would pay to lower them.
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
/// arrays a function reads, so that its network takes `2n` and its answer array holds
/// `2n`. The family stops where the sorts stop, which is what "the same limit as the
/// sorts" means for a merge: the merge of `n` and `n` is the merge of the two halves
/// of an array of the size a sort already reaches, and every type and feature set
/// that builds a sort of `2n` builds the merge beside it. Each size is a power of
/// two, as every size of the catalog is, because both the lanes of a register and the
/// registers of a listing count in powers of two.
const MERGE_SIZES: [u16; 7] = [4, 8, 16, 32, 64, 128, 256];

/// The element types of the merge family: the ten of [`TOP_ELEMENTS`], which are the
/// types of design decision D3 that the five feature sets of the catalog compare. The
/// two 16-bit floats stand out of both families for the same reason and a different
/// one: D24 keeps them closed because the masked padding of their feature set would
/// need two fillers, and the merge keeps them closed because no listing of either has
/// ever run on hardware.
const MERGE_ELEMENTS: [Element; 10] = TOP_ELEMENTS;

/// `merge_functions` returns the functions of the merge family: one per size of
/// [`MERGE_SIZES`], per type of [`MERGE_ELEMENTS`] and per end of the order. The
/// network of a size is built once for the twenty functions of that size, because
/// building a merge means proving it: `(n + 1)²` zero-one inputs, 66049 of them at
/// the widest size of the family.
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
/// [`MergeNetwork::batcher`] is that routine, and it proves what it builds over
/// every pair of sorted halves of 0s and 1s, `(part + 1)` squared inputs, so a
/// value of the `MergeNetwork` type is the proof the catalog needs before it hands
/// a network to a listing (`docs/design-rules.md` rule 1).
fn merge_network(part: u16) -> Result<MergeNetwork, String> {
    let half = NonZeroU16::new(part).ok_or("a part of a merge holds at least one value")?;
    MergeNetwork::batcher(half, half)
        .map_err(|e| format!("the merge of two sorted parts of {part} values: {e}"))
}

/// `topk_check_shape` tells whether `function` is one of the shapes of
/// [`TOPK_CHECKS`], which the parameter check of `crates/sort-functions/sortnet-mlir/tests/topk.rs`
/// builds. They are not rows of the family table, so the family's bindings list
/// leaves them out while its listings and methods are written like any other. The
/// check names a shape by its `k`, its type and its size alone, so a row of the
/// family at another feature set that reads the same count of the same type is a row
/// and not a check: only the AVX-512 function of such a shape is the check, which the
/// check of the parameter builds at that feature set alone.
pub(crate) fn topk_check_shape(function: &Function) -> bool {
    function.family() == Kind::TopK
        && function.order == Order::Ascending
        && function.feature_sets.len() == 1
        && std::ptr::eq(function.feature_sets[0], top_avx512())
        && TOPK_CHECKS.iter().any(|(k, element, length)| {
            function.k() == Some(*k) && function.element == *element && function.length() == *length
        })
}

/// The key and value types of the top-k family that answers with the values
/// beside its keys (design decisions D24 and D18). The `u32` value beside a `u32` key
/// and the `u32` value beside a `u64` key are the two pairs whose carried vector D24
/// measured cheapest, and a `u32` value stands beside every key of the family.
/// Beside it the family takes the value of the same width as the key, wherever the
/// key-value sort of design decision D18 has that pair: `u64` beside a 64-bit key,
/// `u16` beside a 16-bit one and `u8` beside an 8-bit one. No other combination: a
/// value of another width names no position the two families answer with.
///
/// A key of either 16-bit float type stays out, because those two build at the two
/// feature sets that offer their hardware compare alone (design decision D6), and the
/// family stands at one feature set. A float of the other two widths reaches the op
/// as the integer key of design decision D3, because the stage-1 text maps the keys
/// before the apply and maps them back after it. The carried vector takes no part in
/// that mapping: the pass decides a move with an integer compare of the keys, which
/// the hardware minimum and maximum of a float cannot answer for a pair that holds a
/// NaN (design decisions D3 and D18).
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
/// position of an array of `length` keys. The family carries the source of a key:
/// the argsort input hands the values array the positions `0 .. length - 1`, and a
/// value that cannot reach the last of them names no pair of the array (design
/// decision D18). The checks of the family hand those positions in for the same
/// reason, so a pair that cannot count them is no function of the family.
fn carried_counts_positions(value: Element, length: u16) -> bool {
    // The length of an array is a `u16`, so a value of 32 bits or more already
    // counts every position one could hand it.
    value.bits() >= 32 || u64::from(length) <= (1_u64 << value.bits())
}

/// `topk_kv_functions` returns the functions of the top-k family that carries a
/// value beside every key: one for each `k` and register count of [`TOPK_ROWS`] that
/// [`topk_holds`] keeps at the AVX-512 feature set, each pair of [`TOPK_KV_PAIRS`]
/// and each order (design decisions D24 and D18). Each reads the array of keys and the
/// array beside it and answers with the `k` keys one end of the order names, in an
/// array of the caller's own, beside the values that entered at their positions. The
/// ascending form keeps the `k` largest keys, the descending form runs the same network
/// with every compare taken the other way round and keeps the `k` smallest, the way the
/// plain top-k family answers at both ends of the order. The two answers come out in
/// any order, and neither input array is written.
///
/// The sizes are those of the plain top-k family at the same `k` and feature set,
/// because the network is the same: a register of the feature set holds 64 values of
/// an 8-bit type, 32 of a 16-bit one, 16 of a 32-bit one and 8 of a 64-bit one, so
/// one list of register counts gives the lists of sizes of the four widths. A type
/// whose register holds fewer lanes than `k` holds no function of that `k`, because
/// one group of a selection network keeps one value per lane of the last register,
/// and [`carried_counts_positions`] drops the shapes whose value type counts no
/// position of so long an array.
///
/// The family stays at the AVX-512 feature set, where D24 measured it and where the
/// key-value sort of design decision D18 stands for the same reason: a carried value
/// moves under the one decision per pair of D18, and only this feature set's
/// instructions write a permute with such a mask, so a lower feature set pays a whole
/// extra select per layer for every carried vector (see
/// [`crate::generation::FamilyRow::key_value`]). The list of the family names one
/// network per function besides the two arrays, and the check of the family rebuilds
/// exactly that network to follow the values, so a second feature set of one shape
/// would need a network of its own on the same line.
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
/// lanes, which is the base every selection network of the family copies onto its
/// groups.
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
/// `registers` registers of `lanes` lanes onto the last `k` channels of its array,
/// where `sorter` sorts one group of `k` lanes. `built` holds every shape built so
/// far, so that each is built once. The construction proves every round as it
/// appends it (`SortingNetwork::selection`, `docs/design-rules.md` rule 1).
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
/// that holds a NaN with either of the two, so a key is never a float the hardware
/// compares: a float key reaches the op as the integer key of design decision D3,
/// because the stage-1 text maps the keys before the apply and maps them back
/// after it. The carried vector takes no part in that mapping, so its type is an
/// integer in every pair. The four float pairs are the twins, at the same key
/// width, of the pairs `u32`/`u32`, `u32`/`u8`, `u64`/`u32` and `u64`/`u64`; a
/// 16-bit float key stays out, because it builds at two feature sets alone. The
/// four 8-bit pairs carry a `u8` or a `u16`, the two widths that name a position of
/// an array the family sorts: a `u8` names one of up to 256 keys, and a `u16`
/// names one of an array too wide for a `u8` to count.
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

/// The key counts of the family at every feature set below AVX-512. D18 measured
/// that every pair of the family spills from eight keys up on a machine of 16
/// registers, and a 128- or 256-key array of these feature sets is 16 or 32
/// registers of keys beside the same count of carried values: the counts above one
/// register of the widest key type are slow code, so the family stops at 64 keys
/// there.
const KV_NARROW_LENGTHS: [u16; 3] = [16, 32, 64];
/// The key counts a pair of the family holds below the shortest count of every
/// pair, by the pair. The key-value drop-in sort of design decision D21 gives a call
/// the smallest generated size that holds its pairs, and the shortest size of the
/// family holds 16 of them, so a call of eight pairs runs the whole network of 16.
/// A pair joins here when the short listing of it sorts its counts over five per
/// cent faster than that network, which is the range the drop-in sort reaches: a
/// caller of the family itself names a size and can name this one. A pair that gains
/// nothing keeps no row.
const KV_SHORT_LENGTHS: [((Element, Element), &[u16]); 6] = [
    ((Element::U32, Element::U32), &KV_SHORT_4_8),
    ((Element::I32, Element::U32), &KV_SHORT_4_8),
    ((Element::F32, Element::U32), &KV_SHORT_4_8),
    ((Element::U64, Element::U64), &KV_SHORT_4_8),
    ((Element::I64, Element::U64), &KV_SHORT_4_8),
    ((Element::F64, Element::U64), &KV_SHORT_4_8),
];
/// The two short counts of the pairs above. Eight pairs of the widest key of the
/// family fill one register, and four pairs fill half of it.
const KV_SHORT_4_8: [u16; 2] = [4, 8];

/// `kv_short_lengths` returns the key counts `pair` has below the shortest count of the
/// family, and nothing for a pair that has none.
fn kv_short_lengths(pair: (Element, Element)) -> &'static [u16] {
    KV_SHORT_LENGTHS
        .iter()
        .find(|(short_pair, _)| *short_pair == pair)
        .map_or(&[], |(_, lengths)| *lengths)
}
/// The key counts of the family at each of its CPU feature sets, keyed by the
/// [`FeatureSet::name`] of that feature set. The keys are the five feature sets whose
/// [`crate::generation::FamilyRow::key_value`] says true, in the order of that row
/// table. The row of the AVX-512 feature set holds every count of [`KV_LENGTHS`]; the
/// four below it hold [`KV_NARROW_LENGTHS`] (design decisions D17, D18 and D21).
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

/// `kv_at` tells whether the family has a function of `length` keys at `feature_set` for
/// `pair`, a key type and the type it carries: the feature set has to be one of the
/// family, build the key type, and hold that count. The short counts of `pair` stand at
/// the AVX-512 feature set alone. The key-value drop-in sort of design decision D21
/// reaches a generated listing only there, and counts below 16 pairs are the ones it
/// brings.
fn kv_at(feature_set: &FeatureSet, pair: (Element, Element), length: u16) -> bool {
    family_row(feature_set).key_value
        && feature_set.builds(pair.0)
        && (kv_lengths(feature_set).contains(&length)
            || (std::ptr::eq(feature_set, top_avx512())
                && kv_short_lengths(pair).contains(&length)))
}

/// `kv_functions` returns the key-value functions of the family: one for each pair
/// of [`KV_PAIRS`], each count of [`KV_LENGTHS`] and each order, beside the short
/// counts of [`KV_SHORT_LENGTHS`] of the pairs that hold them. Each sorts its keys
/// and moves the carried values beside them.
///
/// One function stands at every feature set that builds its key and holds its
/// count, the way a value sort does, so that the picker of design decision D6 has one
/// listing of it to choose among. The two orders of one pair and count keep one copy
/// of the candidate networks of the plain sort of the same keys at each of those
/// feature sets, and the model of a feature set keeps the cheaper of its two carried
/// listings, because the carried vector adds a compare and a permute to every layer
/// and so changes what the two networks cost (design decisions D1 and D22). The two
/// Arm feature sets share one function for the same reason the plain sorts do: the
/// choice between their two listings reads both (design decision D23).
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
/// 12 pairs whose key fills at most half a machine word, so the key of a pair and its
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

/// `packed_key` returns the type a stable key-value sort orders its keys in: the key
/// type of twice the width, unsigned where the key compares as unsigned and signed
/// where it compares as signed. A word of that type that holds the key of [`Element`]
/// in its high half and a position in its low half then orders as the plain sort of
/// that type orders the keys, which is what lets the stable function apply the plain
/// network of the size (design decision D18).
fn packed_key(key: Element) -> Element {
    match key {
        Element::U8 => Element::U16,
        Element::I8 => Element::I16,
        Element::U16 => Element::U32,
        Element::I16 => Element::I32,
        Element::U32 => Element::U64,
        Element::I32 => Element::I64,
        // A float key reaches the network through the integer key of design decision D3,
        // which compares as signed, so its half of the word carries that key.
        Element::F32 => Element::I64,
        // A 64-bit key has no stable form, and the two 16-bit floats build at the two
        // feature sets that offer their hardware compare alone (design decisions D6 and
        // D18). The table above holds no such key.
        Element::U64 | Element::I64 | Element::F64 | Element::F16 | Element::BF16 => {
            unreachable!("the stable key-value family holds no {} key", key.name())
        }
    }
}

/// The final move of a stable key-value listing of design decision D18: the way the
/// values of the second array reach the positions the sorted words carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Move {
    /// One `vector.gather` reads every value at its position. It is the only move the
    /// stage text holds without an operation of a backend dialect.
    Gather,
    /// A tree of permutes of two registers each, with one `arith.select` at every
    /// branch of the tree. `vector.shuffle` takes no dynamic mask in this MLIR, so
    /// the permutes are `llvm` dialect operations, and the tree stands at the feature
    /// set of 512-bit registers alone, where `llvm-mca` models it cheaper than the
    /// gather (`docs/stable-move-cost.md`).
    Tree,
}

/// `stable_move` returns the move that `llvm-mca` models in fewer cycles for a stable
/// key-value listing of `key` keys whose values of `carried` fill `registers` of the
/// machine, sorted `order`, measured over both moves at the AVX-512 feature set
/// (`docs/stable-move-cost.md`, "Both moves at AVX-512").
///
/// The gather reads one value per instruction, so it falls behind as soon as a value
/// is wide enough to spill the array over four registers: at four, eight or sixteen
/// registers of 32-bit values, and at four, eight, sixteen or thirty-two registers of
/// 64-bit values. A narrower value fills a register so thickly that the tree wins at
/// every count.
///
/// Two measurements break that shape. The mapping of design decision D3 changes what
/// the two moves cost each other for `f32` keys of `u32` values, and there the gather
/// is cheaper at two registers and the tree at four. The descending sort of `u32`
/// values at two registers ranks the two moves the other way round from the ascending
/// sort of the same cell, which is why the order is an argument.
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
            // gather and 145.25 for the tree, and the ascending sort reverses those.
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
/// values of one register out of that register, or, when `pair` asks for it, out of
/// the pair of registers it shares with its neighbour. Those are the two steps the
/// tree of [`Move::Tree`] is built of. The suffix of the name holds the element and
/// the width of the register the instruction reads, so this is where both are pinned:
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
    /// The vector of one register of values, and the vector of one mask over it.
    one: &'a str,
    flags: &'a str,
    /// The values of the array, one vector per register.
    values: &'a [String],
}

impl Tree<'_> {
    /// `level` appends the lines that move one register of the answer out of the
    /// `width` registers that begin at `lo`, and returns the vector they name.
    /// `chunk` numbers the register of the answer, and `index` names the masked
    /// position of every one of its lanes. A pair of registers answers with one
    /// permute, whose index picks between them by its high bit. A wider span takes
    /// the answer of its two halves and picks between the two by the position, which
    /// is where the tree reaches beyond the pair one instruction covers.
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

/// `stable_kv_at` tells whether the family has a function of `key` keys and `length` of
/// them at `feature_set`: the feature set has to stand at the family, build both the
/// key type and the wider type the pack needs, and hold that count. The counts and the
/// feature sets are those of the plain key-value family ([`kv_lengths`] and
/// [`crate::generation::FamilyRow::key_value`]), because the pack sorts with the plain
/// network of the same size at the same feature sets (design decision D18).
fn stable_kv_at(feature_set: &FeatureSet, key: Element, length: u16) -> bool {
    family_row(feature_set).key_value
        && feature_set.builds(key)
        && feature_set.builds(packed_key(key))
        && kv_lengths(feature_set).contains(&length)
}

/// `stable_kv_functions` returns the stable key-value functions of the family: one for
/// each pair of [`STABLE_KV_PAIRS`], each count of [`KV_LENGTHS`] and each order (design
/// decision D18). Each packs the key and the position of every pair into one wider
/// word, sorts the words with the plain network of the size, and moves the carried
/// values to the positions the words take. Two equal keys therefore leave with their
/// values in the order they entered in, which the carried form of [`kv_functions`]
/// leaves free.
///
/// The candidates are those of the plain sort of the packed type at that count and
/// feature set: the network orders words of that type, so it is the network that
/// feature set would run on an array of them, and the model of the feature set keeps
/// the cheaper of its two, the way it does for every other family (design decision D22).
/// One function stands at every feature set that builds both of its types and holds the
/// count, and the two Arm feature sets share one function for the reason the plain
/// sorts give: the choice between their two listings reads both (design decision D23).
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

/// The widest thread of the GPU layout: the 16 keys one thread holds in its own
/// registers, which is the register file that won the trials of
/// `docs/research-cuda.md` at 32 and at 64 keys.
const GPU_WIDEST_THREAD: u16 = 16;

/// The GPU architecture the kernel family is built for, in the name of a kernel
/// and of its PTX file. The GTX 1630 is compute capability 7.5, and it is the only
/// GPU this project measures on (design decision D12).
pub(crate) const GPU_ARCH: &str = "sm75";

/// The version tag a GPU kernel name carries, the way the symbol of a CPU listing
/// carries the part of the crate version that semver compares.
pub(crate) const GPU_VERSION: &str = "v0_1";

/// The key type of a GPU kernel and the array sizes it answers. A 32-bit key runs
/// at each of the three sizes whose winning mapping the trials timed; a 64-bit key
/// at 64 keys alone, which is the one 64-bit size those trials ran. Both orders of
/// every row are a case.
const GPU_TYPES: [(Element, &[u16]); 4] = [
    (Element::U32, &[16, 32, 64]),
    (Element::I32, &[16, 32, 64]),
    (Element::U64, &[64]),
    (Element::I64, &[64]),
];

/// `gpu_keys_per_thread` returns how many keys one thread holds for an array of
/// `keys` keys: the widest thread the trials won with, or half the array where the
/// array is too small to fill one, which is the case of 16 keys. The pass derives
/// the same two numbers from the size and keeps no table of them per case
/// (`dialect/lib/GpuKernelLowering.h`).
pub(crate) fn gpu_keys_per_thread(keys: u16) -> u16 {
    (keys / 2).min(GPU_WIDEST_THREAD)
}

/// `gpu_threads_per_array` returns how many neighbouring threads hold one array of
/// `keys` keys.
pub(crate) fn gpu_threads_per_array(keys: u16) -> u16 {
    keys / gpu_keys_per_thread(keys)
}

/// `gpu_functions` returns the GPU kernel family: one function per case the pass
/// `--sortnet-to-gpu` answers. The pass rejects everything outside them, with the
/// rule it breaks in its message (`dialect/lib/SortnetToGpuPass.cpp`), so this
/// table and that pass hold the same scope, and a row here that the pass refuses
/// would stop the run.
///
/// The network of a case is the matrix construction of design decision D1 that the
/// layout asks for: `gpu_keys_per_thread` registers of as many lanes, whose
/// columns the network of `data/` for that many keys sorts. Position
/// `register * lanes + lane` is one register of thread `lane`, which is how the
/// kernel reads its own keys.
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
/// [`FEATURE_SETS`]. A function indexes its candidate lists by these, so both
/// constructors of [`Function`] get the feature sets the same way.
fn feature_sets_of(element: Element) -> Vec<&'static FeatureSet> {
    FEATURE_SETS
        .iter()
        .filter(|feature_set| feature_set.builds(element))
        .collect()
}

/// `network_attribute` returns the network in the syntax of
/// `#sortnet.network`: the input count, then one list of pairs per layer. The
/// three lists a selection carries (design decision D26) come only when
/// `selection` says the function stores the kept values alone. They are
/// permission for the pass to leave a position behind, so a function that
/// writes the whole array must not carry them: it needs every position of every
/// layer.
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
    /// `base` returns the function that `kind` and `order` describe: it is built at
    /// `feature_sets` and answers from `candidates`. The flag says whether it holds the
    /// two extra forms of design decisions D21 and D17. [`Function::named`] words its
    /// symbol and its Rust method from the kind, so every family names its listings the
    /// one way.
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
    /// [`ListingKind::words`] for the aligned form, the symbol with the CPU feature set
    /// after them for the two selection families whose function holds its listing at
    /// one feature set alone, the way design decision D24 named the family, whose every
    /// function held one. A function of the two Arm feature sets holds one shape at two
    /// of them, so its symbol names neither and [`crate::generation::listing_name`]
    /// adds the one each of its two listings sits at.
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
    /// feature set [`crate::generation::listing_name`] adds. The words are those of
    /// [`ListingKind::words`]. The two selection families put the feature set their
    /// function holds its listing at inside the symbol, the way design decision D24 named
    /// the family, whose every function held one. A function of the two Arm feature sets
    /// holds one shape at two of them, so its symbol names neither and
    /// [`crate::generation::listing_name`] adds the one each of its two listings sits
    /// at.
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

    /// `carried` returns the type of the array a key-value function moves beside its
    /// keys, and `None` for every other family.
    pub(crate) fn carried(&self) -> Option<Element> {
        self.kind.carried()
    }

    /// `carried_type` returns the type of the array that a stable key-value function
    /// moves beside its keys, which every writer of a listing of that family needs. The
    /// constructor of the family is the only thing that fills the type in, so the answer
    /// of [`Function::carried`] is never empty for a function built there.
    fn carried_type(&self) -> Element {
        self.carried()
            .expect("a stable key-value function names the type of its values")
    }

    /// `part` returns the count of values of each of the two sorted arrays a merge
    /// function reads, and `None` for every other family.
    pub(crate) fn part(&self) -> Option<u16> {
        self.kind.part()
    }

    /// `single_candidate` returns the candidate lists of a function that holds one
    /// network and chooses among none: `lists` copies of `variant`, one for each
    /// feature set that builds the function, in the order the feature sets stand
    /// in it. Every family that holds one network per function answers from these,
    /// since design decision D22 leaves nothing for the timer to choose.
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
    /// values `order` names of its array, over `registers` registers of `lanes`
    /// lanes, so its array holds `registers * lanes` values (design decision D24).
    /// Its array holds the registers whole, so every lane of every one of them
    /// takes part in the network, and the network's promise holds those `k` values
    /// on the last `k` positions of it: the ascending form keeps the `k` largest
    /// there, and the descending form runs the same network with every compare the
    /// other way round, which keeps the `k` smallest.
    ///
    /// The symbol names the CPU feature set whose listing the function has, because
    /// the family was built at the one feature set whose instructions compare the
    /// type, and that feature set is the only one of most of its functions
    /// (design decision D6). The `k` answers come out in any order, and the function
    /// writes those alone: the array it reads keeps every value its caller left
    /// there, and the caller reads the answers from an array of their own.
    ///
    /// Both forms of design decision D21 and D17 stand at the AVX-512 feature set
    /// alone, which is the one whose masked move the pointer form needs, and
    /// [`Function::forms`] is what keeps them there. The one caller that builds a
    /// shape to prove a parameter contract clears the flag after building it,
    /// because nothing dispatches the forms of a shape no caller names.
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
    /// `pair` names the type of its keys and the type of the values that
    /// stand beside them, and its network moves the `k` keys `order` names, the
    /// largest or the smallest, over `registers` registers of `lanes` lanes, beside
    /// the values that entered beside them (design decisions D24 and D18). The keys and
    /// their values arrive in two arrays the function only reads, and the two answers
    /// leave through arrays the caller owns.
    ///
    /// A carried value moves with its key: every compare that moves a key moves
    /// the value beside it too, under the one decision per pair of design decision
    /// D18, which is what keeps a value from being copied over its own. The symbol
    /// names the CPU feature set whose listing the function has, as
    /// [`Function::symbol_of`] words it.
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

    /// `selection_variant` returns the one candidate of a top-k function: the
    /// selection network of [`topk_sorter_file`] over `registers` registers of
    /// `lanes` lanes, with the three lists of design decision D24 that say which
    /// positions it keeps.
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
    /// The function has no `k` and carries no array beside the values it sorts, so
    /// nothing of it is a row of either family above: it is the third shape, the one
    /// the plan lists first and the repository never built. Its one candidate is the
    /// merge network the caller proved, because a merge network is what makes the
    /// function cheaper than the sort of the same `2 * half` values, and the network
    /// of a sorting network would answer right at the cost of that sort
    /// (`docs/design-rules.md` rule 1).
    ///
    /// The two ends of the order stand the same way round: the ascending function
    /// asks for two ascending arrays and answers with their ascending merge, the
    /// descending one for two descending arrays and their descending merge, which is
    /// the same network with every compare taken the other way round (design decision
    /// D3). The function has neither the drop-in form of design decision D21 nor the
    /// multi form of design decision D17: the first would need a count per array, which
    /// is still an open question, and the second is a loop over a shape
    /// the checks of the family have to see unlooped first.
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
    /// `order` (design decision D18). It sorts one array of keys and moves the array
    /// beside it, so it has neither the drop-in form nor the multi form: a caller
    /// that hands a slice, or many arrays at a stride, has said nothing about where
    /// the carried values of each one start.
    ///
    /// The two extra forms of the family answer the question the array form leaves
    /// open, where the carried values of each array start: the pointer form takes the
    /// first place of two slices and their length, and the multi form takes the first
    /// array of each pair, a count, and the distance from one array to the next in
    /// values of that array. Both stand at the one feature set with a
    /// [`FeatureSet::masked_move`], where the mask of the pointer form exists and the
    /// family has its widest arrays (design decisions D17, D18 and D21).
    ///
    /// `feature_sets` and `candidates` follow the order of [`FEATURE_SETS`], one
    /// candidate list of each of those feature sets, the way a value sort names the
    /// feature sets that build it. The name of a listing adds the feature set after
    /// the symbol (see [`crate::generation::listing_name`]), so the symbol of the
    /// family stays the one design decision D18 writes for it. The method names the
    /// order only when the sort is descending: the plain name of a pair and a count
    /// is its ascending sort.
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
    /// `feature_sets`, in `order` (design decision D18). It sorts the keys and moves
    /// each carried value to the position its key takes, so two equal keys leave with
    /// their values in the order they entered in.
    ///
    /// The family holds the aligned form alone: the pointer form would have to say
    /// what the position field of a slice counts, and the multi form what the
    /// position field of the last array of a batch counts, and neither question is
    /// answered for one array yet. `feature_sets` and `candidates` follow the order of
    /// [`FEATURE_SETS`], one candidate list of each of those feature sets, as a value
    /// sort names the feature sets that build it. The name of a listing adds the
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
        // descending sort counts them back to front, which needs the count to be the
        // width of that half.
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

    /// `gpu_sort` returns the GPU kernel function of `element` keys, `length` of
    /// them in `order`, which applies `variant` (design decision D11, option B).
    ///
    /// The function holds no CPU feature set. `cargo xtask gen` walks it through
    /// the GPU route of [`crate::gpu`] to one PTX file, and no crate holds a
    /// listing of it (design decision D25). Its candidate list holds the network of
    /// the kernel alone, which [`Function::gpu_variant`] returns: the layout of a
    /// case follows from its size, so there is no candidate to choose among.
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

    /// `gpu_variant` returns the one network a GPU kernel function applies, and
    /// nothing for a function of another family. The GPU route writes it into the
    /// stage 1 that `--sortnet-to-gpu` reads.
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
    /// nothing when the function holds no such listing there. It is the one name the
    /// run writes the file under, the symbol the file defines and the count of values
    /// the listing moves; see [`ListingId`].
    pub(crate) fn listing(
        &self,
        form: Form,
        feature_set: &'static FeatureSet,
    ) -> Option<ListingId> {
        ListingId::of_function(self, form, feature_set)
    }

    /// `drop_in_symbol` returns the symbol of the pointer form of the function: the
    /// masked form of design decision D21, which the dispatcher of the drop-in sort
    /// calls with a slice and a top-k function calls with the first `n` values of one
    /// and an array for its answers.
    pub(crate) fn drop_in_symbol(&self) -> String {
        Function::symbol_of(&self.kind, self.order, Form::Pointer, &self.feature_sets)
    }
    /// `drop_in_method` returns the Rust method of the drop-in form.
    pub(crate) fn drop_in_method(&self) -> String {
        format!("{}_ptr", self.method)
    }

    /// `multi_symbol` returns the symbol of the multi form of the function,
    /// which sorts `count` arrays of this length in one call
    /// (design decision D17).
    pub(crate) fn multi_symbol(&self) -> String {
        Function::symbol_of(&self.kind, self.order, Form::Multi, &self.feature_sets)
    }

    /// `form_symbol` returns the symbol that `form` of the function defines: the plain
    /// symbol of the array form, [`Function::drop_in_symbol`] of the masked form of
    /// design decision D21, and [`Function::multi_symbol`] of the multi form of design
    /// decision D17. The CPU feature set that [`crate::generation::listing_name`] adds
    /// to it belongs to the listing, not to the function.
    pub(crate) fn form_symbol(&self, form: Form) -> String {
        match form {
            Form::Aligned => self.symbol.clone(),
            Form::Pointer => self.drop_in_symbol(),
            Form::Multi => self.multi_symbol(),
        }
    }

    /// `multi_method` returns the Rust method of the multi form that takes the
    /// arrays back to back. The other two multi methods add a suffix to its
    /// name (design decision D17).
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
    /// in the order the listings and the tables name them: the aligned form, the
    /// pointer form of design decision D21 and the multi form of design decision D17. A
    /// function that `feature_set` does not build has no form there. Every consumer
    /// that asks how many listings one candidate makes, which bindings to declare, or
    /// which listings a package holds reads this one answer.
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
        // The multi form of the key-value family stands at the one feature set that
        // holds its widest arrays, which is the one with the masked move, so the four
        // narrower rows keep their array form alone. The multi form of the top-k
        // family stands there too: a function of that family is built at one feature
        // set at a time, and its two forms answer at the same one as its array does
        // (design decisions D17, D18, D21 and D24).
        match self.kind.family() {
            Kind::Sort => forms.push(Form::Multi),
            Kind::TopK | Kind::KeyValue => {
                if feature_set.masked_move {
                    forms.push(Form::Multi);
                }
            }
            // The merge family has no multi form: its two arrays and its answer name
            // three strides a caller would have to keep straight, and the checks of the
            // family have to see one merge unlooped first. The stable key-value family
            // holds the aligned form alone, as its constructor says, and so does the
            // top-k family that carries values: its constructor clears the extra forms,
            // so `extra_forms` above already answers for it. A GPU kernel builds
            // no CPU listing at all (`docs/gpu-lowering.md`).
            Kind::Merge | Kind::StableKeyValue | Kind::TopKKeyValue | Kind::GpuSort => {}
        }
        forms
    }

    /// `holds_form` tells whether the function has `form` at any of the CPU feature
    /// sets that build it. The lists of the bindings name one line per function that
    /// holds a form, wherever the form of that family stands.
    pub(crate) fn holds_form(&self, form: Form) -> bool {
        self.feature_sets
            .iter()
            .any(|feature_set| self.forms(feature_set).contains(&form))
    }

    /// `own_listing_forms` returns the forms whose listing the run wrote at the CPU
    /// feature set that runs another feature set's listing in place of its own, or
    /// `None` when no run recorded the answer for this function yet. A run records it
    /// before any binding names a listing, which is why the absence of an answer is a
    /// mistake in the run and not a form that ships no listing.
    pub(crate) fn own_listing_forms(&self) -> Option<&[Form]> {
        self.own_forms.as_deref()
    }

    /// `record_own_listing_forms` stores the forms whose listing a run wrote at the
    /// CPU feature set that runs another feature set's listing in place of its own
    /// (design decision D23), which is what [`crate::generation::listing_row`] reads.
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
    /// function, in the order of [`FEATURE_SETS`]. The list of functions names them so
    /// that a test and the benchmark ask each function at its own feature sets, which
    /// differ by element type: only two feature sets compare the two 16-bit floats, and
    /// only the AVX-512 feature set offers the masked listing of the drop-in sort.
    pub(crate) fn feature_set_names(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.feature_sets.iter().map(|feature_set| feature_set.name)
    }

    /// `feature_sets` returns the CPU feature sets that build the function, in the order of
    /// [`FEATURE_SETS`]. They are the indexes of [`Function::candidates`].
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
    /// with the feature set after it for the two key-value families (design decision
    /// D18), whose listings name their feature set inside the file the way their file
    /// names do. The other families name their function once and let the file name
    /// take the feature set.
    pub(crate) fn name_at(&self, feature_set: &FeatureSet) -> String {
        if matches!(self.family(), Kind::KeyValue | Kind::StableKeyValue) {
            crate::generation::listing_name(&self.symbol, feature_set)
        } else {
            self.symbol.clone()
        }
    }

    /// `stage1` returns the MLIR of the function with the network of
    /// `variant`, before any lowering, naming its function `name`. The
    /// generator passes [`Function::name_at`]; a test that wants the plain
    /// symbol passes it.
    pub(crate) fn stage1(&self, variant: &Variant, name: &str) -> String {
        self.stages(variant, Form::Aligned, name)
    }

    /// `stage1_masked` returns the MLIR of the drop-in form of the function
    /// (design decision D21). It takes the first place of a slice and the number
    /// of values to move, and reads and writes exactly that many of them with
    /// masked moves, so the caller needs neither the 64-byte alignment of design
    /// decision D6 nor a copy into an aligned array (design decision D4). Its
    /// `length` never exceeds the function's own size, which the dispatcher of
    /// the drop-in sort sees to.
    pub(crate) fn stage1_masked(&self, variant: &Variant) -> String {
        let name = self.drop_in_symbol();
        self.stages(variant, Form::Pointer, &name)
    }

    /// `stage1_multi` returns the MLIR of the multi form of the function
    /// (design decision D17). It takes the first array, a count and a stride, and
    /// sorts `count` arrays one after another, each one `stride` values past
    /// the last. It reads and writes exactly the values of each array, with
    /// unaligned moves, because the caller's stride keeps no array but the
    /// first at a 64-byte boundary.
    pub(crate) fn stage1_multi(&self, variant: &Variant) -> String {
        let name = self.multi_symbol();
        self.stages(variant, Form::Multi, &name)
    }

    /// `stage1_kernel` returns the multi form of the function under its own symbol
    /// rather than under the `_multi` symbol of design decision D17. The pass
    /// `--sortnet-to-gpu` names the kernel it builds after the function the apply
    /// sat in, and a host loads a kernel by the name the catalog gives the case, so
    /// the two names have to be one name (design decision D11). The multi form names
    /// its function once, in its own line; a form that names none is an error of
    /// the generator, not a kernel with the wrong name.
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
    /// memory past them is written.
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
        // turn `from` into `to`, which the stable key-value family writes the same
        // way, so both draw on [`key_map`].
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
        // leaves it paired with them: the second result holds, at every position,
        // the carried value that entered beside the key of the first result there
        // (design decision D18).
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
    /// vector of keys. One word holds the key of a pair in its high half and the
    /// position of that pair in its low half, the plain network of that size sorts
    /// the words, and one move takes the carried values to the positions the words
    /// carry. A compare that exchanges two words exchanges their positions too, and
    /// two equal keys are ranked by their positions, which is what keeps the promise
    /// the family makes.
    ///
    /// The word is of [`packed_key`], twice the width of the key, so the key and the
    /// position each have a half of it and never overlap. The position a lane counts
    /// with follows the direction the network ranks its compares in, so that a tie
    /// between two equal keys always breaks the way the family promises, and the
    /// padding of a network wider than the array counts at the far end of the same
    /// field: a padding word then sorts behind every word of the array even where the
    /// array holds the key that sorts last, which a plain sort may leave free because
    /// its padding value equals the value it replaces.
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
        // The position one lane counts with. An ascending sort ranks the larger word
        // behind, so lane `i` counts up from zero; a descending one ranks the larger
        // word first, so lane `i` counts down from `m - 1`. Either way the lanes
        // beside the array, which hold the key that sorts last, count at the other
        // end of the field from the lanes of the array, so they cannot share a
        // position with one of them.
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
        // Every constant of the function, named once at its top.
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
            // The two hold the gather in place: the vector it overwrites, and the
            // mask that reads every lane of the array. The tree needs neither.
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
        // The key of a pair reaches the high half of its word through the wider type
        // of the word, widened the way the plain sort of that type reads the key: a
        // key that compares as signed stays signed, which is what leaves the pack in
        // the order the plain sort of the word orders its values in.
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
        // The mask is the invariant of the whole move: without it the move would
        // read at the address the key sits at, and the array has no such byte.
        let _ = writeln!(
            text,
            "{ind}%low_masked = arith.andi {sorted}, %posmask : {words}"
        );
        let mut masked = "%low_masked".to_string();
        let mut masked_type = words.clone();
        if self.order == Order::Descending {
            // A descending sort ranks the larger word first, so the pack counted the
            // positions back to front. `m - 1` is the field's whole width, so flipping
            // it with the mask reads the position of the lane that entered there.
            let _ = writeln!(
                text,
                "{ind}%low_flip = arith.xori %low_masked, %posmask : {words}"
            );
            masked = "%low_flip".to_string();
        }
        if packed.bits() > 32 {
            // The count of an index is the width a move of one register indexes at, so
            // the low half of the word comes down to it before the cast.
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
    /// the tree, and the aligned name of the family carries it
    /// ([`Function::name_at`]): the gather is one operation over the whole array, so
    /// every other feature set keeps it, and the tree, whose permutes read a register
    /// at a time, belongs to no listing of a narrower one. Where the feature set holds
    /// the choice, [`stable_move`] answers it.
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
    /// the answer the tree of [`Tree::level`] that picks its value out of them. The
    /// masked position of a lane is the index of every permute and every branch, so
    /// one index vector serves the whole move.
    fn packed_tree(&self, text: &mut String, ind: &str, carried: Element) {
        let n = self.length();
        let bits = u16::try_from(carried.bits()).expect("a value has at most 64 bits");
        // The values of one register of the machine, and the count of registers the
        // array needs. The counts of the family are powers of two, so the array fills
        // its last register exactly.
        let whole = top_avx512().register_bits / bits;
        let lanes = n.min(whole);
        let registers = n / lanes;
        let one = format!("vector<{lanes}x{}>", carried.memory_type());
        let flags = format!("vector<{lanes}xi1>");
        let pair = permute_intrinsic(carried, whole, true);
        let single = permute_intrinsic(carried, lanes, false);
        let value_mem = format!("memref<{n}x{}>", carried.memory_type());
        let aligned = aligned_attribute();
        // Every register of the array stands in a vector of its own, which the tree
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
        // the first register of its upper half, from which a lane at or above it
        // reads. The constants of the whole move are named once, before its first use.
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
    /// family writes its own, because the families promise different things about the
    /// memory they touch, so a family that answers nothing here fails the build rather
    /// than speak with the words of the sort.
    fn banner(&self, variant: &Variant, form: Form) -> String {
        match self.family() {
            // The one network a `cargo xtask lower` run applies can be a selection
            // network, which keeps positions of the array it reads.
            Kind::Sort if variant.selection.is_some() => self.in_array_banner(variant, form),
            Kind::Sort => self.sort_banner(variant, form),
            Kind::TopK => self.topk_banner(variant, form),
            Kind::KeyValue => self.key_value_banner(variant, form),
            Kind::TopKKeyValue => self.topk_kv_banner(variant),
            Kind::Merge => self.merge_banner(variant),
            Kind::GpuSort => self.gpu_banner(variant),
            // The family sorts no vector of keys: [`Function::packed_stages`] writes
            // its stage 1, and [`Function::packed_banner`] opens it.
            Kind::StableKeyValue => {
                unreachable!("the stable key-value family writes its own stage 1")
            }
        }
    }

    /// `merge_banner` returns the comments that open the stage-1 file of a merge
    /// function.
    fn merge_banner(&self, variant: &Variant) -> String {
        // The contract of the family is the merge contract: the two arrays are
        // sorted when they arrive and stay untouched, and the answer holds the
        // values of both and nothing else.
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
    /// in what the caller may read afterwards, so the banner says which one this
    /// function is. The same decision decides the network attribute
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
            // lanes behind it keeps them out of the answer.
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
    /// function that keeps the positions of a selection network in the array it
    /// reads, which the one network a `cargo xtask lower` run applies can be.
    fn in_array_banner(&self, variant: &Variant, form: Form) -> String {
        let n = self.length();
        let selection = variant
            .selection
            .as_ref()
            .expect("a selection function names the positions its network keeps");
        let kept = selection.keeps.len();
        let name = self.element.name();
        let order = self.order.word();
        // The network that keeps its positions in the array it reads is the one a
        // `cargo xtask lower` run applies, and that run names the file it read.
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
    /// key-value function of `form`, which moves a value beside every key it sorts.
    fn key_value_banner(&self, variant: &Variant, form: Form) -> String {
        let n = self.length();
        let m = variant.network.inputs();
        let carried = self
            .carried()
            .expect("a key-value function names the type of its values")
            .name();
        // One head per way of reaching the array, one phrase per origin, one
        // tail per way of reaching the array: the three say what the function
        // does, which network it uses, and how the array reaches memory.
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
    /// `form`, which promises the order of the array and nothing beside it.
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
/// the arrays and what they do there, and `decisions` names the design decisions that
/// ask for it, which a reader can look up. A banner that denies the boundary puts
/// the denial into `subject`.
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
/// indentation `ind`: the sign of every value, the bits to flip with it, and the
/// result. The map is its own inverse, so the same three lines turn the keys back,
/// which is what keeps the pair exact. The constant each line reads is named at the
/// top of the function that calls this one.
fn key_map(ind: &str, key: &str, stem: &str, from: &str, to: &str) -> String {
    format!(
        "{ind}%{stem}_sign = arith.shrsi {from}, %sign_shift : {key}\n\
         {ind}%{stem}_flip = arith.shrui %{stem}_sign, %one : {key}\n\
         {ind}{to} = arith.xori {from}, %{stem}_flip : {key}\n"
    )
}

/// The carried array of a key-value sort (design decision D18): one value beside
/// each key, moved by every compare that moves its key and read by none of them.
/// The pass never compares a carried value, so its type answers nothing about
/// signedness.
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
    /// holds. Nothing reads it back: the key beside it sorts last, so the lane ends
    /// up behind every pair the caller owns, and no move writes it out. Any value of
    /// the type would do; this is the one the key reads already name.
    fn pad(&self) -> String {
        self.element.pad(Order::Ascending)
    }
}

/// The shape of one stage-1 file: what the function sorts, how wide its vector
/// is, and how the array reaches memory. The three parts of the file build on
/// these facts, each with one decision per way of reaching the array.
struct Stage1Shape<'a> {
    /// The function the file is for.
    function: &'a Function,
    /// The network the file applies.
    variant: &'a Variant,
    /// How the function reaches its array.
    form: Form,
    /// The inputs of its network, at least `n`.
    m: u16,
    /// The lanes of the vector the function moves and sorts.
    width: u16,
    /// The MLIR type of one value in memory.
    stored: String,
    /// The carried array of a key-value sort, which the function moves beside the
    /// keys, and `None` for every other family (design decision D18).
    carried: Option<Carried>,
    /// The name the function in the text carries. It is the symbol of the function
    /// at every family but the key-value one, which names the function after the
    /// feature set its listing stands at (design decision D18).
    name: String,
    /// The indent of a line inside the loop of the multi form.
    ind: &'static str,
    /// Whether the read moves the whole register of the network under a mask.
    wide_move: bool,
}

impl Stage1Shape<'_> {
    /// `of` returns the shape of the stage-1 file of `function`, with the network
    /// of `variant`, the array access of `form`, and `name` on its function.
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
        // padding, so one masked move covers the values of the array and what the
        // network needs beside them. The other elements read the width they sort.
        let wide_move = form == Form::Multi && m > n && element.hardware().is_some();
        let width = match form {
            // The masked read and the masked write of the pointer form move the
            // lanes of the slice, and the filler holds the lanes the network
            // needs beside them, so the moves stay inside what the caller owns
            // and the network still sees whole registers.
            Form::Pointer | Form::Aligned => n,
            Form::Multi if wide_move => m,
            Form::Multi => n,
        };
        let stored = match form {
            // The masked form of a float that maps moves the bits of its values,
            // because those bits are what the key maps (design decision D3). A float
            // the hardware compares is moved as its own type in every form.
            Form::Pointer if element.compares_with_keys() => format!("i{}", element.bits()),
            Form::Pointer | Form::Aligned | Form::Multi => element.memory_type(),
        };
        // One array is sorted at the top level of the function, and the multi
        // form sorts its arrays inside the body of its loop.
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

    /// `out` is the count of values the function writes to an array of its own,
    /// which its caller owns: the `k` largest of a top-k function, and `None` for a
    /// function that writes its answer back into the array it read (design decision
    /// D24).
    fn out(&self) -> Option<u16> {
        self.function.k()
    }

    /// `merge` is the count of values of each of the two sorted arrays a merge
    /// function reads, and `None` for every other family. The two arrays are the
    /// file's only way in: their halves are read one after the other into the vector
    /// of `n` values the network takes, and the merged values leave through the array
    /// the caller owns.
    fn merge(&self) -> Option<u16> {
        self.function.part()
    }

    /// `keys` returns the MLIR type of a vector of `count` values of the type the
    /// network sorts, its keys for a float that maps.
    fn keys(&self, count: u16) -> String {
        format!("vector<{count}x{}>", self.element().sorted_type())
    }

    /// `prologue` returns the comment on the float order, the alias of the
    /// network, the signature, and the constants the form needs before it reads
    /// the array.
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
                // The second array of a top-k function holds the values the
                // network keeps, which its caller owns: nothing of the array the
                // function reads reaches memory (design decision D24). The second
                // array of a key-value function holds the values it carries
                // beside the keys (design decision D18). A function of both families
                // takes both input arrays and hands back both answer arrays.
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
                    // The two sorted arrays of a merge function are its whole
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
                // pair, the keys and the values beside them, and reads the first
                // `length` places of each (design decision D21). The answers of a top-k
                // function leave through an array of the caller's own; a value sort
                // writes its answer back into the array it read (design decision D24).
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
                // the carried arrays beside them, each with its own stride: the two
                // element types differ, so one distance in values cannot serve both
                // (design decisions D17 and D18). The multi form of a top-k function
                // answers through an array of the caller's own, at a stride of its
                // own beside the stride of the arrays it reads (design decisions D17
                // and D24).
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
                    // The padding, of the type the network sorts, so that it stays
                    // behind the values of the array.
                    let _ = writeln!(
                        text,
                        "  %filler = arith.constant dense<{}> : {}",
                        element.filler(self.function.order),
                        self.keys(m)
                    );
                    if let Some(carried) = &self.carried {
                        // The carried values of the padding lanes hold no value the
                        // function stores: their keys sort last, so they and their
                        // values both stay behind the values of the array.
                        let _ = writeln!(
                            text,
                            "  %carried_filler = arith.constant dense<0> : {}",
                            carried.vector(m)
                        );
                    }
                }
                if wide_move {
                    // The mask of the read and of the write: the lanes of the array,
                    // and none of the padding beside them.
                    let _ = writeln!(text, "  %c{n} = arith.constant {n} : index");
                    let _ = writeln!(text, "  %mask = vector.create_mask %c{n} : vector<{m}xi1>");
                }
            }
        }
        if form == Form::Multi {
            // The pointer arrives as the static memref of the first array,
            // because the bare-pointer calling convention passes only a
            // pointer. The cast widens it to the `count * stride` values the
            // multi spans, and an unaligned move reads each array there, so
            // the caller's stride needs no alignment (design decision D17). The
            // carried array of a key-value sort spans the same count of its own
            // values at its own stride.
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
                // owns, at a stride the caller chooses. It gets the same widening as
                // the arrays it reads, so its stride needs no alignment either
                // (design decisions D17 and D24).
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
                // result of the multi form; the multi reads each array where its
                // index meets the stride. Only the aligned form promises a
                // 64-byte start, so only the read of it says so.
                let (at, read_from, at_64) = if form == Form::Multi {
                    ("%offset", rows, "")
                } else {
                    ("%c0", memref, aligned.as_str())
                };
                if let Some(half) = self.merge() {
                    // The two sorted arrays of a merge function are read one per
                    // array, each exactly its own `half` of values, and the two
                    // inserts put them one behind the other in the vector the
                    // network takes. The value the empty vector starts at never
                    // survives: every lane of it is written by one of the two
                    // reads. The lowering of the two reads and the two inserts is
                    // one aligned move per array and one insert of the second
                    // into the register of the first, so the merge costs nothing
                    // beside what the sort of the same values already costs.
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
                    // where its index meets the caller's own stride, the way it
                    // reads the keys. Either way the two reads move the same
                    // lanes, which is what keeps a value beside its own key
                    // (design decision D18).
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
                // float stays until the key map turns it (design decision D3). A
                // sort hands the padded lanes to the far end of its sorted array,
                // so they take the value that sorts last; a function of the top-k
                // family picks its answer from one end of the order alone, so the
                // lanes behind its mask have to sit at the other end, which is the
                // opposite value of the same order (design decisions D24 and D21).
                let behind = match self.function.family() {
                    Kind::TopK => match self.function.order {
                        Order::Ascending => Order::Descending,
                        Order::Descending => Order::Ascending,
                    },
                    Kind::Sort | Kind::KeyValue | Kind::TopKKeyValue | Kind::GpuSort => {
                        self.function.order
                    }
                    // A merge function is read by two whole aligned arrays and
                    // answers through a third, so it has no masked form whose lanes
                    // would need a padding value at all. The stable key-value family
                    // holds no masked form either, and reaches no masked read here.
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
                    // The same mask moves the carried values of the slice, so the
                    // two arrays are read to the same place and no lane beside the
                    // caller's pairs enters the network (design decisions D4, D18
                    // and D21).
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
                // A selection promises the kept positions alone. When they are
                // the last of the array, the function moves those and leaves the
                // rest of the array where its caller left it: the whole-array
                // store would write back values the network never ordered, and
                // costs a move per register (design decision D26).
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
                        // moves read the same lanes of the two reordered vectors,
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
                    // The merged values of a merge function leave through the array
                    // the caller holds for them. That array stands at a 64-byte
                    // boundary beside the two it reads, which the type of the
                    // caller's array guarantees, so its move says so and the whole
                    // answer leaves in aligned moves
                    // (design decision D6).
                    (None, _) if self.merge().is_some() => format!(
                        "  vector.store %sorted, %out[%c0]{aligned} : {memref}, {value}\n  "
                    ),
                    (None, _) => {
                        // A key-value sort writes the carried values back beside the
                        // keys it sorted, in the array they came from: the two moves
                        // together are what keeps every value beside its own key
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
                        // leave as the pairs that entered and no place beside them
                        // is touched (design decisions D4, D18 and D21).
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
                    // caller's own, `out_stride` values apart, while the arrays they
                    // came from stay as their caller left them (design decisions D17
                    // and D24).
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
                        // padding behind them, unread and unwritten.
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
/// nothing more: two `u32` values in `order`, whose network is the one compare of a
/// 2-input sorter.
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
    /// registers that holds its values, because the construction needs a power
    /// of two. A sort of one register is the bitonic sorter.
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

    /// The merge family holds one function per size of its table, per type that the
    /// instructions compare and per end of the order, each with one candidate: the network
    /// of Batcher's odd-even merge of two sorted parts, which is the routine of
    /// `cargo xtask network batcher --left n --right n`.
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
    /// every pair of sorted halves of 0s and 1s it answers with the sorted whole, and it is
    /// no sorting network, which is the whole of the family's cheapness. A network that
    /// sorted the values it is handed would cost the sort beside it
    /// (`docs/design-rules.md` rule 1).
    #[test]
    fn a_merge_network_merges_two_sorted_parts_and_is_no_sorting_network() {
        for half in [4_u16, 8] {
            let length = half * 2;
            let merge = merge_network(half).expect("the merge of two sorted parts builds");
            let network = merge.network();
            assert_eq!(network.inputs(), length, "a merge of two parts of {half}");
            for left in 0..=half {
                for right in 0..=half {
                    // A sorted part of 0s and 1s is its 0s followed by its 1s.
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

    /// A function of 3 values with a network of 4 pads its keys to 4, sorts
    /// them, and stores only its own 3 values.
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
    /// of a float stays before the key map of design decision D3. The map is its
    /// own inverse, so the padding of the read is the key flipped back into
    /// bits, not the key itself.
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
    /// slice, under a mask of the length, and pads what it read up to the width of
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

    /// The drop-in form of a float reads the bits of its values, which is what
    /// its key maps, so it needs no bitcast at either end.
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
    /// else, and the cast widens it to the `count * stride` values the multi
    /// spans. Each array is read and written unaligned at its own offset, always
    /// exactly the `n` values it owns (design decision D4).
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

    /// What the loop moves stays outside it: the constants of the network are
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

    /// The multi form reads the values of an array and bitcasts them to their
    /// keys, the way the aligned form does: unlike the drop-in form it moves
    /// exactly the values of one array rather than a masked register of bits.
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

    /// A sort of more values than one register holds has the matrix network
    /// first and the network of `data/` for its own length second, so that
    /// the generator can keep the faster one (design decision D22).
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

    /// A sort whose values fit in one register keeps the network of `data/`
    /// and offers the bitonic sorter of the register beside it, so that the
    /// model of the feature set can keep either (design decision D22). The matrix
    /// construction proves every round it appends, which makes the bitonic
    /// sorter of 16 values a sorting network of 16 inputs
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
    /// that the two compete at the same functions and the model keeps the cheaper
    /// of them (design decision D22). It joins last, so that a tie keeps the rule.
    /// The network has 56 inputs, past the reach of a proof, so the random checks
    /// of `crates/tools/sortnet-network/tests/data_files.rs` are what show that it sorts.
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

    /// The four lengths that `data/` gained each hold a network of their own, so
    /// every sort of one of them has that network among its candidates at every
    /// feature set that reaches an instruction at 56 lanes of the type. The two
    /// 16-bit floats are the exception the rule of design decision D1 already makes:
    /// a network of a count of them that is not a power of two reaches no machine
    /// instruction, so only the padded matrix network is their candidate.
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

    /// The network of 52 inputs is the one of its length with the fewest layers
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
    /// rule keeps its file, which [`sorters`] reads as the one network of the
    /// length, and the second network joins the list last, so that a tie keeps
    /// the rule. It joins the sorts of a 64-bit type at a 512-bit register alone,
    /// where a layer of a network costs one write to a mask register.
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

    /// A sort of one register whose length is no power of two pads its bitonic
    /// sorter to the next power of two, the way the matrix network of several
    /// registers pads, because the construction takes a power of two of lanes.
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

    /// The two sizes with no network of their own get a matrix network at
    /// every feature set and for every element type: the values fill `registers`
    /// registers of `lanes` values, and the network has exactly that many
    /// inputs, so the sort pads nothing. The network of `data/` for that many
    /// inputs sorts the columns while `data/` holds one. Above its reach, the
    /// widest network of `data/` sorts them, over as many lanes as needed.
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
    /// Its columns are sorted by the 128-input network of `data/` built as a
    /// matrix of 2 lanes.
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
    /// position behind (design decision D26). They may reach a listing only with the
    /// store that writes the kept positions alone: a store of the whole array
    /// needs every position of every layer. `cargo xtask gen` makes both store
    /// forms of one selection network, so both are checked here.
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
    /// and pays for the registers, and every one of them keeps its `k` answers for a
    /// store of its own. The test reads the whole family: a shape whose network the
    /// builder of D24 cannot prove is no function at all, and that is the rule that
    /// decides which sizes the family has.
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
            // choice of design decision D23 compares their two listings and writes the
            // cheaper alone. Every other feature set holds a function of its own, and
            // its symbol names that feature set.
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
            // The largest form of a shape carries no order marker in its name and
            // the smallest form carries the word `Order` writes in a name.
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
            // parameter check are no row of it and have neither. Which feature set
            // the two forms stand at is the generator's decision, not the
            // catalog's (`Function::forms`, design decisions D17 and D21).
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
        // The sizes a type holds follow from its width, from the rows whose `k` fits
        // one of its registers, and from the registers each feature set pays for, so
        // a new row of the table adds its sizes at every feature set of the family:
        // one entry per function, which is two of them where the family answers in
        // both orders, and more where two rows hold one size or two feature sets do.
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

    /// The top-k family that answers beside its values (design decisions D24 and
    /// D18) holds one function per pair of [`TOPK_KV_PAIRS`], per register count of
    /// [`TOPK_ROWS`] and per order, at the one feature set whose instructions compare
    /// the keys and move a carried value. Each takes two arrays it only reads and
    /// hands the `k` keys of its end of the order back beside their values, so its
    /// stage-1 file names four arrays, carries the values through the op, and stores
    /// each answer once.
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
                        // smallest form names its order as a value sort does.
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
            // The family that carries values stays at the one feature set: D24
            // measured the cost of a carried value beside the keys there, and the
            // check of D24 reads one network per line of its list, which the two Arm
            // listings of one shape are not.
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
    /// of 16 lanes apiece. Each keeps its own `k`, which no row of the family table
    /// holds, so that the check runs the builder, the lowering and the binding on a
    /// count the family does not ship.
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
    /// feature set that builds its key and holds its count. AVX-512 holds all five
    /// counts; the four feature sets below it hold the three that fit their
    /// registers, because D18 measured that every pair spills from eight keys up on
    /// a machine of 16 registers. A pair the key-value drop-in sort takes holds the
    /// short counts of [`KV_SHORT_LENGTHS`] at AVX-512 beside the rest. Every key is
    /// an integer or a float the hardware cannot compare, which is the one the key
    /// map of design decision D3 turns into an integer before the apply. The catalog
    /// offers the multi form of design decision D17 and the pointer form of design
    /// decision D21 with every function of the family; which feature set builds
    /// either of them is the check of
    /// `crates/sort-functions/sortnet-mlir/tests/listings.rs`, and what either of them owes its caller is
    /// the check of `crates/sort-functions/sortnet-mlir/tests/kv_forms.rs`. Every candidate network sorts
    /// exactly the array of its function, which is what lets a carried value move
    /// with the keys of its layer and nothing else. The two orders of one pair and
    /// count share one copy of the candidate networks, which differ by their select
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
            // marks the function that sorts its keys the other way.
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

    /// The rows of [`FAMILY_ROWS`] stand in the order of [`FEATURE_SETS`] and each names
    /// the feature set it answers for, and the two measured tables of the families hold
    /// an entry for a feature set exactly when its row says the family builds there. A
    /// table keyed by another feature set than its own name says would move a count to
    /// that feature set without a word, so every key is read by name here. The row
    /// [`top_avx512`] names is checked too: the two families that stand at one feature
    /// set would otherwise move to another one.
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
    /// family, and AVX-512 holds all five. D18 measured that every pair of the family
    /// spills from eight keys up on a machine of 16 registers, so a 128- or a
    /// 256-key array of those feature sets would be slow code. The two feature sets of
    /// the 16-bit floats hold none of the family, whose keys they do not build. A pair
    /// the key-value drop-in sort takes holds its short counts at AVX-512 alone.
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
    /// at the address the key sits at, which lies beside the array the caller owns. The
    /// run of `cargo xtask gen` writes this text for every listing, so the check reads
    /// the same lines the generated file holds. The listings whose move is the tree of
    /// [`Move::Tree`] hold no gather line to read, and are read by the check below this
    /// one, which asks the same of their move.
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
                // below reads those listings instead.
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
    /// every permute descends from it: the masked words, the positions of the chunk, the
    /// index of the chunk, the permute. A permute that read the unmasked word would read
    /// at the address the key sits at, which lies beside the array the caller owns. The
    /// tree of one answer register has as its leaves the permutes of a pair of the
    /// registers of the array, so it holds half the count of the registers in permutes
    /// and one fewer of them in branches. An array that fills one register of the
    /// machine needs one permute of that register and no branch at all. The run of
    /// `cargo xtask gen` writes this text for every listing, so the check reads the same
    /// lines the generated file holds.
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
                // truncation of a pack wider than the key, and each of them reads what the
                // line before it produced. An index that read the sorted word instead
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
    /// nothing about its cost, while the tree reads a register at a time and was priced
    /// against the gather at the machine alone.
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
    /// permute of the tree names the intrinsic of the type of its own values and of the
    /// width of the register it reads, and holds one vector type for its operands and
    /// its answer.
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
    /// the page prices in fewer cycles and the gather of every cell it prices in more.
    /// The page holds 65 cells, the 60 of the pairs of the family at the machine of
    /// 512-bit registers and the 5 of `u32` keys of `u64` values, which no listing of
    /// the family stands at, and the split is 52 cells of the tree to 13 of the gather.
    ///
    /// Two cells break the plain shape of the rule, which the counts of the registers
    /// alone cannot tell apart. The gather is cheaper for `f32` keys of `u32` values at
    /// two registers and the tree at four, because the mapping of design decision D3
    /// changes what the two moves cost each other there. The descending sort of `u32`
    /// values at two registers ranks the moves the other way round from the ascending
    /// sort of the same cell, which is what the order of the sort is an argument for:
    /// `u32`+`u32` at 32 keys costs 145.25 cycles with the tree and 141.64 with the
    /// gather, where the ascending sort of the same cell costs 144.74 and 145.59.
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

    /// `packed_counts_same_way` tells whether a word of `packed` ranks its values the
    /// way an array of `key` ranks its own: of twice the width, unsigned where the key
    /// compares as unsigned and signed where it compares as signed. The pack of a pair
    /// then orders as the plain sort of the word orders its values, which is what lets
    /// the family apply the plain network (design decision D18).
    fn packed_counts_same_way(packed: Element, key: Element) -> bool {
        packed.bits() == key.bits() * 2 && packed.is_unsigned() == key.is_unsigned()
    }

    /// Every listing file the run writes is named by one listing of the catalog, and
    /// [`listing_map`] holds each of those names. A file carries the symbol of one
    /// form of one function, with the CPU feature set after it, once: the aligned
    /// form, the pointer form of design decision D21 and the multi form of design decision
    /// D17, at every feature set that builds the function. The GPU kernels answer with
    /// a PTX file instead, and no listing of them stands in the map (design decisions D11
    /// and D25).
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
                        // The name the generator words for the file of this form: the
                        // symbol of the form with the feature set after it.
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
