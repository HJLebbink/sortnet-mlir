//! Test input shared by the execution checks and the benchmarks: random values
//! from the seeded generator of `docs/design-rules.md` rule 12, the edge
//! values of each element type, and the reference sort that the generated
//! code must match. The module [`timing`] holds the timing loop of the
//! benchmarks, and the module [`data`] reads the network files of `data/` and
//! the one-line form a generated list carries. The module [`guard`] lays the
//! page guard that the memory checks of a listing stand on and the buffer that
//! holds an answer between the guards of the buffer, and [`offer`] holds
//! the code that asks a CPU feature set whether the processor runs the feature set. The
//! module [`key`] states the key that a listing compares, [`carried`] the positions
//! that a carried array holds beside the keys of the array, and [`end`] the end of the order a
//! top-k function answers at. The [`draws`] builder returns the kinds of input a
//! check runs, [`kept`] the values a top-k function owes at one end of a sort,
//! and [`keeps`] the compare that reads an answer back. The module [`columns`]
//! holds the columns of the benchmark CSV, which the program that prints a row and
//! the runner that stores one share.

use std::fmt::Debug;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::LazyLock;

pub mod carried;
pub mod columns;
pub mod data;
pub mod end;
pub mod guard;
pub mod key;
mod offer;
pub mod timing;

pub use sortnet_network::{Order, Rng, order_word};

pub use crate::end::End;
use crate::key::PaddingKey;

/// Random inputs per check and kind of draw.
pub const RANDOM_INPUTS: usize = 3_000;

/// `MAX_EXHAUSTIVE` is the greatest length for which a check sees every input of 0s and 1s.
pub const MAX_EXHAUSTIVE: usize = 16;

/// What a check or a benchmark needs to know about an element type.
pub trait Element: Copy + Debug {
    /// `zero_one` returns the value that stands for 0 or for 1.
    fn zero_one(one: bool) -> Self;
    /// `random` draws a value from the whole range.
    fn random(rng: &mut Rng) -> Self;
    /// `small` draws one of a few values, so that equal values are common.
    fn small(rng: &mut Rng) -> Self;
    /// `ordinary` draws a value that every sort orders the same way: for the
    /// floats, a whole number, never NaN and never negative zero.
    fn ordinary(rng: &mut Rng) -> Self;
    /// `edges` returns the values at the edges of the range.
    fn edges() -> Vec<Self>;
    /// `reference` sorts `values` ascending, as the generated code must:
    /// `sort_unstable` for the integers, and by `total_cmp` for the floats
    /// (design decision D3).
    fn reference(values: &mut [Self]);
    /// `same` compares two values bit for bit.
    fn same(a: Self, b: Self) -> bool;
}

/// `assert_refuses` asserts that `call` panics with a message that holds `words`.
#[track_caller]
pub fn assert_refuses(call: impl FnOnce(), words: &str) {
    let refusal = catch_unwind(AssertUnwindSafe(call)).expect_err("the function takes the call");
    let message = refusal.downcast::<String>().expect("a panic with a text");
    assert!(message.contains(words), "{message:?} without {words:?}");
}

/// `expected` returns `input` as the reference sort leaves the input in `order`:
/// ascending, or descending as the reverse of the ascending order. Every check of a sort compares
/// the result of the sort with the result of `expected`, so the descending contract has one
/// definition for every caller (design decision D3 maps the floats to a descending key).
pub fn expected<T: Element>(input: &[T], order: Order) -> Vec<T> {
    let mut sorted = input.to_vec();
    T::reference(&mut sorted);
    if let Order::Descending = order {
        sorted.reverse();
    }
    sorted
}

/// `kept` returns the `K` values that the reference sort of `values` puts at `end`, in ascending
/// order: the last `K` values for [`End::Largest`], and the first `K` values for
/// [`End::Smallest`]. Every check of a top-k function compares the answer with the result of
/// `kept`, so one definition holds for both ends.
pub fn kept<T: Element, const K: usize>(values: &[T], end: End) -> Vec<T> {
    let sorted = expected(values, Order::Ascending);
    let front = end.front(sorted.len(), K);
    sorted[front..front + K].to_vec()
}

/// `keeps` tells whether `answer` holds the values of `wanted`, the result of [`kept`]. `keeps`
/// sorts the answer first, because a top-k function writes the values in any order.
pub fn keeps<T: Element>(answer: &[T], wanted: &[T]) -> bool {
    agree(&expected(answer, Order::Ascending), wanted)
}

/// `agree` tells whether `answer` holds the values of `wanted` bit for bit, in the order of
/// `wanted`.
pub fn agree<T: Element>(answer: &[T], wanted: &[T]) -> bool {
    answer.len() == wanted.len()
        && answer
            .iter()
            .zip(wanted)
            .all(|(&there, &here)| T::same(there, here))
}

/// `edge_input` returns `length` values taken from [`Element::edges`] in order,
/// starting at `start` and stepping by `stride`, both counted around the list. A
/// stride coprime with the length of the list puts every edge value in every
/// position, so one builder serves every check of edge values.
pub fn edge_input<T: Element>(length: usize, start: usize, stride: usize) -> Vec<T> {
    let edges = T::edges();
    (0..length)
        .map(|place| edges[(start + place * stride) % edges.len()])
        .collect()
}

/// `drawn` returns `count` values drawn by `draw` from `rng`, the one seeded generator of
/// rule 12. `draw` returns one value, which is any type a check wants, so a check whose
/// input is an array passes a `draw` that returns a whole array.
pub fn drawn<T>(rng: &mut Rng, count: usize, draw: fn(&mut Rng) -> T) -> Vec<T> {
    (0..count).map(|_| draw(rng)).collect()
}

/// The offset basis of the 64-bit FNV-1a hash, the hash before any byte.
pub const FNV_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

/// `fnv1a` folds `bytes` into the 64-bit FNV-1a hash `hash` and returns the new hash. The
/// hash is written out here rather than taken from the standard library, whose hash may
/// change between Rust releases, because files of the repository keep the hash.
#[must_use]
pub fn fnv1a(hash: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(hash, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// `sorted` returns `COUNT` values drawn by `draw` from `rng` and put in the order
/// `order`, the shape of an input of the merge family. The reference sort orders the values, so
/// the code under test prepares no input of a check.
pub fn sorted<T: Element, const COUNT: usize>(
    rng: &mut Rng,
    order: Order,
    draw: fn(&mut Rng) -> T,
) -> [T; COUNT] {
    expected(&drawn(rng, COUNT, draw), order)
        .try_into()
        .expect("the draw holds the count of values it was asked for")
}

/// `zero_one` returns an array of 0s and 1s of `T`: bit `at` of `bits` decides
/// whether position `at` holds the one value or the zero value.
pub fn zero_one<T: Element, const N: usize>(bits: u128) -> [T; N] {
    std::array::from_fn(|at| T::zero_one(bits >> at & 1 == 1))
}

/// `shapes` returns every shape that a slice of `length` values arrives in at a sort of any
/// length, each with a name: random values, values that are no NaN and not `-0.0`, a few distinct
/// values, two distinct values without and with one other value, one value, values in order and in
/// reverse order, an organ pipe, and the edge values of the type.
pub fn shapes<T: Element>(rng: &mut Rng, length: usize) -> Vec<(&'static str, Vec<T>)> {
    let one = T::random(rng);
    let ordered = expected(&drawn(rng, length, T::random), Order::Ascending);
    let organ = (0..length).map(|place| ordered[place.min(length - 1 - place)]);
    let pair = [T::ordinary(rng), T::ordinary(rng)];
    let two: Vec<T> = (0..length).map(|_| *rng.pick(&pair)).collect();
    let mut third = two.clone();
    if length > 0 {
        third[rng.next_u64() as usize % length] = T::ordinary(rng);
    }
    vec![
        ("random", drawn(rng, length, T::random)),
        ("ordinary", drawn(rng, length, T::ordinary)),
        ("two distinct", two),
        ("two distinct and one other", third),
        ("few distinct", drawn(rng, length, T::small)),
        ("equal", vec![one; length]),
        ("organ pipe", organ.collect()),
        ("reversed", expected(&ordered, Order::Descending)),
        ("ordered", ordered),
        ("edge", edge_input(length, 1, 7)),
    ]
}

/// `misleading_shapes` returns the inputs of `length` values whose first look misleads a sort,
/// each with a name. The value that sorts first or last is what a masked read fills a lane
/// behind the count with ([`PaddingKey`]), so copies of that value stand everywhere and at every
/// other place. One value stands out of order, or beside copies of one value, at the front, in
/// the middle or at the back, so a read that ends too early takes the slice for ordered or for
/// one value. The last shape holds both ends beside the copies, so no sample of the slice shows
/// either end.
pub fn misleading_shapes<T: PaddingKey>(
    rng: &mut Rng,
    length: usize,
) -> Vec<(&'static str, Vec<T>)> {
    let [last, first] = [Order::Ascending, Order::Descending].map(T::behind);
    let mut shapes = Vec::new();
    for limit in [first, last] {
        shapes.push(("only the limit", vec![limit; length]));
        let mut values = drawn(rng, length, T::random);
        values
            .iter_mut()
            .step_by(2)
            .for_each(|value| *value = limit);
        shapes.push(("the limit at every other place", values));
    }
    if length < 3 {
        return shapes;
    }
    let ordered = expected(&drawn(rng, length, T::random), Order::Ascending);
    for turn in [1, length - 1] {
        let mut values = ordered.clone();
        values.rotate_left(turn);
        shapes.push(("one value at the other end", values));
    }
    let mut swapped = ordered;
    swapped.swap(length / 2 - 1, length / 2);
    shapes.push(("two middle values swapped", swapped));
    for place in [0, length / 2, length - 1] {
        let mut values = vec![last; length];
        values[place] = first;
        shapes.push(("the first value beside copies of the last", values));
        let mut values = vec![T::ordinary(rng); length];
        (values[length - 1 - place], values[place]) = (last, first);
        shapes.push(("both ends beside copies", values));
    }
    shapes
}

/// `Shapes` names the kinds of input that a check adds to the kinds of every check. Every check
/// runs one value that fills the array, an input in order, the reverse order, and random input.
/// Half of the random input is drawn from a few values, so equal values are common.
pub struct Shapes {
    /// The edge values of the type, rotated through the array and spread over the array.
    pub edges: bool,
    /// The end of the order and the count of answers whose values the sorted input
    /// carries at the front, with the rest of the sorted array behind the answers. `None`
    /// runs no such input.
    pub kept_in_front: Option<(End, usize)>,
    /// Every input of 0s and 1s up to the length [`MAX_EXHAUSTIVE`], and random inputs of 0s
    /// and 1s above that length, as in the checks of a plain sort
    /// (`crates/sort-functions/sortnet-mlir/tests/execution.rs`).
    pub zero_one: bool,
}

/// One input a check runs. `V` is a list of values, or an array of the length the function
/// takes.
pub struct Draw<V> {
    /// The values the function reads.
    pub values: V,
    /// What the input looks like, for the message of an assertion.
    pub kind: &'static str,
    /// Whether every value is a 0 or a 1.
    pub zero_one: bool,
}

/// One input of a check of the key-value or top-k family, as an array of the length
/// the function takes.
pub type Input<T, const N: usize> = Draw<[T; N]>;

/// `draws` returns every input that [`each_draw`] hands over, for a check whose functions take
/// one list of values.
pub fn draws<T: Element>(
    rng: &mut Rng,
    count: usize,
    random: usize,
    shapes: &Shapes,
) -> Vec<Draw<Vec<T>>> {
    let mut draws = Vec::new();
    each_draw(rng, count, random, shapes, |draw| draws.push(draw));
    draws
}

/// `each_draw` hands `each` every input that a check runs on `count` values, drawn by `rng`, in
/// the order of the check. `random` is the count of inputs of each random kind: the array form of
/// a family names [`RANDOM_INPUTS`], and a form whose one input already holds a whole multi names
/// a smaller count, as the pointer form and the multi form of the top-k family do. [`inputs`]
/// builds the same inputs for a caller whose function takes one array.
pub fn each_draw<T: Element>(
    rng: &mut Rng,
    count: usize,
    random: usize,
    shapes: &Shapes,
    mut each: impl FnMut(Draw<Vec<T>>),
) {
    let mut add = |kind: &'static str, values: Vec<T>| {
        let zero_one = kind.ends_with("0 and 1");
        each(Draw {
            values,
            kind,
            zero_one,
        });
    };
    if shapes.edges {
        for start in 0..T::edges().len() {
            add("rotated edge", edge_input(count, start, 1));
            add("spread edge", edge_input(count, start, 7));
        }
    }
    // One value of the type fills the array. A repeated value has to reach the answer as often as
    // the reference sort keeps the value, and no compare of two equal keys may move a carried
    // value away from the key that entered beside the value.
    for value in T::edges() {
        add("all equal", vec![value; count]);
    }
    let sorted = expected(&drawn(rng, count, T::ordinary), Order::Ascending);
    add("sorted", sorted.clone());
    add("reversed", sorted.iter().rev().copied().collect());
    // The kept answers stand at the front of the array, and the other values behind the answers.
    // A network that reads only the kept registers gives a wrong answer.
    if let Some((end, kept)) = shapes.kept_in_front {
        let (front, behind) = end.split(&sorted, kept);
        add(
            "the answers in the first register",
            [front, behind].concat(),
        );
    }
    for _ in 0..random {
        add("random", drawn(rng, count, T::random));
        add("small random", drawn(rng, count, T::small));
    }
    if shapes.zero_one && count <= MAX_EXHAUSTIVE {
        for bits in 0..1_u64 << count {
            let values = (0..count).map(|at| T::zero_one(bits >> at & 1 == 1));
            add("0 and 1", values.collect());
        }
    } else if shapes.zero_one {
        let count = count as u64;
        for _ in 0..random {
            let threshold = rng.next_u64() % (count + 1);
            let values = (0..count).map(|_| T::zero_one(rng.next_u64() % count < threshold));
            add("random 0 and 1", values.collect());
        }
    }
}

/// `inputs` returns every input a check runs on an array of `N` values, drawn by
/// `rng`, in the order the checks run the inputs. See [`draws`] for the kinds.
pub fn inputs<T: Element, const N: usize>(
    rng: &mut Rng,
    random: usize,
    shapes: &Shapes,
) -> Vec<Input<T, N>> {
    draws(rng, N, random, shapes)
        .into_iter()
        .map(|draw| Draw {
            values: draw.values.try_into().expect("the draw holds the array"),
            kind: draw.kind,
            zero_one: draw.zero_one,
        })
        .collect()
}

macro_rules! integer_element {
    ($($ty:ty),*) => {$(
        impl Element for $ty {
            fn zero_one(one: bool) -> Self {
                <$ty>::from(one)
            }
            fn random(rng: &mut Rng) -> Self {
                rng.next_u64() as $ty
            }
            fn small(rng: &mut Rng) -> Self {
                // Values from -4 to 3. For the unsigned types the negative ones wrap
                // to the top of the range, which is still only 8 values.
                ((rng.next_u64() % 8) as i64 - 4) as $ty
            }
            fn ordinary(rng: &mut Rng) -> Self {
                Self::random(rng)
            }
            fn edges() -> Vec<Self> {
                vec![<$ty>::MIN, <$ty>::MAX, 0, 1, <$ty>::MAX - 1, <$ty>::MIN.wrapping_add(1)]
            }
            fn reference(values: &mut [Self]) {
                values.sort_unstable();
            }
            fn same(a: Self, b: Self) -> bool {
                a == b
            }
        }
    )*};
}
integer_element!(i8, i16, i32, i64, isize, u8, u16, u32, u64, usize);

macro_rules! float_element {
    ($ty:ty, $bits:ty, $quiet:expr) => {
        impl Element for $ty {
            fn zero_one(one: bool) -> Self {
                if one { 1.0 } else { 0.0 }
            }
            fn random(rng: &mut Rng) -> Self {
                // Every bit pattern, so NaNs and infinities occur too.
                <$ty>::from_bits(rng.next_u64() as $bits)
            }
            fn small(rng: &mut Rng) -> Self {
                static EDGES: LazyLock<Vec<$ty>> = LazyLock::new(<$ty>::edges);
                EDGES[(rng.next_u64() % EDGES.len() as u64) as usize]
            }
            fn ordinary(rng: &mut Rng) -> Self {
                // A whole number converts to NaN never, and 0 converts to
                // positive zero.
                (rng.next_u64() as i32) as $ty
            }
            fn edges() -> Vec<Self> {
                let quiet: $bits = $quiet;
                vec![
                    <$ty>::NAN,
                    -<$ty>::NAN,
                    <$ty>::from_bits(quiet | 1),
                    -<$ty>::from_bits(quiet | 1),
                    <$ty>::from_bits(<$ty>::INFINITY.to_bits() | 1),
                    <$ty>::INFINITY,
                    <$ty>::NEG_INFINITY,
                    <$ty>::MAX,
                    <$ty>::MIN,
                    <$ty>::MIN_POSITIVE,
                    <$ty>::from_bits(1),
                    -<$ty>::from_bits(1),
                    0.0,
                    -0.0,
                    1.0,
                    -1.0,
                ]
            }
            fn reference(values: &mut [Self]) {
                values.sort_unstable_by(<$ty>::total_cmp);
            }
            fn same(a: Self, b: Self) -> bool {
                a.to_bits() == b.to_bits()
            }
        }
    };
}
float_element!(f32, u32, 0x7FC0_0000);
float_element!(f64, u64, 0x7FF8_0000_0000_0000);

/// `N64` takes the draws of `f64` without the values that `N64` leaves out.
impl Element for sortnet_mlir_core::N64 {
    fn zero_one(one: bool) -> Self {
        Self::new(f64::zero_one(one)).expect("a number")
    }
    fn random(rng: &mut Rng) -> Self {
        std::iter::repeat_with(|| Self::new(f64::random(rng)))
            .flatten()
            .next()
            .expect("a number")
    }
    fn small(rng: &mut Rng) -> Self {
        std::iter::repeat_with(|| Self::new(f64::small(rng)))
            .flatten()
            .next()
            .expect("a number")
    }
    fn ordinary(rng: &mut Rng) -> Self {
        Self::new(f64::ordinary(rng)).expect("a number")
    }
    fn edges() -> Vec<Self> {
        f64::edges().into_iter().filter_map(Self::new).collect()
    }
    fn reference(values: &mut [Self]) {
        values.sort_unstable();
    }
    fn same(a: Self, b: Self) -> bool {
        f64::same(a.get(), b.get())
    }
}

/// The two 16-bit floats of `sortnet-mlir-core`, which a listing compares with
/// the hardware minimum and maximum of their own type (design decision D3). Their
/// `Ord` is the total order of IEEE 754, the order the keys of the other floats
/// give, so the reference sort is the plain one.
///
/// The two draws keep NaN and negative zero out of the input. `vminph`, `vmaxph`
/// and the two `bf16` instructions of the same family answer a compare of a NaN
/// with the *other* operand, and a compare of the two zeros with either zero, so a
/// listing promises nothing for a NaN and for a negative zero. A listing over integer
/// keys, as the other floats have, orders both. No `bf16` listing has run on hardware.
macro_rules! half_float_element {
    ($ty:ty) => {
        impl Element for $ty {
            fn zero_one(one: bool) -> Self {
                if one { <$ty>::ONE } else { <$ty>::ZERO }
            }
            fn random(rng: &mut Rng) -> Self {
                // Every bit pattern of a number, so that infinities and
                // subnormals occur too.
                loop {
                    let value = <$ty>::from_bits(rng.next_u64() as u16);
                    if !value.is_nan() && value.to_bits() & 0x7F_FF != 0 {
                        return value;
                    }
                }
            }
            fn small(rng: &mut Rng) -> Self {
                static EDGES: LazyLock<Vec<$ty>> = LazyLock::new(<$ty>::edges);
                EDGES[(rng.next_u64() % EDGES.len() as u64) as usize]
            }
            fn ordinary(rng: &mut Rng) -> Self {
                // A whole number between -128 and 128. Both formats write every such
                // number exactly, so the draw never turns into a NaN, and 0 stays
                // positive zero.
                let whole = (rng.next_u64() % 257) as i32 - 128;
                <$ty>::from_f32(whole as f32)
            }
            fn edges() -> Vec<Self> {
                // `value` with the sign bit set, for a value of every kind.
                let negative = |value: $ty| <$ty>::from_bits(value.to_bits() | 0x8000);
                vec![
                    <$ty>::INFINITY,
                    <$ty>::NEG_INFINITY,
                    <$ty>::MAX,
                    <$ty>::MIN,
                    <$ty>::MIN_POSITIVE,
                    <$ty>::SMALLEST_SUBNORMAL,
                    negative(<$ty>::SMALLEST_SUBNORMAL),
                    <$ty>::ZERO,
                    <$ty>::ONE,
                    negative(<$ty>::ONE),
                ]
            }
            fn reference(values: &mut [Self]) {
                values.sort_unstable();
            }
            fn same(a: Self, b: Self) -> bool {
                a.to_bits() == b.to_bits()
            }
        }
    };
}
half_float_element!(sortnet_mlir_core::F16);
half_float_element!(sortnet_mlir_core::BF16);
