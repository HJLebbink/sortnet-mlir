//! The two extra forms of the key-value family of design decision D18 sort the storage
//! of the caller. The pointer form (`_ptr`, design decision D21) takes the first place
//! of the two slices of one pair and the length of the pair; the multi form (design
//! decision D17)
//! takes the first array of each kind, a count, and the distance from one array to the
//! next in values of the array.
//!
//! Both forms must keep what the array form keeps, and the checks ask the three
//! questions of `crates/sort-functions/sortnet-mlir/tests/kv.rs` of each form: the keys
//! come out as
//! the reference sort of the order leaves the keys, every position of the carried array
//! answers once, and the key at a position entered beside the position that the carried
//! vector holds at the position. Each array enters as an argsort, holding the positions
//! that
//! the kind of value of the array counts, so the answer names the source of every sorted
//! key.
//!
//! Each form adds what the array form has no need to answer for, and the checks press on
//! the addition of the form.
//!
//! - The pointer form moves only what the caller owns. The mask of the form reaches the
//!   first
//!   `length` places of either slice, so a place past the first `length` places keeps the
//!   value that the caller
//!   left there. The read fills every lane behind the first `length` places with the key
//!   that sorts last,
//!   beside a carried value that nothing reads back, which sends the lanes to the far end
//!   of the sorted register. A pair of the caller whose key equals the key of the filled
//!   lanes
//!   cannot be told apart from a filled lane, so the carried value of the pair can come out
//!   as the
//!   value that a filled lane holds. Every other pair keeps the carried value of the pair
//!   beside the key of the pair,
//!   and the keys come out as the reference sort leaves the keys whatever the pair holds
//!   (`holds_the_pairs_of_a_pointer_form`). One test walks every length from 0 to 256
//!   for one pair of each key width, always through the masked listing of the smallest
//!   size that holds the length, which is how the drop-in sort picks a listing
//!   (`crates/sort-functions/sortnet-mlir/src/dropin.rs`). Another test lays the two slices
//!   against a page that the
//!   OS never committed, so a read beside the pair stops the run instead of passing
//!   quietly (`crates/sort-functions/sortnet-mlir/tests/multi_guard.rs`).
//! - The multi form walks arrays of two kinds at once, and a key and the carried value of
//!   the
//!   key need not be of equal width, so the two strides are separate. Every method of the
//!   multi form is therefore run over a multi whose two strides differ: that is where a
//!   form that gave both arrays one stride loses every pair after the first.
//!
//! The last two tests are the deliberate wrongness of the two forms, the way the array
//! form asks that a carried move deciding each position of a pair alone fails the check of
//! the
//! position. One test moves the pairs the way a pointer form that stored the whole register
//! of
//! the listing of the pointer form would; the other test places the arrays the way a multi
//! form that gave both
//! arrays one stride would. Neither test passes the check of the form of the test.
//!
//! Both forms stand at the AVX-512 feature set alone, where the masked move of the
//! pointer form exists and where the family has the widest arrays of the family (design
//! decisions D17 and D21), so the file builds nothing for the Arm feature sets.

#![cfg(not(sortnet_asm_arm))]

use sortnet_mlir::{Aligned, Avx512};
use sortnet_testkit::carried::{holds_the_pairs, indices, places};
use sortnet_testkit::guard::first_moved;
use sortnet_testkit::key::PaddingKey;
use sortnet_testkit::timing::SEED;
use sortnet_testkit::{Element, Order, Rng, Shapes, draws, expected};

/// The count of arrays of every multi input. Three keeps the case where the masked
/// listing still sorts the arrays before the last array, which the method of the form hands
/// to the
/// array form on a copy.
const COUNTS: [usize; 2] = [1, 3];
/// Random inputs per function and kind of draw. One input of the forms already holds the
/// whole multi of [`COUNTS[1]`] arrays, where the array form holds a single array, so the
/// run of the two extra forms budgets the run of the two forms alone, as the pointer and
/// multi forms of the top-k family do.
const MULTI_INPUTS: usize = 40;
/// The kinds of input that the checks run. The equal keys of the input where one key
/// fills the array are where a carried value parts from the key of the value.
const SHAPES: Shapes = Shapes {
    edges: false,
    kept_in_front: None,
    zero_one: false,
};
/// The longest array of the key-value family, and so the longest pair the pointer form
/// of design decision D21 sorts.
const LONGEST: usize = 256;

/// The pointer form of one function: the form sorts the pairs that the form is handed,
/// however many
/// pairs stand inside one register of the size that the function is built for.
type Pointer<K, C> = Box<dyn Fn(&mut [K], &mut [C])>;

/// A multi form of one function over `count` whole arrays of `N` pairs, each array
/// given as one element of a slice.
type Multi<K, C, const N: usize> = Box<dyn Fn(&mut [[K; N]], &mut [[C; N]])>;

/// The multi form over one aligned object per array, which is what the array listing
/// demands of a single array too.
type AlignedMulti<K, C, const N: usize> =
    Box<dyn Fn(&mut [Aligned<[K; N]>], &mut [Aligned<[C; N]>])>;

/// The multi form over two slices that step by a stride of the slice's own, so that the room
/// after the last key of the last array is not also the room after the last carried
/// value of the last array.
type Strided<K, C> = Box<dyn Fn(&mut [K], &mut [C], usize, usize)>;

/// The four methods of one key-value function, all under the AVX-512 token of design
/// decision D6. The
/// types arrive through the closures, which are the generated methods of the function.
struct Forms<K, C, const N: usize> {
    pointer: Pointer<K, C>,
    back_to_back: Multi<K, C, N>,
    aligned: AlignedMulti<K, C, N>,
    strided: Strided<K, C>,
}

/// `PaddingCarried` is a carried type of the pointer form, and the value that the masked
/// read of the form
/// puts into every lane behind the count. The key beside such a lane sorts last, so no
/// move reads the value back, and any value of the type would do. The read fills the
/// all-ones pattern of the type, which is the greatest value for every carried type of
/// the family.
trait PaddingCarried: Element {
    /// `behind` returns the carried value of a lane behind the count.
    fn behind() -> Self;
}

/// `carried_padding` gives each carried type of the family the value of a lane behind
/// the count. Every carried type counts the places of the array beside which the carried
/// type is carried, so
/// every carried type is unsigned, and the all-ones pattern of the type is the greatest
/// value of the type.
macro_rules! carried_padding {
    ($($ty:ty),* $(,)?) => {$(
        impl PaddingCarried for $ty {
            fn behind() -> Self {
                Self::MAX
            }
        }
    )*};
}
carried_padding!(u8, u16, u32, u64);

/// `holds_the_pairs_of_a_pointer_form` tells whether one pair that the pointer form
/// sorted keeps the promise of the form, which is the promise of design decision D18 less
/// the pairs that
/// a masked read cannot keep. The keys are what the reference sort of `order` leaves,
/// whatever the pair holds. A pair whose key differs from the key of the lanes behind
/// the count keeps the carried value of the pair: the place of the answer holds the value
/// that
/// entered beside the key that the place holds, and no two places answer with equal pairs.
/// A pair
/// whose key equals the key of the filled lanes shares every bit with a lane that the read
/// filled, so the carried value of the pair can come out as the value such a lane holds,
/// and only there. `lanes` is the
/// width of the register that the listing sorts, so `lanes` minus the count of pairs is
/// how
/// many lanes the read filled.
fn holds_the_pairs_of_a_pointer_form<K, C>(
    keys_in: &[K],
    keys_out: &[K],
    carried: &[C],
    order: Order,
    lanes: usize,
) -> bool
where
    K: Element + PaddingKey,
    C: Element + TryFrom<usize> + PaddingCarried,
{
    let length = keys_in.len();
    if keys_out.len() != length || carried.len() != length {
        return false;
    }
    let wanted = expected(keys_in, order);
    if !keys_out
        .iter()
        .zip(&wanted)
        .all(|(&there, &here)| K::same(there, here))
    {
        return false;
    }
    let padding = K::behind(order);
    let filled_value = C::behind();
    // Every filled lane entered the network as one pair, the padding key beside the
    // value that nothing reads back. Each filled lane can end the sort in the place of one
    // pair
    // of the caller, and the only pair that a filled lane cannot be told apart from is one
    // whose key
    // equals the padding key.
    let mut filled = lanes - length;
    let sources = places::<C>(length);
    let mut answered = vec![false; length];
    for (&key, &place) in keys_out.iter().zip(carried) {
        // A place takes the pair of a caller that has answered for nothing else first,
        // and only then a pair that the read filled, because the two can hold one value.
        let own_pair = sources
            .iter()
            .position(|&here| C::same(here, place))
            .filter(|&from| !answered[from] && K::same(keys_in[from], key));
        if let Some(from) = own_pair {
            answered[from] = true;
        } else if K::same(key, padding) && C::same(place, filled_value) && filled > 0 {
            filled -= 1;
        } else {
            return false;
        }
    }
    true
}

/// `untouched` tells whether the places of `after` past the first `owned` still hold
/// what `before` held at the places. The pointer form moves exactly the pairs of the
/// caller, so
/// what the caller owns beside the pairs stays where the caller left the places.
fn untouched<T: Element>(before: &[T], after: &[T], owned: usize) -> bool {
    let block = 0..owned;
    first_moved(before, after, std::slice::from_ref(&block)).is_none()
}

/// `sources` returns, for every value of `sorted`, the place of `keys` that the value came
/// from,
/// taking the first place that still holds the value and has answered for nothing
/// else. The two wrong versions below need the reference answer; a listing works out the
/// answer of the listing.
fn sources<K: Element>(keys: &[K], sorted: &[K]) -> Vec<usize> {
    let mut answered = vec![false; keys.len()];
    let mut out = Vec::with_capacity(sorted.len());
    'each: for &want in sorted {
        for (at, &here) in keys.iter().enumerate() {
            if !answered[at] && K::same(here, want) {
                answered[at] = true;
                out.push(at);
                continue 'each;
            }
        }
        panic!("the sorted array holds a key the input does not");
    }
    out
}

/// One input of a check: `COUNTS[1]` arrays of keys of one length, and the kind of keys
/// that the arrays hold for the message of an assertion.
struct Input<K, const N: usize> {
    /// The arrays of keys.
    keys: Vec<[K; N]>,
    /// What the input looks like, for the message of an assertion.
    kind: &'static str,
}

/// `chunked` groups the values of one draw into arrays of `N`.
fn chunked<K: Element, const N: usize>(values: &[K]) -> Vec<[K; N]> {
    values
        .chunks(N)
        .map(|chunk| chunk.try_into().expect("a multi array holds the length"))
        .collect()
}

/// `inputs` returns every kind of input that one function of the family sees. The kinds
/// are the kinds of the checks of the array form, listed in
/// `crates/sort-functions/sortnet-mlir/tests/kv.rs`.
/// Equal keys are among the kinds, because equal keys are where a carried value parts
/// from the key of the value. One input holds the whole multi, so every array of a
/// `COUNTS[1]` stands in one draw, and the shortest count of the run reads the arrays that
/// the draw begins with.
fn inputs<K: Element, const N: usize>(rng: &mut Rng, name: &str) -> Vec<Input<K, N>> {
    draws(rng, N * COUNTS[1], MULTI_INPUTS, name, &SHAPES)
        .into_iter()
        .map(|draw| Input {
            keys: chunked(&draw.values),
            kind: draw.kind,
        })
        .collect()
}

/// `check` asks the promise of design decision D18 of one multi once a form has sorted the
/// multi
/// in place, naming the form and the kind of input that the form sorted.
fn check<K, C, const N: usize>(
    name: &str,
    form: &str,
    order: Order,
    input: &Input<K, N>,
    keys_out: &[[K; N]],
    carried_out: &[[C; N]],
) where
    K: Element,
    C: Element + TryFrom<usize>,
{
    for (index, (keys_in, (keys, carried))) in input
        .keys
        .iter()
        .zip(keys_out.iter().zip(carried_out))
        .enumerate()
    {
        assert!(
            holds_the_pairs(keys_in, keys, carried, order),
            "{name} at AVX-512 does not keep every carried value beside its own key with \
             the {form} form on the {} input of {index} arrays (seed {SEED:#X})",
            input.kind,
        );
    }
}

/// `run` checks the four methods of one function on every kind of input, in `order`.
fn run<K, C, const N: usize>(name: &str, order: Order, forms: &Forms<K, C, N>)
where
    K: Element + PaddingKey,
    C: Element + TryFrom<usize> + PaddingCarried,
{
    let mut rng = Rng::new(SEED);
    for input in inputs::<K, N>(&mut rng, name) {
        for &count in &COUNTS {
            let keys = &input.keys[..count];
            let want = Input {
                keys: keys.to_vec(),
                kind: input.kind,
            };

            // Forms one after another, and the aligned form over one multi.
            let mut arrays = keys.to_vec();
            let mut carried: Vec<[C; N]> = (0..count).map(|_| indices::<C, N>()).collect();
            (forms.back_to_back)(&mut arrays, &mut carried);
            check(name, "back-to-back", order, &want, &arrays, &carried);

            let mut arrays = keys.to_vec();
            let mut carried: Vec<[C; N]> = (0..count).map(|_| indices::<C, N>()).collect();
            let mut aligned_keys: Vec<Aligned<[K; N]>> =
                arrays.iter().map(|array| Aligned(*array)).collect();
            let mut aligned_carried: Vec<Aligned<[C; N]>> =
                carried.iter().map(|array| Aligned(*array)).collect();
            (forms.aligned)(&mut aligned_keys, &mut aligned_carried);
            for (index, array) in aligned_keys.iter().enumerate() {
                arrays[index] = array.0;
            }
            for (index, array) in aligned_carried.iter().enumerate() {
                carried[index] = array.0;
            }
            check(name, "aligned", order, &want, &arrays, &carried);

            // The strided form, over a multi whose two strides differ, so the arrays of
            // one kind stand nowhere that the arrays of the other kind stand. Here the
            // a multi form that
            // gave both arrays one stride loses every pair after the first.
            let (stride, carried_stride) = (N + 5, N + 11);
            let zero = C::try_from(0usize).ok().expect("zero counts");
            let mut flat_keys = vec![keys[0][0]; (count - 1) * stride + N];
            let mut flat_carried = vec![zero; (count - 1) * carried_stride + N];
            for (index, array) in keys.iter().enumerate() {
                flat_keys[index * stride..index * stride + N].copy_from_slice(array);
                flat_carried[index * carried_stride..index * carried_stride + N]
                    .copy_from_slice(&indices::<C, N>());
            }
            (forms.strided)(&mut flat_keys, &mut flat_carried, stride, carried_stride);
            let mut arrays: Vec<[K; N]> = Vec::new();
            for index in 0..count {
                let mut array = [keys[0][0]; N];
                array.copy_from_slice(&flat_keys[index * stride..index * stride + N]);
                arrays.push(array);
            }
            let mut carried: Vec<[C; N]> = Vec::new();
            for index in 0..count {
                let mut array = [zero; N];
                array.copy_from_slice(
                    &flat_carried[index * carried_stride..index * carried_stride + N],
                );
                carried.push(array);
            }
            check(name, "strided", order, &want, &arrays, &carried);

            // The pointer form over the first array, at the length of the listing and at
            // lengths short enough to leave places that the caller owns behind the mask. The
            // listing sorts the first `length` pairs of each slice and nothing beside the
            // first `length` pairs.
            let keys_in = keys[0];
            let carried_in: [C; N] = indices::<C, N>();
            for length in [N, N - 1, N / 2, 1, 0] {
                let mut keys = keys_in;
                let mut carried = carried_in;
                (forms.pointer)(&mut keys[..length], &mut carried[..length]);
                // The lanes behind the count enter the network as the pair of the key
                // that sorts last beside a value that nothing reads back, so a pair of the
                // caller at that key is the single pair that the listing cannot keep whole.
                // Every
                // other pair keeps the value of the pair beside the key of the pair, and the
                // keys come
                // out as the reference sort leaves the keys whatever the pair holds
                // (`holds_the_pairs_of_a_pointer_form`).
                assert!(
                    holds_the_pairs_of_a_pointer_form(
                        &keys_in[..length],
                        &keys[..length],
                        &carried[..length],
                        order,
                        N,
                    ),
                    "{name} at AVX-512 does not keep every carried value beside its own \
                     key with the pointer form of {length} pairs on the {} input of the \
                     first array (seed {SEED:#X})",
                    input.kind,
                );
                assert!(
                    untouched(&keys_in, &keys, length) && untouched(&carried_in, &carried, length),
                    "{name} at AVX-512 moved a place past the {length} pairs its caller \
                     owns on the {} input with the pointer form (seed {SEED:#X})",
                    input.kind,
                );
            }
        }
    }
}

/// `forms_of` returns the four methods of one function of the family, and leaves the
/// test when the processor of the run has no AVX-512 token to ask the methods of.
macro_rules! forms_of {
    ($ptr:ident, $back:ident, $aligned:ident, $strided:ident) => {{
        sortnet_testkit::with_token!(
            Avx512 as "AVX-512",
            report "stands untested here" for stringify!($ptr),
            otherwise { return },
            |token| {
                Forms {
                    pointer: Box::new(move |keys, carried| token.$ptr(keys, carried)),
                    back_to_back: Box::new(move |keys, carried| token.$back(keys, carried)),
                    aligned: Box::new(move |keys, carried| token.$aligned(keys, carried)),
                    strided: Box::new(move |keys, carried, stride, carried_stride| {
                        token.$strided(keys, carried, stride, carried_stride)
                    }),
                }
            }
        )
    }};
}

/// `kv_form_functions!` makes one test per generated key-value function of design decision
/// D18 whose two extra forms the run builds. The line names the pointer method and the
/// three multi methods, the two element types, the length of each array, and the order
/// (`xtask/src/bindings/lists.rs`). The test runs the four methods of that function over every
/// kind of input the family sees.
macro_rules! kv_form_functions {
    ($($ptr:ident, $back:ident, $aligned:ident, $strided:ident, $key:ty, $carried:ty,
      $n:literal, $order:ident;)*) => {$(
        #[test]
        fn $ptr() {
            let forms = forms_of!($ptr, $back, $aligned, $strided);
            run::<$key, $carried, $n>(
                concat!(stringify!($ptr), " of ", stringify!($key)),
                Order::$order,
                &forms,
            );
        }
    )*};
}

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/kv_form_functions.rs"
));

// The length sweep of the pointer form.

/// One masked listing of a pair: the longest pair that the listing sorts, and the method
/// that sorts a pair of slices with the listing.
type Bucket<K, C> = (usize, Box<dyn Fn(&mut [K], &mut [C])>);

/// `buckets_of` returns the masked listings of one pair and order, shortest first, so
/// that `sweep` always picks the smallest size that holds a length.
macro_rules! buckets_of {
    ($($size:literal : $method:ident),* $(,)?) => {{
        let token = Avx512::detect().expect("the sweep needs the AVX-512 token");
        let mut out: Vec<Bucket<_, _>> = Vec::new();
        $(
            out.push((
                $size,
                Box::new(move |keys, carried| token.$method(keys, carried)),
            ));
        )*
        out
    }};
}

/// The keys that one pair of the sweep holds. A pair whose key equals the key of the lanes
/// behind the count is the single pair whose carried value can part from the key of the
/// value, so the
/// sweep draws the key on purpose and not only when a draw happens to give the key.
#[derive(Clone, Copy)]
enum Keys {
    /// Every key drawn from the whole range of the type.
    Any,
    /// The key of the lanes behind the count at every other place, and an edge value of
    /// the type between the places, so that a filled lane stands beside a pair that only
    /// just
    /// stops short of the key of the filled lanes.
    AtTheEnd,
    /// The key of the lanes behind the count in every place.
    All,
}

/// The kinds of keys that [`sweep`] lays in a pair, in the order that the sweep lays the
/// kinds.
const KEY_KINDS: [Keys; 3] = [Keys::Any, Keys::AtTheEnd, Keys::All];

impl Keys {
    /// `word` names the kind of keys in the message of an assertion.
    fn word(self) -> &'static str {
        match self {
            Keys::Any => "random",
            Keys::AtTheEnd => "the key behind the count beside the edge values",
            Keys::All => "the key behind the count",
        }
    }

    /// `key` returns the key of place `at` of the pair, drawing what the kind leaves open
    /// from `rng`, the single seeded generator of rule 12.
    fn key<K: Element + PaddingKey>(self, rng: &mut Rng, at: usize, order: Order) -> K {
        match self {
            Keys::Any => K::random(rng),
            Keys::All => K::behind(order),
            Keys::AtTheEnd => {
                if at.is_multiple_of(2) {
                    K::behind(order)
                } else {
                    let edges = K::edges();
                    edges[at % edges.len()]
                }
            }
        }
    }
}

/// `sweep` sorts every length from 0 to [`LONGEST`] with the masked listing of the
/// smallest size that holds the length, and asks that the keys come out as the reference
/// sort leaves the keys, that every pair whose key differs from the key of the lanes behind
/// the count kept the carried value of the pair, and that no place past the pairs of the
/// caller moved. The caller owns `length` pairs at the front of an array of `LONGEST`,
/// which is how a caller of the pointer form reaches a listing of the next size up.
fn sweep<K, C>(name: &str, order: Order, buckets: &[Bucket<K, C>])
where
    K: Element + PaddingKey,
    C: Element + TryFrom<usize> + PaddingCarried,
{
    let mut rng = Rng::new(SEED);
    for length in 0..=LONGEST {
        let (size, sort) = buckets
            .iter()
            .find(|(size, _)| *size >= length)
            .unwrap_or_else(|| {
                panic!("{name}: no masked listing of the family holds {length} pairs")
            });
        let size = *size;
        // The places past the pairs of the caller belong to the caller and hold anything:
        // the masked move of the pointer form may not touch a place past the pairs. Only
        // the first `length` of each array is the pair that the caller handed over, and
        // the carried array of the pair holds the places of the pair, so the answer names
        // the source of every key.
        let caller_keys: Vec<K> = (0..LONGEST).map(|_| K::random(&mut rng)).collect();
        let caller_carried: Vec<C> = (0..LONGEST).map(|_| C::random(&mut rng)).collect();
        let pair_carried: Vec<C> = places(length);
        for kind in KEY_KINDS {
            let pair_keys: Vec<K> = (0..length)
                .map(|at| kind.key(&mut rng, at, order))
                .collect();
            let mut keys = caller_keys.clone();
            keys[..length].copy_from_slice(&pair_keys);
            let mut carried = caller_carried.clone();
            carried[..length].copy_from_slice(&pair_carried);
            let (keys_before, carried_before) = (keys.clone(), carried.clone());
            sort(&mut keys[..length], &mut carried[..length]);
            assert!(
                holds_the_pairs_of_a_pointer_form(
                    &keys_before[..length],
                    &keys[..length],
                    &carried[..length],
                    order,
                    size,
                ),
                "{name}: the pointer form of {length} pairs, the masked listing of {size}, \
                 does not keep every carried value beside its own key on the {} input \
                 (seed {SEED:#X})",
                kind.word(),
            );
            assert!(
                untouched(&keys_before, &keys, length)
                    && untouched(&carried_before, &carried, length),
                "{name}: the pointer form of {length} pairs, the masked listing of {size}, \
                 moved a place past the pairs its caller owns (seed {SEED:#X})"
            );
        }
    }
}

/// The pointer form of design decision D21 sorts every length that the family reaches, with
/// the
/// masked listing of the smallest size that holds the length: one pair of each of the four
/// key
/// widths, in both orders, for every length from 0 to 256, and each pair over three kinds
/// of key. The keys come out as the reference sort leaves the keys, every pair whose key
/// differs from the key of the lanes behind the count keeps the carried value of the pair,
/// and no
/// place past the pairs of the caller moves. Two of the kinds draw the key of the filled
/// lanes on purpose, once
/// beside random keys and once beside the edge values of the type (`Keys`). A float key
/// reaches the listing of the key through the key map of design decision D3, so the two
/// float pairs of
/// the family walk the sweep too: the reference of the two float pairs is the order of
/// `total_cmp`, and two values of a float pair count as equal only when the bits of the two
/// are equal.
#[test]
fn the_pointer_form_sorts_every_length_from_zero_to_256_pairs() {
    // One pair of each key width: a byte, two bytes, four bytes, eight bytes.
    sweep(
        "u8 key, u8 carried, ascending",
        Order::Ascending,
        &buckets_of!(
            16: sort_kv_u8_u8_16_ptr,
            32: sort_kv_u8_u8_32_ptr,
            64: sort_kv_u8_u8_64_ptr,
            128: sort_kv_u8_u8_128_ptr,
            256: sort_kv_u8_u8_256_ptr
        ),
    );
    sweep(
        "u16 key, u16 carried, descending",
        Order::Descending,
        &buckets_of!(
            16: sort_kv_u16_u16_16_desc_ptr,
            32: sort_kv_u16_u16_32_desc_ptr,
            64: sort_kv_u16_u16_64_desc_ptr,
            128: sort_kv_u16_u16_128_desc_ptr,
            256: sort_kv_u16_u16_256_desc_ptr
        ),
    );
    sweep(
        "u32 key, u32 carried, ascending",
        Order::Ascending,
        &buckets_of!(
            16: sort_kv_u32_u32_16_ptr,
            32: sort_kv_u32_u32_32_ptr,
            64: sort_kv_u32_u32_64_ptr,
            128: sort_kv_u32_u32_128_ptr,
            256: sort_kv_u32_u32_256_ptr
        ),
    );
    sweep(
        "u64 key, u64 carried, descending",
        Order::Descending,
        &buckets_of!(
            16: sort_kv_u64_u64_16_desc_ptr,
            32: sort_kv_u64_u64_32_desc_ptr,
            64: sort_kv_u64_u64_64_desc_ptr,
            128: sort_kv_u64_u64_128_desc_ptr,
            256: sort_kv_u64_u64_256_desc_ptr
        ),
    );
    sweep(
        "f32 key, u32 carried, ascending",
        Order::Ascending,
        &buckets_of!(
            16: sort_kv_f32_u32_16_ptr,
            32: sort_kv_f32_u32_32_ptr,
            64: sort_kv_f32_u32_64_ptr,
            128: sort_kv_f32_u32_128_ptr,
            256: sort_kv_f32_u32_256_ptr
        ),
    );
    sweep(
        "f64 key, u64 carried, descending",
        Order::Descending,
        &buckets_of!(
            16: sort_kv_f64_u64_16_desc_ptr,
            32: sort_kv_f64_u64_32_desc_ptr,
            64: sort_kv_f64_u64_64_desc_ptr,
            128: sort_kv_f64_u64_128_desc_ptr,
            256: sort_kv_f64_u64_256_desc_ptr
        ),
    );
}

// The two wrong versions. Each version is the move that a listing would make had the
// listing dropped the single
// thing that the form of the listing adds, and each version fails the check that the form
// runs, the way the wrong carried
// move of `crates/sort-functions/sortnet-mlir/tests/kv.rs` fails the check of the array form.

/// `writes_the_whole_register` moves the pairs the way a pointer form that stored the
/// whole register of the listing of the form would: the wrong version sorts the pairs of
/// the caller
/// beside the
/// padding of the mask, the key that sorts last beside a carried value of zero, and then
/// writes back every place of the listing, including the places past the pairs that the
/// caller
/// owns.
fn writes_the_whole_register(
    keys_in: &[u32; 16],
    length: usize,
    order: Order,
) -> ([u32; 16], [u32; 16]) {
    let pair = &keys_in[..length];
    // The padding of the mask: the key that sorts last, beside a carried value that
    // nothing
    // reads, sorted in with the pairs of the caller.
    let last = *expected(pair, order)
        .last()
        .expect("the caller owns at least one pair");
    let mut padded: Vec<u32> = pair.to_vec();
    padded.resize(16, last);
    let sorted = expected(&padded, order);
    // The whole register goes back: the keys that the sort left in every place of the
    // register,
    // and a carried value for each place, zero wherever the padding of the mask sits.
    let mut keys = [last; 16];
    keys.copy_from_slice(&sorted);
    let mut carried = [0u32; 16];
    let mut left: Vec<usize> = (0..length).collect();
    for (at, &key) in sorted.iter().enumerate() {
        if let Some(who) = left.iter().position(|&src| pair[src] == key) {
            carried[at] = left.remove(who) as u32;
        }
    }
    (keys, carried)
}

/// A pointer form that stored the whole register of the listing of the form would move the
/// places that the caller owns beside the pairs, which is exactly what the pointer check
/// asks about. The check fails that form, so the check is worth running.
#[test]
fn the_pointer_check_rejects_a_form_that_writes_the_whole_register_of_its_listing() {
    let length = 5;
    let keys_in: [u32; 16] = [7, 3, 11, 1, 9, 4, 12, 2, 8, 0, 6, 10, 13, 5, 14, 15];
    // The caller left something of the caller's own in every place past the pair.
    let carried_in: [u32; 16] = std::array::from_fn(|at| 100 + at as u32);
    let (keys_out, carried_out) = writes_the_whole_register(&keys_in, length, Order::Ascending);
    assert!(
        !(untouched(&keys_in, &keys_out, length) && untouched(&carried_in, &carried_out, length)),
        "a form that wrote the whole register of its listing left the places past the \
         caller's pairs where they were, so the check of the pointer form would never have \
         caught it"
    );
}

/// `one_stride_for_both_arrays` places the arrays of a multi the way a multi form that
/// took one stride for both kinds would: the wrong version walks the keys at the stride of
/// the caller and writes each sorted array of carried values at that same stride, whatever
/// the width of a carried value is. The caller sized the two slices for the strides of the
/// two kinds, which is the room the naive walk has to work in.
fn one_stride_for_both_arrays(
    keys: &[[u32; 16]],
    stride: usize,
    carried_stride: usize,
    order: Order,
) -> (Vec<u32>, Vec<u32>) {
    let span = (keys.len() - 1) * carried_stride + 16;
    let mut flat_keys = vec![keys[0][0]; span];
    let mut flat_carried = vec![0u32; span];
    for (index, array) in keys.iter().enumerate() {
        flat_keys[index * stride..index * stride + 16].copy_from_slice(array);
        let sorted = expected(array, order);
        let from = sources(array, &sorted);
        let carried: Vec<u32> = from.iter().map(|&src| src as u32).collect();
        // The naive walk writes the carried array at the stride of the keys, so every
        // array of carried values after the first lands where no array of keys stands.
        flat_carried[index * stride..index * stride + 16].copy_from_slice(&carried);
    }
    (flat_keys, flat_carried)
}

/// A multi form that gave the carried arrays the stride of the caller for the keys leaves
/// the carried answer of every array after the first out of reach of the check, which reads
/// each array at the stride given to that array. The check fails that form, so the check of
/// the strided form is worth running.
#[test]
fn the_multi_check_rejects_a_form_that_gives_both_arrays_one_stride() {
    const N: usize = 16;
    // The two strides of the caller, the strides that the method was given.
    let (stride, carried_stride) = (N + 5, N + 7);
    let keys: Vec<[u32; N]> = chunked(
        &(0..3 * N)
            .map(|at| (at * 7 % N) as u32)
            .collect::<Vec<u32>>(),
    );
    let (_flat_keys, flat_carried) =
        one_stride_for_both_arrays(&keys, stride, carried_stride, Order::Ascending);
    let mut caught = false;
    for (index, array) in keys.iter().enumerate() {
        // The check reads each carried array at the stride of the carried array, as the
        // method does.
        let at = index * carried_stride;
        let carried: Vec<u32> = flat_carried[at..at + N].to_vec();
        let sorted = expected(array, Order::Ascending);
        if !holds_the_pairs(array, &sorted, &carried, Order::Ascending) {
            caught = true;
        }
    }
    assert!(
        caught,
        "a form that gave the carried arrays the stride of the keys left every carried \
         answer where the check of the strided form reads it, so that check would never \
         have caught it"
    );
}

// The guard page beside the pointer form: the pair of slices ends at the last byte the OS
// committed, so a read beside the pair reaches a page that holds nothing. The check is
// that the file finishes, which an assert cannot say for a read that should never have
// happened
// (`crates/sort-functions/sortnet-mlir/tests/multi_guard.rs`).

#[cfg(sortnet_asm_x86)]
mod edge_of_the_pairs {
    #![allow(unsafe_code, reason = "a page guard is an OS call, not a listing")]

    use super::{Avx512, Element, Order, expected};
    use sortnet_testkit::Rng;
    use sortnet_testkit::guard::Pages;
    use sortnet_testkit::timing::SEED;

    /// The lengths the guard runs: the whole array of one listing, and a short pair whose
    /// last byte is the last committed byte of the guard.
    const LENGTHS: [usize; 2] = [16, 5];

    /// `pairs_at_the_page_edge` places the `length` pairs of one function so that the
    /// array named `keys_last` ends at the last committed byte of the guard, the other
    /// array of the pair at the far end of one committed page, sorts the pairs with the
    /// pointer form, and compares the keys with the reference sort of the order. A form
    /// that read beside the last pair of the array reaches a page that nothing committed,
    /// and the run stops there: the check is that the run of the test reaches the end.
    fn pairs_at_the_page_edge<K, C>(
        name: &str,
        length: usize,
        keys_last: bool,
        order: Order,
        sort: &mut dyn FnMut(&mut [K], &mut [C]),
    ) where
        K: Element,
        C: Element,
    {
        let key_bytes = length * std::mem::size_of::<K>();
        let carried_bytes = length * std::mem::size_of::<C>();
        let at_edge = if keys_last { key_bytes } else { carried_bytes };
        let bytes = key_bytes + carried_bytes;
        let pages = Pages::reserve();
        assert!(
            2 * bytes <= pages.room_bytes(),
            "{name}: the pair of slices is past one page"
        );
        let mut rng = Rng::new(SEED);
        let keys: Vec<K> = (0..length).map(|_| K::random(&mut rng)).collect();
        let carried: Vec<C> = (0..length).map(|_| C::random(&mut rng)).collect();
        // The array that ends at the last committed byte starts a whole number of values
        // of the array short of that byte, so the array is aligned: the page end is
        // aligned, and the count of bytes of an array is a multiple of the width of the
        // value of the array. The other array of the pair needs no such care, because the
        // pointer form takes the two arrays wherever the caller put the two: the second
        // array stands at the far end of the page, where a read beside the first array
        // cannot reach the second array.
        let edge_start = pages.writable_end() - at_edge;
        let far_start = pages.writable_start();
        let (keys_at, carried_at) = if keys_last {
            (edge_start, far_start)
        } else {
            (far_start, edge_start)
        };
        // SAFETY: each region covers `bytes` of the committed page, the two regions
        // together hold no more than the page holds, and nothing else holds the storage
        // while the check runs.
        let (keys_slice, carried_slice) = unsafe {
            let keys = std::slice::from_raw_parts_mut(keys_at as *mut K, length);
            let carried = std::slice::from_raw_parts_mut(carried_at as *mut C, length);
            (keys, carried)
        };
        keys_slice.copy_from_slice(&keys);
        carried_slice.copy_from_slice(&carried);
        sort(keys_slice, carried_slice);
        let wanted = expected(&keys, order);
        assert!(
            keys_slice
                .iter()
                .zip(&wanted)
                .all(|(&got, &want)| K::same(got, want)),
            "{name}: the pointer form of a pair of slices ending at the last committed byte \
             did not sort its keys"
        );
    }

    /// The pointer form of design decision D21 moves exactly the pairs of the caller, so
    /// neither array of the pair is read beside the last pair of the array: with either
    /// array laid against a page that nothing committed, the run still finishes and every
    /// key still comes out in the order that the reference sort leaves the key. The pair is
    /// long enough to need the masked listing of the next size up at the shorter length,
    /// which is where a read beside the last pair would show.
    #[test]
    fn a_pointer_sort_reads_no_byte_past_the_last_pair_of_its_caller() {
        sortnet_testkit::with_token!(
            Avx512 as "AVX-512",
            report "the guard of the pointer form stands untested here",
            otherwise {},
            |cpu| {
        for &length in &LENGTHS {
            for &keys_last in &[true, false] {
                pairs_at_the_page_edge::<u32, u32>(
                    "sort_kv_u32_u32_256_ptr",
                    length,
                    keys_last,
                    Order::Ascending,
                    &mut |keys, carried| cpu.sort_kv_u32_u32_256_ptr(keys, carried),
                );
                pairs_at_the_page_edge::<u8, u16>(
                    "sort_kv_u8_u16_256_ptr",
                    length,
                    keys_last,
                    Order::Ascending,
                    &mut |keys, carried| cpu.sort_kv_u8_u16_256_ptr(keys, carried),
                );
                pairs_at_the_page_edge::<f64, u64>(
                    "sort_kv_f64_u64_256_desc_ptr",
                    length,
                    keys_last,
                    Order::Descending,
                    &mut |keys, carried| cpu.sort_kv_f64_u64_256_desc_ptr(keys, carried),
                );
            }
        }
            }
        );
    }
}
