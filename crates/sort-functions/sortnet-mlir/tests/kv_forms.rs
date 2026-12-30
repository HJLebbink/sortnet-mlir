//! The two extra forms of the key-value family of design decision D18 sort the storage
//! of the caller. The pointer form (`_ptr`, design decision D21) takes the first place
//! of the two slices of one pair and the length of the pair. The multi form (design
//! decision D17) takes the first array of each kind, a count, and the distance from one
//! array to the next in values of the array.
//!
//! Both forms must keep what the array form keeps, and the checks ask the three
//! questions of `crates/sort-functions/sortnet-mlir/tests/kv.rs` of each form: the keys
//! come out as the reference sort of the order leaves the keys, every position of the
//! carried array answers once, and the key at a position entered beside the position that
//! the carried vector holds at the position. Each array enters as an argsort, so the answer
//! names the source of every sorted key.
//!
//! Each form adds what the array form has no need to answer for:
//!
//! - The pointer form moves only what the caller owns. The form reaches the first `length`
//!   places of either slice, so a later place keeps the value that the caller left there. The
//!   read fills every lane behind the first `length` places with the key that sorts last, beside
//!   a carried value that nothing reads back. A pair of the caller whose key equals the key of
//!   the filled lanes cannot be told apart from a filled lane, so the carried value of the pair
//!   can come out as the value that a filled lane holds. Every other pair keeps the carried value
//!   (`keeps_the_pairs`). A form that ends with a whole store refuses a pair of slices that does
//!   not reach the last register. One test walks every length from 9 to 256, and another test
//!   lays the two slices against a page that the operating system never committed, so a move
//!   beside the pair stops the run.
//! - The multi form walks arrays of two kinds at once, and a key and the carried value of
//!   the key need not be of equal width, so the two strides are separate. The strided method
//!   therefore runs over a multi whose two strides differ: that is where a form that gave
//!   both arrays one stride loses every pair after the first array.
//!
//! Both forms stand at the AVX-512 feature set alone, where the masked move of the
//! pointer form exists and where the family has the widest arrays (design
//! decisions D17 and D21), so the file builds nothing for the Arm feature sets.

#![cfg(sortnet_asm_x86)]

use std::panic::{AssertUnwindSafe, catch_unwind};

use sortnet_mlir::{Aligned, Avx512};
use sortnet_testkit::carried::{holds_the_pairs, indices, places, position};
use sortnet_testkit::guard::{Edge, Pages, first_moved};
use sortnet_testkit::key::PaddingKey;
use sortnet_testkit::timing::SEED;
use sortnet_testkit::{Element, Order, Rng, Shapes, agree, assert_refuses, drawn, draws, expected};

/// The counts of arrays of the multi form. Three keeps the case where the masked
/// listing sorts the arrays before the last array, which the method hands to the
/// array form on a copy.
const COUNTS: [usize; 2] = [1, 3];
/// Random inputs per function and kind of draw. One input already holds the
/// whole multi of [`COUNTS[1]`] arrays, where the array form holds a single array, so the
/// two extra forms take a smaller budget.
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
/// The shortest pair that the listing of 16 pairs sorts at every width of the keys.
const SHORTEST: usize = 9;

/// The pointer form of one function, which sorts the pairs of the two slices.
type Pointer<K, C> = Box<dyn Fn(&mut [K], &mut [C])>;

/// The strided method of one function: the keys and the carried values, each with the stride
/// from one array to the next.
type Strided<K, C> = dyn Fn(&mut [K], &mut [C], usize, usize);

/// The four methods of one key-value function: the pointer form, the arrays back to back, one
/// aligned object per array, and the strided method.
type Forms<K, C, const N: usize> = (
    Pointer<K, C>,
    Box<dyn Fn(&mut [[K; N]], &mut [[C; N]])>,
    Box<dyn Fn(&mut [Aligned<[K; N]>], &mut [Aligned<[C; N]>])>,
    Box<Strided<K, C>>,
);

/// `token` returns the token of AVX-512, or reports that the processor leaves `name`
/// untested.
fn token(name: &str) -> Option<Avx512> {
    let token = Avx512::detect();
    if token.is_none() {
        eprintln!("no AVX-512: {name} stands untested here");
    }
    token
}

/// `keeps_the_pairs` tells whether one pair of slices that the pointer form sorted keeps the
/// promise of design decision D18 less what a masked read cannot keep. The keys are what the
/// reference sort of `order` leaves. Each of the `filled` lanes behind the count entered the
/// network as the key that sorts last beside the greatest carried value, and can end the sort in
/// the place of one pair of the caller with that key. Every other pair keeps the carried value,
/// and no two places answer with one pair.
fn keeps_the_pairs<K, C>(
    keys_in: &[K],
    keys: &[K],
    carried: &[C],
    order: Order,
    mut filled: usize,
) -> bool
where
    K: Element + PaddingKey,
    C: Element + TryFrom<usize> + PaddingKey,
{
    let sources = places::<C>(keys_in.len());
    let mut answered = vec![false; keys_in.len()];
    let kept = keys.iter().zip(carried).all(|(&key, &place)| {
        // A place answers for a pair of the caller first, because a filled lane can hold the
        // value of such a pair.
        let own = (sources.iter().position(|&here| C::same(here, place)))
            .filter(|&from| !answered[from] && K::same(keys_in[from], key));
        if let Some(from) = own {
            answered[from] = true;
            return true;
        }
        let lane = K::same(key, K::behind(order)) && C::same(place, C::behind(Order::Ascending));
        let kept = lane && filled > 0;
        filled -= usize::from(kept);
        kept
    });
    kept && carried.len() == keys_in.len() && agree(keys, &expected(keys_in, order))
}

/// `check_pointer` hands the first `length` pairs to `sort`, a listing of `lanes` pairs, and
/// asks that the pairs keep the promise and that no later place moved. The first `length` places
/// of `carried_in` hold the places of the pairs.
fn check_pointer<K, C>(
    what: &str,
    order: Order,
    lanes: usize,
    (keys_in, carried_in): (&[K], &[C]),
    length: usize,
    sort: &Pointer<K, C>,
) where
    K: Element + PaddingKey,
    C: Element + TryFrom<usize> + PaddingKey,
{
    let (mut keys, mut carried) = (keys_in.to_vec(), carried_in.to_vec());
    sort(&mut keys[..length], &mut carried[..length]);
    let (front, places) = (&keys[..length], &carried[..length]);
    assert!(
        keeps_the_pairs(&keys_in[..length], front, places, order, lanes - length),
        "{what} does not keep every carried value beside its own key with the pointer form of \
         {length} pairs in {lanes} lanes (seed {SEED:#X})",
    );
    let pairs = 0..length;
    let owned = std::slice::from_ref(&pairs);
    assert!(
        first_moved(keys_in, &keys, owned).is_none()
            && first_moved(carried_in, &carried, owned).is_none(),
        "{what} moved a place past the {length} pairs of the caller (seed {SEED:#X})",
    );
}

/// `check_multi` asks the promise of design decision D18 of every array of a multi. The
/// sorted keys and the carried values stand at the two `strides`.
fn check_multi<K: Element, C: Element + TryFrom<usize>, const N: usize>(
    what: &str,
    order: Order,
    arrays: &[[K; N]],
    (keys, carried): (&[K], &[C]),
    strides: (usize, usize),
) {
    for (index, array) in arrays.iter().enumerate() {
        let keys = &keys[index * strides.0..][..N];
        let carried = &carried[index * strides.1..][..N];
        assert!(
            holds_the_pairs(array, keys, carried, order),
            "{what} does not keep every carried value of array {index} beside its own key \
             (seed {SEED:#X})",
        );
    }
}

/// `check_strided` runs the strided method over arrays whose two strides differ, so the arrays
/// of one kind stand nowhere that the arrays of the other kind stand.
fn check_strided<K: Element, C: Element + TryFrom<usize>, const N: usize>(
    what: &str,
    order: Order,
    arrays: &[[K; N]],
    sort: &Strided<K, C>,
) {
    let strides = (N + 5, N + 11);
    let room = |stride| (arrays.len() - 1) * stride + N;
    let mut keys = vec![arrays[0][0]; room(strides.0)];
    let mut carried = vec![position::<C>(0); room(strides.1)];
    for (index, array) in arrays.iter().enumerate() {
        keys[index * strides.0..][..N].copy_from_slice(array);
        carried[index * strides.1..][..N].copy_from_slice(&indices::<C, N>());
    }
    sort(&mut keys, &mut carried, strides.0, strides.1);
    check_multi(what, order, arrays, (&keys, &carried), strides);
}

/// `run` checks the four methods of one function on every kind of input, in `order`.
fn run<K, C, const N: usize>(name: &str, order: Order, shortest: usize, forms: Forms<K, C, N>)
where
    K: Element + PaddingKey,
    C: Element + TryFrom<usize> + PaddingKey,
{
    let (pointer, back_to_back, aligned, strided) = forms;
    let places = indices::<C, N>();
    let mut rng = Rng::new(SEED);
    for input in draws::<K>(&mut rng, N * COUNTS[1], MULTI_INPUTS, &SHAPES) {
        let what = |form| format!("{name}, {form}, on the {} input", input.kind);
        let arrays = input.values.as_chunks::<N>().0;
        for arrays in COUNTS.map(|count| &arrays[..count]) {
            let (mut keys, mut carried) = (arrays.to_vec(), vec![places; arrays.len()]);
            back_to_back(&mut keys, &mut carried);
            let sorted = (keys.as_flattened(), carried.as_flattened());
            check_multi(&what("back to back"), order, arrays, sorted, (N, N));

            let mut keys: Vec<_> = arrays.iter().copied().map(Aligned).collect();
            let mut carried = vec![Aligned(places); arrays.len()];
            aligned(&mut keys, &mut carried);
            let keys: Vec<[K; N]> = keys.iter().map(|array| array.0).collect();
            let carried: Vec<[C; N]> = carried.iter().map(|array| array.0).collect();
            let sorted = (keys.as_flattened(), carried.as_flattened());
            check_multi(&what("aligned"), order, arrays, sorted, (N, N));

            check_strided(&what("strided"), order, arrays, &*strided);
        }
        // The permute in front of a whole store depends on the length, so such a form sorts
        // every length.
        let lengths: Vec<usize> = match shortest {
            0 => vec![N, N - 1, N / 2, 1, 0],
            shortest => (shortest..=N).collect(),
        };
        for length in lengths {
            let pairs = (&arrays[0][..], &places[..]);
            check_pointer(&what("pointer"), order, N, pairs, length, &pointer);
        }
    }
    if let Some(length) = shortest.checked_sub(1) {
        let (mut keys, mut carried) = (vec![K::zero_one(false); length], places[..length].to_vec());
        let call = AssertUnwindSafe(|| pointer(&mut keys, &mut carried));
        assert!(catch_unwind(call).is_err(), "{name} takes {length} pairs");
    }
}

/// `kv_form_functions!` makes one test per generated key-value function of design decision
/// D18 whose two extra forms the run builds. The line names the pointer method and the
/// three multi methods, the two element types, the length of each array, the shortest count of
/// pairs of the pointer method, and the order
/// (`xtask/src/bindings/lists.rs`).
macro_rules! kv_form_functions {
    ($($ptr:ident, $back:ident, $aligned:ident, $strided:ident, $key:ty, $carried:ty,
      $n:literal, $shortest:literal, $order:ident;)*) => {$(
        #[test]
        fn $ptr() {
            let Some(token) = token(stringify!($ptr)) else { return };
            let forms: Forms<$key, $carried, $n> = (
                Box::new(move |keys, carried| token.$ptr(keys, carried)),
                Box::new(move |keys, carried| token.$back(keys, carried)),
                Box::new(move |keys, carried| token.$aligned(keys, carried)),
                Box::new(move |keys, carried, stride, carried_stride| {
                    token.$strided(keys, carried, stride, carried_stride)
                }),
            );
            run(stringify!($ptr), Order::$order, $shortest, forms);
        }
    )*};
}

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/kv_form_functions.rs"
));

/// `sweep` sorts every length from [`SHORTEST`] to [`LONGEST`] with the first listing of
/// `listings` that holds the length. The listings stand shortest first, each behind the count
/// of pairs, so the pick is the pick of the drop-in sort
/// (`crates/sort-functions/sortnet-mlir/src/dropin.rs`). The caller owns `length` pairs at the
/// front of an array of [`LONGEST`]. Two of the three kinds of keys hold the key of the filled
/// lanes, once beside the edge values of the type.
fn sweep<K, C>(name: &str, order: Order, listings: &[(usize, Pointer<K, C>)])
where
    K: Element + PaddingKey,
    C: Element + TryFrom<usize> + PaddingKey,
{
    let mut rng = Rng::new(SEED);
    let (behind, edges) = (K::behind(order), K::edges());
    for length in SHORTEST..=LONGEST {
        let (lanes, sort) = (listings.iter().find(|(size, _)| *size >= length))
            .expect("the longest listing holds the length");
        let mut carried = drawn(&mut rng, LONGEST, C::random);
        carried[..length].copy_from_slice(&places(length));
        let beside = |at: usize| {
            if at.is_multiple_of(2) {
                behind
            } else {
                edges[at % edges.len()]
            }
        };
        for (kind, pairs) in [
            ("random keys", drawn(&mut rng, length, K::random)),
            (
                "the last key beside the edges",
                (0..length).map(beside).collect(),
            ),
            ("the last key", vec![behind; length]),
        ] {
            let mut keys = drawn(&mut rng, LONGEST, K::random);
            keys[..length].copy_from_slice(&pairs);
            let what = format!("{name}, {kind}");
            check_pointer(&what, order, *lanes, (&keys, &carried), length, sort);
        }
    }
}

/// The pointer form of design decision D21 sorts every length that the family reaches, with
/// the masked listing of the smallest size that holds the length: one pair of each of the four
/// key widths and of each float key, which reaches the listing through the key map of design
/// decision D3.
#[test]
fn the_pointer_form_sorts_every_length_from_9_to_256_pairs() {
    let Some(token) = token("the length sweep of the pointer form") else {
        return;
    };
    macro_rules! sweeps {
        ($($order:ident $first:ident $($method:ident)*;)*) => {$({
            // The names of the methods end in the counts 16, 32, 64, 128 and 256.
            let mut size = 16;
            let mut listings: Vec<(usize, Pointer<_, _>)> = vec![
                (size, Box::new(move |keys, carried| token.$first(keys, carried)))
            ];
            $(
                size *= 2;
                listings.push((size, Box::new(move |keys, carried| token.$method(keys, carried))));
            )*
            assert_eq!(size, LONGEST);
            sweep(stringify!($first), Order::$order, &listings);
        })*};
    }
    sweeps! {
        Ascending sort_kv_u8_u8_16_ptr sort_kv_u8_u8_32_ptr sort_kv_u8_u8_64_ptr
            sort_kv_u8_u8_128_ptr sort_kv_u8_u8_256_ptr;
        Descending sort_kv_u16_u16_16_desc_ptr sort_kv_u16_u16_32_desc_ptr
            sort_kv_u16_u16_64_desc_ptr sort_kv_u16_u16_128_desc_ptr sort_kv_u16_u16_256_desc_ptr;
        Ascending sort_kv_u32_u32_16_ptr sort_kv_u32_u32_32_ptr sort_kv_u32_u32_64_ptr
            sort_kv_u32_u32_128_ptr sort_kv_u32_u32_256_ptr;
        Descending sort_kv_u64_u64_16_desc_ptr sort_kv_u64_u64_32_desc_ptr
            sort_kv_u64_u64_64_desc_ptr sort_kv_u64_u64_128_desc_ptr sort_kv_u64_u64_256_desc_ptr;
        Ascending sort_kv_f32_u32_16_ptr sort_kv_f32_u32_32_ptr sort_kv_f32_u32_64_ptr
            sort_kv_f32_u32_128_ptr sort_kv_f32_u32_256_ptr;
        Descending sort_kv_f64_u64_16_desc_ptr sort_kv_f64_u64_32_desc_ptr
            sort_kv_f64_u64_64_desc_ptr sort_kv_f64_u64_128_desc_ptr sort_kv_f64_u64_256_desc_ptr;
    }
}

/// The promise of the pointer form lets a filled lane take the place of a pair with the last
/// key, once per filled lane, and lets no other pair lose the carried value.
#[test]
fn the_pointer_check_lets_a_filled_lane_stand_for_a_pair_of_the_last_key_alone() {
    let last = u32::MAX;
    for (keys_in, keys, carried, filled, kept) in [
        ([3, 1, last], [1, 3, last], [1, 0, 2_u32], 0, true),
        ([3, 1, last], [1, 3, last], [1, 0, last], 1, true),
        ([3, 1, last], [1, 3, last], [1, 0, last], 0, false),
        ([3, last, last], [3, last, last], [0, last, last], 1, false),
        ([3, last, last], [3, last, last], [0, 2, 2], 5, false),
        ([3, 1, last], [1, 3, last], [0, 1, 2], 5, false),
        ([3, 1, last], [1, 3, last], [last, 0, 2], 5, false),
        ([3, 1, last], [3, 1, last], [0, 1, 2], 5, false),
    ] {
        let told = keeps_the_pairs(&keys_in, &keys, &carried, Order::Ascending, filled);
        assert_eq!(told, kept, "{keys_in:?} {keys:?} {carried:?} {filled}");
    }
}

/// The check of the strided method accepts a right method, and refuses a method that gives the
/// carried arrays the stride of the keys.
#[test]
fn the_multi_check_rejects_a_form_that_gives_both_arrays_one_stride() {
    let passes = |one_stride: bool| {
        let sort = move |keys: &mut [u32], carried: &mut [u32], stride, carried_stride| {
            for index in 0..3 {
                let keys = &mut keys[index * stride..][..16];
                let place = index * if one_stride { stride } else { carried_stride };
                let mut pairs: Vec<(u32, u32)> = keys.iter().copied().zip(0..).collect();
                pairs.sort_unstable();
                for (at, &pair) in pairs.iter().enumerate() {
                    (keys[at], carried[place + at]) = pair;
                }
            }
        };
        let arrays = [std::array::from_fn(|at| at as u32 * 7 % 16); 3];
        let check = || check_strided::<u32, u32, 16>("a form", Order::Ascending, &arrays, &sort);
        catch_unwind(AssertUnwindSafe(check)).is_ok()
    };
    assert!(passes(false) && !passes(true));
}

/// The pointer form of design decision D21 moves exactly the pairs of the caller. The two
/// slices end at the last committed byte, so a read beside the last pair stops the run. The
/// shorter length needs the masked listing of a larger size, which is where a read beside the
/// last pair would show. The listing of 16 pairs ends with a whole store at every length, so
/// the slices of the form also start at the first committed byte.
#[test]
fn a_pointer_sort_moves_no_byte_beside_the_pairs_of_its_caller() {
    fn check_at<K: Element, C: Element>(
        order: Order,
        lengths: &[usize],
        sort: impl Fn(&mut [K], &mut [C]),
    ) {
        let mut rng = Rng::new(SEED);
        for edge in [Edge::Start, Edge::End] {
            let mut key_pages = Pages::reserve_beside::<K>(16, edge);
            let mut carried_pages = Pages::reserve_beside::<C>(16, edge);
            for &length in lengths {
                let keys = key_pages.slice_at::<K>(length, edge);
                let carried = carried_pages.slice_at::<C>(length, edge);
                keys.fill_with(|| K::random(&mut rng));
                carried.fill_with(|| C::random(&mut rng));
                let wanted = expected(keys, order);
                sort(keys, carried);
                let name = std::any::type_name::<K>();
                assert!(agree(keys, &wanted), "{length} keys of {name}");
            }
        }
    }
    fn check<K: Element, C: Element>(order: Order, sort: impl Fn(&mut [K], &mut [C])) {
        check_at(order, &[16, 5], sort);
    }
    let Some(cpu) = token("the guard of the pointer form") else {
        return;
    };
    check::<u32, u32>(Order::Ascending, |keys, carried| {
        cpu.sort_kv_u32_u32_256_ptr(keys, carried)
    });
    let whole: Vec<usize> = (SHORTEST..=16).collect();
    check_at::<u32, u32>(Order::Ascending, &whole, |keys, carried| {
        cpu.sort_kv_u32_u32_16_ptr(keys, carried)
    });
    check_at::<i64, u64>(Order::Descending, &whole, |keys, carried| {
        cpu.sort_kv_i64_u64_16_desc_ptr(keys, carried)
    });
    check::<u8, u16>(Order::Ascending, |keys, carried| {
        cpu.sort_kv_u8_u16_256_ptr(keys, carried)
    });
    check::<f64, u64>(Order::Descending, |keys, carried| {
        cpu.sort_kv_f64_u64_256_desc_ptr(keys, carried)
    });
}

/// The strided method refuses a carried slice with room for one array of three, also where the
/// room for three arrays is past the range of `usize`.
#[test]
fn a_carried_slice_without_room_for_every_array_is_refused() {
    let Some(cpu) = token("the room of the carried slice") else {
        return;
    };
    let wide = usize::MAX / 2;
    for stride in [32, wide, wide + 1, wide + 2] {
        let (mut keys, mut carried) = ([0_u32; 3 * 16], [0_u32; 16]);
        assert_refuses(
            || cpu.sort_kv_u32_u32_16_multi_strided(&mut keys, &mut carried, 16, stride),
            &format!("holds no room for 3 arrays at a stride of {stride} values"),
        );
    }
}
