//! `qsort` is the long-list sort of the drop-in sort of design decision D21. From the
//! switch length of the element type, the rounds split a slice around a pivot until the
//! parts are short enough for the generated sorts, and the generated sorts finish the
//! parts.
//!
//! A split step loads one register of values, compares the values with the pivot, and moves the
//! two sides with two compressing stores. The values that do not fill a register make one step
//! of their own, under a mask. The pivot is the middle value of a sample taken at the middle of
//! each bucket of the part, so the two sides of a split stay near equal and the count of rounds
//! stays down.
//!
//! Two rules hold a split step together. The first rule says that a store may write only
//! a value that the step has read already. The step keeps the
//! registers that the step has read and not yet stored in memory of the step, so that
//! both store cursors stay behind both read cursors. The second rule says that the count
//! a store needs comes from a register that no earlier store waits for. The block loop
//! takes all the mask registers and all the counts of one block before the loop stores
//! any of the registers, because the count of one register decides where the stores of
//! the whole block go. One such chain per block, rather than one per register, is what
//! leaves the stores room to overlap.
//!
//! The rounds split a part at most [`DEPTH_LIMIT`] times. A split that goes wrong has
//! then cost more than a whole sort of the part would, and Rust's sort takes the part
//! over, because Rust's sort guards against an input that splits badly. A part that the
//! rounds leave
//! short enough goes to the generated sort of the size that the dispatcher of the type
//! picks for the length of the part, so the rounds and the networks together sort a
//! slice of any length.
//!
//! The code reads and writes only the values of the slice that the caller handed over.
//! Every move of a split step stands inside the slice, so no byte beside the slice is read
//! or written (design decision D4).
//!
//! The split compares the keys of design decision D3, so the two float types need no key
//! pass of the types' own: a step maps the register that the step loaded as the step
//! compares the register. A descending order is split the other way round, which costs no
//! pass either.
//!
//! One set of rounds sorts two slices: the keys and the values that stand beside the
//! keys. That shape is the key-value drop-in sort above the largest size of the key-value
//! family. A step of that shape moves a value under the mask of the key and to the place
//! of the key, so a part of at most 256 pairs goes to the key-value dispatch, where the
//! dispatch keeps every pair (design decision D21). The two shapes share the pivot, the
//! block loop and the split guard, and differ by the single const generic that says
//! whether a value moves beside the key.
//!
//! A compress store names a value of 16, 32 or 64 bits, so the eight types of the three
//! widths have split rounds for the long slices of the types. The compress store of 16
//! bits stands outside what the [`Avx512`] token proves, because the store needs AVX-512
//! VBMI2 as well. [`Part::split_supported`] is how the two types of that width answer for
//! the extra extension: on a processor without VBMI2, the splits of AVX2 sort the long
//! slices of the two types (the `split` module). The two types of 8 bits have no compress
//! instruction that reaches a value, so the counting module counts the two types instead.

use crate::Avx512;

use crate::dropin::{LARGEST_GENERATED, Order, SortElement};
use crate::kvdropin::KvKey;
use crate::kvdropin::kv_dispatch::{LARGEST_KV_GENERATED, SECOND_LARGEST_KV_GENERATED};

/// The registers one round of the block loop reads, holds and stores. Eight is what
/// x86-simd-sort reads at a time too, and eight is enough that the stores of one block
/// overlap the counts of the next block.
pub(crate) const BLOCK: usize = 8;

/// The registers a step reads before the step stores any register: the registers that do
/// not fill a block, the first block of the region and the last block.
pub(crate) const HELD: usize = 3 * BLOCK;

/// The shortest region the block loop runs on, counted in registers. The loop works on a
/// part of fewer registers one register at a time.
pub(crate) const MIN_BLOCK_REGISTERS: usize = 3 * BLOCK;

/// The values the pivot is the middle of: one from the middle of each bucket of the part,
/// in order. On an Intel Core i9-11900K, 16 values make the long sorts up to 8 % faster
/// than 8 values, and 64 values cost more than the better pivot saves.
const SAMPLES: usize = 16;

/// The most times the rounds split one part before Rust's sort takes the part over.
const DEPTH_LIMIT: usize = 64;

/// `Rounds` is the element type of [`Rounds::sort`]: the length at which the split rounds
/// take a slice of the type from the generated listings, and the sort that takes the
/// slice. The eight types of [`Part`] have the rounds, and the two types of 8 bits keep
/// the answers of a type without the rounds.
pub(crate) trait Rounds: SortElement {
    /// `SWITCH` is the shortest length that the split rounds take from the generated
    /// listings. The rounds split a slice of keys of the length or more around a pivot,
    /// and a shorter slice goes to the dispatcher of the type, which picks the cheapest
    /// priced size among the sizes that hold the slice. The table in
    /// `docs/research-large-arrays.md` names the length beside [`Part::STOP`] and
    /// [`Part::LISTED`], because each of the three lengths decides where a listing ends and
    /// a round begins.
    const SWITCH: usize = LARGEST_GENERATED + 1;

    /// `sort` sorts `values` in `order` with the split rounds and the generated sorts, and
    /// returns whether the rounds sorted the values. A type without the rounds declines
    /// the call.
    fn sort(token: Avx512, values: &mut [Self], order: Order) -> bool {
        let _ = (token, values, order);
        false
    }

    /// `sort_numbers` sorts `values` as [`N64`](crate::N64), where the type is `f64` and no
    /// value is a NaN or `-0.0`, and returns whether the sort ran. Every other type declines
    /// the call.
    fn sort_numbers(token: Avx512, values: &mut [Self], order: Order) -> bool {
        let _ = (token, values, order);
        false
    }
}

/// `Part` is the code the split rounds need of one element type: the four split steps,
/// the generated sort that finishes a part, and the key that the pivot sample compares.
/// Only the eight types whose values one compress instruction reaches have the steps,
/// and [`SortElement`] is sealed, so a program cannot add a ninth type.
///
/// Every method that reads the two arrays carries `PAIRS`, the shape of the part that the
/// rounds were called on: the keys alone, or the keys beside the values of the pair. A
/// method of not-`PAIRS` reads nothing of the values, and the caller hands such a method
/// an empty slice.
pub(crate) trait Part: Rounds {
    /// The values of one register of the element type.
    const LANES: usize;

    /// `STOP` is the longest part of keys that a generated listing finishes. The rounds
    /// split a longer part and hand a part of the length or less to the dispatcher of the
    /// type.
    const STOP: usize;

    /// `LISTED` is the shortest part, longer than [`Part::STOP`], that the rounds hand back
    /// to the widest generated listing instead of splitting: the dispatcher finishes a part
    /// of `LISTED` to 512 values, a longer part is split again, and a type whose rounds
    /// split every part above the stop length names no bound, by answering with `None`.
    /// The band above the stop length exists because the masked listing of
    /// 512 values runs half of the network of the listing over places that hold nothing,
    /// which for the comparison and the key of one type costs less than a round and the two
    /// listings of the two parts a round makes, and for the others costs more.
    const LISTED: Option<usize>;

    /// `Value` is the type of what stands beside a key of the pair shape. The two types of
    /// 16 bits hold `()` here, because the two types have no key-value sort.
    type Value: Copy;

    /// `split` moves the keys that sort before `pivot` in `order` to the front of `keys`
    /// and the rest to the back, and returns where the rest starts. With `keeps_equal`,
    /// the keys beside the pivot go to the front too, which gathers the copies of a pivot
    /// that is an edge value of the part. A part of `PAIRS` moves the value of `values`
    /// that entered beside each key to the place that key takes.
    fn split<const PAIRS: bool>(
        token: Avx512,
        keys: &mut [Self],
        values: &mut [Self::Value],
        pivot: Self,
        order: Order,
        keeps_equal: bool,
    ) -> usize;

    /// `split_two` is [`Part::split`] without `keeps_equal` for keys that seem to be `pivot` or
    /// `other`. The second result says that every key is one of the two, so each side of the
    /// split holds one key alone.
    fn split_two<const PAIRS: bool>(
        token: Avx512,
        keys: &mut [Self],
        values: &mut [Self::Value],
        pivot: Self,
        other: Self,
        order: Order,
    ) -> (usize, bool);

    /// `opens_with_two` returns whether the first register of `keys` holds at most two
    /// different keys. Random keys never do. One split sorts a slice of two different keys,
    /// and a listing does the whole work of the size of the listing.
    fn opens_with_two(token: Avx512, keys: &[Self]) -> bool;

    /// `key` returns the bits of the number that the registers compare for `value`. Two
    /// values have one key only when the bits of the two values are equal.
    fn key(value: Self) -> i64;

    /// `all_equal` reports whether every key of the part is `value`, which is the state
    /// that needs no round and no listing: the part already reads in the order the caller
    /// asked for. The caller passes a part of at least one register of the type.
    fn all_equal(token: Avx512, keys: &[Self], value: Self) -> bool;

    /// `split_supported` reports whether the processor runs the split steps of the type.
    /// The [`Avx512`] token of the caller proves the moves that every type with a long-list
    /// sort shares. A type whose steps need an extension beyond that token answers for the
    /// extension here, and on a processor that does not offer the extension the splits of
    /// AVX2 sort the slices of the type.
    fn split_supported() -> bool;

    /// `finish` sorts one part of keys alone with the generated listing that the dispatcher
    /// of the type prices for the length of the part, and returns whether the listing ran.
    fn finish(token: Avx512, keys: &mut [Self], order: Order) -> bool;
}

/// `pivot` returns the middle value of a sample of the part: the value at the middle of
/// each of [`SAMPLES`] buckets of the part, in order. A pivot taken from the whole part
/// keeps the two sides of a split near equal, which is what keeps the count of rounds
/// down. A generated listing sorts the sample without a jump that depends on a value.
///
/// The middle of the sample stands for the middle of the part only while the sample holds
/// keys on both sides of the middle. A round of `order` moves every pair to one side when
/// the pivot is the key at the end of the sample that `order` empties: the smallest key of
/// the part for the ascending order, the largest key of the part for the descending one.
/// Where the middle slot holds the key of that end, the key fills at least half the
/// sample, so the key may well be the whole of that end of the part, and the round is
/// followed by the pass that brings the copies of the pivot together. That is two passes
/// over the part where one pass does the work. The pivot then goes to the nearest slot of
/// the sample on the far side of the middle that holds another key, which is the nearest
/// key the sample carries beyond the key the pivot replaces, and both sides of the round
/// have something to move. The pivot keeps the key at the other end of the sample, because
/// a round at the key there does move the rest of the part. Where the whole sample is one
/// key the pivot stays in the middle.
///
/// The second result is the other key of a sample that holds two different keys.
fn pivot<T: Part>(token: Avx512, values: &[T], order: Order) -> (T, Option<T>) {
    let step = values.len() / (2 * SAMPLES);
    let mut sample: [T; SAMPLES] = std::array::from_fn(|bucket| values[step * (2 * bucket + 1)]);
    let sorted = T::finish(token, &mut sample, Order::Ascending);
    assert!(sorted, "a generated listing holds {SAMPLES} values");
    let key = |at: usize| T::key(sample[at]);
    let middle = SAMPLES / 2;
    let other = |&at: &usize| key(at) != key(middle);
    // A middle slot with the key of the end that a round of the order empties leaves the round
    // nothing to move, so the slot goes to the side of the middle where the other keys stand.
    let slot = match order {
        Order::Ascending if key(middle) == key(0) => (middle + 1..SAMPLES).find(other),
        Order::Descending if key(middle) == key(SAMPLES - 1) => (0..middle).rev().find(other),
        Order::Ascending | Order::Descending => None,
    };
    let last = SAMPLES - 1;
    let ends = [key(0), key(last)];
    let two = ends.contains(&key(middle))
        && ends[0] != ends[1]
        && (0..SAMPLES).all(|at| ends.contains(&key(at)));
    let other = match order {
        Order::Ascending => sample[0],
        Order::Descending => sample[last],
    };
    (sample[slot.unwrap_or(middle)], two.then_some(other))
}

/// `quicksort` sorts `keys` so that the keys read in `order`: a part longer than `stop`
/// is split around a pivot, and a part of at most `stop` goes to the generated sort of the
/// type. The widest listing of the keys shape finishes a part above `stop` too, where the
/// type names a bound, and `PAIRS` decides which shape a part has, because no listing of a
/// pair is wider than the largest key-value listing. The smaller of the two parts of a
/// split is sorted before the larger part, so the calls that nest are the short calls and
/// the arrays that the calls touch are still in the cache.
/// The loop is the larger part of the last split, which is the part that would otherwise
/// cost a call per level, and `depth` counts the splits that the part has been through.
///
/// The two shapes of a part share the rounds: the keys alone, or the keys beside the
/// values of the pair. `PAIRS` decides which shape a part has, and `stop` counts keys or
/// pairs by the shape. The two steps that finish a part come from the caller in the shape
/// of the part: `listing` sorts a part with the generated listing that the dispatcher of
/// the type prices for the part and answers whether the listing ran, and `reference` sorts
/// a part the way Rust does.
#[allow(
    clippy::too_many_arguments,
    reason = "a round needs the part, its order, its depth, its stop length and the two steps \
              that finish a part, and each of them changes from one caller to the next"
)]
fn quicksort<T: Part, const PAIRS: bool>(
    token: Avx512,
    mut keys: &mut [T],
    mut values: &mut [T::Value],
    order: Order,
    mut depth: usize,
    stop: usize,
    listing: impl Fn(Avx512, &mut [T], &mut [T::Value], Order) -> bool + Copy,
    reference: impl Fn(&mut [T], &mut [T::Value], Order) + Copy,
) {
    // The widest listing finishes a part of the keys alone above the stop length, which
    // the dispatcher of a pair never does: the dispatcher of a pair declines above the
    // largest key-value listing, so the rounds keep a pair splitting until the rounds' own
    // stop length.
    let listed = if PAIRS { None } else { T::LISTED };
    loop {
        // A part that holds one key reads in order already, and with few distinct keys the
        // rounds make such parts. The read ends at the first key that differs, so an ordinary
        // part pays one register.
        if keys.len() >= T::LANES && T::all_equal(token, keys, keys[0]) {
            return;
        }
        // A part of at most the stop length goes to the dispatcher of the type. Above the
        // stop length, a part that the widest listing covers goes to a listing instead of
        // another round, because for some types the half of the network that the padding of
        // the listing wastes costs less than a round and the two listings of the parts a
        // round makes.
        let listed = listed.is_some_and(|from| (from..=LARGEST_GENERATED).contains(&keys.len()));
        if (keys.len() <= stop || listed) && !splits_two(token, keys) {
            if keys.len() >= 2 && !listing(token, keys, values, order) {
                reference(keys, values, order);
            }
            return;
        }
        if depth >= DEPTH_LIMIT {
            // A split that goes wrong has cost more than a whole sort of the part would.
            // Rust's sort carries guards against an input that splits badly.
            reference(keys, values, order);
            counted();
            return;
        }
        depth += 1;
        let (pivot, other) = pivot::<T>(token, keys, order);
        let mid = if let Some(other) = other {
            let (mid, two) = T::split_two::<PAIRS>(token, keys, values, pivot, other, order);
            if two {
                return;
            }
            mid
        } else {
            T::split::<PAIRS>(token, keys, values, pivot, order, false)
        };
        if mid == 0 {
            // Nothing sorts before the pivot, so the pivot is the first value of the
            // part in the order of the call. One more split brings all of the copies of
            // the pivot together at the front, and the copies are sorted as the copies
            // stand.
            let copies = T::split::<PAIRS>(token, keys, values, pivot, order, true);
            keys = &mut keys[copies..];
            values = &mut values[if PAIRS { copies } else { 0 }..];
            continue;
        }
        let (front, back) = keys.split_at_mut(mid);
        // A part of keys alone hands an empty slice of values, which stays empty.
        let (carried, behind) = values.split_at_mut(if PAIRS { mid } else { 0 });
        let (nested, nested_values);
        if front.len() < back.len() {
            (nested, nested_values, keys, values) = (front, carried, back, behind);
        } else {
            (nested, nested_values, keys, values) = (back, behind, front, carried);
        }
        quicksort::<T, PAIRS>(
            token,
            nested,
            nested_values,
            order,
            depth,
            stop,
            listing,
            reference,
        );
    }
}

/// The longest part that goes to a listing whatever the keys are.
pub(crate) const LISTED: usize = 64;

/// `splits_two` returns whether a part of more than [`LISTED`] keys starts with a register of
/// at most two different keys. One split sorts a part of two different keys, and a listing does
/// the whole work of the size of the listing.
fn splits_two<T: Part>(token: Avx512, keys: &[T]) -> bool {
    keys.len() > LISTED && T::opens_with_two(token, keys)
}

/// `keys_listing` and `keys_reference` are the two steps that finish a part of keys alone,
/// in the shape that [`quicksort`] calls the two steps with: such a part hands an empty slice
/// of values.
fn keys_listing<T: Part>(token: Avx512, keys: &mut [T], _: &mut [T::Value], order: Order) -> bool {
    T::finish(token, keys, order)
}

/// See [`keys_listing`].
fn keys_reference<T: Part>(keys: &mut [T], _: &mut [T::Value], order: Order) {
    T::sort_reference(keys, order);
}

/// `counted` records that a part went to Rust's sort because the rounds split the part too
/// many times, which is what the test of the guard reads.
fn counted() {
    #[cfg(test)]
    FALLBACKS.set(FALLBACKS.get() + 1);
}

#[cfg(test)]
thread_local! {
    /// The count of parts of the thread that the rounds gave to Rust's sort because of the
    /// split guard.
    static FALLBACKS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// `sort` sorts `values` with the split rounds and the generated sorts, and returns whether
/// the rounds took the slice. The rounds take a slice of the switch length of the type or
/// more, and a part of the stop length of the type or less goes to a generated listing. The
/// rounds take the type only when the processor runs the split steps of the type: a type
/// that needs an extension beyond the [`Avx512`] token declines the call.
///
/// A descending part is split so that the values which sort first stand at the front of the
/// part, which is the walk of the ascending order. The alternative, the ascending sort of
/// the whole slice and a reverse of the answer, walks the slice once more and costs more
/// than the compare that the split already makes. Mapping the bits of a float to the keys of
/// the float, sorting the keys, and mapping the keys back costs more too, beside the extra
/// mapping of the register that a step loads as the step compares the register
/// (`docs/research-large-arrays.md`).
pub(crate) fn sort<T: Part>(token: Avx512, values: &mut [T], order: Order) -> bool {
    // The read of the first keys needs the processor features of the split steps.
    if !T::split_supported() || values.len() < T::SWITCH && !splits_two(token, values) {
        return false;
    }
    // The shape of the keys alone reads nothing of the values, so an empty slice stands for
    // the array of values that the call lacks.
    quicksort::<T, false>(
        token,
        values,
        &mut [],
        order,
        0,
        T::STOP,
        keys_listing,
        keys_reference,
    );
    true
}

/// `sort_pairs` sorts `keys` in `order` and moves the value of `values` that entered beside
/// each key, with the split rounds and the generated key-value sorts of the parts, and
/// returns whether the rounds took the call. The rounds take the key type. `window` is the
/// largest count of pairs for which the rounds are the route of the key-value drop-in sort
/// (`kvdropin`), the figure of the measurements of that pair of types; zero names a pair of
/// types that never takes the rounds inside the family.
///
/// A pair takes the rounds, the pivot and the split guard of the keys alone. A pair with a
/// window splits down to [`SECOND_LARGEST_KV_GENERATED`] pairs at every count, because every
/// part of that count or fewer goes to the listing of the size that holds the part and keeps
/// the pairs of the part, and a part of up to the window costs less in another round than in
/// the listing of 256 pairs. A pair without a window splits down to [`LARGEST_KV_GENERATED`]
/// pairs rather than the 512 values of the keys alone, because above the count no key-value
/// listing exists to keep the pairs, and for the pair the listing of 256 pairs is the
/// cheaper route at every count of the family.
pub(crate) fn sort_pairs<T: Part + KvKey<Value = <T as Part>::Value>>(
    token: Avx512,
    keys: &mut [T],
    values: &mut [<T as Part>::Value],
    order: Order,
    window: usize,
) -> bool {
    // The split steps move the values through a pointer, and count the keys alone.
    assert_eq!(keys.len(), values.len(), "one value stands beside one key");
    let in_window = (SECOND_LARGEST_KV_GENERATED + 1..=window).contains(&keys.len());
    if keys.len() <= LARGEST_KV_GENERATED && !in_window && !splits_two(token, keys) {
        return false;
    }
    let stop = if window == 0 {
        LARGEST_KV_GENERATED
    } else {
        SECOND_LARGEST_KV_GENERATED
    };
    quicksort::<T, true>(
        token,
        keys,
        values,
        order,
        0,
        stop,
        <T as KvKey>::sort_generated,
        <T as KvKey>::sort_reference,
    );
    true
}

/// `vbmi2` tells whether the processor runs `vpcompressw`, the compress store of 16-bit
/// values. The check of [`Avx512`] stops short of AVX-512 VBMI2, so the long-list sort of the
/// two types of 16 bits asks the question of the processor. The check reads the processor
/// once and keeps the answer, as every feature check of the tokens does
/// (`docs/design-rules.md` rule 10).
pub(crate) fn vbmi2() -> bool {
    #[cfg(test)]
    if let Some(answer) = VBMI2.get() {
        return answer;
    }
    std::arch::is_x86_feature_detected!("avx512vbmi2")
}

#[cfg(test)]
thread_local! {
    /// What [`vbmi2`] answers when a test names a processor that lacks the extension.
    /// `None` asks the processor.
    static VBMI2: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
mod tests {
    use sortnet_testkit::key::KeyDomain;
    use sortnet_testkit::timing::SEED;
    use sortnet_testkit::{Element, Rng, agree, expected, keeps};

    use super::*;
    use crate::shapes::check_shapes;

    /// The longest length of the short split check. The length is past the shortest region that
    /// the block loop runs on for every width, so the check covers both loops of a step.
    const SHORT_LENGTH: usize = 3 * MIN_BLOCK_REGISTERS * 16 + 40;
    const _: () = assert!(SHORT_LENGTH > MIN_BLOCK_REGISTERS * u16::LANES);

    /// The orders of every check.
    const ORDERS: [Order; 2] = [Order::Ascending, Order::Descending];

    /// `token` returns the processor that the rounds need, and nothing when the processor is
    /// missing.
    fn token() -> Option<Avx512> {
        let found = crate::dropin::avx512();
        if found.is_none() {
            eprintln!("no AVX-512 on this processor, so the split steps do not run");
        }
        found
    }

    /// `every_round_type!` applies one check to the eight types that the rounds take. The two
    /// types of 16 bits stand only where the processor runs the compressing store of the steps.
    macro_rules! every_round_type {
        ($check:ident $(, $argument:expr)*) => {
            $check::<u32>($($argument),*);
            $check::<i32>($($argument),*);
            $check::<f32>($($argument),*);
            $check::<u64>($($argument),*);
            $check::<i64>($($argument),*);
            $check::<f64>($($argument),*);
            $check::<crate::N64>($($argument),*);
            if vbmi2() {
                $check::<u16>($($argument),*);
                $check::<i16>($($argument),*);
            }
        };
    }

    /// `check_two` splits slices of two different keys, with a third key at every place in turn
    /// and then without a third key. The step has to put every key on the right side, and says
    /// that no third key stands in the slice only where none does. The first register shows a
    /// third key in the same way.
    fn check_two<T: Part + Element>(token: Avx512) {
        let mut rng = Rng::new(SEED);
        let mut three: Vec<T> = Vec::new();
        while three.len() < 3 {
            let key = T::random(&mut rng);
            if three.iter().all(|other| T::key(*other) != T::key(key)) {
                three.push(key);
            }
        }
        let three = expected(&three, Order::Ascending);
        let lengths =
            (2..=2 * T::LANES + 1).chain([MIN_BLOCK_REGISTERS * T::LANES + 3 * T::LANES / 2]);
        for (order, length) in ORDERS
            .into_iter()
            .flat_map(|order| lengths.clone().map(move |length| (order, length)))
        {
            let (pivot, other) = match order {
                Order::Ascending => (three[2], three[0]),
                Order::Descending => (three[0], three[2]),
            };
            for third in 0..=length {
                let mut keys: Vec<T> = (0..length)
                    .map(|_| three[2 * (rng.next_u64() % 2) as usize])
                    .collect();
                if third < length {
                    keys[third] = three[1];
                }
                let first = keys
                    .iter()
                    .filter(|key| T::key(**key) != T::key(pivot))
                    .count();
                let opens = length >= T::LANES && {
                    let mut seen: Vec<i64> =
                        keys[..T::LANES].iter().map(|key| T::key(*key)).collect();
                    seen.sort_unstable();
                    seen.dedup();
                    seen.len() <= 2
                };
                assert_eq!(
                    T::opens_with_two(token, &keys),
                    opens,
                    "{length} keys, third at {third}"
                );
                let answer = T::split_two::<false>(token, &mut keys, &mut [], pivot, other, order);
                assert_eq!(
                    answer,
                    (first, third == length),
                    "{length} keys, third at {third}"
                );
                let sides = keys[..first]
                    .iter()
                    .all(|key| T::key(*key) != T::key(pivot))
                    && keys[first..]
                        .iter()
                        .all(|key| T::key(*key) == T::key(pivot));
                assert!(sides, "{length} keys, third at {third}");
            }
        }
    }

    #[test]
    fn a_split_of_two_keys_sees_a_third_key_at_every_place() {
        if let Some(token) = token() {
            every_round_type!(check_two, token);
        }
    }

    /// `check_split` splits `length` values around a pivot. The values that sort before the
    /// pivot, and the copies of the pivot with `keeps_equal`, stand below the place that the
    /// step returned, the rest above, and no value is lost. An odd length holds few distinct
    /// values, so copies of the pivot are common. The edge values of a float are drawn too.
    fn check_split<T: Part + KeyDomain>(
        token: Avx512,
        length: usize,
        order: Order,
        keeps_equal: bool,
        rng: &mut Rng,
    ) {
        let draw = if length.is_multiple_of(2) {
            T::random
        } else {
            T::small
        };
        let mut keys: Vec<T> = (0..length).map(|_| draw(rng)).collect();
        let wanted = expected(&keys, Order::Ascending);
        let pivot = keys[length / 2];
        let mid = T::split::<false>(token, &mut keys, &mut [], pivot, order, keeps_equal);
        let first = |value: &T| {
            let (key, pivot) = (KeyDomain::key(*value), KeyDomain::key(pivot));
            let before = match order {
                Order::Ascending => key < pivot,
                Order::Descending => key > pivot,
            };
            before || (keeps_equal && key == pivot)
        };
        let what = || {
            let name = std::any::type_name::<T>();
            format!("{length} {name} around {pivot:?}, {order:?}, {keeps_equal}, seed {SEED:#X}")
        };
        assert!(keys[..mid].iter().all(first), "the front of {}", what());
        assert!(!keys[mid..].iter().any(first), "the back of {}", what());
        assert!(keeps(&keys, &wanted), "the values of {}", what());
    }

    /// Every split step of every type leaves each value on the side that the order of the
    /// call puts the value, at every length up to [`SHORT_LENGTH`] and at two lengths past the
    /// largest generated size.
    #[test]
    fn a_split_leaves_every_value_on_the_side_it_belongs_on() {
        let Some(token) = token() else { return };
        let mut rng = Rng::new(SEED);
        for length in (1..=SHORT_LENGTH).chain([10_000, 10_001]) {
            for order in ORDERS {
                for keeps_equal in [false, true] {
                    every_round_type!(check_split, token, length, order, keeps_equal, &mut rng);
                }
            }
        }
    }

    /// `check_one_value` reads parts of copies of the value that sorts last, at lengths around
    /// one register and at lengths that the rounds take. The read answers yes, and no as soon as
    /// another edge value stands at the front, in the middle or at the back.
    fn check_one_value<T: Part + Element>(token: Avx512) {
        let edges = expected(&T::edges(), Order::Ascending);
        let last = edges[edges.len() - 1];
        let lanes = T::LANES;
        for length in [
            lanes,
            lanes + 1,
            2 * lanes - 1,
            2 * lanes,
            3 * lanes + 5,
            513,
            10_000,
        ] {
            let what = std::any::type_name::<T>();
            let mut part = vec![last; length];
            assert!(T::all_equal(token, &part, last), "{length} {what}");
            for place in [0, length / 2, length - 1] {
                for &edge in edges.iter().filter(|edge| !T::same(**edge, last)) {
                    part[place] = edge;
                    let equal = T::all_equal(token, &part, last);
                    assert!(!equal, "{edge:?} at {place} of {length} {what}");
                }
                part[place] = last;
            }
        }
    }

    #[test]
    fn the_read_of_a_part_sees_every_value_of_it() {
        let Some(token) = token() else { return };
        every_round_type!(check_one_value, token);
    }

    /// `check_rounds` sorts `length` values of one type with the rounds from every shape of
    /// input. The rounds have to take every length that the generated listings do not finish.
    fn check_rounds<T: Part + Element>(token: Avx512, rng: &mut Rng, length: usize) {
        for order in ORDERS.into_iter().filter(|_| length > T::STOP) {
            check_shapes(rng, length, order, |values: &mut [T], order| {
                sort(token, values, order)
            });
        }
    }

    /// The rounds sort the eight types at every length up to 2,000 values and at three lengths
    /// well above. The first lengths stand around [`Part::STOP`] and [`Part::LISTED`] of the
    /// types of 64 bits.
    #[test]
    fn the_rounds_sort_the_eight_types_as_rusts_sort_does() {
        let Some(token) = token() else { return };
        let mut rng = Rng::new(SEED);
        let short = [257, 258, 448, 449, 450].into_iter();
        for length in short.chain(512..=2_000).chain([5_000, 20_000, 65_536]) {
            every_round_type!(check_rounds, token, &mut rng, length);
        }
    }

    /// A part that the rounds enter at [`DEPTH_LIMIT`] depth goes to Rust's sort and the
    /// count of fallbacks rises to one, and the part at depth zero is sorted by the networks
    /// and the count stays zero. The guard keeps a bad input off a quadratic run.
    #[test]
    fn a_part_split_past_the_guard_goes_to_rusts_sort_and_is_counted() {
        let Some(token) = token() else { return };
        let input: Vec<u32> = (0..4_000_u32)
            .map(|place| place.wrapping_mul(2_654_435_761))
            .collect();
        for order in ORDERS {
            for (depth, fallbacks) in [(DEPTH_LIMIT, 1), (0, 0)] {
                FALLBACKS.set(0);
                let mut values = input.clone();
                quicksort::<u32, false>(
                    token,
                    &mut values,
                    &mut [],
                    order,
                    depth,
                    u32::STOP,
                    keys_listing,
                    keys_reference,
                );
                assert_eq!(FALLBACKS.get(), fallbacks, "{order:?} from depth {depth}");
                let wanted = expected(&input, order);
                assert!(agree(&values, &wanted), "{order:?} from depth {depth}");
            }
        }
    }

    /// `check_declines` hands 1,000 values of `T` to the rounds, which decline the call and
    /// write nothing into the slice, and then to the drop-in sort, which answers as Rust's sort
    /// does.
    fn check_declines<T: Rounds + Element>(token: Avx512) {
        let mut rng = Rng::new(SEED);
        let input: Vec<T> = (0..1_000).map(|_| T::random(&mut rng)).collect();
        for order in ORDERS {
            let name = std::any::type_name::<T>();
            let what = format!("{name} {order:?}, seed {SEED:#X}");
            let mut values = input.clone();
            assert!(!<T as Rounds>::sort(token, &mut values, order), "{what}");
            assert!(agree(&values, &input), "the rounds wrote {what}");
            crate::sort_unstable_with_order(&mut values, order);
            assert!(agree(&values, &expected(&input, order)), "{what}");
        }
    }

    /// The rounds have no split steps for the two types of 8 bits, and for the two types of 16
    /// bits on a processor without `vpcompressw`. The override of [`vbmi2`] stands in for that
    /// processor, because no machine that runs the project lacks the extension.
    #[test]
    fn a_type_without_split_steps_goes_to_another_sort() {
        let Some(token) = token() else { return };
        check_declines::<u8>(token);
        check_declines::<i8>(token);
        VBMI2.set(Some(false));
        check_declines::<u16>(token);
        check_declines::<i16>(token);
        VBMI2.set(None);
    }
}
