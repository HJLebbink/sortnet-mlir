//! `qsort` is the long-list sort of the drop-in sort of design decision D21. From the
//! switch length of the element type, the rounds split a slice around a pivot until the
//! parts are short enough for the generated sorts, and the generated sorts finish the
//! parts.
//!
//! A split step loads one register of values, compares the values with the pivot, and
//! moves the two sides with two compressing stores. The values that do not fill a
//! register make one step of their own, under a mask. The pivot is the middle value of a sample taken at the
//! middle of each bucket of the part, so the two sides of a split stay near equal and the
//! count of rounds stays down.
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
//! the extra extension: on a processor without VBMI2, the long slices of the two types
//! keep Rust's sort. The two types of 8 bits have no compress instruction that reaches a
//! value, so the counting module counts the two types instead.

use crate::Avx512;

use crate::dropin::{LARGEST_GENERATED, Order, SortElement};
use crate::kvdropin::KvElement;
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
}

/// `Part` is the code the split rounds need of one element type: the four split steps,
/// the generated sort that finishes a part, and the key that the pivot sample sorts on.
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
    const STOP: usize = LARGEST_GENERATED;

    /// `LISTED` is the shortest part, longer than [`Part::STOP`], that the rounds hand back
    /// to the widest generated listing instead of splitting: the dispatcher finishes a part
    /// of `LISTED` to 512 values, a longer part is split again, and a type whose rounds
    /// split every part above the stop length names no bound, by answering with `None`.
    /// The band above the stop length exists because the masked listing of
    /// 512 values runs half of the network of the listing over places that hold nothing,
    /// which for the comparison and the key of one type costs less than a round and the two
    /// listings of the two parts a round makes, and for the others costs more.
    const LISTED: Option<usize> = None;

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

    /// `key` returns the whole number whose order stands in the order of the type, which
    /// is what the pivot sample is sorted on.
    fn key(value: Self) -> i64;

    /// `all_equal` reports whether every key of the part is `value`, which is the state
    /// that needs no round and no listing: the part already reads in the order the caller
    /// asked for. The caller passes a part of at least one register of the type.
    fn all_equal(token: Avx512, keys: &[Self], value: Self) -> bool;

    /// `split_supported` reports whether the processor runs the split steps of the type.
    /// The [`Avx512`] token of the caller proves the moves that every type with a long-list
    /// sort shares. A type whose steps need an extension beyond that token answers for the
    /// extension here, and a processor that does not offer the extension keeps Rust's sort
    /// for the slices of the type.
    fn split_supported() -> bool {
        true
    }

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
/// key the pivot stays in the middle, because the read of the part answers for the part,
/// and no round is spent on the part.
///
/// The second answer says whether the whole sample is one value, which is the question
/// that asks [`Part::all_equal`] whether the part holds that value too, before a round is
/// spent on the part. The sample cannot answer the question alone: the sample reads a part
/// of two distinct values as one value one time in two to the power of the count of the
/// sample.
fn pivot<T: Part>(token: Avx512, values: &[T], order: Order) -> (T, bool) {
    let step = values.len() / (2 * SAMPLES);
    let mut sample: [T; SAMPLES] = std::array::from_fn(|bucket| values[step * (2 * bucket + 1)]);
    let sorted = T::finish(token, &mut sample, Order::Ascending);
    assert!(sorted, "a generated listing holds {SAMPLES} values");
    let one_value = T::key(sample[0]) == T::key(sample[SAMPLES - 1]);
    let middle = SAMPLES / 2;
    // The end of the sample whose key leaves a round of the order with nothing to move,
    // and the side of the middle slot where the other keys of the sample sit.
    let (end, above) = match order {
        Order::Ascending => (0, true),
        Order::Descending => (SAMPLES - 1, false),
    };
    let mut slot = middle;
    if !one_value && T::key(sample[middle]) == T::key(sample[end]) {
        let middle_key = T::key(sample[middle]);
        let other = if above {
            (middle + 1..SAMPLES).find(|&at| T::key(sample[at]) != middle_key)
        } else {
            (0..middle)
                .rev()
                .find(|&at| T::key(sample[at]) != middle_key)
        };
        if let Some(next) = other {
            slot = next;
        }
    }
    (sample[slot], one_value)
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
    keys: &mut [T],
    values: &mut [T::Value],
    order: Order,
    depth: usize,
    stop: usize,
    listing: impl Fn(Avx512, &mut [T], &mut [T::Value], Order) -> bool + Copy,
    reference: impl Fn(&mut [T], &mut [T::Value], Order) + Copy,
) {
    let mut keys = keys;
    let mut values = values;
    let mut depth = depth;
    // The widest listing finishes a part of the keys alone above the stop length, which
    // the dispatcher of a pair never does: the dispatcher of a pair declines above the
    // largest key-value listing, so the rounds keep a pair splitting until the rounds' own
    // stop length.
    let listed = if PAIRS { None } else { T::LISTED };
    loop {
        // A part of at most the stop length goes to the dispatcher of the type. Above the
        // stop length, a part that the widest listing covers goes to a listing instead of
        // another round, because for some types the half of the network that the padding of
        // the listing wastes costs less than a round and the two listings of the parts a
        // round makes.
        if keys.len() <= stop
            || listed.is_some_and(|listed| (listed..=LARGEST_GENERATED).contains(&keys.len()))
        {
            // A part that holds one key reads in order already. With few distinct keys the
            // rounds make such parts below the stop length, where the equal read a step
            // further down never sees the parts. The read ends at the first key that
            // differs, so an ordinary part pays one register.
            if keys.len() >= T::LANES && T::all_equal(token, keys, keys[0]) {
                return;
            }
            finish(token, keys, values, order, listing, reference);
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
        let (pivot, sample_is_one_value) = pivot::<T>(token, keys, order);
        // A part whose whole sample is one value may be all of that value, which is the
        // state a round has nothing left to do: the part already reads in the order the
        // caller asked for, whatever the order of the copies of the pivot is. The read of
        // the part answers for the sample, which is too small to answer alone.
        if sample_is_one_value && T::all_equal(token, keys, pivot) {
            return;
        }
        let mid = T::split::<PAIRS>(token, keys, values, pivot, order, false);
        if mid == 0 {
            // Nothing sorts before the pivot, so the pivot is the first value of the
            // part in the order of the call. One more split brings all of the copies of
            // the pivot together at the front, and the copies are sorted as the copies
            // stand.
            let copies = T::split::<PAIRS>(token, keys, values, pivot, order, true);
            let (_, rest_keys, _, rest_values) = cut::<T, PAIRS>(keys, values, copies);
            keys = rest_keys;
            values = rest_values;
            continue;
        }
        let (left_keys, right_keys, left_values, right_values) = cut::<T, PAIRS>(keys, values, mid);
        if left_keys.len() < right_keys.len() {
            quicksort::<T, PAIRS>(
                token,
                left_keys,
                left_values,
                order,
                depth,
                stop,
                listing,
                reference,
            );
            keys = right_keys;
            values = right_values;
        } else {
            quicksort::<T, PAIRS>(
                token,
                right_keys,
                right_values,
                order,
                depth,
                stop,
                listing,
                reference,
            );
            keys = left_keys;
            values = left_values;
        }
    }
}

/// `cut` divides the keys of a part and the values of the pair at `mid`, the count the
/// rounds split the part at. The rounds hand a part that moves no value an empty slice of
/// values, and an empty slice stays empty however the slice is cut, so `cut` checks `mid`
/// against the length of the values only when the values travel beside the keys.
#[allow(
    clippy::type_complexity,
    reason = "the answer is the two halves of a part, each of them a slice of keys beside \
              a slice of values, and the four pieces of it are what the caller needs"
)]
fn cut<'key, 'value, T: Part, const PAIRS: bool>(
    keys: &'key mut [T],
    values: &'value mut [T::Value],
    mid: usize,
) -> (
    &'key mut [T],
    &'key mut [T],
    &'value mut [T::Value],
    &'value mut [T::Value],
) {
    let (before, after) = keys.split_at_mut(mid);
    let (before_values, after_values) = values.split_at_mut(if PAIRS { mid } else { 0 });
    (before, after, before_values, after_values)
}

/// `finish` sorts a part the rounds left short enough: the generated sort of design
/// decision D21, and Rust's sort for a part the dispatcher does not hold.
fn finish<T: Part>(
    token: Avx512,
    keys: &mut [T],
    values: &mut [T::Value],
    order: Order,
    listing: impl Fn(Avx512, &mut [T], &mut [T::Value], Order) -> bool,
    reference: impl Fn(&mut [T], &mut [T::Value], Order),
) {
    if !(keys.len() > 1 && listing(token, keys, values, order)) {
        reference(keys, values, order);
    }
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
    FALLBACKS.with(|count| count.set(count.get() + 1));
}

#[cfg(test)]
thread_local! {
    /// The count of parts of the thread that the rounds gave to Rust's sort because of the
    /// split guard.
    static FALLBACKS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// `fallbacks` returns the count of parts of the thread that the rounds gave to Rust's
/// sort because the rounds split the parts [`DEPTH_LIMIT`] times.
#[cfg(test)]
fn fallbacks() -> u32 {
    FALLBACKS.with(std::cell::Cell::get)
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
    if values.len() < T::SWITCH || !T::split_supported() {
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
pub(crate) fn sort_pairs<T: Part + KvElement<Value = <T as Part>::Value>>(
    token: Avx512,
    keys: &mut [T],
    values: &mut [<T as Part>::Value],
    order: Order,
    window: usize,
) -> bool {
    let in_window = (SECOND_LARGEST_KV_GENERATED + 1..=window).contains(&keys.len());
    if keys.len() <= LARGEST_KV_GENERATED && !in_window {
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
        <T as KvElement>::sort_generated,
        <T as KvElement>::sort_reference,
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
    if let Some(answer) = VBMI2.with(|asked| asked.get()) {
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
    use sortnet_testkit::timing::SEED;
    use sortnet_testkit::{Element, Order as Wanted, Rng, expected, keeps};

    use super::*;
    use crate::shapes::check_shapes;

    /// The longest length of the short split check: three blocks of the width of 32 bits and
    /// 40 values past the last block, which is past the shortest region the block loop runs on
    /// for every width, so both loops of a step are covered.
    const SHORT_LENGTH: usize = 3 * MIN_BLOCK_REGISTERS * 16 + 40;

    /// The lengths of the long split check: the shortest region the block loop runs on for
    /// the width of 64 bits, the last length of [`SHORT_LENGTH`], and two lengths past the
    /// largest generated size, which is the length that the rounds take a slice over.
    const LONG_LENGTHS: [usize; 4] = [MIN_BLOCK_REGISTERS * 8, SHORT_LENGTH, 1_000, 10_000];

    /// `token` returns the processor that the rounds need, and nothing when the processor is
    /// missing.
    fn token() -> Option<Avx512> {
        let found = crate::dropin::avx512();
        if found.is_none() {
            eprintln!("no AVX-512 on this processor, so the split steps do not run");
        }
        found
    }

    /// `check_split` splits `length` values around a pivot and holds the step to the promise
    /// of the step: every value that sorts before the pivot stands below the split that the
    /// step returned, the rest of the values above the split, and the slice holds the values
    /// that the slice held before the call.
    fn check_split<T: Part + Element>(
        token: Avx512,
        length: usize,
        order: Order,
        keeps_equal: bool,
        rng: &mut Rng,
    ) {
        let mut input: Vec<T> = if length.is_multiple_of(2) {
            (0..length).map(|_| T::random(rng)).collect()
        } else {
            // Values drawn from few distinct values, so that copies of the pivot are common
            // and the check covers the split of the copies too.
            (0..length).map(|_| T::small(rng)).collect()
        };
        let wanted = expected(&input, Wanted::Ascending);
        let pivot = input[length / 2];
        let mid = T::split::<false>(token, &mut input, &mut [], pivot, order, keeps_equal);
        let sorts_below = |value: T| {
            let below = T::key(value) != T::key(pivot);
            let first = match order {
                Order::Ascending => T::key(value) < T::key(pivot),
                Order::Descending => T::key(value) > T::key(pivot),
            };
            if keeps_equal { !below || first } else { first }
        };
        assert!(
            input[..mid].iter().all(|&value| sorts_below(value)),
            "{} values of {} split around {:?} in {order:?} keep {:?} at or above the split \
             of {mid} ({} of them)",
            length,
            std::any::type_name::<T>(),
            pivot,
            input[..mid]
                .iter()
                .copied()
                .max_by_key(|&value| T::key(value))
                .unwrap_or(pivot),
            mid,
        );
        assert!(
            input[mid..].iter().all(|&value| !sorts_below(value)),
            "{} values of {} split around {:?} in {order:?} send {:?} below the split of \
             {mid}",
            length,
            std::any::type_name::<T>(),
            pivot,
            input[mid..]
                .iter()
                .copied()
                .min_by_key(|&value| T::key(value))
                .unwrap_or(pivot),
        );
        assert!(
            keeps(&input, &wanted),
            "{} values of {} lost or made a value in the split around {:?} (seed {SEED:#X})",
            length,
            std::any::type_name::<T>(),
            pivot,
        );
    }

    /// The eight types that the rounds take, listed once. Each `every_round_type!` call
    /// applies one check of the module to all eight types, which is how a type that joins
    /// the rounds joins every check of the module at once. The two types of 16 bits stand
    /// only where the processor runs the compress store that the steps of the two types are
    /// built from, which the read of a part shares with the steps.
    macro_rules! every_round_type {
        ($check:ident $(, $argument:expr)*) => {
            $check::<u32>($($argument),*);
            $check::<i32>($($argument),*);
            $check::<f32>($($argument),*);
            $check::<u64>($($argument),*);
            $check::<i64>($($argument),*);
            $check::<f64>($($argument),*);
            if vbmi2() {
                $check::<u16>($($argument),*);
                $check::<i16>($($argument),*);
            }
        };
    }

    /// Every split step of every type leaves each value on the side that the order of the
    /// call puts the value, at every length from one value to [`SHORT_LENGTH`] and at the
    /// lengths of [`LONG_LENGTHS`].
    #[test]
    fn a_split_leaves_every_value_on_the_side_it_belongs_on() {
        let Some(token) = token() else { return };
        let mut rng = Rng::new(SEED);
        let lengths = (1..=SHORT_LENGTH).chain(LONG_LENGTHS);
        for length in lengths {
            for order in [Order::Ascending, Order::Descending] {
                for keeps_equal in [false, true] {
                    every_round_type!(check_split, token, length, order, keeps_equal, &mut rng);
                }
            }
        }
    }

    /// `check_one_value` holds the read of a part to the two answers of the read. A part that
    /// is `length` copies of the value that sorts last is that value to the read, which is
    /// the answer that stops the rounds on the part. The part with one other edge value put
    /// at `place` is not that value to the read, which is the answer that sends the part to a
    /// round. A read that missed one value of the part would answer the second question as
    /// the read answers the first, and the round that follows would never run.
    fn check_one_value<T: Part + Element>(token: Avx512, length: usize, place: usize) {
        let mut edges = T::edges();
        T::reference(&mut edges);
        let last = edges[edges.len() - 1];
        let whole = vec![last; length];
        assert!(
            T::all_equal(token, &whole, last),
            "a part of {length} copies of the value that sorts last of {} is not that \
             value to the read",
            std::any::type_name::<T>(),
        );
        for edge in &edges {
            if T::same(*edge, last) {
                continue;
            }
            let mut part = whole.clone();
            part[place] = *edge;
            assert!(
                !T::all_equal(token, &part, last),
                "the read of {length} copies of the value that sorts last of {} missed the \
                 value that sorts first of it at place {place}",
                std::any::type_name::<T>(),
            );
        }
    }

    /// `check_one_value_over_lengths` runs [`check_one_value`] of one type at the lengths
    /// around one register of the type and at the lengths that the rounds take, with the
    /// other edge value beside the copies at the front, in the middle, and at the back.
    fn check_one_value_over_lengths<T: Part + Element>(token: Avx512) {
        for length in [
            T::LANES,
            T::LANES + 1,
            2 * T::LANES - 1,
            2 * T::LANES,
            3 * T::LANES + 5,
            513,
            10_000,
        ] {
            for place in [0, length / 2, length - 1] {
                check_one_value::<T>(token, length, place);
            }
        }
    }

    /// The read of a part sees every value of the part: the read answers for a part of copies
    /// of the value that sorts last, and against a part of equal length that holds one other
    /// edge value at the front, in the middle, or at the back of the part.
    #[test]
    fn the_read_of_a_part_sees_every_value_of_it() {
        let Some(token) = token() else { return };
        every_round_type!(check_one_value_over_lengths, token);
    }

    /// The split check walks every length up to [`SHORT_LENGTH`], which is past the shortest
    /// region the block loop runs on for every width. A range that stopped short of the
    /// length would check the single register loop alone, because the block loop needs a region
    /// of [`MIN_BLOCK_REGISTERS`] registers.
    #[test]
    fn the_split_checks_reach_the_block_loop_of_every_width() {
        for (element, lanes) in [
            ("u16", u16::LANES),
            ("u32", u32::LANES),
            ("u64", u64::LANES),
        ] {
            assert!(
                SHORT_LENGTH > MIN_BLOCK_REGISTERS * lanes,
                "the split check stops at {SHORT_LENGTH} values, which is short of the {} \
                 registers of {element} the block loop needs",
                MIN_BLOCK_REGISTERS,
            );
        }
    }

    /// The special values of the two float types split in the order of `total_cmp`: the keys
    /// of design decision D3 put NaN of either sign, both infinities, both zeros, and the
    /// largest and smallest normal values in one order that the split agrees with.
    #[test]
    fn the_edges_of_the_float_types_split_in_the_order_of_total_cmp() {
        let Some(token) = token() else { return };
        for length in [600, 1_000, 5_000] {
            for order in [Order::Ascending, Order::Descending] {
                for keeps_equal in [false, true] {
                    let mut rng = Rng::new(SEED + length as u64);
                    let mut edges: Vec<f32> = (0..length)
                        .map(|_| f32::from_bits(u32::random(&mut rng) & 0x8000_00ff))
                        .collect();
                    check_split::<f32>(token, length, order, keeps_equal, &mut rng);
                    edges.sort_unstable_by(f32::total_cmp);
                    assert!(
                        edges.windows(2).all(|pair| pair[0] <= pair[1]),
                        "{length} edge values of f32 came out of total_cmp unsorted"
                    );
                    let mut edges: Vec<f64> = (0..length)
                        .map(|_| f64::from_bits(u64::random(&mut rng) & 0x8000_0000_0000_00ff))
                        .collect();
                    check_split::<f64>(token, length, order, keeps_equal, &mut rng);
                    edges.sort_unstable_by(f64::total_cmp);
                    assert!(
                        edges.windows(2).all(|pair| pair[0] <= pair[1]),
                        "{length} edge values of f64 came out of total_cmp unsorted"
                    );
                }
            }
        }
    }

    /// `rounds` sorts `values` with the split rounds and returns whether the rounds took the
    /// slice. The caller stops before the call when the processor lacks AVX-512.
    fn rounds<T: Part>(values: &mut [T], order: Order) -> bool {
        sort(
            token().expect("the caller checked for AVX-512"),
            values,
            order,
        )
    }

    /// `check_rounds` sorts `length` values of one type with the rounds from every shape
    /// of input, which is the shape of a sort [`check_shapes`] asks for.
    fn check_rounds<T: Part + Element>(rng: &mut Rng, length: usize, order: Order) {
        check_shapes(rng, length, order, rounds::<T>);
    }

    /// The eight types that the rounds take, each sorted in both orders from every shape of
    /// input. The check sorts every length from one past the largest generated size to 2,000
    /// values, so no length in the range that the rounds take over is untried, beside the
    /// lengths well above the range.
    #[test]
    fn the_rounds_sort_the_eight_types_as_rusts_sort_does() {
        if token().is_none() {
            return;
        }
        let mut rng = Rng::new(SEED);
        let lengths = (513..=2_000).chain([5_000, 20_000, 65_536]);
        for length in lengths {
            for order in [Order::Ascending, Order::Descending] {
                every_round_type!(check_rounds, &mut rng, length, order);
            }
        }
    }

    /// The three lengths that decide where a part goes, at the boundary and one value past
    /// the boundary: the shortest length that the rounds take and the largest size that a
    /// listing holds, and the shortest part that the widest listing finishes above the stop
    /// length, which the check also takes with one value below the bound. Only `f64` names
    /// the bound of the three types that the check runs. A part of a longer slice reaches the
    /// boundaries by the split of the rounds, which is why a slice of a thousand values stands
    /// beside the short slices.
    #[test]
    fn the_boundaries_of_the_three_lengths_sort_as_rusts_sort_does() {
        if token().is_none() {
            return;
        }
        let mut rng = Rng::new(SEED);
        for length in [257, 258, 448, 449, 450, 512, 513, 1_000] {
            for order in [Order::Ascending, Order::Descending] {
                check_shapes(&mut rng, length, order, rounds::<u64>);
                check_shapes(&mut rng, length, order, rounds::<i64>);
                check_shapes(&mut rng, length, order, rounds::<f64>);
            }
        }
    }

    /// A part that the rounds enter at [`DEPTH_LIMIT`] depth goes to Rust's sort and the
    /// count of fallbacks rises to one, and the part at depth zero is sorted by the networks
    /// and the count stays zero. The guard keeps a bad input off a quadratic run.
    #[test]
    fn a_part_split_past_the_guard_goes_to_rusts_sort_and_is_counted() {
        let Some(token) = token() else { return };
        let input: Vec<u32> = (0..4_000u32)
            .map(|place| place.wrapping_mul(2654435761))
            .collect();
        for order in [Order::Ascending, Order::Descending] {
            let mut values = input.clone();
            quicksort::<u32, false>(
                token,
                &mut values,
                &mut [],
                order,
                DEPTH_LIMIT,
                u32::STOP,
                keys_listing,
                keys_reference,
            );
            assert_eq!(
                fallbacks(),
                1,
                "the part at the split guard did not go to Rust's sort"
            );
            let wanted = expected(&input, order);
            assert!(
                values.iter().zip(&wanted).all(|(&a, &b)| u32::same(a, b)),
                "the part the guard took over is not sorted in {order:?}"
            );

            FALLBACKS.with(|count| count.set(0));
            let mut values = input.clone();
            quicksort::<u32, false>(
                token,
                &mut values,
                &mut [],
                order,
                0,
                u32::STOP,
                keys_listing,
                keys_reference,
            );
            assert_eq!(
                fallbacks(),
                0,
                "a part the rounds split well went to Rust's sort"
            );
            let wanted = expected(&input, order);
            assert!(
                values.iter().zip(&wanted).all(|(&a, &b)| u32::same(a, b)),
                "the rounds do not sort 4,000 values in {order:?} (seed {SEED:#X})"
            );
        }
    }

    /// The two types of 8 bits decline the long-list sort, which is what leaves the long
    /// slices of the two types to the counting sort.
    #[test]
    fn the_two_types_of_8_bits_have_no_long_list_sort() {
        let Some(token) = token() else { return };
        let mut rng = Rng::new(SEED);
        for order in [Order::Ascending, Order::Descending] {
            check_no_long_sort::<u8>(token, &mut rng, order);
            check_no_long_sort::<i8>(token, &mut rng, order);
        }
    }

    /// `check_no_long_sort` answers that `T` has no long-list sort and leaves the handed slice
    /// unchanged.
    fn check_no_long_sort<T: Rounds + Element>(token: Avx512, rng: &mut Rng, order: Order) {
        let input: Vec<T> = (0..1_000).map(|_| T::random(rng)).collect();
        let mut values = input.clone();
        assert!(
            !<T as Rounds>::sort(token, &mut values, order),
            "a slice of 1,000 {} reached the long-list sort",
            std::any::type_name::<T>(),
        );
        assert!(
            values.len() == input.len() && values.iter().zip(&input).all(|(&a, &b)| T::same(a, b)),
            "the declined sort wrote into the slice of {}",
            std::any::type_name::<T>(),
        );
    }

    /// A processor without `vpcompressw` leaves the long slices of the two types of 16 bits
    /// to Rust's sort: the rounds decline the slices and write nothing into the slices, and
    /// the drop-in sort returns the answer of Rust's sort. The override of [`vbmi2`] stands
    /// in for the processor, because no machine that runs the project lacks the extension.
    #[test]
    fn a_processor_without_the_wide_compress_leaves_the_two_types_to_rusts_sort() {
        let Some(token) = token() else { return };
        let mut rng = Rng::new(SEED);
        for order in [Order::Ascending, Order::Descending] {
            ask_processor(false, || {
                check_declines::<u16>(token, &mut rng, order);
                check_declines::<i16>(token, &mut rng, order);
            });
        }
    }

    /// `ask_processor` runs `body` while [`vbmi2`] gives `answer` instead of asking the
    /// processor, and restores the earlier answer of [`vbmi2`] after `body` returns.
    fn ask_processor<R>(answer: bool, body: impl FnOnce() -> R) -> R {
        let asked = VBMI2.with(|processor| processor.replace(Some(answer)));
        let answer = body();
        VBMI2.with(|processor| processor.set(asked));
        answer
    }

    /// `check_declines` holds a processor whose answer of [`vbmi2`] the test overrides to the
    /// promise for `T`: the rounds decline the slice and leave every value of the slice where
    /// the rounds found the value, and the drop-in sort of the type returns what Rust's sort
    /// returns.
    fn check_declines<T: Part + Element>(token: Avx512, rng: &mut Rng, order: Order) {
        let input: Vec<T> = (0..1_000).map(|_| T::random(rng)).collect();
        let mut values = input.clone();
        assert!(
            !sort(token, &mut values, order),
            "{} reached the long-list sort of a processor without vpcompressw",
            std::any::type_name::<T>(),
        );
        assert!(
            values.len() == input.len() && values.iter().zip(&input).all(|(&a, &b)| T::same(a, b)),
            "the declined sort of {} wrote into the slice",
            std::any::type_name::<T>(),
        );
        crate::sort(&mut values, order);
        let wanted = expected(&input, order);
        assert!(
            values.len() == wanted.len()
                && values.iter().zip(&wanted).all(|(&a, &b)| T::same(a, b)),
            "the drop-in sort of {} does not answer as Rust's sort does for a processor \
             without vpcompressw (seed {SEED:#X})",
            std::any::type_name::<T>(),
        );
    }
}
