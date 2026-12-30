//! The split of the `split` module in whole registers (design decision D21): [`Splits`] holds
//! the split of each key type on each CPU feature set without a masked move.
//!
//! A split of single values stores every value at two places, and a processor completes one
//! store per cycle when the stores go to two places in turn. The split of `raw` stores a whole
//! register at two places instead. The lanes of the accepted keys stand at the front of the
//! register and the other lanes at the back, so both stores write the same register. The values
//! of a register of keys move with the shuffle of the keys.
//!
//! The choice of the side that the next block comes from is a jump. A select would make the
//! address of every load depend on the counts of the block before, so each block would wait for
//! the block before. The two sides take turns on most inputs, so a processor predicts the jump.

use crate::raw::split_values;

/// The registers of one block. On an Arm Cortex-X925, a split of 100,000 values takes more time
/// in blocks of four, and a split of 1,000 values takes more time in blocks of sixteen.
pub(crate) const BLOCK: usize = 8;

/// The distance in bytes between the block that a step reads and the block that a step asks the
/// memory for. The request saves time on a slice that is larger than the second-level cache: up
/// to a third on an Arm Cortex-X925, and up to a tenth on an Intel Core i9-11900K.
pub(crate) const AHEAD: isize = 2048;

/// `Splits` is the split of a slice of `K` on one CPU feature set. The type that implements the
/// trait is the capability token of the feature set.
pub(crate) trait Splits<K: Ord + Copy>: Copy {
    /// Whether a split moves the keys in registers, which pays also for a part that one
    /// generated function holds.
    const IN_REGISTERS: bool = false;

    /// `split` moves the accepted keys to the front of `keys` and every value of `values` with
    /// the key at the place of the value. The function returns the count of the accepted keys:
    /// the keys equal to `pivot` with `EQUAL`, and the keys below `pivot` without `EQUAL`. A
    /// value is an integer as wide as a key, or `()` for a split of keys alone.
    fn split<const EQUAL: bool, V: Copy>(
        self,
        keys: &mut [K],
        values: &mut [V],
        pivot: K,
    ) -> usize {
        split_values(keys, values, |key| accepts::<EQUAL, K>(key, pivot))
    }

    /// `split_two` is [`Splits::split`] at `pivot` for keys that seem to be `low` or `pivot`.
    /// The second result says that every key is one of the two, so each side of the split holds
    /// one key alone. A feature set without the answer returns false.
    fn split_two<V: Copy>(
        self,
        keys: &mut [K],
        values: &mut [V],
        low: K,
        pivot: K,
    ) -> (usize, bool) {
        let _ = low;
        (self.split::<false, V>(keys, values, pivot), false)
    }

    /// `turn` replaces every key of `keys` with the answer of `turned` for the key.
    fn turn(self, keys: &mut [K], turned: impl Fn(K) -> K) {
        turn_each::<1, K>(keys, turned);
    }
}

/// `turn_each` is [`Splits::turn`], which the compiler builds for the feature set of the caller, in
/// steps of four registers of `LANES` keys. A step writes each register in one store. A generated
/// function loads whole registers behind the pass, and a load of the keys of two stores waits until
/// both stores have reached the cache.
#[inline(always)]
pub(crate) fn turn_each<const LANES: usize, K: Copy>(keys: &mut [K], turned: impl Fn(K) -> K) {
    let (registers, rest) = keys.as_chunks_mut::<LANES>();
    let (fours, registers) = registers.as_chunks_mut::<4>();
    for four in fours {
        for register in four {
            *register = register.map(&turned);
        }
    }
    for register in registers {
        *register = register.map(&turned);
    }
    for key in rest {
        *key = turned(*key);
    }
}

/// `accepts` returns whether a split moves `key` to the front.
#[inline(always)]
pub(crate) fn accepts<const EQUAL: bool, K: Ord>(key: K, pivot: K) -> bool {
    if EQUAL { key == pivot } else { key < pivot }
}

/// `Rows` holds one shuffle of a register per set of accepted lanes. Bit `l` of the number of a
/// row stands for lane `l`.
#[repr(align(64))]
pub(crate) struct Rows<const UNITS: usize, const ROWS: usize>(pub(crate) [[u8; UNITS]; ROWS]);

/// `rows` returns the shuffles of a register of `UNITS` units, the bytes or the 32-bit words
/// that the shuffle instruction moves. A lane is `lane` units wide. Each row names the units of
/// the accepted lanes first, and then the units of the other lanes.
pub(crate) const fn rows<const UNITS: usize, const ROWS: usize>(lane: usize) -> Rows<UNITS, ROWS> {
    assert!(ROWS == 1 << (UNITS / lane), "one row per set of lanes");
    let mut rows = [[0; UNITS]; ROWS];
    let mut row = 0;
    while row < ROWS {
        let mut accepted = 0;
        let mut other = row.count_ones() as usize * lane;
        let mut unit = 0;
        while unit < UNITS {
            let place = if row >> (unit / lane) & 1 == 1 {
                &mut accepted
            } else {
                &mut other
            };
            rows[row][*place] = unit as u8;
            *place += 1;
            unit += 1;
        }
        row += 1;
    }
    Rows(rows)
}

/// The shuffles of the bytes of 16-byte registers, for lanes of 2 and 4 bytes.
pub(crate) static BYTES_BY_2: Rows<16, 256> = rows(2);
pub(crate) static BYTES_BY_4: Rows<16, 16> = rows(4);

/// The shuffles of the bytes of 16-byte registers, for lanes of 8 bytes.
#[cfg(target_arch = "aarch64")]
pub(crate) static BYTES_BY_8: Rows<16, 4> = rows(8);

/// The shuffles of the 32-bit words of 32-byte registers, for lanes of 4 and 8 bytes.
#[cfg(target_arch = "x86_64")]
pub(crate) static WORDS_BY_4: Rows<8, 256> = rows(1);
#[cfg(target_arch = "x86_64")]
pub(crate) static WORDS_BY_8: Rows<8, 16> = rows(2);

#[cfg(test)]
mod tests {
    use sortnet_testkit::Rng;
    use sortnet_testkit::guard::{Edge, Pages};
    use sortnet_testkit::timing::SEED;

    use super::{BLOCK, Splits};
    use crate::N64;
    use crate::padded::{First, Second};

    /// The longest slice of a check: the registers that both ends hold, two blocks, and one key
    /// less than a block more, in the lanes of the most lanes per register.
    const LONGEST: usize = 8 * (2 * BLOCK + 3 * BLOCK) - 1;

    /// `check` splits pairs of slices of every length at both edges of two rooms between
    /// reserved pages, so an access outside a slice stops the run. `draw` makes a key from
    /// random bits, and `name` makes a value from the place of a pair. A split of the keys alone
    /// has to leave the keys in the order in which the split of the pairs leaves the keys.
    fn check<Cpu: Splits<K>, K: Ord + Copy, V: Ord + Copy>(
        cpu: Cpu,
        draw: impl Fn(u64) -> K,
        name: impl Fn(usize) -> V,
    ) {
        let mut rng = Rng::new(SEED);
        for edge in [Edge::Start, Edge::End] {
            let mut key_pages = Pages::reserve_beside::<K>(LONGEST, edge);
            let mut value_pages = Pages::reserve_beside::<V>(LONGEST, edge);
            for length in 0..=LONGEST {
                // Random keys, keys of three distinct values, and equal keys.
                for distinct in [u64::MAX, 3, 1] {
                    let input: Vec<(K, V)> = (0..length)
                        .map(|place| (draw(rng.next_u64() % distinct), name(place)))
                        .collect();
                    let mut sorted = input.clone();
                    sorted.sort_unstable();
                    // Pivots in front of every key, between the keys, and behind most keys.
                    for part in 0..4 {
                        let pivot = sorted.get(length * part / 4).map(|pair| pair.0);
                        let pivot = pivot.unwrap_or_else(|| draw(part as u64));
                        let keys = key_pages.slice_at::<K>(length, edge);
                        let values = value_pages.slice_at::<V>(length, edge);
                        for equal in [false, true] {
                            for (place, &(key, value)) in input.iter().enumerate() {
                                (keys[place], values[place]) = (key, value);
                            }
                            let (mut alone, mut units) = (keys.to_vec(), vec![(); length]);
                            let (accepted, accepted_alone) = if equal {
                                let alone = cpu.split::<true, ()>(&mut alone, &mut units, pivot);
                                (cpu.split::<true, V>(keys, values, pivot), alone)
                            } else {
                                let alone = cpu.split::<false, ()>(&mut alone, &mut units, pivot);
                                (cpu.split::<false, V>(keys, values, pivot), alone)
                            };
                            let accepts =
                                |key: &K| if equal { *key == pivot } else { *key < pivot };
                            let what = format!(
                                "{length} keys of {}, {distinct} distinct, equal {equal}",
                                std::any::type_name::<K>(),
                            );
                            assert!(keys[..accepted].iter().all(accepts), "the front of {what}");
                            assert!(!keys[accepted..].iter().any(accepts), "the back of {what}");
                            let same = accepted == accepted_alone && alone == keys;
                            assert!(same, "keys alone and keys with values differ in {what}");
                            let mut kept: Vec<(K, V)> =
                                keys.iter().copied().zip(values.iter().copied()).collect();
                            kept.sort_unstable();
                            assert!(kept == sorted, "a split changes a pair of {what}");
                        }
                    }
                }
            }
        }
    }

    /// `check_two` splits keys that hold `distinct` different keys at the largest key, and
    /// wants the answer that no third key stands in the slice where `distinct` is two and only
    /// there.
    fn check_two<Cpu: Splits<K>, K: Ord + Copy>(cpu: Cpu, draw: impl Fn(u64) -> K) {
        let mut rng = Rng::new(SEED);
        for length in 2..=LONGEST {
            // The third key stands at every place in turn.
            for third in 0..=length {
                let mut keys: Vec<K> = (0..length)
                    .map(|_| draw(2 * (rng.next_u64() % 2)))
                    .collect();
                if third < length {
                    keys[third] = draw(1);
                }
                let mut sorted = keys.clone();
                sorted.sort_unstable();
                let (low, high) = (draw(0), draw(2));
                let below = sorted.partition_point(|key| *key < high);
                let mut values = vec![(); length];
                let answer = cpu.split_two(&mut keys, &mut values, low, high);
                assert_eq!(
                    answer,
                    (below, third == length),
                    "{length} keys, third at {third}"
                );
                assert!(keys[..below].iter().all(|key| *key < high));
                assert!(keys[below..].iter().all(|key| *key >= high));
            }
        }
    }

    #[test]
    fn a_split_of_two_keys_sees_a_third_key_at_every_place() {
        fn check(cpu: Option<impl Splits<u32> + Splits<i32> + Splits<u16>>) {
            let Some(cpu) = cpu else { return };
            check_two::<_, u32>(cpu, |key| key as u32);
            check_two::<_, i32>(cpu, |key| key as i32 - 1);
            check_two::<_, u16>(cpu, |key| key as u16);
        }
        check(First::detect());
        check(Second::detect());
        if let Some(cpu) = First::detect() {
            check_two::<_, u64>(cpu, |key| key);
            check_two::<_, i64>(cpu, |key| key as i64 - 1);
            check_two::<_, N64>(cpu, |key| N64::new(key as f64 - 1.0).expect("a number"));
        }
    }

    /// `every_key!` checks the split of every key type on the feature set `$cpu`, where the
    /// processor has the feature set.
    macro_rules! every_key {
        ($cpu:ty) => {
            if let Some(cpu) = <$cpu>::detect() {
                every_key!(cpu, u8 u8, i8 u8, u16 u16, i16 u16, u32 u32, i32 u32, u64 u64, i64 u64);
                let number = |bits: u64| N64::new(bits as i64 as f64).expect("a number");
                check::<_, N64, u64>(cpu, number, |place| place as u64);
            }
        };
        ($cpu:ident, $($key:ident $value:ident),*) => {
            $(check::<_, $key, $value>($cpu, |bits| bits as $key, |place| place as $value);)*
        };
    }

    #[test]
    fn a_split_moves_every_pair_to_the_right_side_on_the_first_feature_set() {
        every_key!(First);
    }

    #[test]
    fn a_split_moves_every_pair_to_the_right_side_on_the_second_feature_set() {
        every_key!(Second);
    }
}
