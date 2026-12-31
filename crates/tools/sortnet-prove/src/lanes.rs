//! The steps that the x86 and the Arm instructions share: an answer for each lane of a register, a
//! permute, a shift, and the logic on bytes.

use crate::error::Fault;
use crate::values::{Byte, Ranking, Values, bytes_of_number, number};

// The tables of `Values::bitwise`. The place of an answer holds the bits of the three bytes, the
// first byte highest.

/// The bits of both the first and the second byte.
pub(crate) const AND: u8 = 0b1100_0000;
/// The bits of the first or the second byte.
pub(crate) const OR: u8 = 0b1111_1100;
/// The bits in which the first and the second byte differ.
pub(crate) const XOR: u8 = 0b0011_1100;
/// The bits of the second byte outside the first byte.
pub(crate) const AND_NOT: u8 = 0b0000_1100;
/// The bits outside the first byte.
pub(crate) const NOT: u8 = 0b0000_1111;
/// The bits of the second byte where the first byte holds ones, and of the third elsewhere.
const CHOOSE: u8 = 0b1100_1010;

/// The function that adds one lane to the answer from one lane of each source.
type OnLanes<'a> = dyn FnMut(&mut Values, &[&[Byte]], &mut Vec<Byte>) -> Result<(), Fault> + 'a;

/// The function that gives bytes from a number.
type OnNumber<'a> = dyn FnMut(u64) -> Result<Vec<Byte>, Fault> + 'a;

/// `each_lane` returns the answers of `on_lanes` on the lanes of `lane` bytes of `sources`. The
/// lanes that `on_lanes` gets hold no choice.
pub(crate) fn each_lane(
    values: &mut Values,
    sources: &[&[Byte]],
    lane: usize,
    on_lanes: &mut OnLanes<'_>,
) -> Result<Vec<Byte>, Fault> {
    let mut answer = Vec::with_capacity(sources[0].len());
    let mut all: [&[Byte]; 2] = [&[]; 2];
    let lanes = &mut all[..sources.len()];
    for start in (0..sources[0].len()).step_by(lane) {
        for (lanes, source) in lanes.iter_mut().zip(sources) {
            *lanes = &source[start..start + lane];
        }
        let is_choice = |byte: &Byte| matches!(byte, Byte::Split(_));
        if !lanes.iter().any(|lane| lane.iter().any(is_choice)) {
            on_lanes(values, lanes, &mut answer)?;
            continue;
        }
        answer.extend(values.each(&lanes.concat(), &mut |values, all| {
            let lanes: Vec<&[Byte]> = all.chunks(lane).collect();
            let mut answer = Vec::with_capacity(lane);
            on_lanes(values, &lanes, &mut answer)?;
            Ok(answer)
        })?);
    }
    Ok(answer)
}

/// `by_number` returns the answer of `on_number` on the number that `bytes` hold. Bytes that hold
/// the place of a word give one answer for each place.
pub(crate) fn by_number(
    values: &mut Values,
    bytes: &[Byte],
    on_number: &mut OnNumber<'_>,
) -> Result<Vec<Byte>, Fault> {
    if let Some(value) = number(bytes) {
        return on_number(value);
    }
    let bytes: Vec<Byte> = bytes
        .iter()
        .map(|&byte| values.known_outcomes(byte))
        .collect();
    values.each(&bytes, &mut |_, bytes| {
        on_number(number(bytes).ok_or(Fault::NotKnown("a permute or a sum"))?)
    })
}

/// `permuted` returns the lanes of `table` that the lanes of `index` name. The bits of a place
/// above the count of the lanes change nothing.
pub(crate) fn permuted(
    values: &mut Values,
    index: &[Byte],
    table: &[Byte],
    lane: usize,
) -> Result<Vec<Byte>, Fault> {
    let count = table.len() / lane;
    let mut answer = Vec::with_capacity(index.len());
    for index in index.chunks(lane) {
        if let Some(index) = number(index) {
            let from = index as usize % count * lane;
            answer.extend(&table[from..from + lane]);
            continue;
        }
        answer.extend(by_number(values, index, &mut |index| {
            let from = index as usize % count * lane;
            Ok(table[from..from + lane].to_vec())
        })?);
    }
    Ok(answer)
}

/// `choose` returns `yes` where `mask` holds ones, and `no` where `mask` holds zeros.
pub(crate) fn choose(values: &mut Values, mask: Byte, yes: Byte, no: Byte) -> Result<Byte, Fault> {
    match mask {
        Byte::Known(0) => Ok(no),
        Byte::Known(0xFF) => Ok(yes),
        Byte::Split(split) => values.chosen_byte(split, yes, no),
        Byte::Known(_) | Byte::Of { .. } => values.bitwise(CHOOSE, [mask, yes, no]),
    }
}

/// `sign` returns ones where the top bit of `byte` is set, and zeros elsewhere.
pub(crate) fn sign(values: &mut Values, byte: Byte) -> Result<Byte, Fault> {
    let sign = values.each(&[byte], &mut |values, byte| Ok(vec![values.sign(byte[0])]))?;
    Ok(sign[0])
}

/// `not` returns `bytes` with every bit flipped.
pub(crate) fn not(values: &mut Values, bytes: &[Byte]) -> Result<Vec<Byte>, Fault> {
    let zero = Byte::Known(0);
    let bytes = bytes.iter();
    bytes
        .map(|&byte| values.bitwise(NOT, [byte, zero, zero]))
        .collect()
}

/// `equal` returns ones where the two lanes hold one number or one value, and zeros elsewhere.
pub(crate) fn equal(
    values: &mut Values,
    lanes: &[&[Byte]],
    answer: &mut Vec<Byte>,
) -> Result<(), Fault> {
    let lane = lanes[0].len();
    let sides = [values.lane(lanes[0]), values.lane(lanes[1])];
    let equal = values
        .equal(sides)
        .ok_or(Fault::NotKnown("a test for equal values"))?;
    answer.extend(std::iter::repeat_n(equal, lane));
    Ok(())
}

/// The shifts of the lanes of a register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shift {
    /// To the higher bits.
    Left,
    /// To the lower bits, with zeros behind.
    Right,
    /// To the lower bits, with the sign behind.
    RightSigned,
    /// To the higher bits, with the bits that leave the lane behind.
    Around,
}

/// `shifted` returns the lanes of `lane` bytes of `bytes`, shifted by `amount` bits.
pub(crate) fn shifted(
    values: &mut Values,
    shift: Shift,
    bytes: &[Byte],
    lane: usize,
    amount: usize,
) -> Result<Vec<Byte>, Fault> {
    each_lane(values, &[bytes], lane, &mut |values, lanes, answer| {
        let own = lanes[0];
        let bits = 8 * lane;
        if amount.is_multiple_of(8) || (shift == Shift::RightSigned && amount + 1 == bits) {
            let above = if shift == Shift::RightSigned {
                values.sign(own[lane - 1])
            } else {
                Byte::Known(0)
            };
            if !amount.is_multiple_of(8) {
                answer.extend(std::iter::repeat_n(above, lane));
                return Ok(());
            }
            let moved = amount / 8;
            answer.extend((0..lane).map(|at| match shift {
                Shift::Left => at.checked_sub(moved).map_or(above, |from| own[from]),
                Shift::Right | Shift::RightSigned => own.get(at + moved).copied().unwrap_or(above),
                Shift::Around => own[(at + lane - moved % lane) % lane],
            }));
            return Ok(());
        }
        answer.extend(by_number(values, own, &mut |value| {
            let shifted = match shift {
                Shift::Left => value << amount,
                Shift::Right => value >> amount,
                Shift::RightSigned => {
                    ((value << (64 - bits)) as i64 >> (64 - bits) >> amount) as u64
                }
                Shift::Around => value << amount | value >> (bits - amount),
            };
            Ok(bytes_of_number(shifted, lane).collect())
        })?);
        Ok(())
    })
}

/// `choose_each` returns the bytes of `yes` where the bytes of `mask` hold ones, and the bytes of
/// `no` elsewhere. Two whole lanes of 64 bits that the mask compares stay one lane, the larger or
/// the smaller one: a word of a packed sort holds bytes of two values, and only the whole word is
/// a side of the compare.
pub(crate) fn choose_each(
    values: &mut Values,
    mask: &[Byte],
    yes: &[Byte],
    no: &[Byte],
) -> Result<Vec<Byte>, Fault> {
    const WORD: usize = 8;
    let mut answer = Vec::with_capacity(mask.len());
    for ((mask, yes), no) in mask.chunks(WORD).zip(yes.chunks(WORD)).zip(no.chunks(WORD)) {
        if let Some(word) = values.compared_word(mask, yes, no) {
            answer.extend(word);
            continue;
        }
        for ((&mask, &yes), &no) in mask.iter().zip(yes).zip(no) {
            answer.push(choose(values, mask, yes, no)?);
        }
    }
    Ok(answer)
}

/// `extremes` returns the larger or the smaller lanes of `lane` bytes of two registers.
pub(crate) fn extremes(
    values: &mut Values,
    largest: bool,
    ranking: Ranking,
    sources: [&[Byte]; 2],
    lane: usize,
) -> Result<Vec<Byte>, Fault> {
    let mut answer = Vec::with_capacity(sources[0].len());
    for start in (0..sources[0].len()).step_by(lane) {
        let sides = sources.map(|source| &source[start..start + lane]);
        let is_term = |byte: &Byte| matches!(byte, Byte::Of { .. });
        if sides.iter().all(|side| side.iter().all(is_term)) {
            let sides = sides.map(|side| values.lane(side));
            let extreme = values.extreme(largest, ranking, sides, lane);
            values.push_lane(extreme, lane, &mut answer);
            continue;
        }
        if let Some(extreme) = extended_extreme(values, largest, ranking, sides) {
            answer.extend(extreme);
            continue;
        }
        answer.extend(each_lane(
            values,
            &sides,
            lane,
            &mut |values, sides, answer| {
                let sides = [values.lane(sides[0]), values.lane(sides[1])];
                let extreme = values.extreme(largest, ranking, sides, lane);
                values.push_lane(extreme, lane, answer);
                Ok(())
            },
        )?);
    }
    Ok(answer)
}

/// `extended_extreme` returns the larger or the smaller one of two values that a listing widened
/// to the lane, with the sign or with zeros: the answer for the narrow values, widened again. The
/// narrow values are the terms that the rest of the listing uses. The answer is nothing where a
/// lane is no widened value.
fn extended_extreme(
    values: &mut Values,
    largest: bool,
    ranking: Ranking,
    sides: [&[Byte]; 2],
) -> Option<Vec<Byte>> {
    let lane = sides[0].len();
    let is_known = |byte: &Byte| matches!(byte, Byte::Known(_));
    let widens = |side: &&[Byte]| !matches!(side[lane - 1], Byte::Of { .. });
    if !sides.iter().all(widens) || sides.iter().all(|side| side.iter().all(is_known)) {
        return None;
    }
    [1, 2, 4]
        .into_iter()
        .filter(|&bytes| bytes < lane)
        .find_map(|bytes| {
            let lows = sides.map(|side| &side[..bytes]);
            let starts_value = |low: &[Byte]| {
                low.iter().all(is_known)
                    || (matches!(low[0], Byte::Of { index: 0, .. })
                        && low.iter().all(|byte| matches!(byte, Byte::Of { .. })))
            };
            if !lows.iter().all(|low| starts_value(low)) {
                return None;
            }
            let above = |byte: Byte, side: &[Byte]| side[bytes..].iter().all(|own| *own == byte);
            let zeros = sides.iter().all(|side| above(Byte::Known(0), side));
            let signs = lows.map(|low| values.sign(low[bytes - 1]));
            if !zeros && !(above(signs[0], sides[0]) && above(signs[1], sides[1])) {
                return None;
            }
            // A value with zeros above has no sign, so the narrow values rank as unsigned numbers.
            let ranking = if zeros { Ranking::Unsigned } else { ranking };
            let lanes = lows.map(|low| values.lane(low));
            let extreme = values.extreme(largest, ranking, lanes, bytes);
            let mut answer = values.bytes_of_lane(extreme, bytes);
            let fill = if zeros {
                Byte::Known(0)
            } else {
                values.sign(answer[bytes - 1])
            };
            answer.resize(lane, fill);
            Some(answer)
        })
}

/// `is_nan` returns ones where one of two floats is a NaN, and zeros elsewhere. A listing asks the
/// question about values that the caller promises to be numbers, so the answer is always zeros.
pub(crate) fn is_nan(
    values: &mut Values,
    lanes: &[&[Byte]],
    answer: &mut Vec<Byte>,
) -> Result<(), Fault> {
    for side in lanes {
        let side = values.lane(side);
        if !values.is_number(side) {
            return Err(Fault::NotKnown("a test for a NaN"));
        }
    }
    answer.extend(std::iter::repeat_n(Byte::Known(0), lanes[0].len()));
    Ok(())
}
