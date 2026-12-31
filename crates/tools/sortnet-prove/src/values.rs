//! The values that a listing computes, as terms over the inputs of the function.
//!
//! A register holds bytes, and a [`Byte`] is a known number, one byte of a [`Term`], or a choice
//! between bytes that a [`Selector`] makes. A shuffle of any lane width then only moves bytes.
//! Equal computations give one term: the table [`Values`] stores every term once, and brings a
//! compare into one form first. A minimum of two values that both had the sign bit flipped is a
//! minimum in the other signedness, and a minimum of two float keys of design decision D3 is a
//! minimum of the two floats in the total order.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::rc::Rc;

use crate::error::Fault;
use crate::rows::Rows;

/// One value of 1 to 8 bytes in the table [`Values`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Term(u32);

/// The most outcomes of the choices of one lane that the model follows.
pub(crate) const MOST_OUTCOMES: usize = 1 << 12;

/// The mark of the terms that stand for the words of the stack and the registers before the listing
/// writes a value there. A run has thousands of such words and reads almost none, so the table does
/// not hold the terms.
const UNSET: u32 = 1 << 31;

/// What a caller handed to the function at one place: a key, or the value beside the key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Role {
    /// A value that the function compares.
    Key,
    /// A value that moves with a key.
    Carried,
}

/// One value of the caller. `set` counts the arrays of the multi form.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Place {
    /// Whether the value is a key.
    pub role: Role,
    /// The array of the multi form, and 0 in every other form.
    pub set: u16,
    /// The position in the array.
    pub at: u16,
}

/// How a compare orders two values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ranking {
    /// As signed integers.
    Signed,
    /// As unsigned integers.
    Unsigned,
    /// As floats in the order of Rust's `total_cmp`.
    Total,
    /// As floats, where no value is a NaN or `-0.0`.
    Number(Format),
}

/// The formats of the floats that a listing compares with the instructions of the type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Format {
    /// `f16`.
    Half,
    /// `bf16`.
    Brain,
    /// `f64`.
    Double,
}

/// What a term is.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Node {
    /// A value that the caller handed to the function.
    Input(Place),
    /// An address: a block of the memory and a distance in bytes.
    Address { block: u16, offset: i64 },
    /// A value that the listing may move and may not use: a register of the caller, or the bytes
    /// behind an array.
    Unknown(u32),
    /// A number.
    Known(u64),
    /// The larger or the smaller one of two terms, in ascending order of term.
    Extreme {
        largest: bool,
        ranking: Ranking,
        of: [Term; 2],
    },
    /// `yes` where the test holds, and `no` where the test fails.
    Chosen { test: Test, yes: Term, no: Term },
    /// The signed key of a float (design decision D3). The key of a key is the float again.
    FloatKey(Term),
    /// Eight bits of a mask register, each a byte of ones or zeros: one byte that a listing moves
    /// to the stack and back.
    Bits([Byte; 8]),
    /// Bytes of several terms side by side.
    Joined(Rc<[Byte]>),
}

/// A question about two values, which [`Values`] stores once.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Test(u32);

/// What a [`Test`] asks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Question {
    /// Whether `left` ranks above `right`.
    Above {
        ranking: Ranking,
        left: Term,
        right: Term,
    },
    /// Whether the top bit of byte `index` of `term` is set.
    Sign { term: Term, index: u8 },
}

/// One byte of a register or of the memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Byte {
    /// A number.
    Known(u8),
    /// Byte `index` of `term`, with the bits of `flips` flipped.
    Of { term: Term, index: u8, flips: u8 },
    /// One of several bytes.
    Split(Split),
}

impl Byte {
    /// `unset` returns byte `at` of the stack and the registers before the listing writes a value
    /// there. The registers follow the stack.
    pub(crate) fn unset(at: u32) -> Byte {
        Byte::Of {
            term: Term(UNSET | (at / 8)),
            index: (at % 8) as u8,
            flips: 0,
        }
    }

    /// `unset_register` returns the bytes of register `register` before the listing writes the
    /// register. `kind` sets the general registers apart from the vector registers.
    pub(crate) fn unset_register<const BYTES: usize>(kind: u32, register: usize) -> [Byte; BYTES] {
        /// The first number behind the bytes of the stack.
        const REGISTERS: u32 = 1 << 20;
        /// The bytes of the registers of one kind.
        const KIND: u32 = 1 << 12;
        let first = REGISTERS + kind * KIND + (register * BYTES) as u32;
        std::array::from_fn(|at| Byte::unset(first + at as u32))
    }
}

/// A choice between bytes, which [`Values`] stores once.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Split(u32);

/// What decides a [`Split`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Selector {
    /// The answer of a test: the first byte where the test fails, the second where the test holds.
    Test(Test),
    /// The word of [`Values::words_of`] that a term equals.
    Word(Term),
}

/// The bytes of a [`Split`], one for each outcome of the selector.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Choice {
    pub(crate) selector: Selector,
    pub(crate) bytes: Rc<[Byte]>,
}

/// One lane of a register, without a choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lane {
    /// A number.
    Known(u64),
    /// A term, with the bits of `flips` flipped.
    Of { term: Term, flips: u64 },
}

/// Both sides of a compare in the form that the table stores.
struct Compared {
    ranking: Ranking,
    /// Whether the change of the form turned the order around.
    reversed: bool,
    of: [Term; 2],
    /// The bits that both sides had flipped.
    flips: u64,
    /// Whether both sides were keys of floats.
    keys: bool,
}

/// The function that gives an answer from bytes without a choice.
type OnLeaves<'a> = dyn FnMut(&mut Values, &[Byte]) -> Result<Vec<Byte>, Fault> + 'a;

/// A map with the hash function of [`Mixer`].
pub(crate) type Map<Key, Value> = HashMap<Key, Value, BuildHasherDefault<Mixer>>;

/// A hash function for the small keys of the table. A run looks up a term for every lane of every
/// instruction, and the hash function of the standard library takes most of the time of a run.
#[derive(Default)]
pub(crate) struct Mixer(u64);

impl Hasher for Mixer {
    fn finish(&self) -> u64 {
        self.0 ^ self.0 >> 32
    }

    fn write(&mut self, bytes: &[u8]) {
        for bytes in bytes.chunks(8) {
            let mut word = [0; 8];
            word[..bytes.len()].copy_from_slice(bytes);
            self.write_u64(u64::from_le_bytes(word));
        }
    }

    fn write_u8(&mut self, value: u8) {
        self.write_u64(value.into());
    }

    fn write_u16(&mut self, value: u16) {
        self.write_u64(value.into());
    }

    fn write_u32(&mut self, value: u32) {
        self.write_u64(value.into());
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = (self.0.rotate_left(5) ^ value).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }

    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }
}

/// The table of the terms, the tests and the choices of one run of a listing.
#[derive(Default)]
pub(crate) struct Values {
    nodes: Vec<(Node, u8)>,
    terms: Map<(Node, u8), Term>,
    questions: Vec<Question>,
    tests: Map<Question, Test>,
    choices: Vec<Choice>,
    splits: Map<Choice, Split>,
    words: Map<Term, Rc<[Term]>>,
    unknown: u32,
    /// Whether the caller promises that no key is a NaN or `-0.0`.
    pub(crate) only_numbers: bool,
    /// The answers of the instructions of earlier calls.
    pub(crate) rows: Rows,
}

/// `lowest_bits` returns the number whose lowest `bytes` bytes hold ones.
fn lowest_bits(bytes: usize) -> u64 {
    u64::MAX >> (64 - 8 * bytes)
}

/// `top_bit` returns the number whose top bit of `bytes` bytes is set.
fn top_bit(bytes: usize) -> u64 {
    1 << (8 * bytes - 1)
}

/// `key_of_float` returns the signed key of the float `bits` of `bytes` bytes.
fn key_of_float(bits: u64, bytes: usize) -> u64 {
    if bits & top_bit(bytes) == 0 {
        bits
    } else {
        bits ^ (top_bit(bytes) - 1)
    }
}

/// `truth` returns the byte of a lane of ones or of zeros.
pub(crate) fn truth(holds: bool) -> Byte {
    Byte::Known(if holds { 0xFF } else { 0 })
}

/// `number` returns the bytes of `value` as one little-endian number, or nothing where a byte is
/// not known.
pub(crate) fn number(bytes: &[Byte]) -> Option<u64> {
    bytes.iter().rev().try_fold(0, |value, byte| match byte {
        Byte::Known(byte) => Some(value << 8 | u64::from(*byte)),
        Byte::Of { .. } | Byte::Split(_) => None,
    })
}

/// `bytes_of_number` returns the lowest `count` bytes of `value`.
pub(crate) fn bytes_of_number(value: u64, count: usize) -> impl Iterator<Item = Byte> {
    (0..count).map(move |at| Byte::Known((value >> (8 * at)) as u8))
}

impl Ranking {
    /// `ends` returns the bits of the value that ranks first and of the value that ranks last,
    /// among values of `bytes` bytes.
    fn ends(self, bytes: usize) -> [u64; 2] {
        let (top, all) = (top_bit(bytes), lowest_bits(bytes));
        match self {
            Ranking::Signed => [top, top - 1],
            Ranking::Unsigned => [0, all],
            Ranking::Total => [all, top - 1],
            Ranking::Number(format) => {
                let infinity = match format {
                    Format::Half => 0x7C00,
                    Format::Brain => 0x7F80,
                    Format::Double => 0x7FF0_0000_0000_0000,
                };
                [infinity | top, infinity]
            }
        }
    }

    /// `last` returns the bits of the value that sorts last among values of `bytes` bytes.
    pub fn last(self, bytes: usize, descending: bool) -> u64 {
        self.ends(bytes)[usize::from(!descending)]
    }

    /// `other_sign` returns the ranking of the values with the sign bit flipped.
    fn other_sign(self) -> Option<Ranking> {
        match self {
            Ranking::Signed => Some(Ranking::Unsigned),
            Ranking::Unsigned => Some(Ranking::Signed),
            Ranking::Total | Ranking::Number(_) => None,
        }
    }

    /// `rank` returns a number that grows with the rank of the value `bits`. The caller asks for
    /// no NaN of a [`Ranking::Number`].
    fn rank(self, bits: u64, bytes: usize) -> i128 {
        let sign_extended = |bits: u64| i128::from((bits << (64 - 8 * bytes)) as i64);
        match self {
            Ranking::Signed => sign_extended(bits),
            Ranking::Unsigned => bits.into(),
            Ranking::Total | Ranking::Number(_) => sign_extended(key_of_float(bits, bytes)),
        }
    }
}

impl Values {
    /// `term` returns the term of `node`, a value of `bytes` bytes.
    pub(crate) fn term(&mut self, node: Node, bytes: usize) -> Term {
        let next = Term(self.nodes.len() as u32);
        let key = (node, bytes as u8);
        *self.terms.entry(key).or_insert_with_key(|key| {
            self.nodes.push(key.clone());
            next
        })
    }

    /// `node` returns what `term` is.
    pub(crate) fn node(&self, term: Term) -> &Node {
        if term.0 & UNSET != 0 {
            return &Node::Unknown(UNSET);
        }
        &self.nodes[term.0 as usize].0
    }

    /// `width` returns the count of bytes of `term`.
    pub(crate) fn width(&self, term: Term) -> usize {
        if term.0 & UNSET != 0 {
            return 8;
        }
        self.nodes[term.0 as usize].1.into()
    }

    /// `unknown` returns `count` new bytes that a listing may move and may not use.
    pub(crate) fn unknown(&mut self, count: usize) -> Vec<Byte> {
        self.unknown += 1;
        // A block behind an array is longer than a term.
        (0..count)
            .step_by(8)
            .flat_map(|first| {
                let bytes = (count - first).min(8);
                let unknown = (self.unknown << 8) | (first as u32 / 8);
                let term = self.term(Node::Unknown(unknown), bytes);
                self.bytes(term)
            })
            .collect()
    }

    /// `bytes` returns the bytes of `term`.
    pub(crate) fn bytes(&self, term: Term) -> Vec<Byte> {
        let width = self.width(term);
        match self.node(term) {
            Node::Known(value) => bytes_of_number(*value, width).collect(),
            Node::Joined(bytes) => bytes.to_vec(),
            Node::Input(_)
            | Node::Address { .. }
            | Node::Unknown(_)
            | Node::Bits(_)
            | Node::Extreme { .. }
            | Node::Chosen { .. }
            | Node::FloatKey(_) => (0..width as u8)
                .map(|index| Byte::Of {
                    term,
                    index,
                    flips: 0,
                })
                .collect(),
        }
    }

    /// `choice` returns the bytes of `split` and what decides between the bytes.
    pub(crate) fn choice(&self, split: Split) -> &Choice {
        &self.choices[split.0 as usize]
    }

    /// `question` returns what `test` asks.
    pub(crate) fn question(&self, test: Test) -> Question {
        self.questions[test.0 as usize]
    }

    /// `test` returns the byte of ones where `question` holds, and of zeros elsewhere.
    fn test(&mut self, question: Question) -> Byte {
        let next = Test(self.questions.len() as u32);
        let test = *self.tests.entry(question).or_insert_with(|| {
            self.questions.push(question);
            next
        });
        self.split(Selector::Test(test), [truth(false), truth(true)].into())
    }

    /// `split` returns the byte that `selector` chooses from `bytes`.
    fn split(&mut self, selector: Selector, bytes: Rc<[Byte]>) -> Byte {
        let choice = Choice { selector, bytes };
        let next = Split(self.choices.len() as u32);
        Byte::Split(*self.splits.entry(choice).or_insert_with_key(|choice| {
            self.choices.push(choice.clone());
            next
        }))
    }

    /// `lane` returns the lane of `bytes`, which hold no choice.
    pub(crate) fn lane(&mut self, bytes: &[Byte]) -> Lane {
        if let Some(value) = number(bytes) {
            return Lane::Known(value);
        }
        if let Byte::Of { term, .. } = bytes[0]
            && self.width(term) == bytes.len()
        {
            let whole = bytes.iter().enumerate().try_fold(0, |all, (at, byte)| {
                let &Byte::Of {
                    term: of,
                    index,
                    flips,
                } = byte
                else {
                    return None;
                };
                let flips = u64::from(flips) << (8 * at);
                (of == term && usize::from(index) == at).then_some(all | flips)
            });
            if let Some(flips) = whole {
                return Lane::Of { term, flips };
            }
        }
        // A flipped sign bit stands outside the term, as the flip of a whole term does.
        let mut bytes = bytes.to_vec();
        let mut flips = 0;
        if let Some(Byte::Of { flips: own, .. }) = bytes.last_mut()
            && *own & 0x80 != 0
        {
            *own ^= 0x80;
            flips = top_bit(bytes.len());
        }
        let width = bytes.len();
        let term = self.term(Node::Joined(bytes.into()), width);
        Lane::Of { term, flips }
    }

    /// `bytes_of_lane` returns the bytes of `lane`, which has `width` bytes.
    pub(crate) fn bytes_of_lane(&self, lane: Lane, width: usize) -> Vec<Byte> {
        let mut bytes = Vec::with_capacity(width);
        self.push_lane(lane, width, &mut bytes);
        bytes
    }

    /// `push_lane` adds the bytes of `lane`, which has `width` bytes, to `answer`.
    pub(crate) fn push_lane(&self, lane: Lane, width: usize, answer: &mut Vec<Byte>) {
        match lane {
            Lane::Known(value) => answer.extend(bytes_of_number(value, width)),
            Lane::Of { term, flips } => answer.extend((0..width as u8).map(|index| {
                let flips = (flips >> (8 * index)) as u8;
                self.byte(term, index, flips)
            })),
        }
    }

    /// `each` runs `on_leaves` on `bytes` without a choice: once for every outcome of every
    /// choice. The answers of the outcomes join into choices again.
    pub(crate) fn each(
        &mut self,
        bytes: &[Byte],
        on_leaves: &mut OnLeaves<'_>,
    ) -> Result<Vec<Byte>, Fault> {
        self.each_of(bytes, 1, on_leaves)
    }

    /// `each_of` is [`Values::each`] for one of `outcomes` outcomes of the other choices.
    fn each_of(
        &mut self,
        bytes: &[Byte],
        outcomes_before: usize,
        on_leaves: &mut OnLeaves<'_>,
    ) -> Result<Vec<Byte>, Fault> {
        let split = bytes.iter().find_map(|byte| match byte {
            Byte::Split(split) => Some(*split),
            Byte::Known(_) | Byte::Of { .. } => None,
        });
        let Some(split) = split else {
            return on_leaves(self, bytes);
        };
        let Choice {
            selector,
            bytes: outcomes,
        } = self.choice(split).clone();
        let all = outcomes_before * outcomes.len();
        if all > MOST_OUTCOMES {
            return Err(Fault::Choices);
        }
        let mut answers = Vec::with_capacity(outcomes.len());
        for outcome in 0..outcomes.len() {
            let chosen: Vec<Byte> = bytes
                .iter()
                .map(|&byte| self.outcome(byte, selector, outcome))
                .collect();
            answers.push(self.each_of(&chosen, all, on_leaves)?);
        }
        (0..answers[0].len())
            .map(|at| {
                let bytes: Vec<Byte> = answers.iter().map(|answer| answer[at]).collect();
                self.join(selector, &bytes)
            })
            .collect()
    }

    /// `outcome` returns `byte` where `selector` gives `outcome`.
    pub(crate) fn outcome(&self, byte: Byte, selector: Selector, outcome: usize) -> Byte {
        match byte {
            Byte::Split(split) if self.choice(split).selector == selector => {
                self.choice(split).bytes[outcome]
            }
            Byte::Known(_) | Byte::Of { .. } | Byte::Split(_) => byte,
        }
    }

    /// `chosen_byte` returns `yes` where the choice `mask` holds ones, and `no` where the choice
    /// holds zeros.
    pub(crate) fn chosen_byte(&mut self, mask: Split, yes: Byte, no: Byte) -> Result<Byte, Fault> {
        let Choice { selector, bytes } = self.choice(mask).clone();
        let of = |values: &Values, outcome: usize| match bytes[outcome] {
            Byte::Known(0) => Ok(values.outcome(no, selector, outcome)),
            Byte::Known(0xFF) => Ok(values.outcome(yes, selector, outcome)),
            Byte::Known(_) | Byte::Of { .. } | Byte::Split(_) => Err(Fault::NotKnown("a mask")),
        };
        if bytes.len() == 2 {
            let bytes = [of(self, 0)?, of(self, 1)?];
            return self.join(selector, &bytes);
        }
        let bytes = (0..bytes.len()).map(|outcome| of(self, outcome));
        let bytes: Vec<Byte> = bytes.collect::<Result<_, _>>()?;
        self.join(selector, &bytes)
    }

    /// `join` returns the byte that `selector` chooses from `bytes`, as a byte of one term where
    /// the choice is a term: a choice between two values, or a float whose bits below the sign
    /// flip where the sign is set.
    fn join(&mut self, selector: Selector, bytes: &[Byte]) -> Result<Byte, Fault> {
        if bytes.iter().all(|byte| *byte == bytes[0]) {
            return Ok(bytes[0]);
        }
        if let (Selector::Test(test), &[no, yes]) = (selector, bytes)
            && let Byte::Of {
                term: no,
                index,
                flips,
            } = no
            && let Byte::Of {
                term: yes,
                index: other_index,
                flips: other_flips,
            } = yes
            && index == other_index
        {
            if no != yes && flips == other_flips && self.width(no) == self.width(yes) {
                let term = self.chosen(test, yes, no)?;
                return Ok(self.byte(term, index, flips));
            }
            let width = self.width(no);
            let of_key = if usize::from(index) + 1 == width {
                0x7F
            } else {
                0xFF
            };
            let sign = Question::Sign {
                term: self.float_of(no),
                index: width as u8 - 1,
            };
            if no == yes && flips ^ other_flips == of_key && self.question(test) == sign {
                let key = self.float_key(no);
                return Ok(self.byte(key, index, flips));
            }
        }
        Ok(self.split(selector, bytes.into()))
    }

    /// `byte` returns byte `index` of `term`, with the bits of `flips` flipped.
    pub(crate) fn byte(&self, term: Term, index: u8, flips: u8) -> Byte {
        match self.node(term) {
            Node::Known(value) => Byte::Known((value >> (8 * index)) as u8 ^ flips),
            Node::Joined(bytes) => match bytes[usize::from(index)] {
                Byte::Known(value) => Byte::Known(value ^ flips),
                Byte::Of {
                    term,
                    index,
                    flips: own,
                } => Byte::Of {
                    term,
                    index,
                    flips: own ^ flips,
                },
                Byte::Split(_) => unreachable!("a term holds no choice"),
            },
            Node::Input(_)
            | Node::Address { .. }
            | Node::Unknown(_)
            | Node::Bits(_)
            | Node::Extreme { .. }
            | Node::Chosen { .. }
            | Node::FloatKey(_) => Byte::Of { term, index, flips },
        }
    }

    /// `float_key` returns the key of the float `term`.
    pub(crate) fn float_key(&mut self, term: Term) -> Term {
        let width = self.width(term);
        match *self.node(term) {
            Node::FloatKey(float) => float,
            Node::Known(bits) => self.term(Node::Known(key_of_float(bits, width)), width),
            Node::Input(_)
            | Node::Address { .. }
            | Node::Unknown(_)
            | Node::Bits(_)
            | Node::Extreme { .. }
            | Node::Chosen { .. }
            | Node::Joined(_) => self.term(Node::FloatKey(term), width),
        }
    }

    /// `float_of` returns the float whose key `term` is, or `term` itself. The two have one sign.
    fn float_of(&self, term: Term) -> Term {
        if let &Node::FloatKey(float) = self.node(term) {
            float
        } else {
            term
        }
    }

    /// `chosen` returns `yes` where `test` holds and `no` elsewhere. A choice between the two
    /// sides of a compare is the larger or the smaller side.
    fn chosen(&mut self, test: Test, yes: Term, no: Term) -> Result<Term, Fault> {
        if let (&Node::FloatKey(yes), &Node::FloatKey(no)) = (self.node(yes), self.node(no)) {
            let float = self.chosen(test, yes, no)?;
            return Ok(self.float_key(float));
        }
        let width = self.width(yes);
        if let Question::Above {
            ranking,
            left,
            right,
        } = self.question(test)
            && ([yes, no] == [left, right] || [yes, no] == [right, left])
        {
            return Ok(self.extreme_term(yes == left, ranking, [left, right], width));
        }
        Ok(self.term(Node::Chosen { test, yes, no }, width))
    }

    /// `compared_word` returns the bytes of `yes` or `no` that `mask` chooses, where the two are
    /// the sides of the compare that gives the mask.
    pub(crate) fn compared_word(
        &mut self,
        mask: &[Byte],
        yes: &[Byte],
        no: &[Byte],
    ) -> Option<Vec<Byte>> {
        let is_choice = |byte: &Byte| matches!(byte, Byte::Split(_));
        let Byte::Split(split) = mask[0] else {
            return None;
        };
        if mask.iter().any(|byte| *byte != mask[0]) || yes.iter().chain(no).any(is_choice) {
            return None;
        }
        let Choice { selector, bytes } = self.choice(split).clone();
        let Selector::Test(test) = selector else {
            return None;
        };
        let Question::Above {
            ranking,
            left,
            right,
        } = self.question(test)
        else {
            return None;
        };
        let [mut yes, mut no] = [self.lane(yes), self.lane(no)];
        match bytes[..] {
            [Byte::Known(0), Byte::Known(0xFF)] => {}
            [Byte::Known(0xFF), Byte::Known(0)] => (yes, no) = (no, yes),
            _ => return None,
        }
        let width = mask.len();
        let own = [
            Ranking::Signed,
            Ranking::Unsigned,
            Ranking::Number(Format::Double),
        ];
        own.into_iter().find_map(|own| {
            let form = self.compared(own, [yes, no], width);
            let [first, second] = form.of;
            let sides = if form.reversed {
                [second, first]
            } else {
                [first, second]
            };
            let largest = sides == [left, right];
            if form.ranking != ranking || (!largest && sides != [right, left]) {
                return None;
            }
            let answer = self.extreme(largest, own, [yes, no], width);
            Some(self.bytes_of_lane(answer, width))
        })
    }

    /// `extreme_term` returns the larger or the smaller one of two terms of `width` bytes.
    fn extreme_term(
        &mut self,
        largest: bool,
        ranking: Ranking,
        mut of: [Term; 2],
        width: usize,
    ) -> Term {
        if of[0] == of[1] {
            return of[0];
        }
        let ends = ranking.ends(width);
        for [own, other] in [[of[0], of[1]], [of[1], of[0]]] {
            if let &Node::Known(value) = self.node(own) {
                if value == ends[usize::from(largest)] {
                    return own;
                }
                if value == ends[usize::from(!largest)] {
                    return other;
                }
            }
        }
        of.sort_unstable();
        self.term(
            Node::Extreme {
                largest,
                ranking,
                of,
            },
            width,
        )
    }

    /// `compared` brings the two sides of a compare of `width` bytes into one form.
    fn compared(&mut self, ranking: Ranking, sides: [Lane; 2], width: usize) -> Compared {
        let (top, all) = (top_bit(width), lowest_bits(width));
        let flips = sides.iter().find_map(|side| match side {
            Lane::Of { flips, .. } => Some(*flips),
            Lane::Known(_) => None,
        });
        let flips = flips.unwrap_or(0);
        let equal = sides.iter().all(|side| match side {
            Lane::Of { flips: own, .. } => *own == flips,
            Lane::Known(_) => true,
        });
        let turned = match flips {
            0 => Some((ranking, false)),
            _ if flips == all => Some((ranking, true)),
            // The other sign turns the order of numbers around.
            _ if flips == top && matches!(ranking, Ranking::Number(_)) => Some((ranking, true)),
            _ if flips == top => ranking.other_sign().map(|ranking| (ranking, false)),
            _ if flips == all ^ top => ranking.other_sign().map(|ranking| (ranking, true)),
            _ => None,
        };
        let Some((ranking, reversed)) = turned.filter(|_| equal) else {
            // The flips stay inside the terms.
            let of = sides.map(|side| {
                let bytes = self.bytes_of_lane(side, width);
                self.term(Node::Joined(bytes.into()), width)
            });
            return Compared {
                ranking,
                reversed: false,
                of,
                flips: 0,
                keys: false,
            };
        };
        let of = sides.map(|side| match side {
            Lane::Known(value) => self.term(Node::Known(value ^ flips), width),
            Lane::Of { term, .. } => term,
        });
        let is_key = |term: Term| matches!(self.node(term), Node::FloatKey(_));
        let is_known = |term: Term| matches!(self.node(term), Node::Known(_));
        let keys = ranking == Ranking::Signed
            && of.iter().any(|&term| is_key(term))
            && of.iter().all(|&term| is_key(term) || is_known(term));
        Compared {
            ranking: if keys { Ranking::Total } else { ranking },
            reversed,
            of: if keys {
                of.map(|term| self.float_key(term))
            } else {
                of
            },
            flips,
            keys,
        }
    }

    /// `extreme` returns the larger or the smaller one of two lanes of `width` bytes.
    pub(crate) fn extreme(
        &mut self,
        largest: bool,
        ranking: Ranking,
        sides: [Lane; 2],
        width: usize,
    ) -> Lane {
        let form = self.compared(ranking, sides, width);
        let mut term = self.extreme_term(largest != form.reversed, form.ranking, form.of, width);
        if form.keys {
            term = self.float_key(term);
        }
        let flips = form.flips;
        if let Node::Known(value) = self.node(term) {
            Lane::Known(value ^ flips)
        } else {
            Lane::Of { term, flips }
        }
    }

    /// `above` returns the byte of ones where `sides[0]` ranks above `sides[1]`, and of zeros
    /// elsewhere.
    pub(crate) fn above(&mut self, ranking: Ranking, sides: [Lane; 2], width: usize) -> Byte {
        let form = self.compared(ranking, sides, width);
        let [mut left, mut right] = form.of;
        if form.reversed {
            (left, right) = (right, left);
        }
        let ranking = form.ranking;
        let [first, last] = ranking.ends(width);
        match (self.node(left), self.node(right)) {
            _ if left == right => truth(false),
            (&Node::Known(left), &Node::Known(right)) => {
                truth(ranking.rank(left, width) > ranking.rank(right, width))
            }
            (&Node::Known(value), _) if value == first => truth(false),
            (_, &Node::Known(value)) if value == last => truth(false),
            (&Node::Known(0), _) if matches!(ranking, Ranking::Signed | Ranking::Total) => {
                let top = self.byte(right, width as u8 - 1, 0);
                self.sign(top)
            }
            _ => self
                .above_by_place(ranking, [left, right], width)
                .unwrap_or_else(|| {
                    self.test(Question::Above {
                        ranking,
                        left,
                        right,
                    })
                }),
        }
    }

    /// `above_by_place` is [`Values::above`] where the two sides are a number and the place that a
    /// word of a packed sort holds. The answer is nothing for other sides.
    fn above_by_place(&mut self, ranking: Ranking, sides: [Term; 2], width: usize) -> Option<Byte> {
        let bytes = sides.map(|side| self.bytes(side)).concat();
        let bytes: Vec<Byte> = bytes
            .iter()
            .map(|&byte| self.known_outcomes(byte))
            .collect();
        if bytes.iter().any(|byte| matches!(byte, Byte::Of { .. })) {
            return None;
        }
        let above = self.each(&bytes, &mut |_, bytes| {
            let ranks = [&bytes[..width], &bytes[width..]].map(|side| {
                let value = number(side).expect("no byte is unknown");
                ranking.rank(value, width)
            });
            Ok(vec![truth(ranks[0] > ranks[1])])
        });
        above.ok().map(|above| above[0])
    }

    /// `equal` returns the byte of ones where the two sides hold one number or one value, and of
    /// zeros elsewhere. The answer is nothing where the table cannot tell. The key-value functions
    /// ask whether a key stays in place: whether the smaller or the larger one of two keys is the
    /// first key.
    pub(crate) fn equal(&mut self, sides: [Lane; 2]) -> Option<Byte> {
        let [first, second] = match sides {
            [first, second] if first == second => return Some(truth(true)),
            [Lane::Known(_), Lane::Known(_)] => return Some(truth(false)),
            [
                Lane::Of {
                    term: first,
                    flips: own,
                },
                Lane::Of {
                    term: second,
                    flips: other,
                },
            ] if own == other => [first, second],
            _ => return None,
        };
        let [first, second] = match (self.node(first), self.node(second)) {
            (&Node::FloatKey(first), &Node::FloatKey(second)) => [first, second],
            _ => [first, second],
        };
        for [answer, own] in [[first, second], [second, first]] {
            if let &Node::Extreme {
                largest,
                ranking,
                of,
            } = self.node(answer)
                && of.contains(&own)
            {
                let other = if of[0] == own { of[1] } else { of[0] };
                // The smaller one is the own key unless the own key ranks above the other key.
                let [above, below] = if largest { [other, own] } else { [own, other] };
                let width = self.width(own);
                let sides = [above, below].map(|term| Lane::Of { term, flips: 0 });
                let moves = self.above(ranking, sides, width);
                return Some(self.opposite(moves));
            }
        }
        None
    }

    /// `is_number` returns whether `side` is a float that is no NaN: a key of the caller, one of
    /// two keys, or an infinity of the padding.
    pub(crate) fn is_number(&self, side: Lane) -> bool {
        let Lane::Of { term, .. } = side else {
            return matches!(side, Lane::Known(bits) if !f64::from_bits(bits).is_nan());
        };
        if let Node::Extreme { ranking, .. } = self.node(term) {
            return matches!(ranking, Ranking::Number(_));
        }
        let is_key = |place: &Place| place.role == Role::Key;
        self.only_numbers && matches!(self.node(term), Node::Input(place) if is_key(place))
    }

    /// `opposite` returns ones where the byte `truth` of a test holds zeros, and zeros elsewhere.
    fn opposite(&mut self, truth: Byte) -> Byte {
        match truth {
            Byte::Known(value) => Byte::Known(!value),
            Byte::Of { term, index, flips } => Byte::Of {
                term,
                index,
                flips: !flips,
            },
            Byte::Split(split) => {
                let Choice { selector, bytes } = self.choice(split).clone();
                let bytes = bytes.iter().map(|&byte| self.opposite(byte)).collect();
                self.split(selector, bytes)
            }
        }
    }

    /// `sign` returns the byte of ones where the top bit of `byte` is set, and of zeros elsewhere.
    /// `byte` holds no choice.
    pub(crate) fn sign(&mut self, byte: Byte) -> Byte {
        match self.known_outcomes(byte) {
            Byte::Known(value) => truth(value >= 0x80),
            Byte::Of { term, index, flips } => {
                let term = if usize::from(index) + 1 == self.width(term) {
                    self.float_of(term)
                } else {
                    term
                };
                let sign = self.test(Question::Sign { term, index });
                if flips < 0x80 {
                    return sign;
                }
                self.opposite(sign)
            }
            // The byte holds the place of a word.
            Byte::Split(split) => {
                let Choice { selector, bytes } = self.choice(split).clone();
                let bytes = bytes.iter().map(|&byte| self.sign(byte)).collect();
                self.split(selector, bytes)
            }
        }
    }

    /// `bitwise` returns the byte whose bit is the bit of `table` that the three bits of `of`
    /// name, the first byte as the highest bit of the place in the table.
    pub(crate) fn bitwise(&mut self, table: u8, of: [Byte; 3]) -> Result<Byte, Fault> {
        let answer = self.each(&of, &mut |values, of| {
            if let Some(byte) = one_of(table, [of[0], of[1], of[2]]) {
                return Ok(vec![byte]);
            }
            // A byte that holds the place of a word is one of a few known bytes.
            let numbers: Vec<Byte> = of.iter().map(|&byte| values.known_outcomes(byte)).collect();
            if numbers == of {
                return Err(Fault::Bits);
            }
            let numbers = [numbers[0], numbers[1], numbers[2]];
            Ok(vec![values.bitwise(table, numbers)?])
        })?;
        Ok(answer[0])
    }

    /// `known_outcomes` returns `byte` as a choice between known bytes, where `byte` belongs to
    /// the smaller or the larger one of words that all hold a known byte there. The packed sorts
    /// of design decision D18 keep the place of a key there.
    pub(crate) fn known_outcomes(&mut self, byte: Byte) -> Byte {
        let Byte::Of { term, index, flips } = byte else {
            return byte;
        };
        if !matches!(self.node(term), Node::Extreme { .. }) {
            return byte;
        }
        let words = self.words_of(term);
        let known: Option<Rc<[Byte]>> = words
            .iter()
            .map(|&word| match self.byte(word, index, flips) {
                Byte::Known(value) => Some(Byte::Known(value)),
                Byte::Of { .. } | Byte::Split(_) => None,
            })
            .collect();
        match known {
            Some(bytes) => self.split(Selector::Word(term), bytes),
            None => byte,
        }
    }

    /// `words_of` returns the terms that the compares of `term` choose from, in ascending order.
    pub(crate) fn words_of(&mut self, term: Term) -> Rc<[Term]> {
        if let Some(words) = self.words.get(&term) {
            return words.clone();
        }
        let words: Rc<[Term]> = if let &Node::Extreme { of, .. } = self.node(term) {
            let [first, second] = of.map(|side| self.words_of(side));
            let mut words = [&first[..], &second].concat();
            words.sort_unstable();
            words.dedup();
            words.into()
        } else {
            [term].into()
        };
        self.words.insert(term, words.clone());
        words
    }
}

/// `one_of` returns the answer of [`Values::bitwise`] where the answer is a known byte, or one of
/// the bytes of `of` with some bits flipped. No byte of `of` is a choice.
fn one_of(table: u8, of: [Byte; 3]) -> Option<Byte> {
    // The different unknown bytes, without the flips.
    let mut unknown: Vec<(Term, u8)> = Vec::new();
    let inputs = of.map(|byte| match byte {
        Byte::Known(value) => (None, value),
        Byte::Of { term, index, flips } => {
            let own = (term, index);
            let at = unknown.iter().position(|other| *other == own);
            let at = at.unwrap_or_else(|| {
                unknown.push(own);
                unknown.len() - 1
            });
            (Some(at), flips)
        }
        Byte::Split(_) => unreachable!("the caller takes one outcome of a choice"),
    });
    // The answer for every value of the unknown bits: bit `b` of `answers[case]` is bit `b` of the
    // answer where the unknown byte `at` holds ones for bit `at` of `case`.
    let answers: Vec<u8> = (0..1_u8 << unknown.len())
        .map(|case| {
            let bytes = inputs.map(|(at, bits)| match at {
                Some(at) if case >> at & 1 == 1 => !bits,
                Some(_) | None => bits,
            });
            (0..8).fold(0, |answer, bit| {
                let place = bytes
                    .iter()
                    .fold(0, |place, byte| place << 1 | byte >> bit & 1);
                answer | (table >> place & 1) << bit
            })
        })
        .collect();
    if answers.iter().all(|answer| *answer == answers[0]) {
        return Some(Byte::Known(answers[0]));
    }
    (0..unknown.len()).find_map(|at| {
        let follows = answers.iter().enumerate().all(|(case, answer)| {
            let own = if case >> at & 1 == 1 { 0xFF } else { 0 };
            answer ^ own == answers[0]
        });
        let (term, index) = unknown[at];
        follows.then_some(Byte::Of {
            term,
            index,
            flips: answers[0],
        })
    })
}
