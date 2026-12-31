//! Proves that an assembly listing sorts, from the text of the listing.
//!
//! The tests of the project run the listings, and above 16 values the tests can only sample the
//! inputs. The proof covers every input:
//!
//! 1. A model of the processor runs the listing once, with a name in place of each value of the
//!    caller (`values.rs`, `x86.rs`, `arm.rs`). Every register byte is then a known number, a byte
//!    of a named value, or a byte of the smaller or the larger one of two values. The listings hold
//!    no jump that depends on the values, so one run covers every input.
//! 2. The minima and maxima behind the answer are the compares of a network. The proof rebuilds
//!    the network from the answer alone, without the network that the generator started from.
//! 3. `sortnet-network` proves that the network sorts, merges or selects.
//!
//! The proof also shows that the listing stays inside the arrays of the caller, that an array
//! which the function only reads keeps the values, and that a carried value leaves beside the key
//! that the value entered with.
//!
//! What the proof takes for granted: the model of each instruction, the text of the listing as
//! the assembler reads the text, and `sortnet-network`. The model gives a fault for an
//! instruction that the model does not know.

mod arm;
mod error;
mod lanes;
mod memory;
mod promise;
mod rows;
mod text;
mod values;
mod x86;

use crate::memory::{Block, Memory, Padding, register_of, register_of_number};
use crate::promise::Answer;
use crate::text::Text;
use crate::values::{Byte, Node, Values};

pub use crate::error::Fault;
pub use crate::promise::{Keys, Promise, Proofs};
pub use crate::values::{Format, Place, Ranking, Role};

/// The processor that a listing is written for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Processor {
    /// x86-64, with the arguments in the registers of the System V calling convention.
    X86,
    /// AArch64, with vector registers of 128 bits.
    Arm,
}

/// What the function does with the values of an array.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    /// The array holds the values, and the answers replace the values.
    InPlace,
    /// The array holds the values, and keeps the values.
    Reads,
    /// The array holds nothing that the function may use, and takes the answers.
    Writes,
}

/// An array of the caller.
#[derive(Clone, Debug)]
pub struct Array {
    /// The name of the array in a message.
    pub name: String,
    /// The bytes of a value.
    pub width: usize,
    /// What the function does with the values.
    pub access: Access,
    /// Whether the array starts at a multiple of 64 bytes.
    pub aligned: bool,
    /// Which value stands at each place. The function may not touch a place without a value.
    pub places: Vec<Option<Place>>,
    /// The bytes behind the last value that the function may touch, and that hold no value.
    pub room: usize,
    /// The places behind the values that a mask leaves out, and the bits that the listing puts
    /// there. A carried value has no such bits.
    pub padding: Vec<Place>,
    /// The bits of the padding, for an array of keys.
    pub filler: Option<u64>,
}

/// One argument of the function.
#[derive(Clone, Copy, Debug)]
pub enum Argument {
    /// The address of the array with the number.
    Array(usize),
    /// A count or a distance.
    Number(u64),
}

/// One call of the function.
#[derive(Clone, Debug)]
pub struct Call {
    /// The arrays of the caller.
    pub arrays: Vec<Array>,
    /// The arguments, in order.
    pub arguments: Vec<Argument>,
}

/// `prove` proves that every call of `calls` of the function `listing` keeps `promise` for the
/// `keys` of each of `sets` arrays.
///
/// The first call holds every key of the array. A later call may hold fewer keys, with the padding
/// of [`Array::padding`] in place of the rest. The answers of the later call have to be the terms
/// of the first call, so one proof of the network serves all lengths.
pub fn prove(
    listing: &str,
    processor: Processor,
    promise: Promise,
    keys: Keys,
    sets: u16,
    calls: &[Call],
    proofs: &Proofs,
) -> Result<(), Fault> {
    let code = match processor {
        Processor::X86 => Code::X86(Text::read(listing, "#", x86::operand)?),
        Processor::Arm => Code::Arm(Text::read(listing, "//", arm::operand)?),
    };
    let mut values = Values::default();
    values.only_numbers = matches!(keys.ranking, Ranking::Number(_));
    let mut whole: Vec<Answer> = Vec::new();
    for call in calls {
        let answers = run(&code, &mut values, keys, sets, call)?;
        if whole.is_empty() {
            for (set, answer) in (0..).zip(&answers) {
                promise::prove(&mut values, proofs, promise, keys, set, answer)?;
            }
            whole = answers;
            continue;
        }
        for (answer, whole) in answers.iter().zip(&whole) {
            let pairs = [
                (&answer.keys, &whole.keys),
                (&answer.carried, &whole.carried),
            ];
            for (own, whole) in pairs {
                let differs = own.iter().zip(whole).position(|(own, whole)| own != whole);
                if let Some(place) = differs {
                    return Err(Fault::NoAnswer(place as u16));
                }
            }
        }
    }
    Ok(())
}

/// The text of a listing.
enum Code<'a> {
    X86(Text<'a, x86::Operand<'a>>),
    Arm(Text<'a, arm::Operand<'a>>),
}

/// `run` runs `call` and returns the answer of each array.
fn run(
    code: &Code<'_>,
    values: &mut Values,
    keys: Keys,
    sets: u16,
    call: &Call,
) -> Result<Vec<Answer>, Fault> {
    let blocks: Vec<Block> = call
        .arrays
        .iter()
        .map(|array| block_of(values, array))
        .collect();
    let before: Vec<Vec<Option<Byte>>> = blocks.iter().map(|block| block.bytes.clone()).collect();
    let arguments: Vec<_> = call
        .arguments
        .iter()
        .map(|argument| match *argument {
            Argument::Array(number) => register_of(
                values,
                memory::Address {
                    block: number as u16,
                    offset: 0,
                },
            ),
            Argument::Number(value) => register_of_number(value),
        })
        .collect();
    let memory = match code {
        Code::X86(text) => {
            let memory = Memory::new(blocks, &text.constants, memory::WORD);
            x86::run(text, values, memory, &arguments)?
        }
        Code::Arm(text) => {
            let memory = Memory::new(blocks, &text.constants, 0);
            arm::run(text, values, memory, &arguments)?
        }
    };

    let mut answers = vec![
        Answer {
            keys: vec![Vec::new(); keys.count.into()],
            carried: vec![Vec::new(); keys.count.into()],
        };
        sets.into()
    ];
    for ((array, before), block) in call.arrays.iter().zip(before).zip(&memory.blocks) {
        for (at, place) in array.places.iter().enumerate() {
            let bytes = at * array.width..(at + 1) * array.width;
            let (Some(place), true) = (place, array.access != Access::Reads) else {
                if block.bytes[bytes.clone()] != before[bytes.clone()] {
                    return Err(Fault::Changed {
                        block: block.name.clone(),
                        offset: bytes.start,
                    });
                }
                continue;
            };
            let answer = &mut answers[usize::from(place.set)];
            let answer = match place.role {
                Role::Key => &mut answer.keys,
                Role::Carried => &mut answer.carried,
            };
            let bytes: Option<Vec<Byte>> = block.bytes[bytes].iter().copied().collect();
            answer[usize::from(place.at)] = bytes.expect("a place of an array stays open");
        }
    }
    for answer in &mut answers {
        // A selection has fewer answers than keys, and a short call has fewer than a whole call.
        answer.keys.retain(|bytes| !bytes.is_empty());
        answer.carried.retain(|bytes| !bytes.is_empty());
    }
    Ok(answers)
}

/// `block_of` returns the block of the memory that holds `array`.
fn block_of(values: &mut Values, array: &Array) -> Block {
    let mut value_of = |place: Place| {
        let term = values.term(Node::Input(place), array.width);
        values.bytes(term)
    };
    let mut bytes: Vec<Option<Byte>> = Vec::new();
    for place in &array.places {
        let value = place.filter(|_| array.access != Access::Writes);
        match value.map(&mut value_of) {
            Some(value) => bytes.extend(value.into_iter().map(Some)),
            None => bytes.extend(vec![None; array.width]),
        }
    }
    let padding: Vec<Byte> = array.padding.iter().copied().flat_map(value_of).collect();
    let start = bytes.len();
    for (at, place) in array.places.iter().enumerate() {
        if place.is_some() && array.access == Access::Writes {
            let unused = values.unknown(array.width).into_iter().map(Some);
            bytes.splice(at * array.width..(at + 1) * array.width, unused);
        }
    }
    bytes.extend(values.unknown(array.room).into_iter().map(Some));
    let skew = if array.aligned { 0 } else { array.width };
    let block = Block::new(&array.name, bytes).skewed(skew);
    if padding.is_empty() {
        return block;
    }
    block.padded(Padding {
        start,
        bytes: padding,
        filler: array.filler,
    })
}
