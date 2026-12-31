//! The NEON and SVE2 instructions of the listings, on the bytes of [`crate::values`].
//!
//! The SVE2 listings serve registers of 128 bits (design decision D23), so a `z` register is the
//! `v` register of the number. An instruction or a form that no arm knows is a fault, so a listing
//! never passes on a guess.

use crate::error::Fault;
use crate::lanes::{self, AND, AND_NOT, NOT, OR, Shift, XOR, choose_each, each_lane};
use crate::memory::{self, Address, Memory, WORD, address_of, register_of, register_of_number};
use crate::text::{Instruction, Text, integer};
use crate::values::{Byte, Format, Ranking, Values, bytes_of_number, number};

/// The bytes of a vector register.
const VECTOR: usize = 16;
/// The most instructions of one run.
const STEPS: usize = 1 << 20;
/// The number of the stack pointer among the general registers.
const STACK_POINTER: usize = 31;

/// One operand of an instruction.
#[derive(Clone, Debug)]
pub(crate) enum Operand<'a> {
    /// A general register, or the stack pointer.
    General { register: usize, bytes: usize },
    /// The register that holds zero.
    Zero,
    /// The lowest bytes of a vector register, in lanes of `lane` bytes.
    Vector {
        register: usize,
        bytes: usize,
        lane: usize,
    },
    /// One lane of a vector register.
    Lane {
        register: usize,
        lane: usize,
        at: usize,
    },
    /// Several vector registers, whole or one lane of each.
    List {
        registers: Vec<usize>,
        lane: usize,
        at: Option<usize>,
    },
    /// A number.
    Number(u64),
    /// A shift of the operand in front.
    Shift(u32),
    /// A place in the memory.
    Memory {
        base: usize,
        distance: Distance<'a>,
        /// Whether the base moves to the place.
        moves: bool,
    },
    /// The predicate register of the listings, as the target of an instruction.
    NewPredicate,
    /// The first two lanes, as the lanes of a new predicate.
    TwoLanes,
    /// The predicate register of the listings, as the lanes that an instruction works on.
    Predicate,
    /// The label of a jump or of a constant.
    Label(&'a str),
}

/// The distance of a place from the base.
#[derive(Clone, Debug)]
pub(crate) enum Distance<'a> {
    Bytes(i64),
    General(usize),
    /// The lower half of the address of a label. The base holds the upper half.
    Low(&'a str),
}

/// Where the run goes behind an instruction.
enum Flow<'a> {
    Next,
    Jump(&'a str),
    Return,
}

/// `lane_of` returns the bytes of the lanes that a letter names.
fn lane_of(letter: &str) -> Option<usize> {
    match letter {
        "b" => Some(1),
        "h" => Some(2),
        "s" => Some(4),
        "d" => Some(8),
        "q" => Some(16),
        _ => None,
    }
}

/// `amount` reads a number behind the sign `#`.
fn amount(text: &str) -> Option<i128> {
    integer(text.trim().strip_prefix('#')?)
}

/// `general` returns the number and the bytes of the general register `name`.
fn general(name: &str) -> Option<(usize, usize)> {
    if name == "sp" {
        return Some((STACK_POINTER, WORD));
    }
    let bytes = match name.get(..1)? {
        "x" => WORD,
        "w" => 4,
        _ => return None,
    };
    let register = name[1..].parse().ok()?;
    (register < STACK_POINTER).then_some((register, bytes))
}

/// `vector` returns the operand of a vector register such as `v1.16b`, `z1.d`, `q1` or `v1.s[2]`.
fn vector(name: &str) -> Option<Operand<'_>> {
    let (kind, rest) = (name.get(..1)?, &name[1..]);
    let (register, arrangement) = rest.split_once('.').unwrap_or((rest, ""));
    let register = register.parse().ok()?;
    let whole = |bytes, lane| Operand::Vector {
        register,
        bytes,
        lane,
    };
    match kind {
        "q" | "d" | "s" | "h" | "b" if arrangement.is_empty() => {
            let bytes = lane_of(kind)?;
            Some(whole(bytes, bytes))
        }
        "z" if arrangement.is_empty() => Some(whole(VECTOR, VECTOR)),
        "z" => Some(whole(VECTOR, lane_of(arrangement)?)),
        "v" => {
            if let Some((letter, at)) = arrangement.split_once('[') {
                return Some(Operand::Lane {
                    register,
                    lane: lane_of(letter)?,
                    at: at.strip_suffix(']')?.parse().ok()?,
                });
            }
            let letter = arrangement.trim_start_matches(|digit: char| digit.is_ascii_digit());
            let count: usize = arrangement.strip_suffix(letter)?.parse().ok()?;
            let lane = lane_of(letter)?;
            Some(whole(count * lane, lane))
        }
        _ => None,
    }
}

/// `list` reads the registers between braces, with the lane behind the braces.
fn list(text: &str) -> Option<Operand<'_>> {
    let (registers, at) = text.strip_prefix('{')?.split_once('}')?;
    let at = match at.strip_prefix('[') {
        Some(at) => Some(at.strip_suffix(']')?.parse().ok()?),
        None => None,
    };
    let mut lane = 1;
    let mut numbers = Vec::new();
    for name in registers.split(',') {
        let (register, arrangement) = name.trim().strip_prefix('v')?.split_once('.')?;
        lane = lane_of(&arrangement[arrangement.len() - 1..])?;
        numbers.push(register.parse().ok()?);
    }
    Some(Operand::List {
        registers: numbers,
        lane,
        at,
    })
}

/// `place` reads the address between the brackets of an operand.
fn place(text: &str) -> Option<Operand<'_>> {
    let (inside, behind) = text.strip_prefix('[')?.split_once(']')?;
    let mut parts = inside.split(',').map(str::trim);
    let (base, _) = general(parts.next()?)?;
    let distance = match (parts.next(), parts.next()) {
        (None, None) => Distance::Bytes(0),
        (Some(part), None) if part.starts_with(":lo12:") => Distance::Low(&part[6..]),
        (Some(part), None) if part.starts_with('#') => Distance::Bytes(amount(part)? as i64),
        (Some(part), None) => Distance::General(general(part)?.0),
        (Some(part), Some("mul vl")) => Distance::Bytes(amount(part)? as i64 * VECTOR as i64),
        _ => return None,
    };
    Some(Operand::Memory {
        base,
        distance,
        moves: behind == "!",
    })
}

/// `operand` reads one operand of a listing.
pub(crate) fn operand(text: &str) -> Option<Operand<'_>> {
    if let Some(value) = amount(text) {
        return Some(Operand::Number(value as u64));
    }
    if let Some(shift) = text.strip_prefix("lsl ") {
        return Some(Operand::Shift(amount(shift)? as u32));
    }
    match text.get(..1)? {
        "[" => return place(text),
        "{" => return list(text),
        "." => return Some(Operand::Label(text)),
        _ => {}
    }
    if text == "xzr" || text == "wzr" {
        return Some(Operand::Zero);
    }
    if let Some((register, bytes)) = general(text) {
        return Some(Operand::General { register, bytes });
    }
    match text {
        "p0.d" => return Some(Operand::NewPredicate),
        "vl2" => return Some(Operand::TwoLanes),
        "p0/m" => return Some(Operand::Predicate),
        _ => {}
    }
    vector(text)
}

/// The processor in the middle of a run.
struct Machine<'a> {
    text: &'a Text<'a, Operand<'a>>,
    values: &'a mut Values,
    memory: Memory,
    general: [[Byte; WORD]; 32],
    vectors: [[Byte; VECTOR]; 32],
    /// The two sides of the last compare of numbers.
    compared: Option<(i64, i64)>,
    /// Whether the predicate register names both lanes of 64 bits.
    predicate: bool,
    /// The target of `movprfx`, where the last instruction was `movprfx`.
    prefixed: Option<usize>,
}

/// `run` runs the listing `text` with `arguments` in the registers of the calling convention, and
/// returns the memory behind the last instruction.
pub(crate) fn run(
    text: &Text<'_, Operand<'_>>,
    values: &mut Values,
    memory: Memory,
    arguments: &[[Byte; WORD]],
) -> Result<Memory, Fault> {
    let mut machine = Machine {
        general: std::array::from_fn(|register| Byte::unset_register(0, register)),
        vectors: std::array::from_fn(|register| Byte::unset_register(1, register)),
        text,
        values,
        memory,
        compared: None,
        predicate: false,
        prefixed: None,
    };
    machine.general[STACK_POINTER] = register_of(machine.values, machine.memory.stack());
    machine.general[..arguments.len()].copy_from_slice(arguments);
    let before = (machine.general, machine.vectors);
    let mut next = 0;
    for _ in 0..STEPS {
        let instruction = text.instructions.get(next).ok_or(Fault::NoReturn)?;
        let flow = machine.step(instruction).map_err(|fault| Fault::At {
            line: instruction.line.to_string(),
            fault: fault.into(),
        })?;
        next = match flow {
            Flow::Next => next + 1,
            Flow::Jump(label) => text.label(label)?.instruction,
            Flow::Return => {
                // The function gives back `x19` to `x30`, the stack pointer, and the lower halves
                // of `v8` to `v15`.
                let general = (19..=STACK_POINTER)
                    .find(|&at| machine.general[at] != before.0[at])
                    .map(|at| format!("x{at}"));
                let vector = (8..16)
                    .find(|&at| machine.vectors[at][..WORD] != before.1[at][..WORD])
                    .map(|at| format!("d{at}"));
                return match general.or(vector) {
                    Some(register) => Err(Fault::Register(register)),
                    None => Ok(machine.memory),
                };
            }
        };
    }
    Err(Fault::NoReturn)
}

impl<'a> Machine<'a> {
    /// `step` runs one instruction.
    fn step(&mut self, instruction: &Instruction<'a>) -> Result<Flow<'a>, Fault> {
        let name = instruction.name;
        let text = self.text;
        let operands = text.operands(instruction);
        if let Some(prefixed) = self.prefixed.take() {
            // The next instruction works on the target of `movprfx` in place, and reads the target
            // as the first source alone. The processor promises nothing for other instructions.
            let is_target = |operand: &Operand| {
                let Operand::Vector { register, .. } = operand else {
                    return false;
                };
                *register == prefixed
            };
            let ([target, Operand::Predicate, first, second] | [target, first, second]) = operands
            else {
                return Err(unknown(name));
            };
            if !is_target(target) || !is_target(first) || is_target(second) {
                return Err(unknown(name));
            }
        }
        match (name, operands) {
            ("ret", []) => return Ok(Flow::Return),
            ("b.ge" | "b.lt", [Operand::Label(label)]) => {
                let (left, right) = self.compared.ok_or(Fault::NotKnown("a jump"))?;
                if (left < right) == (name == "b.lt") {
                    return Ok(Flow::Jump(label));
                }
            }
            ("ptrue", [Operand::NewPredicate, Operand::TwoLanes]) => self.predicate = true,
            _ if self.on_memory(name, operands)? || self.on_general(name, operands)? => {}
            _ => {
                let (&Operand::Vector { register, .. }, sources) =
                    operands.split_first().ok_or_else(|| unknown(name))?
                else {
                    return Err(unknown(name));
                };
                let bytes = self.on_vectors(name, &operands[0], sources)?;
                self.write_vector(register, &bytes);
                self.prefixed = (name == "movprfx").then_some(register);
            }
        }
        Ok(Flow::Next)
    }

    /// `write_vector` writes `bytes` to the lowest bytes of a vector register, and zeros behind.
    fn write_vector(&mut self, register: usize, bytes: &[Byte]) {
        self.vectors[register].fill(Byte::Known(0));
        self.vectors[register][..bytes.len()].copy_from_slice(bytes);
    }

    /// `write_general` writes `bytes` to a general register. Four bytes clear the upper half.
    fn write_general(&mut self, register: usize, bytes: &[Byte]) {
        self.general[register].fill(Byte::Known(0));
        self.general[register][..bytes.len()].copy_from_slice(bytes);
    }

    /// `read` returns the bytes of a register or of a lane, or the eight bytes of a number.
    fn read(&self, operand: &Operand) -> Result<Vec<Byte>, Fault> {
        Ok(match *operand {
            Operand::General { register, bytes } => self.general[register][..bytes].to_vec(),
            Operand::Zero => vec![Byte::Known(0); WORD],
            Operand::Vector {
                register, bytes, ..
            } => self.vectors[register][..bytes].to_vec(),
            Operand::Lane { register, lane, at } => {
                self.vectors[register][at * lane..][..lane].to_vec()
            }
            Operand::Number(value) => bytes_of_number(value, WORD).collect(),
            Operand::List { .. }
            | Operand::Shift(_)
            | Operand::Memory { .. }
            | Operand::NewPredicate
            | Operand::TwoLanes
            | Operand::Predicate
            | Operand::Label(_) => return Err(Fault::NotKnown("an operand")),
        })
    }

    /// `known` returns the number in a general register, or the number of the operand.
    fn known(&self, operand: &Operand) -> Result<u64, Fault> {
        number(&self.read(operand)?).ok_or(Fault::NotKnown("a count"))
    }

    /// `on_memory` runs a load or a store. The answer is whether the name is such an instruction.
    fn on_memory(&mut self, name: &str, operands: &[Operand]) -> Result<bool, Fault> {
        let loads = match name {
            "ldr" | "ldp" | "ld1" => true,
            "str" | "stp" | "st1" | "stur" => false,
            _ => return Ok(false),
        };
        // An index behind the place moves the base after the access.
        let (values, base, distance, moves, behind) = match operands {
            [
                values @ ..,
                Operand::Memory {
                    base,
                    distance,
                    moves,
                },
            ] => (values, *base, distance, *moves, None),
            [
                values @ ..,
                Operand::Memory { base, distance, .. },
                Operand::Number(behind),
            ] => (values, *base, distance, true, Some(*behind as i64)),
            _ => return Err(unknown(name)),
        };
        let distance = match *distance {
            Distance::Bytes(distance) => distance,
            Distance::Low(label) => {
                // `adrp` gave the base the whole address of one label in the model.
                let constant = self.memory.constant(self.text.label(label)?.constant);
                if address_of(self.values, &self.general[base]) != Some(constant) {
                    return Err(Fault::NotKnown("the address of a constant"));
                }
                0
            }
            Distance::General(register) => {
                let distance = number(&self.general[register]);
                distance.ok_or(Fault::NotKnown("an address"))? as i64
            }
        };
        let start = self.general[base];
        let mut offset = distance;
        for value in values {
            let Operand::List {
                registers,
                lane,
                at,
            } = value
            else {
                offset += self.move_register(name, value, &start, offset, loads)? as i64;
                continue;
            };
            match (loads, *at) {
                (true, Some(at)) => {
                    let loaded = self.load(&start, offset, *lane)?;
                    self.vectors[registers[0]][at * lane..][..*lane].copy_from_slice(&loaded);
                }
                (true, None) => {
                    for &register in registers {
                        let loaded = self.load(&start, offset, VECTOR)?;
                        self.write_vector(register, &loaded);
                        offset += VECTOR as i64;
                    }
                }
                (false, None) => {
                    let registers = registers.iter();
                    let stored: Vec<Byte> = registers.flat_map(|&at| self.vectors[at]).collect();
                    let address = self.address(&start)?.moved(offset);
                    self.memory.store(address, &stored)?;
                    offset += stored.len() as i64;
                }
                (false, Some(_)) => return Err(unknown(name)),
            }
        }
        if moves {
            let moved = self.address(&start)?.moved(behind.unwrap_or(distance));
            self.general[base] = register_of(self.values, moved);
        }
        Ok(true)
    }

    /// `move_register` loads the register `operand` from `offset` behind the address `start`, or
    /// stores the register there. The answer is the count of the bytes.
    fn move_register(
        &mut self,
        name: &str,
        operand: &Operand,
        start: &[Byte],
        offset: i64,
        loads: bool,
    ) -> Result<usize, Fault> {
        if !loads {
            let stored = self.read(operand)?;
            let address = self.address(start)?.moved(offset);
            self.memory.store(address, &stored)?;
            return Ok(stored.len());
        }
        if let Operand::General { register, bytes } = *operand {
            let loaded = self.load(start, offset, bytes)?;
            self.write_general(register, &loaded);
            return Ok(bytes);
        }
        let Operand::Vector {
            register, bytes, ..
        } = *operand
        else {
            return Err(unknown(name));
        };
        let loaded = self.load(start, offset, bytes)?;
        self.write_vector(register, &loaded);
        Ok(bytes)
    }

    /// `address` returns the address in the bytes of a general register.
    fn address(&mut self, bytes: &[Byte]) -> Result<Address, Fault> {
        address_of(self.values, bytes).ok_or(Fault::NotKnown("an address"))
    }

    /// `load` returns the `bytes` bytes at `offset` from the address `start`. The address may
    /// depend on the place that a word of a packed sort holds.
    fn load(&mut self, start: &[Byte], offset: i64, bytes: usize) -> Result<Vec<Byte>, Fault> {
        let memory = &self.memory;
        self.values.each(start, &mut |values, start| {
            let start = address_of(values, start).ok_or(Fault::NotKnown("an address"))?;
            memory.load(start.moved(offset), bytes)
        })
    }

    /// `on_general` runs an instruction on the general registers, or a move of one lane. The
    /// answer is whether the name is such an instruction.
    fn on_general(&mut self, name: &str, operands: &[Operand]) -> Result<bool, Fault> {
        match (name, operands) {
            ("cmp", [left, right]) => {
                self.compared = Some((self.known(left)? as i64, self.known(right)? as i64));
            }
            ("adrp", [Operand::General { register, .. }, Operand::Label(label)]) => {
                let constant = self.memory.constant(self.text.label(label)?.constant);
                self.general[*register] = register_of(self.values, constant);
            }
            (
                "add" | "sub" | "lsl" | "mul" | "addvl",
                [Operand::General { register, .. }, first, second, shift @ ..],
            ) => {
                let mut distance = self.known(second);
                if let [Operand::Shift(shift)] = shift {
                    distance = distance.map(|distance| distance << shift);
                }
                if name == "addvl" {
                    distance = distance.map(|count| count.wrapping_mul(VECTOR as u64));
                }
                let first = self.read(first)?;
                let sum = match (address_of(self.values, &first), number(&first), distance) {
                    (Some(start), _, Ok(distance)) if name != "lsl" && name != "mul" => {
                        let distance = distance as i64;
                        register_of(
                            self.values,
                            start.moved(if name == "sub" { -distance } else { distance }),
                        )
                    }
                    (None, Some(first), Ok(second)) => register_of_number(match name {
                        "sub" => first.wrapping_sub(second),
                        "lsl" => first << second,
                        "mul" => first.wrapping_mul(second),
                        _ => first.wrapping_add(second),
                    }),
                    (None, Some(distance), Err(_)) if name == "add" => {
                        let start = self.read(second)?;
                        let start = self.address(&start)?.moved(distance as i64);
                        register_of(self.values, start)
                    }
                    _ => return Err(Fault::NotKnown("a count or an address")),
                };
                self.general[*register] = sum;
            }
            (
                "movk",
                [
                    Operand::General { register, bytes },
                    Operand::Number(value),
                    shift @ ..,
                ],
            ) => {
                let [Operand::Shift(shift)] = shift else {
                    return Err(unknown(name));
                };
                let old = number(&self.general[*register]).ok_or(Fault::NotKnown("a count"))?;
                let new = old & !(0xFFFF << shift) | value << shift;
                self.write_general(*register, &register_of_number(new)[..*bytes]);
            }
            ("mov" | "fmov" | "umov", [Operand::General { register, bytes }, source]) => {
                let mut value = self.read(source)?;
                value.resize(*bytes, Byte::Known(0));
                self.write_general(*register, &value);
            }
            ("mov", [Operand::Lane { register, lane, at }, source]) => {
                let value = self.read(source)?;
                self.vectors[*register][at * lane..][..*lane].copy_from_slice(&value[..*lane]);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// `on_vectors` returns the bytes that an instruction writes to the vector register `target`.
    fn on_vectors(
        &mut self,
        name: &str,
        target: &Operand,
        sources: &[Operand],
    ) -> Result<Vec<Byte>, Fault> {
        let &Operand::Vector {
            bytes: size, lane, ..
        } = target
        else {
            return Err(unknown(name));
        };
        if let Some(bytes) = self.constant(name, target, sources)? {
            return Ok(bytes);
        }
        let (sources, amount) = match sources {
            [sources @ .., Operand::Number(amount)] => (sources, *amount as usize),
            _ => (sources, 0),
        };
        if let ("tbl", [Operand::List { registers, .. }, index]) = (name, sources) {
            let registers = registers.iter();
            let table: Vec<Byte> = registers.flat_map(|&at| self.vectors[at]).collect();
            let index = self.read(index)?;
            let mut bytes = Vec::with_capacity(size);
            for index in index.chunks(1) {
                bytes.extend(lanes::by_number(self.values, index, &mut |index| {
                    let byte = table.get(index as usize).copied();
                    Ok(vec![byte.unwrap_or(Byte::Known(0))])
                })?);
            }
            return Ok(bytes);
        }
        let mut read = Vec::with_capacity(3);
        for source in sources {
            if !matches!(source, Operand::Predicate) {
                read.push(self.read(source)?);
            } else if !self.predicate || lane != WORD {
                return Err(Fault::NotKnown("the lanes of a predicate"));
            }
        }
        let old = self.read(target)?;
        let from = match sources.last() {
            Some(&Operand::Vector { lane, .. } | &Operand::Lane { lane, .. }) => lane,
            _ => lane,
        };
        // The forms whose name ends in 2 read or write the upper half.
        let upper = name.ends_with('2') && !name.starts_with(['z', 'u', 't'])
            || matches!(name, "ushll2" | "uaddw2");
        Ok(match (name, &read[..]) {
            ("mov" | "movprfx" | "fmov", [source]) => {
                let mut bytes = source.clone();
                bytes.resize(size, Byte::Known(0));
                bytes
            }
            ("dup", [source]) => source[..lane].iter().copied().cycle().take(size).collect(),
            ("ext", [first, second]) => [&first[amount..], &second[..amount]].concat(),
            ("rev16" | "rev32" | "rev64", [source]) => {
                let bits: usize = name[3..].parse().map_err(|_| unknown(name))?;
                let group = bits / 8;
                (0..size)
                    .map(|at| {
                        let own = at % group / lane;
                        source[at / group * group + (group / lane - 1 - own) * lane + at % lane]
                    })
                    .collect()
            }
            ("zip1" | "zip2" | "uzp1" | "uzp2" | "trn1" | "trn2", [first, second]) => {
                let count = size / lane;
                let odd = usize::from(name.ends_with('2'));
                let both = [&first[..], second].concat();
                (0..size)
                    .map(|at| {
                        let own = at / lane;
                        let from = match &name[..3] {
                            "zip" => own % 2 * count + odd * count / 2 + own / 2,
                            "uzp" => 2 * own + odd,
                            _ => own % 2 * count + own / 2 * 2 + odd,
                        };
                        both[from * lane + at % lane]
                    })
                    .collect()
            }
            ("and", [first, second]) => self.logic(AND, first, second)?,
            ("orr", [first, second]) => self.logic(OR, first, second)?,
            ("eor", [first, second]) => self.logic(XOR, first, second)?,
            ("bic", [first, second]) => self.logic(AND_NOT, second, first)?,
            ("mvn", [source]) => self.logic(NOT, source, source)?,
            // The target, the second or the second source chooses.
            ("bsl", [yes, no]) => choose_each(self.values, &old, yes, no)?,
            ("bit", [yes, mask]) => choose_each(self.values, mask, yes, &old)?,
            ("bif", [no, mask]) => choose_each(self.values, mask, &old, no)?,
            ("smin", [first, second]) => {
                lanes::extremes(self.values, false, Ranking::Signed, [first, second], lane)?
            }
            ("smax", [first, second]) => {
                lanes::extremes(self.values, true, Ranking::Signed, [first, second], lane)?
            }
            ("umin", [first, second]) => {
                lanes::extremes(self.values, false, Ranking::Unsigned, [first, second], lane)?
            }
            ("umax", [first, second]) => {
                lanes::extremes(self.values, true, Ranking::Unsigned, [first, second], lane)?
            }
            ("fminnm" | "fmaxnm", [first, second]) if lane == 8 => {
                let ranking = Ranking::Number(Format::Double);
                lanes::extremes(
                    self.values,
                    name == "fmaxnm",
                    ranking,
                    [first, second],
                    lane,
                )?
            }
            ("fneg", [source]) => {
                let top = |at: usize| Byte::Known(if at % lane == lane - 1 { 0x80 } else { 0 });
                let signs: Vec<Byte> = (0..size).map(top).collect();
                self.logic(XOR, source, &signs)?
            }
            ("cmgt" | "cmhi", [first, second]) => {
                let ranking = if name == "cmgt" {
                    Ranking::Signed
                } else {
                    Ranking::Unsigned
                };
                each_lane(
                    self.values,
                    &[first, second],
                    lane,
                    &mut |values, sides, answer| {
                        let sides = [values.lane(sides[0]), values.lane(sides[1])];
                        let above = values.above(ranking, sides, lane);
                        answer.extend(std::iter::repeat_n(above, lane));
                        Ok(())
                    },
                )?
            }
            ("cmeq", [first, second]) => {
                each_lane(self.values, &[first, second], lane, &mut lanes::equal)?
            }
            ("cmlt", [source]) if amount == 0 => {
                lanes::shifted(self.values, Shift::RightSigned, source, lane, 8 * lane - 1)?
            }
            ("shl", [source]) => lanes::shifted(self.values, Shift::Left, source, lane, amount)?,
            ("ushr", [source]) => lanes::shifted(self.values, Shift::Right, source, lane, amount)?,
            ("sshr", [source]) => {
                lanes::shifted(self.values, Shift::RightSigned, source, lane, amount)?
            }
            ("add" | "sub", [first]) => {
                // A number that every lane takes.
                let amount = if name == "sub" {
                    (amount as u64).wrapping_neg()
                } else {
                    amount as u64
                };
                let all: Vec<Byte> = bytes_of_number(amount, lane).collect();
                let all: Vec<Byte> = all.iter().copied().cycle().take(size).collect();
                each_lane(self.values, &[first, &all], lane, &mut memory::sum)?
            }
            ("add", [first, second]) => {
                each_lane(self.values, &[first, second], lane, &mut memory::sum)?
            }
            ("and", [first]) => {
                let all: Vec<Byte> = bytes_of_number(amount as u64, lane).collect();
                let all: Vec<Byte> = all.iter().copied().cycle().take(size).collect();
                self.logic(AND, first, &all)?
            }
            ("uaddw" | "uaddw2", [first, second]) => {
                let second = &second[if upper { VECTOR / 2 } else { 0 }..];
                let wide = self.widened(second, from, lane, false)?;
                each_lane(self.values, &[first, &wide], lane, &mut memory::sum)?
            }
            ("ushll" | "ushll2" | "sshll" | "sshll2" | "shll" | "shll2", [source]) => {
                let source = &source[if upper { VECTOR / 2 } else { 0 }..];
                let wide = self.widened(source, from, lane, name.starts_with("ss"))?;
                lanes::shifted(self.values, Shift::Left, &wide, lane, amount)?
            }
            ("xtn" | "xtn2", [source]) => {
                let narrow = source.chunks(from).flat_map(|wide| &wide[..lane]).copied();
                if upper {
                    old[..VECTOR / 2].iter().copied().chain(narrow).collect()
                } else {
                    narrow.collect()
                }
            }
            _ => return Err(unknown(name)),
        })
    }

    /// `constant` returns the bytes of an instruction that writes a constant, or nothing for every
    /// other instruction.
    fn constant(
        &mut self,
        name: &str,
        target: &Operand,
        sources: &[Operand],
    ) -> Result<Option<Vec<Byte>>, Fault> {
        let &Operand::Vector {
            bytes: size, lane, ..
        } = target
        else {
            return Err(unknown(name));
        };
        let (value, shift) = match *sources {
            [Operand::Number(value)] => (value, 0),
            [Operand::Number(value), Operand::Shift(shift)] => (value, shift),
            [Operand::Number(first), Operand::Number(step)] if name == "index" => {
                let lanes = (0..(size / lane) as u64).flat_map(|at| {
                    bytes_of_number(first.wrapping_add(step.wrapping_mul(at)), lane)
                });
                return Ok(Some(lanes.collect()));
            }
            _ => return Ok(None),
        };
        let value = value << shift;
        let all: Vec<Byte> = match name {
            "movi" | "mov" => bytes_of_number(value, lane).collect(),
            "mvni" => bytes_of_number(!value, lane).collect(),
            "bic" => {
                let kept: Vec<Byte> = bytes_of_number(!value, lane).collect();
                let kept: Vec<Byte> = kept.iter().copied().cycle().take(size).collect();
                let old = self.read(target)?;
                return Ok(Some(self.logic(AND, &old, &kept)?));
            }
            _ => return Err(unknown(name)),
        };
        Ok(Some(all.iter().copied().cycle().take(size).collect()))
    }

    /// `widened` returns the first lanes of `source`, from `from` bytes to `to` bytes, with the
    /// sign or zeros above each lane.
    fn widened(
        &mut self,
        source: &[Byte],
        from: usize,
        to: usize,
        signed: bool,
    ) -> Result<Vec<Byte>, Fault> {
        let mut bytes = Vec::with_capacity(VECTOR);
        for lane in source.chunks(from).take(VECTOR / to) {
            let above = if signed {
                lanes::sign(self.values, lane[from - 1])?
            } else {
                Byte::Known(0)
            };
            bytes.extend(lane);
            bytes.extend(std::iter::repeat_n(above, to - from));
        }
        Ok(bytes)
    }

    /// `logic` returns the answer of `table` on every byte of two registers.
    fn logic(&mut self, table: u8, first: &[Byte], second: &[Byte]) -> Result<Vec<Byte>, Fault> {
        let pairs = first.iter().zip(second);
        pairs
            .map(|(&first, &second)| self.values.bitwise(table, [first, second, Byte::Known(0)]))
            .collect()
    }
}

/// `unknown` returns the fault of an instruction that no arm knows.
fn unknown(name: &str) -> Fault {
    Fault::Instruction(name.to_string())
}
