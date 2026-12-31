//! The x86 instructions of the listings, on the bytes of [`crate::values`].
//!
//! The names of an instruction with and without a leading `v` share one arm: the first source of
//! the form without the `v` is the destination. An instruction or a form that no arm knows is a
//! fault, so a listing never passes on a guess.

use crate::error::Fault;
use crate::lanes::{self, AND, AND_NOT, OR, Shift, XOR, choose, each_lane, permuted};
use crate::memory::{self, Address, Memory, WORD, address_of, register_of, register_of_number};
use crate::rows::{INPUTS, Step, VECTOR};
use crate::text::{Instruction, Text, integer};
use crate::values::{Byte, Format, Node, Ranking, Values, bytes_of_number, number, truth};

/// The bytes of a lane that a shuffle of the older instructions stays inside.
const HALF: usize = 16;
/// The most instructions of one run.
const STEPS: usize = 1 << 20;
/// The number of the stack pointer.
const STACK_POINTER: usize = 4;
/// The registers that a function gives back: `rbx`, `rsp`, `rbp` and `r12` to `r15`.
const KEPT: [usize; 7] = [3, STACK_POINTER, 5, 12, 13, 14, 15];
/// The registers of the arguments, in order.
const ARGUMENTS: [usize; 6] = [7, 6, 2, 1, 8, 9];

/// One operand of an instruction.
#[derive(Clone, Debug)]
pub(crate) struct Operand<'a> {
    what: What<'a>,
    /// The mask register that chooses the lanes of the destination.
    mask: Option<usize>,
    /// Whether a lane that the mask leaves out becomes zero.
    zeroing: bool,
    /// Whether one lane of the memory fills the register.
    repeated: bool,
}

/// The kinds of operands.
#[derive(Clone, Debug)]
enum What<'a> {
    General { register: usize, bytes: usize },
    Vector { register: usize, bytes: usize },
    Mask(usize),
    Number(i64),
    Memory { bytes: usize, at: Place<'a> },
    Label(&'a str),
}

/// The address of an operand in the memory.
#[derive(Clone, Debug, Default)]
struct Place<'a> {
    base: Option<usize>,
    index: Option<(Index, i64)>,
    distance: i64,
    label: Option<&'a str>,
}

/// The register that an address multiplies.
#[derive(Clone, Copy, Debug)]
enum Index {
    General(usize),
    Vector { register: usize, bytes: usize },
}

/// Where the run goes behind an instruction.
enum Flow<'a> {
    Next,
    Jump(&'a str),
    Return,
}

/// `general` returns the number and the bytes of the general register `name`.
fn general(name: &str) -> Option<(usize, usize)> {
    const NAMES: [[&str; 4]; 8] = [
        ["rax", "eax", "ax", "al"],
        ["rcx", "ecx", "cx", "cl"],
        ["rdx", "edx", "dx", "dl"],
        ["rbx", "ebx", "bx", "bl"],
        ["rsp", "esp", "sp", "spl"],
        ["rbp", "ebp", "bp", "bpl"],
        ["rsi", "esi", "si", "sil"],
        ["rdi", "edi", "di", "dil"],
    ];
    for (register, names) in NAMES.iter().enumerate() {
        if let Some(at) = names.iter().position(|own| *own == name) {
            return Some((register, WORD >> at));
        }
    }
    let digits = name.strip_prefix('r')?;
    let (digits, bytes) = match digits.trim_end_matches(char::is_alphabetic) {
        short if short.len() == digits.len() => (digits, WORD),
        short => match &digits[short.len()..] {
            "d" => (short, 4),
            "w" => (short, 2),
            "b" => (short, 1),
            _ => return None,
        },
    };
    let register = digits.parse().ok()?;
    (8..16).contains(&register).then_some((register, bytes))
}

/// `vector` returns the number and the bytes of the vector register `name`.
fn vector(name: &str) -> Option<(usize, usize)> {
    [("xmm", 16), ("ymm", 32), ("zmm", 64)]
        .iter()
        .find_map(|(prefix, bytes)| Some((name.strip_prefix(prefix)?.parse().ok()?, *bytes)))
}

/// `operand` reads one operand of a listing.
pub(crate) fn operand(text: &str) -> Option<Operand<'_>> {
    let mut mask = None;
    let mut zeroing = false;
    let mut repeated = false;
    let mut name = text;
    while let Some(start) = name.rfind('{') {
        let mark = name[start..].trim().strip_prefix('{')?.strip_suffix('}')?;
        if mark == "z" {
            zeroing = true;
        } else if mark.starts_with("1to") {
            repeated = true;
        } else {
            mask = Some(mark.strip_prefix('k')?.parse().ok()?);
        }
        name = name[..start].trim_end();
    }
    let what = if let Some((register, bytes)) = general(name) {
        What::General { register, bytes }
    } else if let Some((register, bytes)) = vector(name) {
        What::Vector { register, bytes }
    } else if let Some(value) = integer(name) {
        What::Number(value as i64)
    } else if let Some(at) = name.find('[') {
        let bytes = match name[..at].trim() {
            "" => 0,
            "byte ptr" => 1,
            "word ptr" => 2,
            "dword ptr" => 4,
            "qword ptr" => 8,
            "xmmword ptr" => 16,
            "ymmword ptr" => 32,
            "zmmword ptr" => 64,
            _ => return None,
        };
        let at = place(name[at..].strip_prefix('[')?.strip_suffix(']')?)?;
        What::Memory { bytes, at }
    } else if let Some(register) = name.strip_prefix('k').and_then(|k| k.parse().ok()) {
        What::Mask(register)
    } else {
        What::Label(name)
    };
    Some(Operand {
        what,
        mask,
        zeroing,
        repeated,
    })
}

/// `place` reads the address between the brackets of an operand.
fn place(text: &str) -> Option<Place<'_>> {
    let mut place = Place::default();
    let mut negative = false;
    for part in text.split_whitespace() {
        match part {
            "+" => negative = false,
            "-" => negative = true,
            "rip" => {}
            _ if part.starts_with('.') => {
                let (label, distance) = part.split_once('+').unwrap_or((part, "0"));
                place.label = Some(label);
                place.distance += integer(distance)? as i64;
            }
            _ => {
                if let Some(value) = integer(part) {
                    let value = value as i64;
                    place.distance += if negative { -value } else { value };
                } else if let Some((scale, register)) = part.split_once('*') {
                    let index = match vector(register) {
                        Some((register, bytes)) => Index::Vector { register, bytes },
                        None => Index::General(general(register)?.0),
                    };
                    place.index = Some((index, integer(scale)? as i64));
                } else {
                    let (register, _) = general(part)?;
                    if place.base.is_none() {
                        place.base = Some(register);
                    } else {
                        place.index = Some((Index::General(register), 1));
                    }
                }
            }
        }
    }
    Some(place)
}

/// The processor in the middle of a run.
struct Machine<'a> {
    text: &'a Text<'a, Operand<'a>>,
    values: &'a mut Values,
    memory: Memory,
    general: [[Byte; WORD]; 16],
    vectors: [[Byte; VECTOR]; 32],
    /// A lane of ones or zeros for each bit of a mask register.
    masks: [[Byte; VECTOR]; 8],
    /// The numbers of the contents of the vector registers and the mask registers in [`Rows`], or 0
    /// for a content that has no number yet.
    ///
    /// [`Rows`]: crate::rows::Rows
    vector_numbers: [u32; 32],
    mask_numbers: [u32; 8],
    /// The two sides of the last compare of numbers.
    compared: Option<(i64, i64)>,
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
        masks: [[truth(false); VECTOR]; 8],
        vector_numbers: [0; 32],
        mask_numbers: [0; 8],
        text,
        values,
        memory,
        compared: None,
    };
    // The call left the way back to the caller on the stack.
    machine.general[STACK_POINTER] = register_of(machine.values, machine.memory.stack());
    for (&register, &argument) in ARGUMENTS.iter().zip(arguments) {
        machine.general[register] = argument;
    }
    let before = machine.general;
    let mut next = 0;
    for _ in 0..STEPS {
        let instruction = text.instructions.get(next).ok_or(Fault::NoReturn)?;
        let flow = machine.step(next, instruction).map_err(|fault| Fault::At {
            line: instruction.line.to_string(),
            fault: fault.into(),
        })?;
        next = match flow {
            Flow::Next => next + 1,
            Flow::Jump(label) => text.label(label)?.instruction,
            Flow::Return => {
                let changed = KEPT.iter().find(|&&at| machine.general[at] != before[at]);
                return match changed {
                    Some(register) => Err(Fault::Register(format!("number {register}"))),
                    None => Ok(machine.memory),
                };
            }
        };
    }
    Err(Fault::NoReturn)
}

/// `lane_of` returns the bytes of the lanes that the last letters of an instruction name.
fn lane_of(name: &str) -> Option<usize> {
    const LANES: [(&str, usize); 18] = [
        ("pminsd", 4),
        ("pmaxsd", 4),
        ("bf16", 2),
        ("ph", 2),
        ("sh", 2),
        ("ps", 4),
        ("ss", 4),
        ("pd", 8),
        ("sd", 8),
        ("32x4", 4),
        ("32x8", 4),
        ("64x2", 8),
        ("64x4", 8),
        ("128", 8),
        ("b", 1),
        ("w", 2),
        ("d", 4),
        ("q", 8),
    ];
    let moves = [
        ("dqu8", 1),
        ("dqu16", 2),
        ("32", 4),
        ("64", 8),
        ("dqa", 8),
        ("dqu", 8),
    ];
    let mut all = moves.iter().chain(&LANES);
    all.find_map(|(end, bytes)| name.ends_with(end).then_some(*bytes))
}

impl<'a> Machine<'a> {
    /// `step` runs one instruction.
    fn step(&mut self, place: usize, instruction: &Instruction<'a>) -> Result<Flow<'a>, Fault> {
        let name = instruction.name;
        let text = self.text;
        let operands = text.operands(instruction);
        let label = || match operands {
            [
                Operand {
                    what: What::Label(label),
                    ..
                },
            ] => Ok(*label),
            _ => Err(self.unknown(name)),
        };
        match name {
            "ret" => return Ok(Flow::Return),
            "vzeroupper" => {
                for register in &mut self.vectors[..16] {
                    register[HALF..].fill(Byte::Known(0));
                }
                self.vector_numbers[..16].fill(0);
            }
            // The one function that a listing calls is the stack probe, which changes no register.
            "call" if label()? == "__chkstk" => {}
            "jmp" => return Ok(Flow::Jump(label()?)),
            "jl" | "jge" | "jle" | "jg" | "je" | "jne" => {
                let (left, right) = self.compared.ok_or(Fault::NotKnown("a jump"))?;
                let jumps = match name {
                    "jl" => left < right,
                    "jge" => left >= right,
                    "jle" => left <= right,
                    "jg" => left > right,
                    "je" => left == right,
                    _ => left != right,
                };
                if jumps {
                    return Ok(Flow::Jump(label()?));
                }
            }
            _ if self.on_general(name, operands)? => {}
            _ => {
                let short = name.strip_prefix('v').unwrap_or(name);
                self.check_alignment(name, operands)?;
                if let [
                    Operand {
                        what: What::Memory { bytes, at },
                        mask: None,
                        ..
                    },
                    Operand {
                        what: What::Vector { register, .. },
                        ..
                    },
                ] = operands
                    && short.starts_with("mov")
                    && !short.starts_with("movh")
                {
                    // Every other move stores the lowest bytes of the register.
                    let address = self.address(at)?;
                    self.memory
                        .store(address, &self.vectors[*register][..*bytes])?;
                    return Ok(Flow::Next);
                }
                let known = self.known_step(place, short, operands)?;
                if let Some(step) = &known
                    && let Some((number, row)) = self.values.rows.answer(step)
                {
                    if let What::Mask(mask) = operands[0].what {
                        self.masks[mask] = row;
                        self.mask_numbers[mask] = number;
                    } else if let What::Vector { register, .. } = operands[0].what {
                        self.vectors[register] = row;
                        self.vector_numbers[register] = number;
                    }
                    return Ok(Flow::Next);
                }
                if self.on_masks(name, operands)? {
                    if let (Some(step), &What::Mask(mask)) = (known, &operands[0].what) {
                        let row = &self.masks[mask];
                        self.mask_numbers[mask] = self.values.rows.keep(step, row);
                    }
                    return Ok(Flow::Next);
                }
                let bytes = self
                    .on_vectors(short, operands)?
                    .ok_or_else(|| self.unknown(name))?;
                // A name without a lane takes no mask.
                let lane = lane_of(name).unwrap_or(1);
                let target = &operands[0];
                if !uses_mask(short, operands) {
                    self.write(name, target, &bytes, lane)?;
                } else {
                    let whole = Operand {
                        mask: None,
                        ..target.clone()
                    };
                    self.write(name, &whole, &bytes, lane)?;
                    if let (Some(mask), true) = (target.mask, short == "pgatherqd") {
                        self.masks[mask].fill(truth(false));
                        self.mask_numbers[mask] = 0;
                    }
                }
                if let (Some(step), &What::Vector { register, .. }) = (known, &target.what) {
                    let row = &self.vectors[register];
                    self.vector_numbers[register] = self.values.rows.keep(step, row);
                }
            }
        }
        Ok(Flow::Next)
    }

    /// `check_alignment` checks that a whole register in the memory starts at a multiple of the
    /// bytes of the register, where the instruction asks for the multiple: the aligned moves, and
    /// every instruction without a leading `v` but the unaligned moves.
    fn check_alignment(&mut self, name: &str, operands: &[Operand]) -> Result<(), Fault> {
        let is_aligned = name.contains("movdqa") || name.contains("movap");
        let is_older = !name.starts_with('v') && !name.contains("movu") && name != "movdqu";
        if !is_aligned && !is_older {
            return Ok(());
        }
        for operand in operands {
            if let What::Memory { bytes, at } = &operand.what
                && *bytes >= HALF
            {
                let address = self.address(at)?;
                self.memory.check_alignment(address, *bytes)?;
            }
        }
        Ok(())
    }

    /// `known_step` returns the numbers of everything that the instruction at `place` reads. The
    /// answer is nothing for an instruction that writes no vector register and no mask register, or
    /// that reads the memory under a mask. `name` has no leading `v`.
    fn known_step(
        &mut self,
        place: usize,
        name: &str,
        operands: &[Operand],
    ) -> Result<Option<Step>, Fault> {
        let Some((target, sources)) = operands.split_first() else {
            return Ok(None);
        };
        if !matches!(target.what, What::Vector { .. } | What::Mask(_)) {
            return Ok(None);
        }
        let bytes = self.size_of(operands);
        if uses_mask(name, operands) || name == "pgatherqd" || sources.len() + 2 > INPUTS {
            return Ok(None);
        }
        let mut numbers = [0; INPUTS];
        for (at, operand) in operands.iter().enumerate() {
            numbers[at] = match operand.what {
                What::Vector { register, .. } => {
                    if self.vector_numbers[register] == 0 {
                        let row = &self.vectors[register];
                        self.vector_numbers[register] = self.values.rows.number(row);
                    }
                    self.vector_numbers[register]
                }
                What::Number(_) => 0,
                What::General { .. } | What::Memory { .. } => {
                    let mut row = [Byte::Known(0); VECTOR];
                    match (&operand.what, self.is_split(operand)) {
                        (What::Memory { bytes, at }, false) => {
                            let address = self.address(at)?;
                            self.memory.load_into(address, &mut row[..*bytes])?;
                        }
                        _ => {
                            let read = self.read(operand, bytes)?;
                            row[..read.len()].copy_from_slice(&read);
                        }
                    }
                    self.values.rows.number(&row)
                }
                What::Mask(mask) => self.mask_number(mask),
                What::Label(_) => return Ok(None),
            };
        }
        if let Some(mask) = target.mask {
            numbers[INPUTS - 1] = self.mask_number(mask);
        }
        Ok(Some((place, numbers)))
    }

    /// `mask_number` returns the number of the content of a mask register.
    fn mask_number(&mut self, mask: usize) -> u32 {
        if self.mask_numbers[mask] == 0 {
            self.mask_numbers[mask] = self.values.rows.number(&self.masks[mask]);
        }
        self.mask_numbers[mask]
    }

    /// `unknown` returns the fault of an instruction that no arm knows.
    fn unknown(&self, name: &str) -> Fault {
        Fault::Instruction(name.to_string())
    }

    /// `address` returns the address of a place without a vector index.
    fn address(&mut self, at: &Place) -> Result<Address, Fault> {
        const WHAT: Fault = Fault::NotKnown("an address");
        let index = match at.index {
            Some((Index::General(register), scale)) => {
                let own = self.general[register];
                if scale == 1 && address_of(self.values, &own).is_some() {
                    // The base and the index may change places.
                    let base = at.base.map(|base| number(&self.general[base]).ok_or(WHAT));
                    let base = base.transpose()?.unwrap_or(0) as i64;
                    let start = address_of(self.values, &own).ok_or(WHAT)?;
                    return Ok(start.moved(base.wrapping_add(at.distance)));
                }
                (number(&own).ok_or(WHAT)? as i64).wrapping_mul(scale)
            }
            Some((Index::Vector { .. }, _)) => return Err(WHAT),
            None => 0,
        };
        let distance = index.wrapping_add(at.distance);
        let start = match (&at.label, at.base) {
            (Some(label), _) => self.memory.constant(self.text.label(label)?.constant),
            (None, Some(base)) => {
                let base = self.general[base];
                address_of(self.values, &base).ok_or(WHAT)?
            }
            (None, None) => return Err(WHAT),
        };
        Ok(start.moved(distance))
    }

    /// `read` returns the bytes of an operand. A number has the bytes of a general register, and
    /// one lane of the memory fills `size` bytes where the operand repeats the lane.
    fn read(&mut self, operand: &Operand, size: usize) -> Result<Vec<Byte>, Fault> {
        Ok(match &operand.what {
            What::General { register, bytes } => self.general[*register][..*bytes].to_vec(),
            What::Vector { register, bytes } => self.vectors[*register][..*bytes].to_vec(),
            What::Number(value) => bytes_of_number(*value as u64, WORD).collect(),
            What::Memory { bytes, at } => {
                let loaded = self.load(at, *bytes)?;
                if operand.repeated {
                    loaded.iter().copied().cycle().take(size).collect()
                } else {
                    loaded
                }
            }
            What::Mask(_) | What::Label(_) => return Err(Fault::NotKnown("an operand")),
        })
    }

    /// `is_split` returns whether the address of `operand` depends on a choice.
    fn is_split(&self, operand: &Operand) -> bool {
        let What::Memory { at, .. } = &operand.what else {
            return false;
        };
        let is_choice = |byte: &Byte| matches!(byte, Byte::Split(_));
        at.base
            .is_some_and(|base| self.general[base].iter().any(is_choice))
    }

    /// `load` returns the `bytes` bytes of the memory at the place `at`. The address may depend on
    /// the place that a word of a packed sort holds.
    fn load(&mut self, at: &Place, bytes: usize) -> Result<Vec<Byte>, Fault> {
        let base = at.base.map(|base| self.general[base]);
        let is_choice = |byte: &Byte| matches!(byte, Byte::Split(_));
        let Some(base) = base.filter(|base| base.iter().any(is_choice)) else {
            let address = self.address(at)?;
            return self.memory.load(address, bytes);
        };
        if at.index.is_some() {
            return Err(Fault::NotKnown("an address"));
        }
        let memory = &self.memory;
        self.values.each(&base, &mut |values, base| {
            let start = address_of(values, base).ok_or(Fault::NotKnown("an address"))?;
            memory.load(start.moved(at.distance), bytes)
        })
    }

    /// `write` writes `bytes` to the vector register or the memory of `operand`, for the lanes of
    /// `lane` bytes that the mask of the operand names.
    fn write(
        &mut self,
        name: &str,
        operand: &Operand,
        bytes: &[Byte],
        lane: usize,
    ) -> Result<(), Fault> {
        let mask = operand.mask.map(|mask| self.masks[mask]);
        match &operand.what {
            What::Vector { register, .. } => {
                let register = *register;
                let old = self.vectors[register];
                let mut new = old;
                if name.starts_with('v') {
                    new.fill(Byte::Known(0));
                }
                new[..bytes.len()].copy_from_slice(bytes);
                if let Some(mask) = mask {
                    for (at, byte) in new[..bytes.len()].iter_mut().enumerate() {
                        let left = if operand.zeroing {
                            Byte::Known(0)
                        } else {
                            old[at]
                        };
                        *byte = choose(self.values, mask[at / lane], *byte, left)?;
                    }
                }
                self.vectors[register] = new;
                self.vector_numbers[register] = 0;
            }
            What::General { register, .. } => self.write_general(*register, bytes),
            What::Memory { at, .. } => {
                let address = self.address(at)?;
                let Some(mask) = mask else {
                    return self.memory.store(address, bytes);
                };
                for (at, value) in bytes.chunks(lane).enumerate() {
                    if is_set(mask[at])? {
                        let address = address.moved((at * lane) as i64);
                        self.memory.store(address, value)?;
                    }
                }
            }
            What::Mask(_) | What::Number(_) | What::Label(_) => return Err(self.unknown(name)),
        }
        Ok(())
    }

    /// `write_general` writes `bytes` to a general register. Four bytes clear the upper half, and
    /// fewer bytes keep the rest of the register.
    fn write_general(&mut self, register: usize, bytes: &[Byte]) {
        if bytes.len() == 4 {
            self.general[register].fill(Byte::Known(0));
        }
        self.general[register][..bytes.len()].copy_from_slice(bytes);
    }

    /// `on_general` runs an instruction on the general registers. The answer is whether the name
    /// is such an instruction.
    fn on_general(&mut self, name: &str, operands: &[Operand]) -> Result<bool, Fault> {
        const WHAT: Fault = Fault::NotKnown("a count or an address");
        match (name, operands) {
            ("push", [source]) => {
                let bytes = self.read(source, WORD)?;
                let stack = self.stack_pointer()?.moved(-(WORD as i64));
                self.memory.store(stack, &bytes)?;
                self.general[STACK_POINTER] = register_of(self.values, stack);
            }
            ("pop", [target]) => {
                let stack = self.stack_pointer()?;
                let bytes = self.memory.load(stack, WORD)?;
                self.write(name, target, &bytes, WORD)?;
                self.general[STACK_POINTER] = register_of(self.values, stack.moved(WORD as i64));
            }
            ("mov" | "movabs", [target, source]) => {
                let (What::General { bytes, .. } | What::Memory { bytes, .. }) = target.what else {
                    return Err(self.unknown(name));
                };
                let mut value = self.read(source, bytes)?;
                value.truncate(bytes);
                self.write(name, target, &value, bytes)?;
            }
            ("movzx", [target, source]) => {
                let mut value = self.read(source, WORD)?;
                value.resize(WORD, Byte::Known(0));
                self.write(name, target, &value, WORD)?;
            }
            (
                "lea",
                [
                    target,
                    Operand {
                        what: What::Memory { at, .. },
                        ..
                    },
                ],
            ) => {
                let &What::General { register, bytes } = &target.what else {
                    return Err(self.unknown(name));
                };
                // The registers of the place hold an address and a distance, or two numbers.
                let value = match self.address(at) {
                    Ok(address) => register_of(self.values, address),
                    Err(_) => {
                        let mut sum = at.distance;
                        if let Some(base) = at.base {
                            sum = sum.wrapping_add(number(&self.general[base]).ok_or(WHAT)? as i64);
                        }
                        if let Some((Index::General(index), scale)) = at.index {
                            let index = number(&self.general[index]).ok_or(WHAT)? as i64;
                            sum = sum.wrapping_add(index.wrapping_mul(scale));
                        }
                        register_of_number(sum as u64)
                    }
                };
                self.write_general(register, &value[..bytes]);
            }
            ("cmp", [left, right]) => {
                let [left, right] = [left, right].map(|side| {
                    let bytes = self.read(side, WORD)?;
                    let value = number(&bytes).ok_or(Fault::NotKnown("a compare of counts"))?;
                    let unused = 64 - 8 * bytes.len();
                    Ok::<i64, Fault>((value << unused) as i64 >> unused)
                });
                self.compared = Some((left?, right?));
            }
            ("cmovl" | "cmovge", [target, source]) => {
                let (left, right) = self.compared.ok_or(WHAT)?;
                let moves = (left < right) == (name == "cmovl");
                // A move that does not take place still clears the upper half of four bytes.
                let bytes = self.read(if moves { source } else { target }, WORD)?;
                self.write(name, target, &bytes, WORD)?;
            }
            ("inc", [target]) => {
                let one = Operand {
                    what: What::Number(1),
                    mask: None,
                    zeroing: false,
                    repeated: false,
                };
                self.arithmetic("add", target, &[target.clone(), one])?;
            }
            ("add" | "sub" | "and" | "shl" | "imul" | "xor", [target, sources @ ..])
                if matches!(target.what, What::General { .. }) =>
            {
                let sources = match sources {
                    [source] => [target.clone(), source.clone()],
                    [first, second] => [first.clone(), second.clone()],
                    _ => return Err(self.unknown(name)),
                };
                self.arithmetic(name, target, &sources)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// `stack_pointer` returns the address in the stack pointer.
    fn stack_pointer(&mut self) -> Result<Address, Fault> {
        let bytes = self.general[STACK_POINTER];
        address_of(self.values, &bytes).ok_or(Fault::NotKnown("the stack pointer"))
    }

    /// `arithmetic` writes the answer of `name` on two general registers or numbers to `target`.
    /// One side of a sum or a difference may be an address.
    fn arithmetic(
        &mut self,
        name: &str,
        target: &Operand,
        sources: &[Operand; 2],
    ) -> Result<(), Fault> {
        const WHAT: Fault = Fault::NotKnown("a count or an address");
        let (What::General { register, bytes }, [left, right]) = (&target.what, sources) else {
            return Err(self.unknown(name));
        };
        let (register, bytes) = (*register, *bytes);
        self.compared = None;
        let same = |first: &Operand, second: &Operand| match (&first.what, &second.what) {
            (What::General { register: a, .. }, What::General { register: b, .. }) => a == b,
            _ => false,
        };
        let value = if name == "xor" && same(left, right) {
            register_of_number(0)
        } else {
            let [left, right] = [self.read(left, WORD)?, self.read(right, WORD)?];
            match (
                address_of(self.values, &left),
                number(&left),
                number(&right),
            ) {
                (Some(start), _, Some(distance)) => {
                    let distance = distance as i64;
                    let moved = match name {
                        "add" => start.moved(distance),
                        "sub" => start.moved(distance.wrapping_neg()),
                        "and" => self.memory.aligned(start, distance)?,
                        _ => return Err(WHAT),
                    };
                    register_of(self.values, moved)
                }
                (None, Some(left), Some(right)) => register_of_number(match name {
                    "add" => left.wrapping_add(right),
                    "sub" => left.wrapping_sub(right),
                    "and" => left & right,
                    "xor" => left ^ right,
                    "shl" => left << right,
                    _ => left.wrapping_mul(right),
                }),
                (None, Some(distance), None) if name == "add" => {
                    let start = address_of(self.values, &right).ok_or(WHAT)?;
                    register_of(self.values, start.moved(distance as i64))
                }
                _ => return Err(WHAT),
            }
        };
        self.write_general(register, &value[..bytes]);
        Ok(())
    }

    /// `on_masks` runs an instruction that writes a mask register or moves one to a general
    /// register. The answer is whether the name is such an instruction.
    fn on_masks(&mut self, name: &str, operands: &[Operand]) -> Result<bool, Fault> {
        const WHAT: Fault = Fault::NotKnown("a mask");
        if let Some(rest) = name.strip_prefix("kmov") {
            let bytes = lane_of(rest).ok_or(WHAT)?;
            let [target, source] = operands else {
                return Err(self.unknown(name));
            };
            let bits: Vec<Byte> = if let What::Mask(mask) = source.what {
                self.masks[mask].to_vec()
            } else {
                let mut value = self.read(source, bytes)?;
                value.resize(WORD, Byte::Known(0));
                // A listing writes 16 bits and moves 32, and uses the 16 bits alone.
                let bits = value.iter().flat_map(|byte| match byte {
                    Byte::Known(value) => std::array::from_fn(|bit| truth(value >> bit & 1 == 1)),
                    &Byte::Of { term, flips: 0, .. }
                        if let &Node::Bits(bits) = self.values.node(term) =>
                    {
                        bits
                    }
                    Byte::Of { .. } | Byte::Split(_) => [self.values.unknown(1)[0]; 8],
                });
                bits.collect()
            };
            if let What::Mask(mask) = target.what {
                self.masks[mask].fill(truth(false));
                self.masks[mask][..8 * bytes].copy_from_slice(&bits[..8 * bytes]);
                self.mask_numbers[mask] = 0;
            } else {
                let mut value = Vec::with_capacity(WORD);
                for bits in bits.chunks(8).take(bytes) {
                    value.push(self.byte_of_bits(bits.try_into().expect("eight bits")));
                }
                value.resize(bytes.max(4), Byte::Known(0));
                if let What::Memory { bytes, .. } = target.what {
                    value.truncate(bytes);
                }
                self.write(name, target, &value, WORD)?;
            }
            return Ok(true);
        }
        let Some(&Operand {
            what: What::Mask(target),
            mask,
            ..
        }) = operands.first()
        else {
            return Ok(false);
        };
        let mask_at = |at: usize| match operands.get(at) {
            Some(&Operand {
                what: What::Mask(mask),
                ..
            }) => Ok(self.masks[mask]),
            _ => Err(WHAT),
        };
        let amount = match operands.last() {
            Some(Operand {
                what: What::Number(amount),
                ..
            }) => *amount as usize,
            _ => 0,
        };
        // The last letter names the bytes of a mask, but for the moves of a sign.
        let count = 8 * lane_of(name).unwrap_or(WORD);
        let mut bits = [truth(false); VECTOR];
        if let Some(rest) = name.strip_prefix("kshift") {
            let source = mask_at(1)?;
            let kept = count.saturating_sub(amount);
            if rest.starts_with('l') {
                bits[count - kept..count].copy_from_slice(&source[..kept]);
            } else {
                bits[..kept].copy_from_slice(&source[count - kept..count]);
            }
        } else if name.starts_with("kunpck") {
            // The name holds the bytes of a source and of the answer: `bw`, `wd` or `dq`.
            let [high, low] = [mask_at(1)?, mask_at(2)?];
            bits[..count / 2].copy_from_slice(&low[..count / 2]);
            bits[count / 2..count].copy_from_slice(&high[..count / 2]);
        } else if let Some(rest) = name.strip_prefix('k') {
            let [first, second] = [mask_at(1)?, mask_at(2)?];
            let table = match rest.trim_end_matches(['b', 'w', 'd', 'q']) {
                "an" => AND,
                "andn" => AND_NOT,
                "or" => OR,
                "xnor" => !XOR,
                "xor" => XOR,
                _ => return Err(self.unknown(name)),
            };
            for at in 0..count {
                bits[at] = self
                    .values
                    .bitwise(table, [first[at], second[at], Byte::Known(0)])?;
            }
        } else if name.starts_with("vpmov") {
            // The top bit of every lane goes to the mask.
            let lane = lane_of(name.trim_end_matches("2m")).ok_or(WHAT)?;
            let bytes = self.read(&operands[1], VECTOR)?;
            for (at, lane) in bytes.chunks(lane).enumerate() {
                bits[at] = lanes::sign(self.values, lane[lane.len() - 1])?;
            }
        } else if let Some(rest) = name.strip_prefix("vpcmp") {
            let lane = lane_of(name).ok_or(WHAT)?;
            let rest = &rest[..rest.len() - 1];
            let (question, ranking) = match rest.strip_suffix('u') {
                Some(question) => (question, Ranking::Unsigned),
                None => (rest, Ranking::Signed),
            };
            let size = self.size_of(&operands[1..]);
            let first = self.read(&operands[1], size)?;
            let second = self.read(&operands[2], size)?;
            let answers = self.compare(name, question, ranking, [&first, &second], lane)?;
            for (at, answer) in answers.iter().step_by(lane).enumerate() {
                bits[at] = *answer;
            }
        } else {
            return Err(self.unknown(name));
        }
        if let Some(mask) = mask {
            for at in 0..VECTOR {
                let both = [bits[at], self.masks[mask][at], Byte::Known(0)];
                bits[at] = self.values.bitwise(AND, both)?;
            }
        }
        self.masks[target] = bits;
        self.mask_numbers[target] = 0;
        Ok(true)
    }

    /// `byte_of_bits` returns the byte that holds eight bits of a mask register.
    fn byte_of_bits(&mut self, bits: [Byte; 8]) -> Byte {
        let known = bits.iter().rev().try_fold(0, |value, bit| match bit {
            Byte::Known(bit) => Some(value << 1 | bit & 1),
            Byte::Of { .. } | Byte::Split(_) => None,
        });
        known.map_or_else(
            || Byte::Of {
                term: self.values.term(Node::Bits(bits), 1),
                index: 0,
                flips: 0,
            },
            Byte::Known,
        )
    }

    /// `size_of` returns the bytes of the longest vector register of `operands`.
    fn size_of(&self, operands: &[Operand]) -> usize {
        let sizes = operands.iter().map(|operand| match operand.what {
            What::Vector { bytes, .. } | What::Memory { bytes, .. } => bytes,
            What::General { .. } | What::Mask(_) | What::Number(_) | What::Label(_) => 0,
        });
        sizes.max().unwrap_or(0)
    }

    /// `compare` returns ones in the lanes where the two sides answer `question` with yes.
    fn compare(
        &mut self,
        name: &str,
        question: &str,
        ranking: Ranking,
        [first, second]: [&[Byte]; 2],
        lane: usize,
    ) -> Result<Vec<Byte>, Fault> {
        let (turned, denied) = match question {
            "gt" | "nle" => (false, false),
            "lt" => (true, false),
            "le" => (false, true),
            "nlt" => (true, true),
            "eq" => return each_lane(self.values, &[first, second], lane, &mut lanes::equal),
            "neq" => {
                let equal = each_lane(self.values, &[first, second], lane, &mut lanes::equal)?;
                return lanes::not(self.values, &equal);
            }
            _ => return Err(self.unknown(name)),
        };
        let sides = if turned {
            [second, first]
        } else {
            [first, second]
        };
        let answer = each_lane(self.values, &sides, lane, &mut |values, sides, answer| {
            let sides = [values.lane(sides[0]), values.lane(sides[1])];
            let above = values.above(ranking, sides, lane);
            answer.extend(std::iter::repeat_n(above, lane));
            Ok(())
        })?;
        if denied {
            return lanes::not(self.values, &answer);
        }
        Ok(answer)
    }

    /// `on_vectors` returns the bytes that an instruction with a vector register writes to the
    /// first operand, or nothing where no arm knows the name. `name` has no leading `v`.
    fn on_vectors(&mut self, name: &str, operands: &[Operand]) -> Result<Option<Vec<Byte>>, Fault> {
        let Some((target, sources)) = operands.split_first() else {
            return Ok(None);
        };
        let size = match target.what {
            What::General { bytes, .. }
            | What::Vector { bytes, .. }
            | What::Memory { bytes, .. } => bytes,
            What::Mask(_) | What::Number(_) | What::Label(_) => return Ok(None),
        };
        let (sources, amount) = match sources {
            [
                Operand {
                    what: What::Number(amount),
                    ..
                },
            ] => (&operands[..1], *amount as usize),
            [
                sources @ ..,
                Operand {
                    what: What::Number(amount),
                    ..
                },
            ] => (sources, *amount as usize),
            _ => (sources, 0),
        };
        if let Some(bytes) = self.moved(name, target, sources, amount, size)? {
            return Ok(Some(bytes));
        }
        let lane = lane_of(name).unwrap_or(1);
        let mut read = Vec::with_capacity(3);
        for source in sources {
            read.push(self.read(source, size)?);
        }
        // The first source of the older form is the target.
        let count = read.len();
        if count == 1 {
            read.insert(0, self.read(target, size)?);
        }
        let [first, second, ..] = &read[..] else {
            return Ok(None);
        };
        let one = &read[read.len() - 1];
        let shuffled = |from: &dyn Fn(usize) -> usize| -> Vec<Byte> {
            // Places above the size of the register count into the second source.
            let both = |at: usize| {
                if at < size {
                    first[at]
                } else {
                    second[at - size]
                }
            };
            (0..size).map(|at| both(from(at))).collect()
        };
        // The place of a byte: the lane of 16 bytes, the lane of the instruction there, the byte.
        let split = |at: usize| (at / HALF * HALF, at % HALF / lane, at % lane);
        let bit = |at: usize| amount >> at & 1;
        let two_bits = |at: usize| amount >> (2 * at) & 3;
        let bytes = match name {
            "pand" | "pandd" | "pandq" | "andps" | "andpd" => self.logic(AND, first, second)?,
            "pandn" | "pandnd" | "pandnq" | "andnps" | "andnpd" => {
                self.logic(AND_NOT, first, second)?
            }
            "por" | "pord" | "porq" | "orps" | "orpd" => self.logic(OR, first, second)?,
            "pxor" | "pxord" | "pxorq" | "xorps" | "xorpd" => self.logic(XOR, first, second)?,
            "pternlogd" | "pternlogq" => {
                let old = self.read(target, size)?;
                let of = |at: usize| [old[at], first[at], second[at]];
                let bytes = (0..size).map(|at| self.values.bitwise(amount as u8, of(at)));
                bytes.collect::<Result<_, _>>()?
            }
            "pshufd" | "permilps" if count == 1 => shuffled(&|at| {
                let (half, own, byte) = split(at);
                size + half + two_bits(own) * lane + byte
            }),
            "permilpd" if count == 1 => shuffled(&|at| {
                let (half, _, byte) = split(at);
                size + half + bit(at / lane) * lane + byte
            }),
            "pshuflw" | "pshufhw" => shuffled(&|at| {
                let (half, own, byte) = split(at);
                let start = if name == "pshufhw" { 4 } else { 0 };
                let from = if (start..start + 4).contains(&own) {
                    start + two_bits(own - start)
                } else {
                    own
                };
                size + half + from * lane + byte
            }),
            "permq" | "permpd" if count == 1 => {
                shuffled(&|at| size + at / 32 * 32 + two_bits(at % 32 / lane) * lane + at % lane)
            }
            "shufps" => shuffled(&|at| {
                let (half, own, byte) = split(at);
                own / 2 * size + half + two_bits(own) * lane + byte
            }),
            "shufpd" => shuffled(&|at| {
                let (half, own, byte) = split(at);
                own * size + half + bit(at / lane) * lane + byte
            }),
            "blendps" | "blendpd" | "pblendd" | "pblendw" => shuffled(&|at| {
                // The eight bits of the 16-bit form serve every 16 bytes.
                let chosen = bit(if lane == 2 {
                    at % HALF / lane
                } else {
                    at / lane
                });
                chosen * size + at
            }),
            "blendvps" | "blendvpd" | "pblendvb" => {
                let mask = one;
                let [no, yes] = if name_is_older(operands) {
                    // The older form names the first register alone as the mask.
                    if !matches!(sources[1].what, What::Vector { register: 0, .. }) {
                        return Ok(None);
                    }
                    [self.read(target, size)?, first.clone()]
                } else {
                    [first.clone(), second.clone()]
                };
                let mut signs = Vec::with_capacity(size);
                for lane in mask.chunks(lane) {
                    let sign = lanes::sign(self.values, lane[lane.len() - 1])?;
                    signs.extend(vec![sign; lane.len()]);
                }
                lanes::choose_each(self.values, &signs, &yes, &no)?
            }
            "pblendmb" | "pblendmw" | "pblendmd" | "pblendmq" | "blendmps" | "blendmpd" => {
                let mask = target.mask.ok_or_else(|| self.unknown(name))?;
                let mask = self.masks[mask];
                let chosen =
                    |at: usize| choose(self.values, mask[at / lane], second[at], first[at]);
                (0..size).map(chosen).collect::<Result<_, _>>()?
            }
            "palignr" => shuffled(&|at| {
                let from = at % HALF + amount;
                let half = at / HALF * HALF;
                if from < HALF {
                    size + half + from
                } else {
                    half + from - HALF
                }
            }),
            "alignd" | "alignq" => shuffled(&|at| {
                let from = at + amount * lane;
                if from < size {
                    size + from
                } else {
                    from - size
                }
            }),
            "unpcklps" | "unpcklpd" | "unpckhps" | "unpckhpd" => {
                shuffled(&|at| unpacked(at, lane, size, name.contains('h')))
            }
            _ if name.starts_with("punpck") => {
                // The name ends in the bytes of a source lane and of the pair of lanes.
                let lane = match &name[name.len() - 2..] {
                    "bw" => 1,
                    "wd" => 2,
                    "dq" if !name.ends_with("qdq") => 4,
                    _ => 8,
                };
                shuffled(&|at| unpacked(at, lane, size, name.contains('h')))
            }
            "perm2f128" | "perm2i128" => {
                let of = |at: usize| amount >> (4 * (at / HALF));
                let mut bytes = shuffled(&|at| (of(at) & 3) * HALF + at % HALF);
                for (at, byte) in bytes.iter_mut().enumerate() {
                    if of(at) & 8 != 0 {
                        *byte = Byte::Known(0);
                    }
                }
                bytes
            }
            "shuff32x4" | "shuff64x2" | "shufi32x4" | "shufi64x2" => shuffled(&|at| {
                let half = at / HALF;
                if size == VECTOR {
                    half / 2 * size + two_bits(half) * HALF + at % HALF
                } else {
                    half * size + bit(half) * HALF + at % HALF
                }
            }),
            "pslldq" | "psrldq" => (0..size)
                .map(|at| {
                    let from = if name == "pslldq" {
                        (at % HALF).checked_sub(amount)
                    } else {
                        Some(at % HALF + amount).filter(|&from| from < HALF)
                    };
                    from.map_or(Byte::Known(0), |from| one[at / HALF * HALF + from])
                })
                .collect(),
            "insertps" => {
                let from = if second.len() == HALF {
                    amount >> 6 & 3
                } else {
                    0
                };
                let to = amount >> 4 & 3;
                let mut bytes = first.clone();
                bytes[to * lane..][..lane].copy_from_slice(&second[from * lane..][..lane]);
                for at in (0..size).filter(|&at| bit(at / lane) == 1) {
                    bytes[at] = Byte::Known(0);
                }
                bytes
            }
            "pshufb" => {
                let table = &first;
                let mut bytes = Vec::with_capacity(size);
                for at in 0..size {
                    let half = at / HALF * HALF;
                    let answer = lanes::by_number(self.values, &second[at..=at], &mut |index| {
                        Ok(vec![if index & 0x80 == 0 {
                            table[half + index as usize % HALF]
                        } else {
                            Byte::Known(0)
                        }])
                    })?;
                    bytes.extend(answer);
                }
                bytes
            }
            // The second source holds the places in the lane of 16 bytes.
            "permilps" | "permilpd" => {
                let (table, count) = (&first, HALF / lane);
                let mut bytes = Vec::with_capacity(size);
                for (at, index) in second.chunks(lane).enumerate() {
                    let start = at / count * HALF;
                    bytes.extend(lanes::by_number(self.values, index, &mut |index| {
                        // The form of two lanes reads the second bit.
                        let from = index as usize >> (lane / 8) & (count - 1);
                        Ok(table[start + from * lane..][..lane].to_vec())
                    })?);
                }
                bytes
            }
            // The first source holds the places in the second source.
            "permb" | "permw" | "permd" | "permq" | "permps" | "permpd" => {
                permuted(self.values, first, second, lane)?
            }
            _ if name.starts_with("permi2") || name.starts_with("permt2") => {
                let old = self.read(target, size)?;
                let (index, low) = if name.starts_with("permi2") {
                    (&old[..], &first[..])
                } else {
                    (&first[..], &old[..])
                };
                permuted(self.values, index, &[low, second].concat(), lane)?
            }
            "pminsb" | "pminsw" | "pminsd" | "pminsq" => {
                lanes::extremes(self.values, false, Ranking::Signed, [first, second], lane)?
            }
            "pmaxsb" | "pmaxsw" | "pmaxsd" | "pmaxsq" => {
                lanes::extremes(self.values, true, Ranking::Signed, [first, second], lane)?
            }
            "pminub" | "pminuw" | "pminud" | "pminuq" => {
                lanes::extremes(self.values, false, Ranking::Unsigned, [first, second], lane)?
            }
            "pmaxub" | "pmaxuw" | "pmaxud" | "pmaxuq" => {
                lanes::extremes(self.values, true, Ranking::Unsigned, [first, second], lane)?
            }
            "minpd" | "maxpd" | "minph" | "maxph" | "minbf16" | "maxbf16" => {
                let format = match lane {
                    8 => Format::Double,
                    _ if name.ends_with("ph") => Format::Half,
                    _ => Format::Brain,
                };
                let ranking = Ranking::Number(format);
                lanes::extremes(
                    self.values,
                    name.starts_with("max"),
                    ranking,
                    [first, second],
                    lane,
                )?
            }
            "minsd" | "maxsd" => {
                // The upper lane comes from the first source.
                let ranking = Ranking::Number(Format::Double);
                let sides = [&first[..lane], &second[..lane]];
                let mut bytes =
                    lanes::extremes(self.values, name == "maxsd", ranking, sides, lane)?;
                bytes.extend(&first[lane..]);
                bytes
            }
            "pcmpgtb" | "pcmpgtw" | "pcmpgtd" | "pcmpgtq" => {
                self.compare(name, "gt", Ranking::Signed, [first, second], lane)?
            }
            "cmpunordpd" => each_lane(self.values, &[first, second], lane, &mut lanes::is_nan)?,
            "pcmpeqb" | "pcmpeqw" | "pcmpeqd" | "pcmpeqq" => {
                self.compare(name, "eq", Ranking::Signed, [first, second], lane)?
            }
            "paddb" | "paddw" | "paddd" | "paddq" => {
                each_lane(self.values, &[first, second], lane, &mut memory::sum)?
            }
            "psllw" | "pslld" | "psllq" => {
                lanes::shifted(self.values, Shift::Left, one, lane, amount)?
            }
            "psrlw" | "psrld" | "psrlq" => {
                lanes::shifted(self.values, Shift::Right, one, lane, amount)?
            }
            "psraw" | "psrad" | "psraq" => {
                lanes::shifted(self.values, Shift::RightSigned, one, lane, amount)?
            }
            "prold" | "prolq" => lanes::shifted(self.values, Shift::Around, one, lane, amount)?,
            "packssdw" | "packsswb" | "packusdw" | "packuswb" => {
                self.packed(name, first, second)?
            }
            _ => return Ok(None),
        };
        Ok(Some(bytes))
    }

    /// `moved` returns the bytes of an instruction that only moves values between registers and
    /// the memory, or nothing where the instruction does more.
    fn moved(
        &mut self,
        name: &str,
        target: &Operand,
        sources: &[Operand],
        amount: usize,
        size: usize,
    ) -> Result<Option<Vec<Byte>>, Fault> {
        let zeros = |mut bytes: Vec<Byte>| {
            bytes.resize(size, Byte::Known(0));
            bytes
        };
        let bytes = match (name, sources) {
            (
                "movdqa" | "movdqu" | "movdqa32" | "movdqa64" | "movdqu8" | "movdqu16" | "movdqu32"
                | "movdqu64" | "movaps" | "movapd" | "movups" | "movupd",
                [source],
            ) => match (&source.what, target.mask) {
                (What::Memory { at, .. }, Some(mask)) => {
                    let lane = lane_of(name).ok_or_else(|| self.unknown(name))?;
                    let address = self.address(at)?;
                    let old = if target.zeroing {
                        vec![Byte::Known(0); size]
                    } else {
                        self.read(target, size)?
                    };
                    self.load_masked(address, &old, self.masks[mask], lane)?
                }
                _ => self.read(source, size)?,
            },
            (
                _,
                [
                    first,
                    Operand {
                        what: What::Memory { at, .. },
                        repeated: false,
                        ..
                    },
                ],
            ) if name.contains("blendm") && target.mask.is_some() => {
                let lane = lane_of(name).ok_or_else(|| self.unknown(name))?;
                let mask = self.masks[target.mask.unwrap_or(0)];
                let address = self.address(at)?;
                let first = self.read(first, size)?;
                self.load_masked(address, &first, mask, lane)?
            }
            ("movd" | "movq", [source]) => {
                let bytes = lane_of(name).unwrap_or(WORD);
                let mut value = self.read(source, size)?;
                value.truncate(bytes);
                zeros(value)
            }
            ("movss" | "movsd" | "movsh" | "movw", [source]) => {
                let bytes = lane_of(name).unwrap_or(WORD);
                let mut value = self.read(source, size)?;
                value.truncate(bytes);
                match (&target.what, &source.what) {
                    // A move between two registers keeps the upper lanes.
                    (What::Vector { .. }, What::Vector { .. }) => {
                        let old = self.read(target, size)?;
                        value.extend(&old[bytes..]);
                        value
                    }
                    (What::Vector { .. }, _) => zeros(value),
                    _ => value,
                }
            }
            ("movss" | "movsd" | "movsh", [first, second]) => {
                let bytes = lane_of(name).unwrap_or(WORD);
                let mut value = self.read(second, size)?;
                value.truncate(bytes);
                value.extend(&self.read(first, size)?[bytes..]);
                value
            }
            ("movlpd" | "movhlps" | "movlhps", _) => {
                let [first, second] = match sources {
                    [second] => [target, second],
                    [first, second] => [first, second],
                    _ => return Ok(None),
                };
                let second = self.read(second, size)?;
                if matches!(target.what, What::Memory { .. }) {
                    return Ok(Some(second[..8].to_vec()));
                }
                let first = self.read(first, size)?;
                match name {
                    "movlpd" => [&second[..8], &first[8..]].concat(),
                    "movhlps" => [&second[8..], &first[8..]].concat(),
                    _ => [&first[..8], &second[..8]].concat(),
                }
            }
            ("movddup", [source]) => {
                let value = self.read(source, size)?;
                (0..size)
                    .map(|at| value[at / HALF * HALF + at % 8])
                    .collect()
            }
            (_, [source]) if name.starts_with("pmovzx") || name.starts_with("pmovsx") => {
                let (from, to) = lanes_of_pair(name).ok_or_else(|| self.unknown(name))?;
                let value = self.read(source, size)?;
                let mut bytes = Vec::with_capacity(size);
                for lane in value.chunks(from).take(size / to) {
                    let above = if name.starts_with("pmovsx") {
                        lanes::sign(self.values, lane[from - 1])?
                    } else {
                        Byte::Known(0)
                    };
                    bytes.extend(lane);
                    bytes.extend(vec![above; to - from]);
                }
                bytes
            }
            (_, [source]) if name.starts_with("pmov") => {
                let (from, to) = lanes_of_pair(name).ok_or_else(|| self.unknown(name))?;
                let value = self.read(source, size)?;
                let kept = value.chunks(from).flat_map(|lane| &lane[..to]);
                zeros(kept.copied().collect())
            }
            (_, [source]) if name.starts_with("broadcast") || name.starts_with("pbroadcast") => {
                let bytes = match name.split_once("cast").map_or("", |(_, of)| of) {
                    "i128" | "f128" | "i32x4" | "f32x4" | "i64x2" | "f64x2" => 16,
                    "i64x4" | "f64x4" | "i32x8" => 32,
                    _ => lane_of(name).ok_or_else(|| self.unknown(name))?,
                };
                let value = self.read(source, size)?;
                value[..bytes].iter().copied().cycle().take(size).collect()
            }
            (_, [first, second]) if name.starts_with("insert") && name != "insertps" => {
                let mut bytes = self.read(first, size)?;
                let part = self.read(second, size)?;
                bytes[amount * part.len()..][..part.len()].copy_from_slice(&part);
                bytes
            }
            (_, [source]) if name.starts_with("extract") => {
                self.read(source, size)?[amount * size..][..size].to_vec()
            }
            ("pextrb" | "pextrw" | "pextrd" | "pextrq", [source]) => {
                let lane = lane_of(name).unwrap_or(WORD);
                let value = self.read(source, size)?;
                zeros(value[amount * lane..][..lane].to_vec())
            }
            ("pinsrb" | "pinsrw" | "pinsrd" | "pinsrq", _) => {
                let lane = lane_of(name).unwrap_or(WORD);
                let (first, part) = match sources {
                    [part] => (target, part),
                    [first, part] => (first, part),
                    _ => return Ok(None),
                };
                let mut bytes = self.read(first, size)?;
                let part = self.read(part, size)?;
                bytes[amount * lane..][..lane].copy_from_slice(&part[..lane]);
                bytes
            }
            (
                "pgatherqd",
                [
                    Operand {
                        what: What::Memory { at, .. },
                        ..
                    },
                ],
            ) => self.gathered(at, target, 4)?,
            _ => return Ok(None),
        };
        Ok(Some(bytes))
    }

    /// `load_masked` loads the lanes that `mask` names, and takes the other lanes from `old`. A
    /// lane that the mask leaves out touches no memory. Where such a lane lies behind the values of the
    /// caller and the listing puts the value that sorts last there, the lane becomes the padding of
    /// the array.
    fn load_masked(
        &mut self,
        address: Address,
        old: &[Byte],
        mask: [Byte; VECTOR],
        lane: usize,
    ) -> Result<Vec<Byte>, Fault> {
        let mut bytes = Vec::with_capacity(old.len());
        for (at, old) in old.chunks(lane).enumerate() {
            let address = address.moved((at * lane) as i64);
            if mask[at] == truth(false) {
                bytes.extend(self.memory.padding(address, old).unwrap_or(old.to_vec()));
                continue;
            }
            let loaded = self.memory.load(address, lane)?;
            for (&loaded, &old) in loaded.iter().zip(old) {
                bytes.push(choose(self.values, mask[at], loaded, old)?);
            }
        }
        Ok(bytes)
    }

    /// `gathered` loads one lane of `lane` bytes for each 64-bit lane of the index of `at`.
    fn gathered(&mut self, at: &Place, target: &Operand, lane: usize) -> Result<Vec<Byte>, Fault> {
        let Some((Index::Vector { register, bytes }, scale)) = at.index else {
            return Err(self.unknown("vpgatherqd"));
        };
        let start = self.address(&Place {
            index: None,
            ..at.clone()
        })?;
        let index = self.vectors[register];
        let mask = target.mask.ok_or_else(|| self.unknown("vpgatherqd"))?;
        let mut loaded = Vec::with_capacity(bytes / 2);
        for (at, index) in index[..bytes].chunks(WORD).enumerate() {
            if !is_set(self.masks[mask][at])? {
                return Err(self.unknown("vpgatherqd"));
            }
            let memory = &self.memory;
            loaded.extend(lanes::by_number(self.values, index, &mut |index| {
                memory.load(start.moved(index as i64 * scale), lane)
            })?);
        }
        Ok(loaded)
    }

    /// `logic` returns the answer of `table` on every byte of two registers.
    fn logic(&mut self, table: u8, first: &[Byte], second: &[Byte]) -> Result<Vec<Byte>, Fault> {
        let pairs = first.iter().zip(second);
        pairs
            .map(|(&first, &second)| self.values.bitwise(table, [first, second, Byte::Known(0)]))
            .collect()
    }

    /// `packed` returns the lanes of two registers in half the width, each number held to the
    /// range of the narrow lanes.
    fn packed(&mut self, name: &str, first: &[Byte], second: &[Byte]) -> Result<Vec<Byte>, Fault> {
        let to = if name.ends_with("wb") { 1 } else { 2 };
        let from = 2 * to;
        let range = if name.starts_with("packus") {
            0..=(1_i64 << (8 * to)) - 1
        } else {
            -(1_i64 << (8 * to - 1))..=(1 << (8 * to - 1)) - 1
        };
        let mut bytes = Vec::with_capacity(first.len());
        for (first, second) in first.chunks(HALF).zip(second.chunks(HALF)) {
            for source in [first, second] {
                for lane in source.chunks(from) {
                    // A value that fits stays, and the zeros above the value go.
                    let above = &lane[to..];
                    if above.iter().all(|byte| *byte == Byte::Known(0)) && *range.start() == 0 {
                        bytes.extend(&lane[..to]);
                        continue;
                    }
                    bytes.extend(lanes::by_number(self.values, lane, &mut |value| {
                        let unused = 64 - 8 * from;
                        let value = (value << unused) as i64 >> unused;
                        let held = value.clamp(*range.start(), *range.end());
                        Ok(bytes_of_number(held as u64, to).collect())
                    })?);
                }
            }
        }
        Ok(bytes)
    }
}

/// `is_set` returns whether the bit of a mask is set, for a mask that the listing alone decides.
fn is_set(bit: Byte) -> Result<bool, Fault> {
    match bit {
        Byte::Known(value) => Ok(value != 0),
        Byte::Of { .. } | Byte::Split(_) => Err(Fault::NotKnown("a mask of the memory")),
    }
}

/// `uses_mask` returns whether an instruction uses the mask of the target for more than the write:
/// a blend chooses between two sources, and a load touches no memory of a lane that the mask leaves
/// out. `name` has no leading `v`.
fn uses_mask(name: &str, operands: &[Operand]) -> bool {
    let [target, .., source] = operands else {
        return false;
    };
    let loads = name.starts_with("mov") && matches!(source.what, What::Memory { .. });
    target.mask.is_some() && (loads || name.contains("blendm") || name == "pgatherqd")
}

/// `name_is_older` returns whether a blend by a register has the form of SSE4.1, whose target is
/// the first source.
fn name_is_older(operands: &[Operand]) -> bool {
    operands.len() == 3
}

/// `lanes_of_pair` returns the bytes of the two lanes that the last two letters of a widening or a
/// narrowing move name.
fn lanes_of_pair(name: &str) -> Option<(usize, usize)> {
    let (from, to) = name[name.len() - 2..].split_at(1);
    Some((lane_of(from)?, lane_of(to)?))
}

/// `unpacked` returns the place that an interleave of two registers of `size` bytes takes the byte
/// `at` from. The places of the second register follow the places of the first.
fn unpacked(at: usize, lane: usize, size: usize, high: bool) -> usize {
    let own = at % HALF / lane;
    let half = at / HALF * HALF + if high { HALF / 2 } else { 0 };
    own % 2 * size + half + own / 2 * lane + at % lane
}
