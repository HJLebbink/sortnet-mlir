//! Shortens the code of an x86 listing and keeps what the instructions compute.
//!
//! Many processors decode 16 bytes of code per cycle, and a listing that is longer than
//! the cache of decoded instructions runs no faster than the bytes arrive. The sorts of
//! AVX2 and SSE4.2 for wide arrays are such listings. `llc` spends bytes in two places
//! that [`shorten`] changes:
//!
//! - **The distance of an address.** One byte holds a distance from -128 to 127, and
//!   every other distance takes four bytes. A function with hundreds of values on the
//!   stack reaches most of the values with four bytes. [`shorten`] points free general
//!   registers into the stack and into the arrays, so that one byte is enough.
//! - **The move of a whole register at SSE4.2.** `movaps`, `movapd` and `movdqa` write
//!   the same bits, and `movaps` takes one byte less.
//!
//! On an Intel Core i5-1135G7, the sort of 512 `u16` values at AVX2 takes 16 to 21 % less
//! time, and the sort of 512 `u32` values at SSE4.2 takes 20 % less time. A function that
//! fits in the cache stays unchanged ([`LONG_FUNCTION`]).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::ops::{Range, RangeInclusive};

use super::{is_function_label, split_instruction};

/// The distances that one byte of an address holds.
const NEAR: RangeInclusive<i64> = -128..=127;

/// The instructions of a function from which on [`shorten`] changes the function. A cache of
/// decoded instructions holds 1,536 entries or more, so a shorter function gains nothing
/// from shorter code. On an Intel Core i5-1135G7, sorts of up to 1,100 instructions take up
/// to 2 % more time with both changes, and sorts from 1,280 instructions on take at most
/// 0.5 % more time and up to 21 % less.
const LONG_FUNCTION: usize = 1200;

/// The accesses that a pointer has to serve. The instruction that sets the pointer takes
/// an execution port and up to eight bytes. With 5 accesses as the limit, the sort of
/// 256 `u16` values at AVX2 takes 0.6 % more time than without pointers, and with 16
/// accesses the same time.
const LEAST_ACCESSES: usize = 16;

/// The general registers that the System V convention leaves to a function, each with every
/// name of the register and of the parts of the register. The first four come first because
/// an address against `r8` and up takes one byte more.
const SCRATCH: [[&str; 5]; 8] = [
    ["rax", "eax", "ax", "al", "ah"],
    ["rcx", "ecx", "cx", "cl", "ch"],
    ["rdx", "edx", "dx", "dl", "dh"],
    ["rsi", "esi", "si", "sil", "sil"],
    ["r8", "r8d", "r8w", "r8b", "r8b"],
    ["r9", "r9d", "r9w", "r9b", "r9b"],
    ["r10", "r10d", "r10w", "r10b", "r10b"],
    ["r11", "r11d", "r11w", "r11b", "r11b"],
];

/// The names of the two other registers that an address counts from: the first array and the
/// stack.
const OTHER_BASES: [[&str; 5]; 2] = [
    ["rdi", "edi", "di", "dil", "dil"],
    ["rsp", "esp", "sp", "spl", "spl"],
];

/// `shorten` returns the listing `raw` of `llc` with shorter instructions, function by
/// function.
pub(super) fn shorten(raw: &str) -> String {
    let lines: Vec<&str> = raw.lines().collect();
    let labels = (1..lines.len()).filter(|&at| is_function_label(lines[at]));
    let bounds: Vec<usize> = [0].into_iter().chain(labels).chain([lines.len()]).collect();
    let mut out = String::with_capacity(raw.len());
    for bounds in bounds.windows(2) {
        shorten_function(&lines[bounds[0]..bounds[1]], &mut out);
    }
    out
}

/// `shorten_function` appends the function `lines` to `out`, with shorter instructions when
/// the function is long.
fn shorten_function(lines: &[&str], out: &mut String) {
    let lines: Vec<Line> = lines.iter().map(|text| Line::of(text)).collect();
    let instructions = lines.iter().filter(|line| line.instruction.is_some());
    let long = instructions.count() >= LONG_FUNCTION;
    let (from, pointers) = if long {
        pointers(&lines)
    } else {
        (0, Vec::new())
    };
    for (at, line) in lines.iter().enumerate() {
        if at == from {
            for pointer in &pointers {
                let target = address(pointer.base, pointer.middle);
                // A `String` takes every write.
                let _ = writeln!(out, "\tlea\t{}, {target}", pointer.register);
            }
        }
        let mut text = line.text.to_string();
        if let Some(access) = &line.access
            && !NEAR.contains(&access.distance)
            && let Some(pointer) = pointers.iter().find(|pointer| pointer.reaches(access))
        {
            let near = address(pointer.register, access.distance - pointer.middle);
            text.replace_range(access.place.clone(), &near);
        }
        if long
            && let Some((mnemonic, _)) = line.instruction
            && let Some(shorter) = shorter_move(mnemonic)
        {
            text = text.replacen(mnemonic, shorter, 1);
        }
        out.push_str(&text);
        out.push('\n');
    }
}

/// `shorter_move` returns the instruction with the shortest code that writes the same bits
/// as `mnemonic`, or `None` where `mnemonic` is the shortest or no such instruction. The
/// three names of a move differ in the element type, which no move reads.
fn shorter_move(mnemonic: &str) -> Option<&'static str> {
    match mnemonic {
        "movdqa" | "movapd" => Some("movaps"),
        "movdqu" | "movupd" => Some("movups"),
        "xorpd" => Some("xorps"),
        _ => None,
    }
}

/// `Line` is one line of a function, read once.
struct Line<'text> {
    text: &'text str,
    /// The mnemonic and the operands, or `None` for a line that is no instruction.
    instruction: Option<(&'text str, &'text str)>,
    access: Option<Access<'text>>,
}

impl Line<'_> {
    fn of(text: &str) -> Line<'_> {
        Line {
            text,
            instruction: split_instruction(text),
            access: access(text),
        }
    }
}

/// `Access` is the memory operand of an instruction that reads or writes a vector: a base
/// register plus a fixed distance.
struct Access<'text> {
    base: &'text str,
    distance: i64,
    /// Where the operand stands in the line, brackets included.
    place: Range<usize>,
}

/// `access` returns the memory operand of `line`, or `None` for a line without a vector
/// register, and for an address that is no register plus a distance, such as the address
/// of a constant.
fn access(line: &str) -> Option<Access<'_>> {
    let (_, operands) = split_instruction(line)?;
    if !["xmm", "ymm"].iter().any(|name| operands.contains(name)) {
        return None;
    }
    let code = line.split('#').next()?;
    let open = code.find('[')?;
    let close = open + code[open..].find(']')?;
    let mut words = code[open + 1..close].split_whitespace();
    let base = words.next()?;
    let distance = match (words.next(), words.next(), words.next()) {
        (None, None, None) => 0,
        (Some("+"), Some(number), None) => number.parse().ok()?,
        (Some("-"), Some(number), None) => -number.parse::<i64>().ok()?,
        _ => return None,
    };
    Some(Access {
        base,
        distance,
        place: open..close + 1,
    })
}

/// `address` writes the memory operand of `distance` bytes from `base`, as `llc` does.
fn address(base: &str, distance: i64) -> String {
    match distance {
        0 => format!("[{base}]"),
        1.. => format!("[{base} + {distance}]"),
        _ => format!("[{base} - {}]", -distance),
    }
}

/// `Pointer` is a general register that holds an address for the rest of a function.
struct Pointer<'text> {
    register: &'static str,
    /// The register that the address counts from.
    base: &'text str,
    /// The distance of the address from `base`.
    middle: i64,
}

impl Pointer<'_> {
    /// `reaches` tells whether one byte holds the distance of the access from the pointer.
    fn reaches(&self, access: &Access) -> bool {
        self.base == access.base && NEAR.contains(&(access.distance - self.middle))
    }
}

/// `pointers` picks the pointers of a function, and the line in front of which the function
/// sets the pointers. Each pointer takes the 256 bytes with the most accesses that no earlier
/// pointer reaches.
fn pointers<'text>(lines: &[Line<'text>]) -> (usize, Vec<Pointer<'text>>) {
    let mut chosen = Vec::new();
    // A function with a jump runs the lines in another order than the text, and an
    // instruction with a 512-bit register or a mask counts a distance in whole registers,
    // so one byte already reaches far.
    let jumps_or_counts_registers = |(mnemonic, operands): (&str, &str)| {
        mnemonic.starts_with('j') || operands.contains("zmm") || operands.contains("{k")
    };
    let from = lines.iter().position(|line| line.access.is_some());
    let mut instructions = lines.iter().filter_map(|line| line.instruction);
    let (Some(from), false) = (from, instructions.any(jumps_or_counts_registers)) else {
        return (0, chosen);
    };
    let body = &lines[from..];
    let mut far: BTreeMap<(&str, i64), usize> = BTreeMap::new();
    for access in body.iter().filter_map(|line| line.access.as_ref()) {
        if !NEAR.contains(&access.distance) {
            *far.entry((access.base, access.distance)).or_default() += 1;
        }
    }
    let mut bases: BTreeSet<&str> = far.keys().map(|(base, _)| *base).collect();
    bases.retain(|base| is_steady(body, base));
    far.retain(|(base, _), _| bases.contains(base));
    let named: BTreeSet<&str> = body
        .iter()
        .filter_map(|line| line.instruction)
        .flat_map(|(_, operands)| operands.split(|c: char| !c.is_ascii_alphanumeric()))
        .collect();
    for names in SCRATCH {
        if names.iter().any(|name| named.contains(name)) {
            continue;
        }
        let served = |base: &'text str, middle: i64| -> usize {
            let reach = (base, middle + NEAR.start())..=(base, middle + NEAR.end());
            far.range(reach).map(|(_, accesses)| accesses).sum()
        };
        // The lowest access of the bytes of a pointer stands at the lowest distance that
        // one byte holds.
        let best = far
            .keys()
            .map(|&(base, distance)| (base, distance - NEAR.start()))
            .max_by_key(|&(base, middle)| served(base, middle));
        let Some((base, middle)) = best else { break };
        if served(base, middle) < LEAST_ACCESSES {
            break;
        }
        far.retain(|&(of, distance), _| of != base || !NEAR.contains(&(distance - middle)));
        chosen.push(Pointer {
            register: names[0],
            base,
            middle,
        });
    }
    (from, chosen)
}

/// `is_steady` tells whether `base` keeps one value from the first line of `body` to the last
/// access against `base`.
fn is_steady(body: &[Line], base: &str) -> bool {
    let counts_from_base = |line: &Line| {
        line.access
            .as_ref()
            .is_some_and(|access| access.base == base)
    };
    let Some(last) = body.iter().rposition(counts_from_base) else {
        return true;
    };
    let mut tables = SCRATCH.iter().chain(&OTHER_BASES);
    let Some(names) = tables.find(|names| names[0] == base) else {
        return false;
    };
    let mut instructions = body[..=last].iter().filter_map(|line| line.instruction);
    !instructions.any(|(mnemonic, operands)| {
        let moves_stack = base == "rsp" && ["push", "pop", "call"].contains(&mnemonic);
        let written = operands.split(',').next().map(str::trim);
        moves_stack || written.is_some_and(|written| names.contains(&written))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `function` returns a long function that runs `body` between a prologue and an epilogue
    /// of `llc`.
    fn function(body: &str) -> String {
        padded(body, LONG_FUNCTION)
    }

    /// `padded` returns the function of `body` with `compares` instructions behind `body` that
    /// touch no memory.
    fn padded(body: &str, compares: usize) -> String {
        let compares = "\tpminud\txmm8, xmm9\n".repeat(compares);
        format!(
            "\t.globl\tsort\nsort:                                   # @sort\n\tpush\trbp\n\
             \tsub\trsp, 1200\n\tlea\trbp, [rsp + 128]\n\tand\trsp, -32\n{body}{compares}\
             \tlea\trsp, [rbp + 1072]\n\tpop\trbp\n\tvzeroupper\n\tret\n"
        )
    }

    /// `loads` returns one load of a 32-byte register for each distance from `base`.
    fn loads(base: &str, distances: impl IntoIterator<Item = i64>) -> String {
        distances
            .into_iter()
            .map(|distance| {
                format!(
                    "\tvmovdqa\tymm1, ymmword ptr {}   # 32-byte Reload\n",
                    address(base, distance)
                )
            })
            .collect()
    }

    /// `resolved` returns the vector accesses of a listing against the registers that `llc`
    /// chose: an access against a pointer counts from the base of the pointer.
    fn resolved(listing: &str) -> Vec<(String, i64)> {
        let mut pointers: BTreeMap<String, (String, i64)> = BTreeMap::new();
        let mut accesses = Vec::new();
        for line in listing.lines() {
            if let Some(("lea", operands)) = split_instruction(line)
                && let Some((register, rest)) = operands.split_once(", ")
                && SCRATCH.iter().any(|names| names[0] == register)
                && let Some(target) = access(&format!("\tlea\txmm0, {rest}"))
            {
                let target = (target.base.to_string(), target.distance);
                pointers.insert(register.to_string(), target);
            }
            if let Some(access) = access(line) {
                accesses.push(match pointers.get(access.base) {
                    Some((base, middle)) => (base.clone(), middle + access.distance),
                    None => (access.base.to_string(), access.distance),
                });
            }
        }
        accesses
    }

    /// `pointer_count` returns how many pointers [`shorten`] adds to `listing`.
    fn pointer_count(listing: &str) -> usize {
        shorten(listing).lines().count() - listing.lines().count()
    }

    /// A pointer stands 128 bytes above the lowest access of the pointer, in front of the first
    /// access, and every other line stays.
    #[test]
    fn a_pointer_serves_the_bytes_that_the_stack_pointer_reaches_with_four_bytes() {
        let listing = function(&loads("rsp", (0..16).map(|at| 128 + 32 * (at % 8))));
        let expected = function(&format!(
            "\tlea\trax, [rsp + 256]\n{}",
            loads("rax", (0..16).map(|at| 32 * (at % 8) - 128))
        ));
        assert_eq!(shorten(&listing), expected);
    }

    /// Every access reaches the byte that `llc` named, for the stack and for two arrays, with
    /// more bytes than the pointers reach.
    #[test]
    fn every_access_keeps_its_place() {
        let body: String = (0..3)
            .flat_map(|_| ["rsp", "rdi", "rsi"])
            .map(|base| loads(base, (0..160).map(|at| 32 * (at * 7 % 160))))
            .collect();
        let listing = function(&body);
        let shorter = shorten(&listing);
        assert_eq!(resolved(&shorter), resolved(&listing));
        // Seven pointers: `rsi` holds an array.
        assert_eq!(pointer_count(&listing), 7);
    }

    /// A function that fits in the cache of decoded instructions keeps every line.
    #[test]
    fn a_short_function_stays() {
        let body = loads("rsp", (0..32).map(|at| 128 + 32 * (at % 8)));
        let listing = padded(&format!("{body}\tmovdqa\txmm0, xmm1\n"), 0);
        assert_eq!(shorten(&listing), listing);
    }

    /// A pointer with fewer accesses than the limit costs more time than the saved bytes.
    #[test]
    fn few_accesses_get_no_pointer() {
        let few = LEAST_ACCESSES as i64 - 1;
        let listing = function(&loads("rsp", (0..few).map(|at| 128 + 32 * (at % 8))));
        assert_eq!(shorten(&listing), listing);
    }

    /// One byte reaches the accesses next to the stack pointer without a pointer.
    #[test]
    fn near_accesses_get_no_pointer() {
        let listing = function(&loads("rsp", (0..64).map(|at| 32 * (at % 4))));
        assert_eq!(shorten(&listing), listing);
    }

    /// A register that the function uses holds a value, whichever part the function names.
    #[test]
    fn a_register_in_use_is_no_pointer() {
        let far = loads("rsp", (0..32).map(|at| 128 + 32 * (at % 8)));
        let listing = function(&format!("{far}\tmov\teax, 255\n\tmov\tcl, 1\n"));
        assert!(shorten(&listing).contains("\tlea\trdx, [rsp + 256]\n"));
    }

    /// A loop, a 512-bit register, a mask and a base that moves each leave the addresses alone.
    #[test]
    fn a_function_whose_addresses_cannot_shrink_stays() {
        let far = loads("rsp", (0..32).map(|at| 128 + 32 * (at % 8)));
        for line in [
            "\tjl\t.LBB0_1\n",
            "\tvpminud\tzmm0, zmm1, zmm2\n",
            "\tvpminud\tymm0 {k1}, ymm1, ymm2\n",
            "\tsub\trsp, 64\n",
            "\tpush\trbx\n",
            "\tmov\tesp, 64\n",
        ] {
            let listing = function(&format!("{far}{line}{far}"));
            assert_eq!(shorten(&listing), listing, "{line}");
        }
    }

    /// Two functions of one listing each get pointers of their own.
    #[test]
    fn each_function_sets_its_own_pointers() {
        let far = loads("rsp", (0..32).map(|at| 128 + 32 * (at % 8)));
        let one = function(&far);
        let listing = format!("{one}{}", one.replace("sort", "merge"));
        assert_eq!(pointer_count(&listing), 2);
        assert_eq!(resolved(&shorten(&listing)), resolved(&listing));
    }

    /// The moves of SSE4.2 take the shortest name, and a move of a part stays.
    #[test]
    fn a_move_of_a_whole_register_takes_the_shortest_code() {
        let listing = function(
            "\tmovdqa\txmm0, xmmword ptr [rdi]\n\tmovapd\txmm1, xmm0\n\
             \tmovdqu\txmmword ptr [rdi], xmm1\n\tmovupd\txmm2, xmmword ptr [rdi]\n\
             \txorpd\txmm3, xmm3\n\tmovq\txmm4, qword ptr [rdi]\n\tpxor\txmm5, xmm5\n",
        );
        let expected = function(
            "\tmovaps\txmm0, xmmword ptr [rdi]\n\tmovaps\txmm1, xmm0\n\
             \tmovups\txmmword ptr [rdi], xmm1\n\tmovups\txmm2, xmmword ptr [rdi]\n\
             \txorps\txmm3, xmm3\n\tmovq\txmm4, qword ptr [rdi]\n\tpxor\txmm5, xmm5\n",
        );
        assert_eq!(shorten(&listing), expected);
    }
}
