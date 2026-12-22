//! Turns an `llc` listing into one that assembles inside Rust's `global_asm!`
//! on Windows and on Linux, for x86-64 and for AArch64 (design decision D6,
//! steps 2 and 3, and design decision D23 for the Arm feature sets).
//!
//! Every function of a listing gets a section of the function's own, because the
//! linker keeps and discards sections. Many listings share one `global_asm!`
//! unit, so a listing that stayed in the plain `.text` of `llc` would hold the
//! code of the listing in one section with every other listing of the unit, and a
//! program that calls one function would pay for every function of the unit.
//!
//! Every rule that edits the text of a listing lives here. `cargo xtask gen`
//! applies [`clean_for`], and `cargo xtask package` also applies
//! [`strip_comments`] to the files that the command copies.

mod short;

use crate::generation::Arch;

/// The start that the bytes of one listing function are asked to stand at. The ask is a
/// count of bytes, which the directive that [`clean_for`] writes in front of the label
/// spells as the power of two. A listing opens a section of the function's own, and the
/// linker places such a section at the first address the ask allows, so the ask is the
/// whole of what fixes the address of a listing. A listing that no timing placed
/// elsewhere keeps [`Align::WIDE`]: the search of design decision D22 times one listing at
/// every ask of [`Align::ALL`] and keeps the fastest start, which is the choice of the
/// ranking of design decision D22, made by timing before the counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Align {
    /// One instruction cache line of the cores this family is tuned for: a program that
    /// links a listing then gets the same address modulo 64 of that listing in every
    /// build, and code that grows elsewhere in the program cannot move the sort across a
    /// cache line.
    Bytes64,
    /// Half a cache line.
    Bytes32,
    /// A quarter of a cache line, the width of one 128-bit register.
    Bytes16,
}

impl Align {
    /// Every ask a listing takes, the widest first. The order is the order of the rows a
    /// search file gives one listing of one candidate, and it is the tie-break of the
    /// ranking of [`crate::cost::pick`]: a narrower start has to hold the margin of
    /// [`crate::cost::MARGIN`] over the widest one to take the function, because the
    /// widest start is the only one a build of the program cannot move.
    pub(crate) const ALL: [Align; 3] = [Align::Bytes64, Align::Bytes32, Align::Bytes16];

    /// `wide` is the ask of a listing that no timing placed at a narrower start, which
    /// is what a search file without an `align` column says of every one of its rows.
    pub(crate) const WIDE: Align = Align::Bytes64;

    /// `word` is the `align` column of a search file, the ask in bytes.
    pub(crate) const fn word(self) -> &'static str {
        match self {
            Align::Bytes64 => "64",
            Align::Bytes32 => "32",
            Align::Bytes16 => "16",
        }
    }

    /// `directive` is the line that aligns the bytes below it, the assembler ask of the
    /// alignment as a power of two.
    pub(crate) const fn directive(self) -> &'static str {
        match self {
            Align::Bytes64 => "\t.p2align\t6",
            Align::Bytes32 => "\t.p2align\t5",
            Align::Bytes16 => "\t.p2align\t4",
        }
    }

    /// `from_word` returns the ask whose [`Align::word`] is `word`, for the `align` column
    /// of a search file. A word outside [`Align::ALL`] is no ask of a listing.
    pub(crate) fn from_word(word: &str) -> Option<Self> {
        Align::ALL.into_iter().find(|align| align.word() == word)
    }
}

/// `clean_for` returns the listing of one function, renamed from `symbol` to
/// `renamed`, for the `global_asm!` unit of `arch`. `clean_for` removes the
/// directives that the assembler of that target rejects or does not need, and
/// gives every local label the function name as a prefix. Many listings share one
/// `global_asm!` unit, so without the prefix two listings would both define a
/// label such as `.LCPI0_0`. At the x86 feature sets, `clean_for` also zeroes a
/// vector register in front of an instruction that builds all ones by reading that
/// register, and [`short::shorten`] shortens the code. Each function that `clean_for`
/// writes opens a section named after the function, so that the linker of a program can
/// drop the functions that the program never calls. The line that opens the code of a
/// function is the ask of `align`, so the same `raw` timed at another start is another
/// call of `clean_for`.
pub(crate) fn clean_for(
    raw: &str,
    symbol: &str,
    renamed: &str,
    arch: Arch,
    align: Align,
) -> String {
    let shorter = (arch == Arch::X86).then(|| short::shorten(raw));
    let raw = shorter.as_deref().unwrap_or(raw);
    let mut out = String::with_capacity(raw.len());
    let mut written: u32 = 0;
    // The eight strings of the COFF constant renamings belong to the listing, not
    // to the lines of the listing, so the loop reads the strings once instead of
    // building the strings per line.
    let constants = comdat_names(renamed);
    let functions = Functions::of(raw, symbol, renamed);
    let mut text = Line::default();
    for (at, line) in raw.lines().enumerate() {
        let directive = line.trim_start();
        if is_coff_only(directive) || is_unneeded(directive) {
            continue;
        }
        // The alignment that `llc` asked for in front of a function label is the ask
        // of that one function, so the ask of `align` replaces it. An alignment
        // directive of a constant or of a loop body stays, and stays a line of the
        // listing that the steps below read like any other line.
        if is_align(directive) && functions.drops_align(at) {
            continue;
        }
        let opens_function = is_function_label(line);
        if opens_function {
            out.push_str(align.directive());
            out.push('\n');
        }
        if arch == Arch::X86 {
            if opens_function {
                written = 0;
            }
            // The all-ones instruction reads the register that the instruction also
            // writes. When no earlier instruction of the function wrote that
            // register, the first instruction that needs the padding waits for the
            // last write of the register by the previous call, and two calls cannot
            // overlap. A zeroing of the register in front of the instruction writes
            // the register here, so the read has nothing to wait for.
            if let Some(number) = all_ones_reads_own_destination(line)
                && written & (1u32 << u32::from(number)) == 0
            {
                out.push_str(&zeroing(number));
            }
            if let Some(number) = written_register(line) {
                written |= 1u32 << u32::from(number);
            }
        }
        // A listing puts the bytes below a text line into a section named after the
        // function, so that the linker drops a function that no program calls,
        // together with the constants of that function. The COFF constant section of
        // `llc` becomes such a line too, because a constant that stayed in a separate
        // section would outlive the code that reads the constant. An ELF constant
        // section names a section of the target, which the assembler of the target
        // reads unchanged, so an ELF listing keeps the constant section and the
        // constants stay mergeable with the constants of any other listing. The line
        // holds no symbol to rename, so the line goes straight into the output and
        // not through the buffer, whose text comes from a line of the raw listing.
        if is_text(directive) || (arch == Arch::X86 && is_coff_rdata(directive)) {
            out.push_str(&section_line(functions.owner(at), arch));
            out.push('\n');
            continue;
        }
        text.begin(line);
        // A renaming of a line that holds none of the needles of the renaming leaves
        // the line unchanged, so the loop skips the step and the line keeps the text
        // of the line.
        if text.holds(symbol) {
            text.rewrite(|line, buffer| replace_word_into(line, symbol, renamed, buffer));
        }
        if text.holds(LOCAL_PREFIX) {
            text.rewrite(|line, buffer| prefix_local_labels_into(line, renamed, buffer));
        }
        if text.holds(COMDAT_PREFIX) {
            for (needle, replacement) in &constants {
                if text.holds(needle) {
                    text.rewrite(|line, buffer| {
                        replace_all_into(line, needle, replacement, buffer)
                    });
                }
            }
        }
        let line = text.text();
        // A COFF constant is global so that the linker can fold copies. A local
        // label cannot be global, so the run drops the directive of such a label.
        let global_local = line
            .trim_start()
            .strip_prefix(".globl")
            .is_some_and(|rest| rest.trim_start().starts_with(".L"));
        if !global_local {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

/// `is_align` is true for the directive that aligns the bytes below it. `llc` writes
/// the `.p2align` form, and the assembler of an ELF target knows the two other
/// spellings of the same ask.
fn is_align(directive: &str) -> bool {
    [".p2align", ".align", ".balign"].iter().any(|name| {
        directive
            .strip_prefix(*name)
            .is_some_and(|rest| rest.starts_with([' ', '\t']))
    })
}

/// `is_function_label` is true for the line that opens a function: a label in
/// the first column, whose name is a plain word and not a local label (`.L…`)
/// nor a COFF constant name (`__…`). The comment that `llc` writes behind the
/// colon names the function to a reader and nothing to the assembler, so the
/// comment belongs to the line. The registers one function writes are
/// counted for that function alone, so the count starts again here.
fn is_function_label(line: &str) -> bool {
    let Some((name, rest)) = line.split_once(':') else {
        return false;
    };
    !name.is_empty()
        && name.starts_with(|c: char| c.is_ascii_alphabetic())
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
        && matches!(rest.trim_start().chars().next(), None | Some('#' | '/'))
}

/// `all_ones_reads_own_destination` returns the number of the vector register
/// when `line` holds `vpternlogd zmmN, zmmN, zmmN, 255`, the instruction a
/// compiler uses to build an all-ones vector. The instruction reads the register
/// that the instruction also writes, which is why `clean_for` zeroes the register
/// in front of the instruction. Only a feature set with AVX-512 has `zmm`
/// registers, so the listings of the other feature sets hold no such instruction.
fn all_ones_reads_own_destination(line: &str) -> Option<u8> {
    let (mnemonic, operands) = split_instruction(line)?;
    if mnemonic != "vpternlogd" {
        return None;
    }
    let mut operands = operands.split(',').map(str::trim);
    let (Some(first), Some(second), Some(third), Some(fourth), None) = (
        operands.next(),
        operands.next(),
        operands.next(),
        operands.next(),
        operands.next(),
    ) else {
        return None;
    };
    if first != second || second != third || fourth != "255" {
        return None;
    }
    first
        .strip_prefix("zmm")
        .and_then(|number| number.parse::<u8>().ok())
        .filter(|number| *number < 32)
}

/// `written_register` returns the number of the vector register that an
/// instruction writes, which the first operand names when that operand is a
/// vector register and not memory, a mask or a scalar. A write of `xmmN` or
/// `ymmN` writes all of `zmmN` too, because a vector write clears the bits above
/// the width of the write.
fn written_register(line: &str) -> Option<u8> {
    let (_, operands) = split_instruction(line)?;
    let first = operands.split(',').next()?.trim();
    let first = first.split([' ', '\t', '{']).next()?;
    ["zmm", "ymm", "xmm"]
        .iter()
        .find_map(|width| first.strip_prefix(*width))
        .and_then(|number| number.parse::<u8>().ok())
        .filter(|number| *number < 32)
}

/// `split_instruction` splits an assembly line into the mnemonic of the
/// instruction and the operand text, with the trailing comment removed.
/// `split_instruction` returns `None` for anything that is not an instruction: a
/// line that does not start indented, an empty line, a directive, a comment or a
/// label.
fn split_instruction(line: &str) -> Option<(&str, &str)> {
    if !line.starts_with(char::is_whitespace) {
        return None;
    }
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.ends_with(':') {
        return None;
    }
    let (mnemonic, operands) = trimmed.split_once(char::is_whitespace)?;
    if mnemonic.starts_with(['.', '#']) {
        return None;
    }
    Some((mnemonic, operands.split('#').next()?))
}

/// `zeroing` returns the listing lines that write a fresh value into a vector
/// register, so that the instruction behind the lines does not wait for the value
/// that a previous call left in the register. `vpxor xmmN, xmmN, xmmN`, the
/// zeroing idiom that a compiler uses, does that for a register below 16 and
/// clears the bits above 128 of `zmmN` along with the rest. The encoding of
/// `vpxor` names only the first sixteen registers, and the assembler built into
/// rustc rejects the four-register 512-bit form that would cover the rest. A
/// register from 16 on therefore takes an unaligned load of the width of the
/// register from the stack: the value that the load brings is whatever the stack
/// holds, and no instruction reads that value, so only the write ever matters, and
/// the write is what breaks the wait.
fn zeroing(number: u8) -> String {
    if number < 16 {
        format!("\tvpxor\txmm{number}, xmm{number}, xmm{number}\n")
    } else {
        format!("\tvmovdqu64\tzmm{number}, zmmword ptr [rsp]\n")
    }
}

/// `is_unneeded` is true for the directive that carries nothing a `global_asm!`
/// unit needs: the note that marks the stack non-executable, which every object
/// file of an ELF target already carries, and the alignment padding hint, which
/// only the AArch64 output of `llc` writes and which only the AArch64 assembler
/// names.
fn is_unneeded(directive: &str) -> bool {
    directive.starts_with(".prefalign") || directive.contains(r#"".note.GNU-stack""#)
}

/// `is_coff_only` is true for the directives that the ELF assembler rejects or
/// that carry nothing a `global_asm!` unit needs.
fn is_coff_only(directive: &str) -> bool {
    const WHOLE: [&str; 4] = [".file", ".intel_syntax", ".endef", ".ident"];
    const WITH_OPERAND: [&str; 3] = [".def", ".scl", ".type"];
    WHOLE.iter().any(|name| directive.starts_with(name))
        || WITH_OPERAND.iter().any(|name| {
            directive
                .strip_prefix(name)
                .is_some_and(|rest| rest.starts_with([' ', '\t']))
        })
        || directive.contains("@feat.00")
}

/// `is_text` is true for the line that puts the following bytes in the text
/// section of the whole unit. `llc` writes one such line above the code of each
/// function, and one above the constants that `llc` leaves in the text rather than
/// in a separate constant section.
fn is_text(directive: &str) -> bool {
    directive
        .strip_prefix(".text")
        .is_some_and(|rest| rest.trim().is_empty())
}

/// `is_coff_rdata` is true for a COFF constant section line, such as
/// `.section .rdata,"dr",discard,__ymm@...` or `.section .rdata,"dr"`.
fn is_coff_rdata(directive: &str) -> bool {
    directive
        .strip_prefix(".section")
        .filter(|rest| rest.starts_with([' ', '\t']))
        .and_then(|rest| rest.trim_start().strip_prefix(".rdata"))
        .is_some_and(|rest| rest.trim_start().starts_with(','))
}

fn is_identifier_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '$' | '.' | '@')
}

/// The start of a local label.
const LOCAL_PREFIX: &str = ".L";
/// The start of every COFF constant name of `llc`, which tells a line that no
/// constant renaming applies to the line.
const COMDAT_PREFIX: &str = "__";
/// The kinds a COFF constant name carries after the two underscores of the name.
const COMDAT_KINDS: [&str; 4] = ["real", "xmm", "ymm", "zmm"];

/// `comdat_names` returns the COFF constant name of each kind together with the
/// local label that replaces the constant name. The `@` in a COFF constant name is
/// a symbol version separator to the ELF assembler, and the name has to become
/// local because a global label cannot carry the prefix that keeps the labels of
/// many listings apart.
fn comdat_names(function: &str) -> Vec<(String, String)> {
    COMDAT_KINDS
        .iter()
        .map(|kind| (format!("__{kind}@"), format!(".L{function}_{kind}_")))
        .collect()
}

/// `section_line` returns the line that opens the section of one function. The
/// COFF form names the section after the function and asks for a COMDAT group of
/// the section, the unit that the linker of Windows discards when nothing reaches
/// the function and folds when two listings hold equal bytes. The flag string of
/// the COFF form is `xr`: the assembler built into rustc knows `x` and `r` and
/// refuses `e`, so the `er` that `llc` writes for the text sections of `llc`
/// cannot be used. The ELF form names the section after the function, the unit
/// that the linker of Linux discards under `--gc-sections`.
pub(crate) fn section_line(function: &str, arch: Arch) -> String {
    match arch {
        Arch::X86 => format!("\t{COFF_SECTION}{function},\"xr\",discard,{function}"),
        Arch::Arm => format!("\t{ELF_SECTION}{function}{ELF_SECTION_TAIL}"),
    }
}

/// The start of the line that opens one function in a section named after the
/// function, as the COFF assembler spells the line. `llc` lowers for Windows, so a
/// listing of an x86 feature set carries the spelling of `llc`.
pub(crate) const COFF_SECTION: &str = ".section .text$";

/// The start of a section line in the spelling that an ELF assembler reads. The
/// name of the function follows the start.
pub(crate) const ELF_SECTION: &str = ".section .text.";

/// The flags an ELF assembler reads behind the name of the section.
pub(crate) const ELF_SECTION_TAIL: &str = ",\"ax\",@progbits";

/// `elf_section` returns the line that opens the section of a COFF section line, in
/// the spelling that an ELF assembler reads, and `None` for a line that opens no
/// section. The build script of a feature set crate turns a COFF section line into
/// the matching ELF section line, because the crate that the release publishes
/// carries no copy of the module. `cargo xtask gen` quotes [`COFF_SECTION`],
/// [`ELF_SECTION`] and [`ELF_SECTION_TAIL`] into the script, and a test of
/// `crate::build_script` checks the checked-in script against the text that the run
/// writes, so the two copies cannot drift apart without a test failing.
pub(crate) fn elf_section(line: &str) -> Option<String> {
    let name = line
        .trim_start()
        .strip_prefix(COFF_SECTION)?
        .split(',')
        .next()
        .filter(|name| !name.is_empty())?;
    Some(format!("{}\n", section_line(name, Arch::Arm)))
}

/// `strip_comments` returns a listing without the assembler comments `llc`
/// writes, whose marker [`Arch::comment`] names. `cargo xtask package` runs
/// `strip_comments` on the file that `cargo xtask gen` wrote, and `cargo xtask gen`
/// does not: the bytes under `generated/` keep what `llc` printed beside every
/// instruction, and the bytes that a package ships leave the assembler comments
/// out. A comment goes together with the spaces and the tabs in front of the
/// comment, and a line that held nothing else goes too. The first line keeps the
/// marker of the line: the marker names the run of `cargo xtask gen` that made the
/// listing, so every copy says where the copy came from. A marker inside a quoted
/// string belongs to the text of the line, so `strip_comments` reads a quoted
/// string as one piece and finds no comment inside the string.
pub(crate) fn strip_comments(listing: &str, arch: Arch) -> String {
    let marker = arch.comment().marker();
    let mut text = String::with_capacity(listing.len());
    for (number, line) in listing.lines().enumerate() {
        let comment = if number == 0 {
            None
        } else {
            comment_at(line, marker)
        };
        match comment {
            Some(at) => {
                let kept = line[..at].trim_end_matches([' ', '\t']);
                if !kept.is_empty() {
                    text.push_str(kept);
                    text.push('\n');
                }
            }
            None => {
                text.push_str(line);
                text.push('\n');
            }
        }
    }
    text
}

/// `comment_at` returns where the comment of `line` starts, past the marker of the
/// comment, or `None` when the line holds no comment. The scan skips a quoted string
/// whole, and a backslash keeps the character behind the backslash part of the
/// string, so a marker in a string is never the start of a comment.
fn comment_at(line: &str, marker: &str) -> Option<usize> {
    let mut inside_string = false;
    let mut escaped = false;
    for (at, character) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match character {
            '"' => inside_string = !inside_string,
            '\\' if inside_string => escaped = true,
            _ if !inside_string && line[at..].starts_with(marker) => return Some(at),
            _ => {}
        }
    }
    None
}

/// The functions of a listing whose names the sections of the listing carry.
struct Functions {
    /// The line number of each global directive of the listing, with the symbol that
    /// the directive declares as [`clean_for`] writes the symbol.
    declared: Vec<(usize, String)>,
    /// The line number of each alignment directive that stands in front of a function
    /// label, ascending. The ask of [`Align`] replaces the ask of such a line.
    above_label: Vec<usize>,
    /// The name of the function of the listing, used for a listing that declares no
    /// symbol.
    listing: String,
}

impl Functions {
    /// `of` reads the global directives of the listing as `llc` wrote the listing.
    /// Only a global symbol names a function that a program can reach, and the linker
    /// takes a global symbol as the root of the section that the linker discards, so a
    /// section of a listing is named after a global symbol.
    fn of(raw: &str, symbol: &str, renamed: &str) -> Self {
        let lines: Vec<&str> = raw.lines().collect();
        Self {
            declared: lines
                .iter()
                .enumerate()
                .filter_map(|(at, line)| global_symbol(line, at, symbol, renamed))
                .collect(),
            above_label: alignment_of_functions(&lines),
            listing: renamed.to_string(),
        }
    }

    /// `drops_align` tells whether [`clean_for`] replaces the alignment directive of
    /// line `at` with the ask of [`Align`].
    fn drops_align(&self, at: usize) -> bool {
        self.above_label.binary_search(&at).is_ok()
    }

    /// `owner` returns the function that the bytes below line `at` belong to: the
    /// function that the global directive at or after line `at` declares, the last
    /// declared function of the listing when no later directive follows, and the
    /// name of the listing when the listing declares no directive.
    fn owner(&self, at: usize) -> &str {
        self.declared
            .iter()
            .find(|(line, _)| *line >= at)
            .or_else(|| self.declared.last())
            .map_or(self.listing.as_str(), |(_, name)| name)
    }
}

/// `alignment_of_functions` returns the line number of each alignment directive that
/// stands in front of a function label, ascending and without repeats. The lines
/// between the directive and the label are the lines [`clean_for`] drops anyway, so
/// the directive is the alignment of that function rather than of a constant above
/// it. A label that no directive aligns is absent, and [`clean_for`] aligns that
/// function too.
fn alignment_of_functions(lines: &[&str]) -> Vec<usize> {
    let mut lines_above: Vec<usize> = Vec::new();
    for (label, line) in lines.iter().enumerate() {
        if !is_function_label(line) {
            continue;
        }
        for back in (0..label).rev() {
            let above = lines[back].trim_start();
            if is_align(above) {
                if lines_above.last() != Some(&back) {
                    lines_above.push(back);
                }
                break;
            }
            if !is_coff_only(above) && !is_unneeded(above) && !above.is_empty() {
                break;
            }
        }
    }
    lines_above
}

/// `global_symbol` returns the line `at` and the symbol of a global directive,
/// renamed as [`clean_for`] renames the symbol. The directive of a COFF constant
/// names no function, and [`clean_for`] drops such a directive, because a constant
/// cannot be global once the constant carries the prefix that keeps the labels of
/// many listings apart. The name ends where a word character ends the name, because
/// `llc` writes the comment that names a function behind the first directive of
/// that function, and a comment of a name is no name.
fn global_symbol(line: &str, at: usize, symbol: &str, renamed: &str) -> Option<(usize, String)> {
    let rest = line
        .trim_start()
        .strip_prefix(".globl")
        .filter(|rest| rest.starts_with([' ', '\t']))?
        .trim_start();
    let name = rest
        .find(|c: char| !is_identifier_char(c))
        .map_or(rest, |end| &rest[..end]);
    if name.is_empty() || name.starts_with(LOCAL_PREFIX) || name.starts_with(COMDAT_PREFIX) {
        return None;
    }
    let name = if name == symbol { renamed } else { name };
    Some((at, name.to_string()))
}

/// The text of one line while the renamings of the line are applied. Each step
/// writes into the buffer that does not hold the current text, so the lines of one
/// listing share the two allocations that the steps need.
#[derive(Default)]
struct Line<'a> {
    /// The text as the last step left the text, and the text as the step before the
    /// last step left the text.
    buffers: [String; 2],
    /// Which of `buffers` holds the current text, or `None` while the line stands for
    /// the text that the caller passed to [`Line::begin`].
    at: Option<usize>,
    /// The text the caller passed to [`Line::begin`].
    source: &'a str,
}

impl<'a> Line<'a> {
    /// `begin` makes `text` the current line without copying the text.
    fn begin(&mut self, text: &'a str) {
        self.source = text;
        self.at = None;
    }

    /// `text` is the current text of the line.
    fn text(&self) -> &str {
        match self.at {
            None => self.source,
            Some(0) => &self.buffers[0],
            Some(_) => &self.buffers[1],
        }
    }

    /// `holds` tells whether the current text holds `needle`.
    fn holds(&self, needle: &str) -> bool {
        self.text().contains(needle)
    }

    /// `rewrite` lets `step` write the new text of the line into the buffer that
    /// does not hold the current one, and makes that buffer the current text.
    fn rewrite(&mut self, step: impl FnOnce(&str, &mut String)) {
        let source = self.source;
        let [first, second] = &mut self.buffers;
        let (line, buffer, at) = match self.at {
            None => (source, first, 0),
            Some(0) => (&first[..], second, 1),
            Some(_) => (&second[..], first, 0),
        };
        buffer.clear();
        step(line, buffer);
        self.at = Some(at);
    }
}

/// `replace_word_into` writes `line` with every occurrence of `word` that is not
/// part of a longer identifier replaced by `replacement`.
fn replace_word_into(line: &str, word: &str, replacement: &str, out: &mut String) {
    out.reserve(line.len());
    let mut rest = line;
    while let Some(at) = rest.find(word) {
        let before = rest[..at].chars().next_back();
        let after = rest[at + word.len()..].chars().next();
        out.push_str(&rest[..at]);
        if before.is_some_and(is_identifier_char) || after.is_some_and(is_identifier_char) {
            out.push_str(word);
        } else {
            out.push_str(replacement);
        }
        rest = &rest[at + word.len()..];
    }
    out.push_str(rest);
}

/// `prefix_local_labels_into` writes `line` with every local label `.Lxyz` turned
/// into `.L<function>_xyz`.
fn prefix_local_labels_into(line: &str, function: &str, out: &mut String) {
    out.reserve(line.len());
    let mut rest = line;
    while let Some(at) = rest.find(".L") {
        let before = rest[..at].chars().next_back();
        let after = rest[at + 2..].chars().next();
        out.push_str(&rest[..at + 2]);
        let starts_label = !before.is_some_and(is_identifier_char)
            && after.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        if starts_label {
            out.push_str(function);
            out.push('_');
        }
        rest = &rest[at + 2..];
    }
    out.push_str(rest);
}

/// `replace_all_into` writes `line` with every occurrence of `needle` replaced by
/// `replacement`.
fn replace_all_into(line: &str, needle: &str, replacement: &str, out: &mut String) {
    out.reserve(line.len());
    let mut rest = line;
    while let Some(at) = rest.find(needle) {
        out.push_str(&rest[..at]);
        out.push_str(replacement);
        rest = &rest[at + needle.len()..];
    }
    out.push_str(rest);
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    /// `clean` returns [`clean_for`] of a listing of x86.
    fn clean(raw: &str, symbol: &str, renamed: &str, align: Align) -> String {
        clean_for(raw, symbol, renamed, Arch::X86, align)
    }
    use crate::generation::FEATURE_SETS;

    /// The name one listing defines, which holds the part of the crate version that
    /// tells two listings of one function apart.
    const RENAMED: &str = "sortnet_sort_u64_16_asc_neon_v0_1";

    /// The AArch64 output of `llc` for one small function: a constant in
    /// `.rodata.cst16`, the code that reads the constant, and the directives an ELF
    /// object file carries beside the code.
    const ARM_FUNCTION: &str = "\t.file\t\"LLVMDialectModule\"\n\
                                \t.section\t.rodata.cst16,\"aM\",@progbits,16\n\
                                \t.p2align\t4, 0x0\n\
                                .LCPI0_0:\n\
                                \t.xword\t-1\n\
                                \t.text\n\
                                \t.globl\tsortnet_sort_u64_16_asc\n\
                                \t.p2align\t2\n\
                                \t.prefalign\t4, .Lfunc_end0, nop\n\
                                \t.type\tsortnet_sort_u64_16_asc,@function\n\
                                sortnet_sort_u64_16_asc:\n\
                                \t.cfi_startproc\n\
                                \tadrp\tx8, .LCPI0_0\n\
                                \tldr\tq8, [x8, :lo12:.LCPI0_0]\n\
                                \tsmax\tv0.2d, v0.2d, v1.2d\n\
                                \tret\n\
                                .Lfunc_end0:\n\
                                \t.size\tsortnet_sort_u64_16_asc, \
                                .Lfunc_end0-sortnet_sort_u64_16_asc\n\
                                \t.cfi_endproc\n\
                                \t.section\t\".note.GNU-stack\",\"\",@progbits\n";

    /// An AArch64 listing keeps the code, the constant section, the call symbol and
    /// the unwind lines, because `global_asm!` on AArch64 Linux needs each part.
    #[test]
    fn an_arm_listing_keeps_its_code_its_constants_and_its_symbol() {
        let clean = clean_for(
            ARM_FUNCTION,
            "sortnet_sort_u64_16_asc",
            RENAMED,
            Arch::Arm,
            Align::WIDE,
        );
        assert!(clean.contains("\t.section\t.rodata.cst16,\"aM\",@progbits,16\n"));
        assert!(clean.contains("\t.xword\t-1\n"));
        assert!(clean.contains("\tldr\tq8, [x8, :lo12:"));
        assert!(clean.contains("\tsmax\tv0.2d, v0.2d, v1.2d\n"));
        assert!(clean.contains(&format!("\t.globl\t{RENAMED}\n")));
        assert!(clean.contains(&format!("{RENAMED}:\n")));
        assert!(clean.contains("\t.cfi_startproc\n"));
        assert!(clean.contains("\t.cfi_endproc\n"));
    }

    /// An AArch64 listing loses the directives of the object file that a
    /// `global_asm!` unit does not need, and the name that the feature set gave the
    /// function, so that the listings of two feature sets of one function cannot both
    /// define the function name.
    #[test]
    fn an_arm_listing_loses_the_object_directives_and_the_old_name() {
        let clean = clean_for(
            ARM_FUNCTION,
            "sortnet_sort_u64_16_asc",
            RENAMED,
            Arch::Arm,
            Align::WIDE,
        );
        assert!(!clean.contains(".note.GNU-stack"), "{clean}");
        assert!(!clean.contains(".prefalign"), "{clean}");
        assert!(!clean.contains(".type"), "{clean}");
        assert!(!clean.contains(".file"), "{clean}");
        assert!(
            !clean.contains("sortnet_sort_u64_16_asc\n"),
            "the listing still defines the name of the feature set: {clean}"
        );
    }

    /// Every listing function starts at the alignment the run asks for, whichever
    /// target the listing runs on. A listing opens a section of its own, so the
    /// linker places that section at the first address its alignment allows: with
    /// the ask below, the address modulo 64 of a function is the same in every
    /// program that links the listing.
    #[test]
    fn every_listing_function_starts_at_the_alignment_of_the_run() {
        let arm = clean_for(
            ARM_FUNCTION,
            "sortnet_sort_u64_16_asc",
            RENAMED,
            Arch::Arm,
            Align::WIDE,
        );
        assert_eq!(
            line_above_label(&arm, RENAMED),
            Some(Align::WIDE.directive())
        );

        const MULTI: &str = "sortnet_sort_u64_20_asc_multi_avx512_v0_1";
        let x86 = clean_for(
            TWO_FUNCTIONS,
            "sortnet_sort_u64_20_asc_multi",
            MULTI,
            Arch::X86,
            Align::WIDE,
        );
        assert_eq!(line_above_label(&x86, MULTI), Some(Align::WIDE.directive()));
        assert_eq!(
            line_above_label(&x86, "sortnet_sort_u64_20_asc_ptr"),
            Some(Align::WIDE.directive()),
            "the second function of a listing of two functions: {x86}"
        );
    }

    /// The text in front of the label is the ask of the candidate: the three alignments
    /// that `cargo xtask search` times of one listing differ in that one line alone, so
    /// the timing of the three compares one code at three starts. A narrower ask is a
    /// weaker ask, because the linker may then place the section of the listing at an
    /// address that a 64-byte ask would have ruled out.
    #[test]
    fn the_line_above_the_label_carries_the_alignment_of_the_candidate() {
        for align in Align::ALL {
            let clean = clean_for(
                ARM_FUNCTION,
                "sortnet_sort_u64_16_asc",
                RENAMED,
                Arch::Arm,
                align,
            );
            assert_eq!(line_above_label(&clean, RENAMED), Some(align.directive()));
            assert_eq!(
                clean
                    .lines()
                    .filter(|line| line.starts_with("\t.p2align"))
                    .count(),
                2,
                "the ask of the function and the ask that `llc` wrote for the constant",
            );
            assert!(
                clean.contains("\tsmax\tv0.2d, v0.2d, v1.2d\n"),
                "the code of the listing does not depend on the ask: {clean}"
            );
        }
        assert_ne!(
            Align::Bytes64.directive(),
            Align::Bytes32.directive(),
            "the three asks name three different alignments",
        );
    }

    /// The alignment that `llc` wrote for a constant of a listing, and the alignment
    /// it wrote for a loop body inside a function, are the ask of those bytes and not
    /// of the function, so both stay in the listing as `llc` wrote them.
    #[test]
    fn the_alignment_of_a_constant_or_a_loop_body_stays_as_llc_wrote_it() {
        let arm = clean_for(
            ARM_FUNCTION,
            "sortnet_sort_u64_16_asc",
            RENAMED,
            Arch::Arm,
            Align::WIDE,
        );
        assert!(
            arm.contains(
                "\t.p2align\t4, 0x0\n\
                 .Lsortnet_sort_u64_16_asc_neon_v0_1_CPI0_0:\n\
                 \t.xword\t-1\n"
            ),
            "the alignment of the constant: {arm}"
        );

        let looped = clean_for(
            ALIGNED_LOOP,
            "sortnet_sort_u16_8_asc",
            RENAMED,
            Arch::Arm,
            Align::WIDE,
        );
        assert_eq!(
            looped.matches(Align::WIDE.directive()).count(),
            1,
            "the function of a listing takes one alignment: {looped}"
        );
        assert_eq!(
            looped.matches("\t.p2align\t2\n").count(),
            1,
            "the alignment of the loop body stays: {looped}"
        );
    }

    /// A function whose label no alignment directive precedes still starts at the
    /// alignment the run asks for.
    #[test]
    fn a_function_that_llc_leaves_unaligned_still_gets_the_alignment() {
        let clean = clean(
            WRITTEN_BEFORE,
            "sortnet_sort_u64_20_asc",
            "sortnet_sort_u64_20_asc_avx512_v0_1",
            Align::WIDE,
        );
        assert!(
            clean
                .contains("\t.globl\tsortnet_sort_u64_20_asc_avx512_v0_1\n\t.p2align\t6\nsortnet_sort_u64_20_asc_avx512_v0_1:\n"),
            "the directive stands between the global ask and the label: {clean}"
        );
    }

    /// The line above the label that defines `function`, or `None` when the listing
    /// holds no such label.
    fn line_above_label<'a>(clean: &'a str, function: &str) -> Option<&'a str> {
        let label = format!("{function}:");
        let lines: Vec<&str> = clean.lines().collect();
        let at = lines.iter().position(|line| *line == label)?;
        lines.get(at.checked_sub(1)?).copied()
    }

    /// An AArch64 listing that aligns a loop body inside its one function, beside
    /// the function itself.
    const ALIGNED_LOOP: &str = "\t.text\n\
                                \t.globl\tsortnet_sort_u16_8_asc\n\
                                \t.p2align\t2\n\
                                sortnet_sort_u16_8_asc:\n\
                                \t.cfi_startproc\n\
                                \tb.gt\t.Ltmp0\n\
                                \t.p2align\t2\n\
                                .Ltmp0:\n\
                                \tret\n\
                                \t.cfi_endproc\n";

    /// Every local label of an AArch64 listing carries the name of the listing, in
    /// the definition of the label and in every place that reads the label. Many
    /// listings share one `global_asm!` unit, so a bare `.LCPI0_0` in two listings
    /// would not assemble.
    #[test]
    fn every_local_label_of_an_arm_listing_carries_its_name() {
        let clean = clean_for(
            ARM_FUNCTION,
            "sortnet_sort_u64_16_asc",
            RENAMED,
            Arch::Arm,
            Align::WIDE,
        );
        let prefixed = clean
            .match_indices(".L")
            .all(|(at, _)| clean[at + 2..].starts_with(RENAMED));
        assert!(prefixed, "{clean}");
        assert!(clean.contains(".L"), "the listing holds no local label");
    }

    /// A COFF listing carries the constants and the code of the listing in a section
    /// named after the function, which is what lets the linker of Windows drop a
    /// listing that no program calls, constants and code together. An ELF listing
    /// keeps the mergeable constant sections of `llc` and opens a section named after
    /// the function for the code alone.
    #[test]
    fn a_coff_listing_opens_a_section_of_its_own_above_its_constants() {
        let raw = "\t.section\t.rdata,\"dr\"\n\t__ymm@0f0f0f0f0f0f0f0f:\n\t.text\n";
        let coff = clean(
            raw,
            "sortnet_sort_u32_16_asc",
            "sortnet_sort_u32_16_asc_avx2_v0_1",
            Align::WIDE,
        );
        let section = "\t.section .text$sortnet_sort_u32_16_asc_avx2_v0_1,\
                       \"xr\",discard,sortnet_sort_u32_16_asc_avx2_v0_1\n";
        assert_eq!(
            coff,
            format!(
                "{section}\t.Lsortnet_sort_u32_16_asc_avx2_v0_1_ymm_0f0f0f0f0f0f0f0f:\n{section}"
            ),
            "the constant and the code of a listing stand in its own section, and no \
             line leaves them in the text of the whole unit"
        );
    }

    /// The listing of `llc` for two functions that both answer to a caller: a
    /// constant above the two functions and one constant below the two functions.
    const TWO_FUNCTIONS: &str = "\t.text\n\
                                 \t.p2align\t6, 0x0\n\
                                 .LCPI0_0:\n\
                                 \t.long\t7\n\
                                 \t.text\n\
                                 \t.globl\tsortnet_sort_u64_20_asc_multi\n\
                                 \t.p2align\t4\n\
                                 sortnet_sort_u64_20_asc_multi:\n\
                                 \t.cfi_startproc\n\
                                 \tret\n\
                                 \t.cfi_endproc\n\
                                 \t.globl\tsortnet_sort_u64_20_asc_ptr\n\
                                 \t.p2align\t4\n\
                                 sortnet_sort_u64_20_asc_ptr:\n\
                                 \t.cfi_startproc\n\
                                 \tret\n\
                                 \t.cfi_endproc\n\
                                 \t.text\n\
                                 \t.quad\t7\n";

    /// A listing of more than one function gives every function a section named after
    /// the function, because the linker discards one section at a time. The bytes
    /// above the first function go with the section of the first function, and the
    /// bytes below the last function go with the section of the last function.
    #[test]
    fn a_listing_gives_every_function_a_section_of_its_own() {
        let clean = clean(
            TWO_FUNCTIONS,
            "sortnet_sort_u64_20_asc_multi",
            "sortnet_sort_u64_20_asc_multi_avx512_v0_1",
            Align::WIDE,
        );
        assert_eq!(
            clean
                .lines()
                .filter_map(coff_section_of)
                .collect::<Vec<_>>(),
            [
                "sortnet_sort_u64_20_asc_multi_avx512_v0_1",
                "sortnet_sort_u64_20_asc_multi_avx512_v0_1",
                "sortnet_sort_u64_20_asc_ptr",
            ],
            "the sections of a listing of two functions, in the order they open: {clean}"
        );
        assert!(
            !clean.lines().any(|line| line.trim() == ".text"),
            "the listing still holds the section of the whole unit: {clean}"
        );
    }

    /// An AArch64 listing names the section after the function that the section holds
    /// and keeps the mergeable constant section of `llc`, which the linker folds with
    /// the constant sections of every other listing that needs equal bytes.
    #[test]
    fn an_arm_listing_names_its_section_after_its_function() {
        let clean = clean_for(
            ARM_FUNCTION,
            "sortnet_sort_u64_16_asc",
            RENAMED,
            Arch::Arm,
            Align::WIDE,
        );
        assert!(
            clean.contains(&format!("\t.section .text.{RENAMED},\"ax\",@progbits\n")),
            "{clean}"
        );
        assert!(
            !clean.lines().any(|line| line.trim() == ".text"),
            "the listing still holds the section of the whole unit: {clean}"
        );
        let section = clean
            .find(&format!(".text.{RENAMED}"))
            .expect("the section of the function");
        let constant = clean.find(".xword").expect("the constant");
        assert!(
            section > constant,
            "the constants of an Arm listing stay in their own section: {clean}"
        );
    }

    /// A COFF constant is global so that the linker can fold copies of the constant,
    /// and [`clean_for`] makes the constant local, which drops the global directive of
    /// the constant. A constant name reaches no caller, so the constant name names no
    /// section either: the function of the listing gives the section the name.
    #[test]
    fn the_section_of_a_listing_names_a_function_and_not_a_constant() {
        const FUNCTION: &str = "sortnet_sort_f64_8_asc_avx512_v0_1";
        let raw = "\t.globl\t__real@7ff0000000000000\n\
                   __real@7ff0000000000000:\n\
                   \t.quad\t0x7ff0000000000000\n\
                   \t.text\n";
        let clean = clean(raw, "sortnet_sort_f64_8_asc", FUNCTION, Align::WIDE);
        assert_eq!(
            clean
                .lines()
                .filter_map(coff_section_of)
                .collect::<Vec<_>>(),
            [FUNCTION],
            "the section of a listing whose only global symbol is a constant: {clean}"
        );
    }

    /// `llc` writes the comment that names a function behind the first directive of
    /// that function, so the name of a global symbol is the part of the line that
    /// spells a word and nothing more. A section named after the whole line would hold
    /// no symbol of the listing, and the linker would drop the code of a program that
    /// calls the function.
    #[test]
    fn a_comment_behind_a_global_directive_names_no_section() {
        const COFF: &str = "sortnet_sort_f32_2_asc_avx512_v0_1";
        let raw = "\t.text\n\
                   \t.globl\tsortnet_sort_f32_2_asc\t# -- Begin function sortnet_sort_f32_2_asc\n\
                   \t.p2align\t4\n\
                   sortnet_sort_f32_2_asc:                 # @sortnet_sort_f32_2_asc\n\
                   \tvpxor\txmm0, xmm0, xmm0\n";
        let clean = clean(raw, "sortnet_sort_f32_2_asc", COFF, Align::WIDE);
        assert_eq!(
            clean
                .lines()
                .filter_map(coff_section_of)
                .collect::<Vec<_>>(),
            [COFF],
            "the section of a listing whose global directive carries a comment: {clean}"
        );

        const ELF: &str = "sortnet_sort_f32_2_asc_multi_neon_v0_1";
        let raw = "\t.text\n\
                   \t.globl\tsortnet_sort_f32_2_asc_multi\t// -- Begin function sortnet_sort_f32_2_asc_multi\n\
                   \t.p2align\t2\n\
                   sortnet_sort_f32_2_asc_multi:           // @sortnet_sort_f32_2_asc_multi\n\
                   \tmovi\td0, #0x0\n";
        let clean = clean_for(
            raw,
            "sortnet_sort_f32_2_asc_multi",
            ELF,
            Arch::Arm,
            Align::WIDE,
        );
        assert_eq!(
            clean.lines().filter_map(elf_section_of).collect::<Vec<_>>(),
            [ELF],
            "the section of an Arm listing whose global directive carries a comment: {clean}"
        );
    }

    /// The function one section line names, in the COFF form of the x86 feature
    /// sets. A line spelled any other way is a line the assembler of rustc rejects,
    /// so only the line [`section_line`] writes for x86 answers here.
    fn coff_section_of(line: &str) -> Option<&str> {
        let rest = line.trim_start().strip_prefix(".section .text$")?;
        let (function, group) = rest.split_once(",\"xr\",discard,")?;
        (function == group).then_some(function)
    }

    /// The function one section line names, in the ELF form of the Arm feature sets.
    fn elf_section_of(line: &str) -> Option<&str> {
        let function = line
            .trim_start()
            .strip_prefix(".section .text.")?
            .strip_suffix(",\"ax\",@progbits")?;
        (!function.is_empty()).then_some(function)
    }

    /// The symbol one global directive of a cleaned listing declares, as
    /// [`global_symbol`] reads the symbol. The listing carries the renamed symbols
    /// already, so no name changes here.
    fn global_of(line: &str) -> Option<String> {
        global_symbol(line, 0, "", "").map(|(_, name)| name)
    }

    /// The start of an ascending sort that pads the spare lanes of the sort: the
    /// all-ones instruction reads `zmm3`, and no earlier instruction of the function
    /// writes that register.
    const PADDING_FIRST: &str = "\t.text\n\
                                \t.globl\tsortnet_sort_u64_20_asc\n\
                                \t.p2align\t6, 0x0\n\
                                sortnet_sort_u64_20_asc:\n\
                                \t.cfi_startproc\n\
                                \tvmovdqa64\tzmm0, zmmword ptr [rcx]\n\
                                \tvmovdqa64\tzmm1, zmmword ptr [rcx + 64]\n\
                                \tvpternlogd\tzmm3, zmm3, zmm3, 255   # zmm3 = -1\n\
                                \tvshufi64x2\tzmm1, zmm1, zmm3, 228   # zmm1 = zmm1[0,1,2,3],zmm3[4,5,6,7]\n\
                                \tret\n\
                                \t.cfi_endproc\n";

    /// An AVX-512 listing zeroes the vector register in front of the all-ones
    /// instruction that reads the register, so the read cannot wait for a write of
    /// the previous call.
    #[test]
    fn an_avx512_listing_zeroes_the_register_its_all_ones_instruction_reads() {
        let clean = clean(
            PADDING_FIRST,
            "sortnet_sort_u64_20_asc",
            "sortnet_sort_u64_20_asc_avx512_v0_1",
            Align::WIDE,
        );
        assert!(
            clean.contains("\tvpxor\txmm3, xmm3, xmm3\n\tvpternlogd\tzmm3, zmm3, zmm3, 255"),
            "{clean}"
        );
        assert_eq!(clean.matches("vpxor").count(), 1, "{clean}");
    }

    /// The start of `PADDING_FIRST` with one instruction more: `vpminuq` writes
    /// `zmm3` before the all-ones instruction reads the register.
    const WRITTEN_BEFORE: &str = "\t.text\n\
                                  \t.globl\tsortnet_sort_u64_20_asc\n\
                                  sortnet_sort_u64_20_asc:\n\
                                  \t.cfi_startproc\n\
                                  \tvmovdqa64\tzmm0, zmmword ptr [rcx]\n\
                                  \tvmovdqa64\tzmm1, zmmword ptr [rcx + 64]\n\
                                  \tvpminuq\tzmm3, zmm0, zmm1\n\
                                  \tvpternlogd\tzmm3, zmm3, zmm3, 255   # zmm3 = -1\n\
                                  \tvshufi64x2\tzmm1, zmm1, zmm3, 228\n\
                                  \tret\n\
                                  \t.cfi_endproc\n";

    /// A listing carries no zeroing when an earlier instruction already wrote
    /// the register the all-ones instruction reads.
    #[test]
    fn a_listing_needs_no_zeroing_when_an_earlier_instruction_wrote_the_register() {
        let clean = clean(
            WRITTEN_BEFORE,
            "sortnet_sort_u64_20_asc",
            "sortnet_sort_u64_20_asc_avx512_v0_1",
            Align::WIDE,
        );
        assert!(!clean.contains("vpxor"), "{clean}");
        assert_eq!(clean.matches("vpternlogd").count(), 1, "{clean}");
    }

    /// The multi function writes `zmm2` before the all-ones instruction of the multi
    /// function. The pointer function reads `zmm2` with an all-ones instruction of the
    /// pointer function, with no earlier write of the register inside the pointer
    /// function.
    const MULTI_AND_POINTER: &str = "\t.text\n\
                                     sortnet_sort_u64_20_asc_multi:\n\
                                     \tvpminuq\tzmm2, zmm0, zmm1\n\
                                     \tvpternlogd\tzmm2, zmm2, zmm2, 255   # zmm2 = -1\n\
                                     \tret\n\
                                     sortnet_sort_u64_20_asc_ptr:\n\
                                     \tvmovdqa64\tzmm0, zmmword ptr [rdx]\n\
                                     \tvpternlogd\tzmm2, zmm2, zmm2, 255   # zmm2 = -1\n\
                                     \tret\n";

    /// The zeroing decision judges every function of a listing separately: the
    /// pointer function of a multi listing gets a zeroing although the multi function
    /// wrote the register.
    #[test]
    fn the_zeroing_judges_each_function_of_a_pointer_or_multi_listing_on_its_own() {
        let clean = clean(
            MULTI_AND_POINTER,
            "sortnet_sort_u64_20_asc_multi",
            "sortnet_sort_u64_20_asc_multi_avx512_v0_1",
            Align::WIDE,
        );
        assert_eq!(clean.matches("vpternlogd").count(), 2, "{clean}");
        assert_eq!(
            clean.matches("\tvpxor\txmm2, xmm2, xmm2\n").count(),
            1,
            "{clean}"
        );
        let pointer_read = clean
            .rfind("\tvpternlogd\tzmm2, zmm2, zmm2, 255")
            .expect("the pointer function keeps its all-ones instruction");
        assert!(
            clean[..pointer_read].ends_with("\tvpxor\txmm2, xmm2, xmm2\n"),
            "{clean}"
        );
    }

    /// The folder of the cleaned AVX-512 listings, under the repository root.
    const AVX512_ASM: &str = "generated/asm/avx512";

    /// The folder of the cleaned NEON listings, under the repository root.
    const NEON_ASM: &str = "generated/asm/neon";

    /// The fewest cleaned AVX-512 listings that a run of `cargo xtask gen` leaves in
    /// [`AVX512_ASM`]. A folder with fewer means that `gen` has not run.
    const FEWEST_KEPT_LISTINGS: usize = 300;

    /// The fewest cleaned NEON listings that a run of `cargo xtask gen` leaves in
    /// [`NEON_ASM`].
    const FEWEST_KEPT_NEON_LISTINGS: usize = 300;

    /// `waiting_and_zeroed` counts, for one cleaned listing: the all-ones
    /// `vpternlogd` instructions that read a register which no earlier instruction of
    /// one function wrote, and the count of the instructions that a zeroing of the
    /// register immediately precedes.
    fn waiting_and_zeroed(listing: &str) -> (usize, usize) {
        let mut waiting = 0;
        let mut zeroed = 0;
        let mut written: u32 = 0;
        let mut last = "";
        for line in listing.lines() {
            if is_function_label(line) {
                written = 0;
                last = "";
                continue;
            }
            if split_instruction(line).is_none() {
                continue;
            }
            if let Some(number) = all_ones_reads_own_destination(line) {
                if written & (1u32 << u32::from(number)) == 0 {
                    waiting += 1;
                }
                if last == zeroing(number).trim_end() {
                    zeroed += 1;
                }
            }
            if let Some(number) = written_register(line) {
                written |= 1u32 << u32::from(number);
            }
            last = line;
        }
        (waiting, zeroed)
    }

    /// `kept_names` returns the folder `dir` below the repository root and the file
    /// names of the cleaned listings that the folder holds, sorted. `kept_names` stops
    /// with a message that names `cargo xtask gen` when the folder holds `fewest` or
    /// fewer files, because the tests that read the listings mean nothing before `gen`
    /// has written the listings.
    fn kept_names(dir: &str, fewest: usize) -> (PathBuf, Vec<String>) {
        let dir = crate::fixtures::root().join(dir);
        let mut names: Vec<String> = std::fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("{}: {e}\nrun `cargo xtask gen` first", dir.display()))
            .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
            .filter(|name| name.ends_with(".s"))
            .collect();
        assert!(
            names.len() > fewest,
            "only {} listings in {}\nrun `cargo xtask gen` first",
            names.len(),
            dir.display()
        );
        names.sort();
        (dir, names)
    }

    /// `for_each_kept_listing` hands `check` the file name and the text of every
    /// cleaned listing of `dir`, one file at a time in file name order, so a test
    /// never holds a whole folder of listings. `fewest` is the count of
    /// [`kept_names`].
    fn for_each_kept_listing(dir: &str, fewest: usize, mut check: impl FnMut(&str, &str)) {
        let (dir, names) = kept_names(dir, fewest);
        for name in &names {
            let text = crate::files::read_file(&dir.join(name)).unwrap_or_else(|e| panic!("{e}"));
            check(name, &text);
        }
    }

    /// No kept AVX-512 listing reads the register of the all-ones padding of the
    /// listing before an instruction of that function has written the register.
    #[test]
    fn no_kept_avx512_listing_reads_a_register_no_earlier_instruction_wrote() {
        for_each_kept_listing(AVX512_ASM, FEWEST_KEPT_LISTINGS, |name, text| {
            let (waiting, _) = waiting_and_zeroed(text);
            assert_eq!(waiting, 0, "{name} reads its all-ones register");
        });
    }

    /// The kept AVX-512 listings that build all ones by reading the register carry the
    /// zeroing in front of the instruction. The kept set holds such a listing in 220 of
    /// the AVX-512 files: 91 of the plain sort family, 12 of the aligned form, 26 of the
    /// multi form and 53 of the pointer form; 88 of the pointer form of the key-value
    /// family of design decision D18 (a fill of all ones behind the mask, design
    /// decision D21); and 41 of the pointer form of the top-k family of design decision
    /// D24. Each form keeps the candidate that the counts of its own listings put first
    /// (design decision D22), so a multi listing can sort another network than the
    /// aligned listing of the same function, which is why the multi group of 26 is
    /// wider than the aligned group of 12. The aligned and
    /// the multi listing of the 8-bit sort of 224 values keep the AVX2 listing that design
    /// decision D27 borrows. The AVX2 listing fills the padding without reading the
    /// all-ones register, and the check above holds that no kept listing reads the
    /// register unwritten. The masked move of the
    /// top-k family builds the value that the lanes beside the count of values take. The
    /// value sorts last in the order that the function reads the answer from,
    /// so the value is all ones for the smallest form of an unsigned type and for the
    /// largest form of a float; the pointer listings of every other shape build a fill
    /// that is not all ones. Every other padded function keeps a listing that builds the
    /// padding in another way and so carries no zeroing.
    ///
    /// The run writes no file of a masked sort listing behind a size that no drop-in arm
    /// calls, which the folder check below holds, so every one of the 53 pointer listings of
    /// the plain sort family answers to an arm of a dispatcher.
    #[test]
    fn the_kept_avx512_listings_with_a_waiting_all_ones_padding_carry_the_zeroing() {
        let mut carriers: Vec<String> = Vec::new();
        for_each_kept_listing(AVX512_ASM, FEWEST_KEPT_LISTINGS, |name, text| {
            if waiting_and_zeroed(text).1 > 0 {
                carriers.push(name.to_string());
            }
        });
        assert_eq!(
            carriers.len(),
            220,
            "the listings that carry the zeroing: {}",
            carriers.join(", "),
        );
    }

    /// The folder of the feature set with the masked move holds the masked listing of a
    /// plain sort exactly where an arm of a drop-in dispatcher calls the listing: every
    /// size that the answer names has both listings of the size there, and the folder
    /// holds no masked listing of another size. The picker of design decision D21 sends
    /// a length to the size of the fewest modelled cycles among the sizes that hold the
    /// length, so a size that no length reaches stands behind no call, and the file of
    /// such a size would be assembly that no program runs (design decision D25). The
    /// check reads the plan that `cargo xtask gen` wrote the dispatchers from and that
    /// `cargo xtask package` keeps the listings by, so the folder, the dispatchers and a
    /// package cannot drift apart. The check reads the folder of a full run: a run
    /// narrowed with `--filter` writes the listings of the filtered functions alone.
    #[test]
    fn the_folder_holds_a_masked_sort_listing_exactly_where_a_drop_in_arm_calls_it() {
        use crate::catalog::{Form, ListingId};
        let plan = crate::fixtures::drop_in_plan();
        let feature_set = crate::bindings::drop_in_feature_set();
        let held: std::collections::BTreeSet<String> = kept_names(AVX512_ASM, FEWEST_KEPT_LISTINGS)
            .1
            .into_iter()
            .filter(|name| name.starts_with("sortnet_sort_") && name.ends_with("_ptr_avx512.s"))
            .collect();
        let called: std::collections::BTreeSet<String> = crate::fixtures::sorts()
            .iter()
            .filter(|function| function.forms(feature_set).contains(&Form::Pointer))
            .map(|function| ListingId::of_form(function, Form::Pointer, feature_set))
            .filter(|listing| {
                let crate::catalog::ListingKind::Sort { element, length } = &listing.kind else {
                    return false;
                };
                plan.calls(*element, *length)
            })
            .map(|listing| format!("{}.s", listing.stem()))
            .collect();
        assert!(
            !called.is_empty(),
            "no masked sort listing stands behind an arm, so this test checks nothing"
        );
        assert_eq!(
            held, called,
            "the folder and the drop-in pickers do not call for the same masked listings"
        );
    }

    /// `assert_own_sections` checks that every kept listing of `dir` stands in sections
    /// named after the functions of the listing: no line leaves a function in the text
    /// of the whole unit, every function that the listing declares global opens a
    /// section of the name of that function, every section that the listing opens names
    /// a function that the listing declares, and every section name starts with the name
    /// of the listing. `section_of` reads the function that a section line names, in the
    /// spelling of the feature set of `dir`, and `fewest` is the count of
    /// [`kept_names`].
    fn assert_own_sections(dir: &str, fewest: usize, section_of: fn(&str) -> Option<&str>) {
        for_each_kept_listing(dir, fewest, |name, text| {
            let stem = name.trim_end_matches(".s");
            assert!(
                !text.lines().any(|line| line.trim() == ".text"),
                "{name} still lands in the section of the whole unit"
            );
            let opened: Vec<&str> = text.lines().filter_map(section_of).collect();
            let declared: Vec<String> = text.lines().filter_map(global_of).collect();
            assert!(!opened.is_empty(), "{name} opens no section of its own");
            for opened in &opened {
                assert!(
                    declared.iter().any(|declared| declared == opened),
                    "{name} opens a section of {opened}, which it does not declare"
                );
                assert!(
                    opened.starts_with(stem),
                    "{name} opens a section that does not carry its own name: {opened}"
                );
            }
            for declared in &declared {
                assert!(
                    opened.contains(&declared.as_str()),
                    "{name} declares {declared} in no section of its own"
                );
            }
        });
    }

    /// Every kept AVX-512 listing stands in a section named after the function of the
    /// listing, which opens the COMDAT group of that function. The linker of Windows
    /// discards a COMDAT group that no program reaches and folds two COMDAT groups that
    /// hold equal bytes, so a listing that stayed in the text of the unit would reach
    /// every program that calls any listing of that unit.
    #[test]
    fn every_kept_avx512_listing_opens_a_comdat_group_of_its_own() {
        assert_own_sections(AVX512_ASM, FEWEST_KEPT_LISTINGS, coff_section_of);
    }

    /// Every kept NEON listing opens an executable section named after the function of
    /// the listing and leaves no line in the text of the whole unit. The constants of
    /// the listing stay in the mergeable section of `llc`, which the linker of Linux
    /// folds with the constant sections of every other listing of equal bytes, so the
    /// code alone is what a listing gives up when nothing reaches the listing.
    #[test]
    fn every_kept_neon_listing_opens_a_section_named_after_its_function() {
        assert_own_sections(NEON_ASM, FEWEST_KEPT_NEON_LISTINGS, elf_section_of);
    }

    /// The fewest cleaned x86 listings, over all five feature sets, that a run of
    /// `cargo xtask gen` leaves in `generated/asm`.
    const FEWEST_KEPT_X86_LISTINGS: usize = 1000;

    /// `elf_section` answers with the line that opens the section of a function in the
    /// ELF spelling, where the COFF line names the function, and with `None` for a line
    /// that opens no section or names no function.
    #[test]
    fn the_elf_line_of_a_section_names_the_function_the_coff_line_names() {
        const ONE_FUNCTION: &str = "sortnet_sort_u32_16_asc_avx2_v0_1";
        let coff = format!("\t{COFF_SECTION}{ONE_FUNCTION},\"xr\",discard,{ONE_FUNCTION}");
        assert_eq!(
            elf_section(&coff),
            Some(format!("{}\n", section_line(ONE_FUNCTION, Arch::Arm))),
            "the ELF line names the same function as the COFF line, indents with one \
             tab, and ends with the line's end"
        );
        assert_eq!(elf_section("\t.text"), None, "a line that opens no section");
        assert_eq!(
            elf_section("\t.section .text$,\"ax\""),
            None,
            "a section line that names no function"
        );
    }

    /// A listing of an x86 feature set reaches the assembler of the target through the
    /// build script of the crate, which writes the line that opens a function in a
    /// section named after the function, in the spelling that the assembler reads. The
    /// listings are COFF, because `llc` lowers for Windows, so a section line that a
    /// build script leaves alone stops a build for a target whose objects are ELF with
    /// `error: unknown flag`. The script quotes the constants that [`section_line`]
    /// writes, and the check takes from the kept listings that no listing asks for more
    /// than the line that [`section_line`] writes.
    #[test]
    fn every_section_line_of_an_x86_listing_is_one_the_build_scripts_translate() {
        let mut kept = 0;
        for feature_set in FEATURE_SETS.iter().filter(|row| row.arch == Arch::X86) {
            let dir = format!("generated/asm/{}", feature_set.name);
            for_each_kept_listing(&dir, 0, |name, text| {
                kept += 1;
                for line in text
                    .lines()
                    .filter(|line| line.trim_start().starts_with(".section"))
                {
                    let opened = coff_section_of(line).unwrap_or_else(|| {
                        panic!("{}: the section line {line} stands in no rule", name)
                    });
                    assert_eq!(
                        section_line(opened, Arch::X86),
                        line,
                        "{name} spells a section line other than the one xtask writes"
                    );
                }
            });
        }
        assert!(
            kept > FEWEST_KEPT_X86_LISTINGS,
            "only {kept} cleaned x86 listings\nrun `cargo xtask gen` first"
        );
    }

    /// A listing that spills a 32-byte or a 64-byte register aligns the stack first, so no
    /// spill crosses a cache line or a page (design decision D6). `llc` writes the width of
    /// a spill behind the instruction.
    #[test]
    fn every_x86_listing_with_a_wide_spill_aligns_the_stack() {
        let mut spilling = 0;
        for feature_set in FEATURE_SETS.iter().filter(|row| row.arch == Arch::X86) {
            let dir = format!("generated/asm/{}", feature_set.name);
            for_each_kept_listing(&dir, 0, |name, text| {
                if ["# 32-byte Spill", "# 64-byte Spill"]
                    .iter()
                    .any(|spill| text.contains(spill))
                {
                    spilling += 1;
                    assert!(
                        text.contains("\tand\trsp, -"),
                        "{name} spills at 16-byte alignment"
                    );
                }
            });
        }
        assert!(
            spilling > 0,
            "no listing spills\nrun `cargo xtask gen` first"
        );
    }

    /// The zeroing of a register from 16 on is a load from the stack, because
    /// the encoding of `vpxor` names only the first sixteen registers and the
    /// four-register 512-bit form is rejected by the assembler.
    #[test]
    fn a_high_register_gets_the_wide_zeroing() {
        let raw = "\t.text\n\
                   sortnet_sort_f32_256_desc_ptr:\n\
                   \tvmovups\tzmm5, zmmword ptr [rcx]\n\
                   \tvpternlogd\tzmm30, zmm30, zmm30, 255   # zmm30 = -1\n\
                   \tvshufi64x2\tzmm5, zmm5, zmm30, 228\n\
                   \tret\n";
        let clean = clean(
            raw,
            "sortnet_sort_f32_256_desc_ptr",
            "sortnet_sort_f32_256_desc_ptr_avx512_v0_1",
            Align::WIDE,
        );
        assert!(
            clean.contains("\tvmovdqu64\tzmm30, zmmword ptr [rsp]\n\tvpternlogd\tzmm30"),
            "{clean}"
        );
    }

    /// The line `cargo xtask gen` writes at the top of every listing, which the copy
    /// that a package ships keeps, so that the copy names the origin of the listing.
    const HEADER: &str = "# Generated by cargo xtask gen from a stage 1 file. \
                          Do not edit by hand.";

    /// The first line of a listing keeps the marker of the line, because the marker
    /// tells the reader of the package where the listing came from.
    #[test]
    fn the_first_line_of_a_listing_keeps_its_marker() {
        for arch in [Arch::X86, Arch::Arm] {
            let stripped = strip_comments(&format!("{HEADER}\n\t.ret\n"), arch);
            assert_eq!(stripped, format!("{HEADER}\n\t.ret\n"));
        }
    }

    /// An x86 listing loses the `#` comment `llc` aligns behind an instruction,
    /// together with the spaces that align the comment.
    #[test]
    fn an_x86_listing_loses_its_trailing_comment_and_the_spaces_before_it() {
        let listing = format!(
            "{HEADER}\n\tmovaps\txmmword ptr [rsp + 416], xmm15  # 16-byte Spill\n\
             \tvpshufd\tzmm1, zmm2, 177                 # zmm1 = zmm2[1,0,3,2]\n"
        );
        let stripped = strip_comments(&listing, Arch::X86);
        assert_eq!(
            stripped,
            format!(
                "{HEADER}\n\tmovaps\txmmword ptr [rsp + 416], xmm15\n\
                 \tvpshufd\tzmm1, zmm2, 177\n"
            )
        );
    }

    /// An Arm listing loses the `//` comment `llc` aligns behind an instruction,
    /// together with the spaces that align the comment.
    #[test]
    fn an_arm_listing_loses_its_trailing_comment_and_the_spaces_before_it() {
        let listing = format!(
            "{HEADER}\n\t.word\t4294967295                      // 0xffffffff\n\
             \t.xword\t-1                              // 0xffffffffffffffff\n"
        );
        let stripped = strip_comments(&listing, Arch::Arm);
        assert_eq!(
            stripped,
            format!("{HEADER}\n\t.word\t4294967295\n\t.xword\t-1\n")
        );
    }

    /// A line that held nothing but a comment leaves no empty line behind, in either
    /// family, and the lines around the dropped line keep the order of the lines. The
    /// header on the first line is a comment of that shape and stays.
    #[test]
    fn a_line_that_held_only_a_comment_is_dropped() {
        let arm = format!(
            "{HEADER}\n// %bb.0:\n\tcmlt\tv5.4s, v0.4s, #0\n\t.ret\n\
             \t\t                          // -- End function\n"
        );
        assert_eq!(
            strip_comments(&arm, Arch::Arm),
            format!("{HEADER}\n\tcmlt\tv5.4s, v0.4s, #0\n\t.ret\n")
        );
        let x86 = format!(
            "{HEADER}\n# %bb.0:\n\tvpshufd\tzmm1, zmm2, 177\n\t.ret\n\
             \t\t                            # -- End function\n"
        );
        assert_eq!(
            strip_comments(&x86, Arch::X86),
            format!("{HEADER}\n\tvpshufd\tzmm1, zmm2, 177\n\t.ret\n")
        );
    }

    /// A marker inside a quoted string is text of the line, not a comment, so a line
    /// whose only marker sits inside a string stays unchanged.
    #[test]
    fn a_marker_inside_a_quoted_string_is_not_a_comment() {
        let x86 = format!("{HEADER}\n\t.ascii\t\"a#b\"\n\t.ret\n");
        assert_eq!(strip_comments(&x86, Arch::X86), x86);
        let arm = format!("{HEADER}\n\t.asciz\t\"two slashes: // here\"\n\t.ret\n");
        assert_eq!(strip_comments(&arm, Arch::Arm), arm);
    }

    /// The `#` of an Arm immediate is not a marker, and the `//` of an x86 listing is
    /// not a marker either: each family reads only the marker of that family.
    #[test]
    fn each_family_reads_only_its_own_marker() {
        let arm = format!("{HEADER}\n\tmvni\tv3.4s, #128, lsl #24\n\t.ret\n");
        assert_eq!(strip_comments(&arm, Arch::Arm), arm);
        let x86 = format!("{HEADER}\n\t.long\t0x2f2f2f2f  // not a marker\n");
        assert_eq!(strip_comments(&x86, Arch::X86), x86);
    }

    /// A packaged listing is the bytes a build script hands to the assembler of
    /// the target, so every `llc` comment that survived the stripping would ship
    /// in every package of the family. Below the line that opens the file, no
    /// line of a stripped listing holds a comment of the family of the listing: no
    /// comment behind an instruction and no comment that filled a whole line. A
    /// marker that is text, as in an immediate or a quoted string, is not a comment
    /// and stays.
    #[test]
    fn a_stripped_listing_holds_no_comment_below_the_line_that_opens_it() {
        let x86 = format!(
            "{HEADER}\n\
             \t.text\n\
             \t.globl\tsortnet_sort_u32_16_asc\t# @sortnet_sort_u32_16_asc\n\
             sortnet_sort_u32_16_asc:                 # @sortnet_sort_u32_16_asc\n\
             \tmovaps\txmmword ptr [rsp + 416], xmm15  # 16-byte Spill\n\
             \t.long\t0x2f2f2f2f  // the marker of the other family\n\
             \t.ascii\t\"a#b\"\n\
             \t\t                            # -- End function\n"
        );
        let arm = format!(
            "{HEADER}\n\
             \t.text\n\
             \t.globl\tsortnet_sort_u64_16_asc  // @sortnet_sort_u64_16_asc\n\
             \tmvni\tv3.4s, #128, lsl #24\n\
             \t.asciz\t\"two slashes: // here\"\n\
             \t.word\t4294967295                      // 0xffffffff\n\
             \t\t                          // -- End function\n"
        );
        for (listing, arch) in [(x86, Arch::X86), (arm, Arch::Arm)] {
            let marker = arch.comment().marker();
            for line in strip_comments(&listing, arch).lines().skip(1) {
                assert!(
                    comment_at(line, marker).is_none(),
                    "{} listing still holds a comment: {line}",
                    arch.word()
                );
            }
        }
    }
}
