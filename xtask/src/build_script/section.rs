// The two spellings of the line that opens one function in a section of the function's own.
// The build scripts and the module `listing` of xtask read the file, so both write one line.

/// The start of the line that opens one function in a section named after the function, as the
/// COFF assembler spells the line. `llc` lowers the x86 listings for Windows, so an x86 listing
/// carries the COFF spelling.
pub(crate) const COFF_SECTION: &str = ".section .text$";

/// The start of a section line in the spelling that an ELF assembler reads. The name of the
/// function follows the start.
pub(crate) const ELF_SECTION: &str = ".section .text.";

/// The flags that an ELF assembler reads behind the name of the section.
pub(crate) const ELF_SECTION_TAIL: &str = ",\"ax\",@progbits";

/// `elf_section` returns the line that opens the section of the COFF line `line`, in the
/// spelling that an ELF assembler reads, or `None` for a line that opens no section. A section
/// line in another spelling stays, so that the assembler of the target reports the line.
pub(crate) fn elf_section(line: &str) -> Option<String> {
    let name = line
        .trim_start()
        .strip_prefix(COFF_SECTION)?
        .split(',')
        .next()
        .filter(|name| !name.is_empty())?;
    Some(format!("\t{ELF_SECTION}{name}{ELF_SECTION_TAIL}"))
}
