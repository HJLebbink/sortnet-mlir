// The shared unit of the build scripts: the lines that join the generated listings into the one
// file a crate assembles. `cargo xtask gen` writes this text whole, so it holds only items that
// a carrying script calls.

/// `Unit` is the unit of one instruction set: the directive that turns its feature on for the
/// assembler, which the baseline CPU of the crate that assembles the unit does not have, and the
/// two spellings of the line that opens one function in a section of its own.
struct Unit {
    extension: &'static str,
    coff_section: &'static str,
    elf_section: &'static str,
    elf_section_tail: &'static str,
}

/// `StandIn` is the folder of a second feature set whose listings a unit holds in place of the
/// forms its own folder holds none of, beside the name that ends the file of a listing of that
/// feature set. A unit of a repository build marks those listings weakly, where the crate of the
/// second feature set holds the strong copies (design decision D23). A package passes `None`.
type StandIn<'a> = (&'a str, &'a std::path::Path);

impl Unit {
    /// `join` writes `<name>.s` into `out`: every listing of `own` in file name order, each with
    /// the lines the assembler of the target takes, behind the directive that turns the feature
    /// of the unit on. A unit that stands in for a second feature set marks the listings it borrows
    /// weakly, which is the case a package has none of.
    fn join(
        &self,
        out: &std::path::Path,
        name: &str,
        own: &std::path::Path,
        stand_in: Option<StandIn<'_>>,
    ) {
        let coff = matches!(
            std::env::var("CARGO_CFG_TARGET_OS")
                .unwrap_or_default()
                .as_str(),
            "windows" | "uefi"
        );
        let mut unit = String::from(self.extension);
        for listing in listings(own) {
            self.append(&mut unit, &listing, coff, false);
        }
        if let Some((delegate, folder)) = stand_in {
            for listing in listings(folder) {
                if has_own_listing(own, &listing, delegate, name) {
                    continue;
                }
                self.append(&mut unit, &listing, coff, true);
            }
        }
        let path = out.join(format!("{name}.s"));
        std::fs::write(&path, unit).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    }

    /// `append` adds one listing to the unit. A target whose objects are ELF takes neither of the
    /// two COFF-only lines of a listing: it reads the line that opens a function in the ELF
    /// spelling, and it rejects the Windows unwind lines.
    ///
    /// With `weak` set, the listing is the copy of another folder's listing, so its symbol is
    /// marked weak where that folder marks it global and the linker keeps one of the two.
    fn append(&self, unit: &mut String, listing: &std::path::Path, coff: bool, weak: bool) {
        let text = std::fs::read_to_string(listing)
            .unwrap_or_else(|e| panic!("{}: {e}", listing.display()));
        let stem = listing
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or_else(|| panic!("{} has no file stem", listing.display()));
        let mut to_mark = weak.then(|| standing_symbol(&text, stem, listing));
        for line in text.lines() {
            let directive = line.trim_start();
            if !coff {
                if let Some(section) = self.elf_section_of(directive) {
                    unit.push_str(&section);
                    continue;
                }
                if directive.starts_with(".seh_") {
                    continue;
                }
            }
            let want = to_mark.as_deref();
            if let Some(symbol) = want.filter(|symbol| is_global_of(line, symbol)) {
                // The assembler refuses a symbol that is global and weak at once, so the
                // line loses the global directive instead of gaining a weak one.
                unit.push_str(&format!("\t.weak\t{symbol}\n"));
                to_mark = None;
                continue;
            }
            unit.push_str(line);
            unit.push('\n');
        }
    }

    /// `elf_section_of` returns the line that opens the same section as the COFF line
    /// `directive`, in the spelling an ELF assembler reads, or `None` for a line that opens no
    /// section. A line that opens a section in a spelling other than [`Unit::coff_section`]
    /// stands as it is, so that the assembler of the target reports it.
    fn elf_section_of(&self, directive: &str) -> Option<String> {
        let name = directive
            .strip_prefix(self.coff_section)?
            .split(',')
            .next()
            .filter(|name| !name.is_empty())?;
        Some(format!(
            "\t{}{name}{}",
            self.elf_section, self.elf_section_tail
        ))
    }
}

/// `standing_symbol` returns the symbol a listing makes visible with its own global line,
/// which is the line that starts with `.globl` and names a symbol beginning with the
/// file's stem.
fn standing_symbol(text: &str, stem: &str, listing: &std::path::Path) -> String {
    text.lines()
        .find(|line| {
            let mut words = line.split_whitespace();
            matches!(words.next(), Some(".globl"))
                && words.next().is_some_and(|name| name.starts_with(stem))
        })
        .unwrap_or_else(|| {
            panic!(
                "{} defines no symbol with a global directive, so the copy of it could not \
                 be marked weak",
                listing.display()
            )
        })
        .split_whitespace()
        .nth(1)
        .expect("the global directive names its symbol")
        .to_string()
}

/// `has_own_listing` tells whether `own` holds a listing of the same form as `other`: the two
/// files of one form differ only in the feature set that ends their names.
fn has_own_listing(
    own: &std::path::Path,
    other: &std::path::Path,
    delegate: &str,
    feature_set: &str,
) -> bool {
    let Some(stem) = form_stem(other, delegate) else {
        return false;
    };
    own.join(format!("{stem}_{feature_set}.s")).is_file()
}

/// `form_stem` returns the name a listing has without the feature set that ends it.
fn form_stem<'a>(listing: &'a std::path::Path, delegate: &str) -> Option<&'a str> {
    listing
        .file_stem()?
        .to_str()?
        .strip_suffix(&format!("_{delegate}"))
}

/// `is_global_of` tells whether `line` is the line that makes `symbol` visible outside its
/// object file. `llc` sometimes writes a comment about the symbol on the same line.
fn is_global_of(line: &str, symbol: &str) -> bool {
    let mut words = line.split_whitespace();
    matches!(words.next(), Some(".globl")) && words.next() == Some(symbol)
}

/// `listings` returns the `.s` files of `dir` in file name order, or none when the folder
/// does not exist.
fn listings(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<_> = entries
        .map(|entry| entry.expect("a readable folder entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "s"))
        .collect();
    files.sort();
    files
}
