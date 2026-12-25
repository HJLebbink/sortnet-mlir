// The shared unit of the build scripts: the lines that join the generated listings into the one
// file that a crate assembles.

use std::io::Write;

/// `StandIn` is the folder of a second feature set whose listings a unit holds in place of the
/// forms that the folder of the unit lacks, beside the name that ends the file of a listing of that
/// feature set. A unit of a repository build marks the listings weakly, where the crate of the
/// second feature set holds the strong copies (design decision D23). A package passes `None`.
type StandIn<'a> = (&'a str, &'a std::path::Path);

/// `write_unit` writes `<name>.s` into `out`: every listing of `own` in file name order, each
/// with the lines that the assembler of the target takes, behind `extension`, the directive that
/// turns the feature of the unit on. A unit that stands in for a second feature set marks the
/// borrowed listings weakly. The listings of a feature set hold up to 200 MB, so the function
/// writes one listing at a time and never holds the whole unit in memory.
fn write_unit(
    extension: &str,
    out: &std::path::Path,
    name: &str,
    own: &std::path::Path,
    stand_in: Option<StandIn<'_>>,
) {
    let path = out.join(format!("{name}.s"));
    let fail = |e: std::io::Error| -> ! { panic!("{}: {e}", path.display()) };
    let mut unit = std::fs::File::create(&path).unwrap_or_else(|e| fail(e));
    let mut write = |text: &str| unit.write_all(text.as_bytes()).unwrap_or_else(|e| fail(e));
    write(extension);
    for listing in listings(own) {
        write(&assembled(&listing, false));
    }
    if let Some((delegate, folder)) = stand_in {
        for listing in listings(folder) {
            if !has_own_listing(own, &listing, delegate, name) {
                write(&assembled(&listing, true));
            }
        }
    }
}

/// `assembled` returns one listing as the assembler of the target takes the listing. A target
/// whose objects are ELF takes neither of the two COFF-only lines of a listing: the assembler
/// reads the line that opens a function in the ELF spelling, and rejects the Windows unwind
/// lines.
///
/// With `weak` set, the listing is the copy of another folder's listing, so the symbol of the
/// listing is marked weak where that folder marks the symbol global and the linker keeps one of the
/// two.
fn assembled(listing: &std::path::Path, weak: bool) -> String {
    let system = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let coff = matches!(system.as_str(), "windows" | "cygwin" | "uefi");
    let text =
        std::fs::read_to_string(listing).unwrap_or_else(|e| panic!("{}: {e}", listing.display()));
    let stem = listing
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or_else(|| panic!("{} has no file stem", listing.display()));
    let mut to_mark = weak.then(|| standing_symbol(&text, stem, listing));
    let mut unit = String::with_capacity(text.len());
    for line in text.lines() {
        if !coff {
            if let Some(section) = elf_section(line) {
                unit.push_str(&section);
                unit.push('\n');
                continue;
            }
            if line.trim_start().starts_with(".seh_") {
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
    unit
}

/// `standing_symbol` returns the symbol a listing makes visible with the global line of the
/// listing, which is the line that starts with `.globl` and names a symbol beginning with the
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

/// `form_stem` returns the name a listing has without the feature set that ends the name.
fn form_stem<'a>(listing: &'a std::path::Path, delegate: &str) -> Option<&'a str> {
    listing
        .file_stem()?
        .to_str()?
        .strip_suffix(&format!("_{delegate}"))
}

/// `is_global_of` tells whether `line` is the line that makes `symbol` visible outside the object
/// file. `llc` sometimes writes a comment about the symbol on the same line.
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
