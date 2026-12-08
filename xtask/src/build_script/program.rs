use std::path::{Path, PathBuf};

fn main() {
    declare_asm_cfgs();
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets it"));
    let bindings = format!("{FEATURE_SET}.rs");
    let generated = generated_dir(&manifest, Some(bindings.as_str()));
    let stamp = generated.join("rust").join(VERSION_TXT);
    println!("cargo:rerun-if-changed={}", stamp.display());
    check_version(&stamp);
    let own = generated.join("asm").join(FEATURE_SET);
    println!("cargo:rerun-if-changed={}", own.display());
    if let Some(delegate) = DELEGATE_SET {
        println!(
            "cargo:rerun-if-changed={}",
            generated.join("asm").join(delegate).display()
        );
    }
    println!(
        "cargo:rerun-if-changed={}",
        generated.join("rust").join(&bindings).display()
    );
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("cargo sets OUT_DIR"));
    copy_generated(&generated, &out, &bindings);
    if !ASM_TARGET.runs_here() {
        return;
    }
    let coff = matches!(
        std::env::var("CARGO_CFG_TARGET_OS")
            .unwrap_or_default()
            .as_str(),
        "windows" | "uefi"
    );
    let mut unit = String::from(ARCH_EXTENSION);
    for listing in listings(&own) {
        append(&mut unit, &listing, coff, false);
    }
    if let Some(delegate) = DELEGATE_SET {
        for listing in listings(&generated.join("asm").join(delegate)) {
            if has_own_listing(&own, &listing) {
                continue;
            }
            append(&mut unit, &listing, coff, true);
        }
    }
    let path = out.join(format!("{FEATURE_SET}.s"));
    std::fs::write(&path, unit).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

/// `append` adds one listing to the unit. A target whose objects are ELF takes neither of the
/// two COFF-only lines of a listing: it reads the line that opens a function in the ELF
/// spelling, and it rejects the Windows unwind lines.
///
/// With `weak` set, the listing is the copy of another crate's listing, so its symbol is
/// marked weak where that crate marks it global and the linker keeps one of the two.
fn append(unit: &mut String, listing: &Path, coff: bool, weak: bool) {
    let text =
        std::fs::read_to_string(listing).unwrap_or_else(|e| panic!("{}: {e}", listing.display()));
    let stem = listing
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or_else(|| panic!("{} has no file stem", listing.display()));
    let mut to_mark = weak.then(|| standing_symbol(&text, stem, listing));
    for line in text.lines() {
        let directive = line.trim_start();
        if !coff {
            if let Some(section) = elf_section(directive) {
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

/// `standing_symbol` returns the symbol a listing makes visible with its own global line,
/// which is the line that starts with `.globl` and names a symbol beginning with the
/// file's stem.
fn standing_symbol(text: &str, stem: &str, listing: &Path) -> String {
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

/// `elf_section` returns the line that opens the same section as the COFF line
/// `directive`, in the spelling an ELF assembler reads, or `None` for a line that opens no
/// section. A line that opens a section in a spelling other than [`COFF_SECTION`] stands as
/// it is, so that the assembler of the target reports it.
fn elf_section(directive: &str) -> Option<String> {
    let name = directive
        .strip_prefix(COFF_SECTION)?
        .split(',')
        .next()
        .filter(|name| !name.is_empty())?;
    Some(format!("\t{ELF_SECTION}{name}{ELF_SECTION_TAIL}"))
}

/// `has_own_listing` tells whether this feature set holds a listing of the same form as
/// `other`: the two files of one form differ only in the feature set that ends their names.
fn has_own_listing(own: &Path, other: &Path) -> bool {
    let Some(stem) = form_stem(other) else {
        return false;
    };
    own.join(format!("{stem}_{FEATURE_SET}.s")).is_file()
}

/// `form_stem` returns the name a listing has without the feature set that ends it.
fn form_stem(listing: &Path) -> Option<&str> {
    let delegate = DELEGATE_SET?;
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
fn listings(dir: &Path) -> Vec<PathBuf> {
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
