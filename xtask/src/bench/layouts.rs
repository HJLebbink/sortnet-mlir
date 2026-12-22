//! Builds a timing program in several layouts, and runs the builds in turns (design
//! decision D9).
//!
//! The linker decides at which address a function stands, and the address changes the time
//! of a short sort. One build therefore times the code together with one accident of the
//! linker. [`Layouts`] holds [`LAYOUTS`] builds of one program, each with the functions at
//! other addresses, and [`in_turns`] starts every build [`TURNS`] times. The middle time of
//! the processes then describes the code.

use std::path::{Path, PathBuf};

use sortnet_testkit::Rng;
use sortnet_testkit::timing::SEED;

use crate::toolchain::{self, run_command};

/// The builds of one timing program.
pub(crate) const LAYOUTS: usize = 8;

/// The processes that [`in_turns`] starts of each program.
const TURNS: usize = 2;

/// The processes behind one time of [`Layouts`]. Two groups of 16 processes that time one
/// code give middles within 3 % of each other in 143 of 144 comparisons, and two single
/// processes give times within 3 % of each other in 80 % of 2,880 comparisons. The single
/// miss is a sort of three values, whose time moves in steps of whole processor cycles. The
/// program was `longsort`, with the build of each process drawn at random (Intel Core
/// i5-1135G7, and design decision D9 names the commit).
pub(crate) const PROCESSES: usize = LAYOUTS * TURNS;

/// The bytes of one memory page. The low twelve bits of an address select the place in a
/// first-level cache, and a distance below one page reaches every value of the twelve bits.
const PAGE: usize = 4096;

/// The builds of one timing program, each with the functions at other addresses. The
/// folder of the builds holds `<program>-0` to `<program>-7`, and build 0 keeps the order
/// of the compiler.
pub(crate) struct Layouts {
    folder: PathBuf,
    programs: Vec<PathBuf>,
}

impl Layouts {
    /// `build` builds the program `bin` of `package` in the checkout `root` and replaces the
    /// builds of an earlier run in `<target>/layouts/<bin>`. Both paths are absolute, because
    /// cargo and the linker start in `root`. Each build overwrites the program in the release
    /// folder of `target`, and the next `cargo build` writes the plain program again.
    ///
    /// A run that compares two checkouts names two `target` folders, one for each checkout. In
    /// a shared folder the second call of `build` removes the builds of the first checkout, and
    /// cargo can take the libraries of the first checkout for the second.
    ///
    /// `options` goes to cargo in front of the options of the linker, for example the
    /// features of the package.
    pub(crate) fn build(
        root: &Path,
        target: &Path,
        package: &str,
        bin: &str,
        options: &[&str],
    ) -> Result<Layouts, String> {
        let folder = target.join("layouts").join(bin);
        if folder.is_dir() {
            crate::files::remove_dir(&folder)?;
        }
        crate::files::make_dir(&folder)?;
        let suffix = std::env::consts::EXE_SUFFIX;
        let built = target.join("release").join(format!("{bin}{suffix}"));
        let target = target.display().to_string();
        let mut programs = Vec::with_capacity(LAYOUTS);
        for number in 0..LAYOUTS {
            eprintln!("{bin}: build {} of {LAYOUTS}", number + 1);
            let link = link_options(root, &folder, bin, number)?;
            let mut args = vec!["rustc", "--release", "--package", package, "--bin", bin];
            args.extend(options);
            args.extend(["--target-dir", &target, "--"]);
            args.extend(link.iter().map(String::as_str));
            run_command(&toolchain::cargo(), &args, b"", Some(root))?;
            let program = folder.join(format!("{bin}-{number}{suffix}"));
            crate::files::copy_file(&built, &program)?;
            programs.push(program);
        }
        Ok(Layouts { folder, programs })
    }

    /// `folder` returns the folder that holds the builds.
    pub(crate) fn folder(&self) -> &Path {
        &self.folder
    }

    /// `programs` returns the builds in the order of the numbers.
    pub(crate) fn programs(&self) -> &[PathBuf] {
        &self.programs
    }
}

/// The input and the stack of one process, which the caller hands to a program that takes
/// the two options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Turn {
    /// The seed of the timed arrays.
    pub(crate) seed: u64,
    /// The bytes that the stack moves down, less than one page.
    pub(crate) stack: usize,
}

/// `turns` returns one [`Turn`] for each of `count` processes. The turns follow from
/// [`SEED`], so two runs hand identical seeds and identical stack offsets to the processes.
fn turns(count: usize) -> Vec<Turn> {
    let mut rng = Rng::new(SEED);
    (0..count)
        .map(|_| Turn {
            seed: rng.next_u64(),
            stack: rng.below(PAGE),
        })
        .collect()
}

/// `in_turns` runs `time` for [`PROCESSES`] processes spread evenly over `programs`, and
/// returns the answers. Every program runs once before a program runs again, so a slow
/// phase of the machine slows no single program.
pub(crate) fn in_turns<T>(
    programs: &[PathBuf],
    mut time: impl FnMut(&Path, Turn) -> Result<T, String>,
) -> Result<Vec<T>, String> {
    turns(PROCESSES)
        .into_iter()
        .zip(programs.iter().cycle())
        .map(|(turn, program)| time(program, turn))
        .collect()
}

/// `link_options` returns the options that make rustc link build `number` with `lld`. On
/// Linux `lld` shuffles the sections of the functions by a seed. On Windows `lld` takes a
/// list of the functions, which comes from the linker map of build 0. A generated listing
/// stands there in a section `.text$<symbol>`, and `lld` puts such sections behind the other
/// functions, sorted by name. The list moves no listing, so the build also links a
/// [`filler`], which gives every listing another place.
///
/// The linker map stands beside `folder` and not inside `folder`. [`Layouts::build`] empties
/// `folder`, and cargo links build 0 only after a change of the code or of the options, so
/// a map inside `folder` would be missing in the run after an interrupted run.
fn link_options(
    root: &Path,
    folder: &Path,
    bin: &str,
    number: usize,
) -> Result<Vec<String>, String> {
    if cfg!(not(windows)) {
        let mut options = vec![
            format!("-Clink-arg=-B{}", linker_folder(root)?.display()),
            "-Clink-arg=-fuse-ld=lld".to_string(),
        ];
        if number > 0 {
            options.push(format!("-Clink-arg=-Wl,--shuffle-sections=.text*={number}"));
        }
        return Ok(options);
    }
    let map = folder.with_extension("map");
    let linker = "-Clinker=rust-lld".to_string();
    if number == 0 {
        return Ok(vec![linker, format!("-Clink-arg=/MAP:{}", map.display())]);
    }
    let text = crate::files::read_file(&map)?;
    let mut functions = functions(&text);
    if functions.is_empty() {
        return Err(format!("{} names no function", map.display()));
    }
    let mut rng = Rng::new(number as u64);
    rng.shuffle(&mut functions);
    let order = folder.join(format!("{bin}-{number}.order"));
    crate::files::write_file(functions.join("\n"), &order)?;
    let filler = filler(root, folder, number, &filler_code(&functions, &mut rng))?;
    Ok(vec![
        linker,
        format!("-Clink-arg=/ORDER:@{}", order.display()),
        format!("-Clink-arg={}", filler.display()),
    ])
}

/// `linker_folder` returns the folder of the Rust toolchain that holds `ld.lld`, the name
/// under which a C compiler looks for `lld`. The toolchain ships the linker, so the machine
/// needs no other copy.
fn linker_folder(root: &Path) -> Result<PathBuf, String> {
    let args = ["--print", "target-libdir"];
    let library = run_command(Path::new("rustc"), &args, b"", Some(root))?;
    Ok(Path::new(library.trim()).with_file_name("bin/gcc-ld"))
}

/// `filler_code` returns the assembly text of bytes that no function calls. Up to one page
/// of bytes stands in front of the sections that the linker sorts by name, and moves every
/// listing. A listing that starts at a multiple of 64 bytes rounds the distance up, so the
/// listings behind would keep the place modulo 64. A gap of 0 to 48 bytes behind every
/// listing therefore moves a listing that starts at a multiple of 16 or 32 bytes. The
/// section of the gap takes the name of the listing, with an ending that sorts behind the
/// listing. A name with a character that no listing holds, such as the name of a C++
/// function, gets no gap.
fn filler_code(functions: &[&str], rng: &mut Rng) -> String {
    let mut code = format!(".text\n.skip {}, 0xCC\n", rng.below(PAGE));
    let plain = |byte: u8| byte.is_ascii_alphanumeric() || byte == b'_';
    for function in functions.iter().filter(|name| name.bytes().all(plain)) {
        let bytes = 16 * rng.below(4);
        code.push_str(&format!(
            ".section .text${function}_gap, \"xr\"\n.p2align 4\n.skip {bytes}, 0xCC\n"
        ));
    }
    code + ".text\n"
}

/// `filler` compiles the assembly text `code` of build `number` into an object file, and
/// returns the path of the file.
fn filler(root: &Path, folder: &Path, number: usize, code: &str) -> Result<PathBuf, String> {
    let source = folder.join(format!("filler-{number}.rs"));
    let text = format!("#![no_std]\ncore::arch::global_asm!(r#\"\n{code}\"#, options(raw));\n");
    crate::files::write_file(text, &source)?;
    let object = source.with_extension("obj");
    let [source, output] = [&source, &object].map(|path| path.display().to_string());
    let mut args = vec!["--edition=2024", "--crate-type=lib", "--emit=obj"];
    args.extend(["-o", &output, &source]);
    run_command(Path::new("rustc"), &args, b"", Some(root))?;
    Ok(object)
}

/// `functions` returns the functions that the linker map `text` of a Windows program names.
/// A line of a function starts with the section of the code, `0001`, and the offset, and
/// then names the function. A line that describes a whole section holds a length there, a
/// hexadecimal number behind which an `H` stands, and the name of the section.
fn functions(text: &str) -> Vec<&str> {
    text.lines()
        .filter_map(|line| {
            let mut words = line.split_whitespace();
            let place = words.next()?;
            let name = words.next()?;
            let next = words.next()?;
            (place.starts_with("0001:") && !next.starts_with('.')).then_some(name)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reader of a linker map takes the functions of the code section, and neither the
    /// line of a whole section nor the data of another section.
    #[test]
    fn a_linker_map_gives_the_functions_of_the_code_section() {
        let map = " Start         Length     Name                   Class\n \
                   0001:00000000 000f0a0H .text                   CODE\n\n  \
                   Address         Publics by Value              Rva+Base               Lib:Object\n\n \
                   0001:00000000       main                       0000000140001000     a.obj\n \
                   0002:00000000       table                      0000000140002000     a.obj\n \
                   0001:00000040       sort                       0000000140001040     b.obj\n";
        assert_eq!(functions(map), ["main", "sort"]);
    }

    /// Every listing gets a gap, and the gaps of many listings take all four sizes, so a
    /// listing that starts at a multiple of 16 bytes can reach every place modulo 64.
    #[test]
    fn every_listing_gets_a_gap_of_up_to_48_bytes() {
        let names: Vec<String> = (0..64).map(|number| format!("sort_{number}")).collect();
        let mut functions: Vec<&str> = names.iter().map(String::as_str).collect();
        functions.push("?sort@@YAXXZ");
        let code = filler_code(&functions, &mut Rng::new(SEED));
        assert_eq!(code.matches("_gap").count(), names.len(), "seed {SEED:#X}");
        for bytes in [0, 16, 32, 48] {
            let gap = format!(".p2align 4\n.skip {bytes}, 0xCC\n");
            assert!(code.contains(&gap), "seed {SEED:#X}: no gap of {bytes}");
        }
    }

    /// The linker map stands outside the folder that every run empties, because cargo does
    /// not link build 0 again when nothing changed.
    #[cfg(windows)]
    #[test]
    fn the_linker_map_stands_outside_the_folder_of_the_builds() {
        let folder = Path::new("target").join("layouts").join("sort");
        let options =
            link_options(Path::new("."), &folder, "sort", 0).expect("build 0 reads no map");
        let map = options
            .iter()
            .find_map(|option| option.strip_prefix("-Clink-arg=/MAP:"))
            .expect("build 0 writes the map");
        assert!(!Path::new(map).starts_with(&folder), "{map}");
    }

    /// Every program runs equally often, and every program runs once before a program runs
    /// again.
    #[test]
    fn every_program_runs_once_before_a_program_runs_again() {
        let programs: Vec<PathBuf> = (0..LAYOUTS).map(|n| PathBuf::from(n.to_string())).collect();
        let ran = in_turns(&programs, |program, _| Ok(program.to_path_buf()))
            .expect("the closure never fails");
        assert_eq!(ran.len(), PROCESSES);
        for turn in ran.chunks(LAYOUTS) {
            assert_eq!(turn, programs);
        }
    }

    /// One seed gives one list of turns, so two runs time identical arrays. The turns
    /// differ from one process to the next, and no stack moves by a whole page.
    #[test]
    fn two_runs_take_identical_turns() {
        let turns = turns(PROCESSES);
        assert_eq!(turns, super::turns(PROCESSES), "seed {SEED:#X}");
        for (place, turn) in turns.iter().enumerate() {
            assert!(turn.stack < PAGE, "seed {SEED:#X}: {turn:?}");
            assert!(
                !turns[..place].contains(turn),
                "seed {SEED:#X}: {turn:?} stands twice"
            );
        }
    }

    /// The first process that fails stops the run with the message of the process.
    #[test]
    fn a_failed_process_stops_the_run() {
        let mut started = 0;
        let answer: Result<Vec<()>, String> = in_turns(&[PathBuf::from("a")], |_, _| {
            started += 1;
            Err("no time".to_string())
        });
        assert_eq!(answer, Err("no time".to_string()));
        assert_eq!(started, 1);
    }
}
