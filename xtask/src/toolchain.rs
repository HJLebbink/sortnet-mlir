//! Finds the LLVM tools and runs them.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// The file that holds the LLVM releases this project has run on, newest first, one
/// release on a line of its own. Both routes to the tools read it: this module for
/// cargo, and `tools/mlir/env.ps1` for PowerShell. A release joins the list only after
/// the project has built the dialect and run its tests on it, so a new release is one
/// new line of this one file. A folder of a release the list does not name is never
/// taken. `docs/development.md` explains the move to a new release.
const RELEASE_LIST: &str = "tools/mlir/llvm-releases.txt";

/// `releases_of` returns the releases of the release-list `text`, in the order of its
/// lines, which is newest first. One release stands on one line; a blank line and a
/// line whose first non-blank character is `#` hold no release.
fn releases_of(text: &str) -> Vec<String> {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(str::to_string)
        .collect()
}

/// `accepted_releases` returns the releases of [`RELEASE_LIST`], newest first. The
/// message of a run that cannot read them says which file it tried, and a file that
/// names no release is an error rather than a toolchain that is never found.
fn accepted_releases() -> Result<Vec<String>, String> {
    let path = crate::repository_root().join(RELEASE_LIST);
    let text = crate::files::read_file(&path)?;
    let releases = releases_of(&text);
    if releases.is_empty() {
        return Err(format!(
            "{RELEASE_LIST} holds no release. Name one release on a line of its own, \
             newest first, or see {DOC}."
        ));
    }
    Ok(releases)
}

/// The tools xtask runs out of the `bin` folder of the toolchain. A release
/// counts as installed only when its folder holds every one of them, so a
/// half-installed build never becomes the toolchain of a run.
const TOOLS: [&str; 6] = [
    "mlir-opt",
    "mlir-translate",
    "llc",
    "llvm-mca",
    "FileCheck",
    "clang-format",
];

/// The tools the GPU route runs out of the `bin` folder of a CUDA toolkit. A toolkit
/// counts as installed only when its folder holds every one of them, the way
/// [`TOOLS`] decides it for an LLVM release.
const CUDA_TOOLS: [&str; 2] = ["ptxas", "cuobjdump"];

/// The front of the name of every toolchain folder of the list: the folder of a
/// release is `LLVM-<release>` in the home folder.
const FOLDER_PREFIX: &str = "LLVM-";

/// The name the run calls the formatter of its generated Rust under, the program
/// every system holds once `rustup` has installed it.
pub(crate) const RUSTFMT: &str = "rustfmt";

/// The flags every run of the formatter takes. A cache of what the formatter
/// wrote holds them as part of the key of an entry, so that a run never reads
/// back the answer of a formatter called with other flags.
pub(crate) const RUSTFMT_FLAGS: [&str; 2] = ["--edition", "2024"];

/// `rustfmt` returns `text` as the formatter writes it. The program runs in
/// `root`, the repository folder, because that is the folder it reads
/// `.rustfmt.toml` from.
pub(crate) fn rustfmt(root: &Path, text: &str) -> Result<String, String> {
    run_command(
        Path::new(RUSTFMT),
        &RUSTFMT_FLAGS,
        text.as_bytes(),
        Some(root),
    )
}

/// `exe_path` returns the path of the tool `name` inside the `bin` folder `bin`.
/// The suffix comes from the target the run builds for: `.exe` on Windows and
/// nothing elsewhere, so this one rule finds a tool on every system. What needs
/// Windows is the search for the folder a tool stands in, which reads the home
/// folder of the system and looks under `C:` for the CUDA toolkit; naming a tool
/// inside a folder the caller already holds needs no system at all. The test that
/// lays out a fake toolchain spells the suffix again on its own, so that this
/// rule is checked and not only used.
pub(crate) fn exe_path(bin: &Path, name: &str) -> PathBuf {
    bin.join(format!("{name}{}", std::env::consts::EXE_SUFFIX))
}

/// The document that says what a toolchain must hold and how a release joins
/// [`RELEASE_LIST`], which a finder error sends the reader to.
const DOC: &str = "docs/development.md";

/// `llvm_root` returns the toolchain folder of a run. `named`, the folder of the
/// `--llvm-root` option, wins over every folder when it names one. Else the
/// answer is the newest release of `accepted` that `home`, the home folder of the
/// system, holds a toolchain in: the folder `LLVM-<release>` there whose
/// `bin` folder holds every tool of [`TOOLS`].
///
/// The folder of the option arrives as an argument rather than as a read of the
/// environment, so a test hands it over directly. An empty value names no folder,
/// as in `tools/mlir/env.ps1`. The function fails when the named folder holds no
/// tool, and when no release of the list is installed; either message names the
/// folders it looked for and the option that names one.
fn llvm_root(
    home: Option<&Path>,
    accepted: &[&str],
    named: Option<&Path>,
) -> Result<PathBuf, String> {
    if let Some(root) = named.filter(|root| !root.as_os_str().is_empty()) {
        let root = root.to_path_buf();
        if let Some(tool) = missing_tool(&root) {
            return Err(format!(
                "--llvm-root {} holds no toolchain: {} is missing. The folder needs a \
                 bin folder that holds every tool: {}. See {DOC}.",
                root.display(),
                tool.display(),
                TOOLS.join(", ")
            ));
        }
        return Ok(root);
    }
    let Some(home) = home else {
        return Err(format!(
            "the home folder of the system names no folder to look for an LLVM release in. \
             Run with --llvm-root <folder> to name the folder of a toolchain, or see {DOC}."
        ));
    };
    let looked_for: Vec<PathBuf> = accepted
        .iter()
        .map(|release| home.join(format!("{FOLDER_PREFIX}{release}")))
        .collect();
    if let Some(root) = looked_for
        .iter()
        .find(|folder| missing_tool(folder).is_none())
    {
        return Ok(root.clone());
    }
    let folders = looked_for
        .iter()
        .map(|folder| format!("  {}", folder.display()))
        .collect::<Vec<String>>()
        .join("\n");
    Err(format!(
        "No accepted LLVM release is installed. Looked for these folders:\n{folders}\nEach one \
         needs a bin folder that holds every tool: {}.\nRun with --llvm-root <folder> to name \
         the folder of a toolchain, or name the release in {RELEASE_LIST} once the project has \
         run on it. See {DOC}.",
        TOOLS.join(", ")
    ))
}

/// `missing_tool` returns the path of the first tool of [`TOOLS`] that the `bin`
/// folder of the toolchain folder `root` does not hold. A folder that misses
/// nothing is a usable toolchain.
fn missing_tool(root: &Path) -> Option<PathBuf> {
    let bin = root.join("bin");
    TOOLS
        .iter()
        .map(|tool| exe_path(&bin, tool))
        .find(|path| !path.is_file())
}

/// `print_root` prints the folder of the toolchain that a run uses, the one
/// [`Toolchain::find`] returns, on a line of its own. A script that needs a tool
/// asks here and joins the tool name to the answer, so that it names no release
/// itself.
pub(crate) fn print_root(llvm_root: Option<&Path>) -> Result<(), String> {
    println!("{}", Toolchain::find(llvm_root)?.root().display());
    Ok(())
}

/// The `bin` folder of the LLVM and MLIR toolchain.
pub(crate) struct Toolchain {
    bin: PathBuf,
}

impl Toolchain {
    /// `find` locates the toolchain as `tools/mlir/env.ps1` does: the folder the
    /// `--llvm-root` option names, else the newest release of [`RELEASE_LIST`] that
    /// the home folder of the system holds a toolchain in. See [`llvm_root`].
    pub(crate) fn find(named: Option<&Path>) -> Result<Toolchain, String> {
        let releases = accepted_releases()?;
        let names: Vec<&str> = releases.iter().map(String::as_str).collect();
        let home = std::env::home_dir();
        let root = llvm_root(home.as_deref(), &names, named)?;
        Ok(Toolchain {
            bin: root.join("bin"),
        })
    }

    /// `root` returns the folder of the toolchain, which is the folder that holds
    /// its `bin` folder.
    pub(crate) fn root(&self) -> &Path {
        self.bin
            .parent()
            .expect("the bin folder sits in the toolchain folder")
    }

    /// `path` returns the path of the tool `name` in the toolchain.
    pub(crate) fn path(&self, name: &str) -> PathBuf {
        exe_path(&self.bin, name)
    }

    /// `run` runs the tool `name` with `args`, writes `stdin` to its input, and
    /// returns its output with LF line endings. It fails when the tool exits
    /// with an error, and the error holds what the tool wrote to stderr.
    pub(crate) fn run(&self, name: &str, args: &[&str], stdin: &[u8]) -> Result<String, String> {
        run_command(&self.path(name), args, stdin, None)
    }
}

/// The folder that holds the versioned CUDA toolkit folders on this machine.
const CUDA_ROOT: &str = "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA";

/// The `bin` folder of a CUDA toolkit that holds the two tools of the GPU route.
/// It is the GPU counterpart of [`Toolchain`]: the LLVM tools come from one
/// folder and the CUDA tools from another, and a machine may hold neither.
pub(crate) struct Cuda {
    bin: PathBuf,
}

impl Cuda {
    /// `find` returns the CUDA toolkit of a run: the folder that the `--cuda-home`
    /// option names when it names one, else the newest toolkit that the machine
    /// holds, or `None` for a machine that holds none. The GPU route needs
    /// `ptxas` and `cuobjdump` alone: no nvcc and no CUDA runtime take part in a
    /// kernel this project builds (see `docs/research-cuda-route.md`).
    ///
    /// The folder of the option arrives as an argument rather than as a read of the
    /// environment, so a test hands it over directly. An empty value names no
    /// folder, as in `tools/mlir/env.ps1`. A named folder wins over the search and
    /// is trusted no further than its tools: a folder that holds neither of them,
    /// or only one, leaves the run with no toolkit, which is a warning and never
    /// an error (`crate::gpu`).
    pub(crate) fn find(named: Option<&Path>) -> Option<Cuda> {
        match named.filter(|root| !root.as_os_str().is_empty()) {
            Some(root) => {
                let cuda = Cuda::of_folder(root);
                cuda.holds_all().then_some(cuda)
            }
            None => newest_of(&candidates()),
        }
    }

    /// `of_folder` returns the toolkit of the folder `root`, whether or not that
    /// folder holds the two tools of [`CUDA_TOOLS`].
    fn of_folder(root: &Path) -> Cuda {
        Cuda {
            bin: root.join("bin"),
        }
    }

    /// `path` returns the path of the tool `name` in the toolkit.
    pub(crate) fn path(&self, name: &str) -> PathBuf {
        exe_path(&self.bin, name)
    }

    /// `holds` tells whether the toolkit holds the tool `name`.
    fn holds(&self, name: &str) -> bool {
        self.path(name).is_file()
    }

    /// `holds_all` tells whether the toolkit holds every tool of [`CUDA_TOOLS`], which is
    /// the one test that makes a folder the toolkit of a run.
    fn holds_all(&self) -> bool {
        CUDA_TOOLS.iter().all(|tool| self.holds(tool))
    }

    /// `run` runs the tool `name` of the toolkit, as [`Toolchain::run`] does.
    pub(crate) fn run(&self, name: &str, args: &[&str], stdin: &[u8]) -> Result<String, String> {
        run_command(&self.path(name), args, stdin, None)
    }
}

/// `candidates` returns the toolkit folders the search tries: `CUDA_PATH`, which
/// NVIDIA's installer sets, and every folder of [`CUDA_ROOT`], newest version first.
/// The toolkit `CUDA_PATH` names is the one Visual Studio builds against, which can
/// hold no `ptxas`, so no candidate is trusted until [`newest_of`] has read its
/// tools.
fn candidates() -> Vec<PathBuf> {
    let mut candidates: Vec<PathBuf> = std::env::var_os("CUDA_PATH")
        .map(|root| vec![PathBuf::from(root)])
        .unwrap_or_default();
    if let Ok(entries) = std::fs::read_dir(CUDA_ROOT) {
        candidates.extend(entries.flatten().map(|entry| entry.path()));
    }
    candidates.sort_by_key(|root| std::cmp::Reverse(cuda_version(root)));
    candidates
}

/// `cuda_version` returns the numbers in the name of the toolkit folder `root`, such as 12
/// and 9 for `v12.9`, or no number for a folder without a version. The numbers order two
/// versions, and the text of the names does not: `v9.2` sorts behind `v12.9` as text.
fn cuda_version(root: &Path) -> Vec<u32> {
    let name = root.file_name().unwrap_or_default().to_string_lossy();
    name.split(|c: char| !c.is_ascii_digit())
        .filter_map(|number| number.parse().ok())
        .collect()
}

/// `newest_of` returns the first folder of `candidates` whose `bin` folder holds
/// every tool of [`CUDA_TOOLS`], and `None` when none of them does.
fn newest_of(candidates: &[PathBuf]) -> Option<Cuda> {
    candidates
        .iter()
        .map(|root| Cuda::of_folder(root))
        .find(Cuda::holds_all)
}

/// `cargo` returns the cargo program of the run, which cargo names for the programs that
/// cargo starts.
pub(crate) fn cargo() -> PathBuf {
    std::env::var_os("CARGO").map_or_else(|| PathBuf::from("cargo"), PathBuf::from)
}

/// `run_cargo` runs `cargo <subcommand> <args>` in `root`, with the output of cargo on the
/// terminal. Cargo writes into [`crate::target_dir`], also when the configuration of cargo
/// names another folder. An error names `subcommand` alone, because `args` can hold the token
/// of an upload.
pub(crate) fn run_cargo(root: &Path, subcommand: &str, args: &[&str]) -> Result<(), String> {
    let status = Command::new(cargo())
        .arg(subcommand)
        .args(args)
        .current_dir(root)
        .env("CARGO_TARGET_DIR", crate::target_dir(root))
        .status()
        .map_err(|e| format!("cargo does not start: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("cargo {subcommand} failed: {status}"))
    }
}

/// `run_command` runs `program` with `args` in `dir`, or in the current folder
/// when `dir` is `None`. See [`Toolchain::run`].
pub(crate) fn run_command(
    program: &Path,
    args: &[&str],
    stdin: &[u8],
    dir: Option<&Path>,
) -> Result<String, String> {
    let name = program.display();
    let mut command = Command::new(program);
    command
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(dir) = dir {
        command.current_dir(dir);
    }
    let mut child = command
        .spawn()
        .map_err(|e| format!("{name} does not start: {e}"))?;
    let mut input = child.stdin.take().expect("stdin is piped");
    // A separate thread writes the input, so a tool that writes a large output
    // before it reads all its input cannot block on a full pipe.
    let output = std::thread::scope(|scope| {
        scope.spawn(move || input.write_all(stdin));
        child.wait_with_output()
    })
    .map_err(|e| format!("{name} does not finish: {e}"))?;
    if !output.status.success() {
        // Some tools, such as CMake and Ninja, print their errors to stdout,
        // so the message holds the end of both streams.
        let stdout = String::from_utf8_lossy(&output.stdout);
        let lines: Vec<&str> = stdout.lines().collect();
        let tail = lines[lines.len().saturating_sub(40)..].join("\n");
        // The exit status is the only reason a tool gives when the tool crashes
        // without a word on either stream.
        return Err(format!(
            "{name} {} failed with {}.{}\n{tail}\n{}",
            args.join(" "),
            output.status,
            save_input(program, stdin),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let text = String::from_utf8(output.stdout).map_err(|_| format!("{name} wrote non-UTF-8"))?;
    // Only a Windows build of a tool writes "\r\n": the check skips a copy of
    // every text that holds no carriage return.
    if text.contains('\r') {
        Ok(text.replace("\r\n", "\n"))
    } else {
        Ok(text)
    }
}

/// The folder in the cargo target folder that holds the input of a tool that
/// failed, beside the `lower` folder of `cargo xtask lower`.
const FAILING_DIR: &str = "failing";

/// `save_input` writes the input of a failed tool into [`FAILING_DIR`], under
/// the name of the tool and of the function that input holds, and returns the
/// sentence that says where it is. A crash of `llc`, and a verifier error too,
/// can then be reproduced by hand instead of by a run of `cargo xtask gen` that
/// takes half an hour to reach it again. When the write fails the sentence says
/// that, because the error of the tool is the one that matters.
fn save_input(program: &Path, stdin: &[u8]) -> String {
    let Some(tool) = program.file_stem().and_then(|stem| stem.to_str()) else {
        return String::new();
    };
    let name = named_function(stdin).unwrap_or_else(|| "input".to_string());
    // The extension of the tool's own language, so an editor highlights it.
    let extension = if tool == "llc" { "ll" } else { "mlir" };
    let path = crate::target_dir(&crate::repository_root())
        .join(FAILING_DIR)
        .join(format!("{tool}-{name}.{extension}"));
    match crate::files::write_file(stdin, &path) {
        Ok(()) => format!(" The input is in {}.", crate::shown(&path)),
        Err(e) => format!(" The input could not be saved: {e}."),
    }
}

/// `named_function` returns the first function name of a tool's input, which is
/// the function of the listing or of the stage file, or `None` when the input
/// holds none.
fn named_function(stdin: &[u8]) -> Option<String> {
    let text = String::from_utf8_lossy(stdin);
    let (_, name) = text.split_once('@')?;
    let kept: String = name
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    (!kept.is_empty()).then_some(kept)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::temp_folder;

    /// `tools/mlir/env.ps1` counts a release as installed on the same tools as
    /// [`TOOLS`], so the PowerShell route and the cargo route take the same folder.
    #[test]
    fn the_powershell_route_asks_for_the_same_tools_as_the_cargo_route() {
        let script = include_str!("../../tools/mlir/env.ps1");
        let listed = TOOLS.map(|tool| format!("'{tool}'")).join(", ");
        assert!(
            script.contains(&format!("$SortnetTools = {listed}")),
            "env.ps1 must name the tools {listed} in $SortnetTools"
        );
    }

    /// The newer and the older release of the list one test hands the finder. A
    /// list of two makes the order of the list the thing under test.
    const NEWER: &str = "23.2.0";
    const OLDER: &str = "23.1.6";

    /// The release of a folder that no list holds, which a finder that looked at
    /// the disk instead of at the list would take.
    const UNLISTED: &str = "23.9.9";

    /// The start of the name of the temporary folder that stands for the home folder in
    /// one test. [`install`] makes the folder.
    const HOME_FOLDER: &str = "sortnet-toolchain-test";

    /// `install` puts the toolchain of `release` into `home`, as an executable
    /// file for every name of `tools`. An empty `tools` leaves the folder of the
    /// release standing with no tool in it.
    fn install(home: &Path, release: &str, tools: &[&str]) {
        let bin = home.join(format!("{FOLDER_PREFIX}{release}")).join("bin");
        std::fs::create_dir_all(&bin)
            .unwrap_or_else(|e| panic!("{} is not creatable: {e}", bin.display()));
        for tool in tools {
            let exe = bin.join(format!("{tool}{}", std::env::consts::EXE_SUFFIX));
            std::fs::write(&exe, b"")
                .unwrap_or_else(|e| panic!("{} is not writable: {e}", exe.display()));
        }
    }

    /// `root_in` returns what the finder makes of a home folder, a list and the
    /// folder of the `--llvm-root` option, and fails the test when the finder finds
    /// no accepted release.
    fn root_in(home: &Path, accepted: &[&str], named: Option<&Path>) -> PathBuf {
        llvm_root(Some(home), accepted, named)
            .unwrap_or_else(|e| panic!("the finder found no toolchain: {e}"))
    }

    /// The two installed releases of the list are one run's candidates, and the
    /// list, not the disk, decides which of them the run gets.
    #[test]
    fn the_newest_release_of_the_list_wins_when_two_are_installed() {
        let home = temp_folder(HOME_FOLDER, "newest-wins");
        install(&home, NEWER, &TOOLS);
        install(&home, OLDER, &TOOLS);
        let root = root_in(&home, &[NEWER, OLDER], None);
        assert_eq!(root, home.join(format!("{FOLDER_PREFIX}{NEWER}")));
    }

    /// A folder of a release the project never ran on stays out of the run,
    /// however new it is and however complete it is.
    #[test]
    fn a_folder_of_a_release_that_is_not_on_the_list_is_never_taken() {
        let home = temp_folder(HOME_FOLDER, "unlisted");
        install(&home, UNLISTED, &TOOLS);
        install(&home, OLDER, &TOOLS);
        let root = root_in(&home, &[OLDER], None);
        assert_eq!(
            root,
            home.join(format!("{FOLDER_PREFIX}{OLDER}")),
            "the finder took a folder of a release no list holds"
        );
    }

    /// The finder walks the list in its own order, so a missing newest release
    /// reaches the next one instead of failing the run.
    #[test]
    fn a_listed_release_that_is_not_installed_falls_to_the_next_one() {
        let home = temp_folder(HOME_FOLDER, "next-of-list");
        install(&home, OLDER, &TOOLS);
        let root = root_in(&home, &[NEWER, OLDER], None);
        assert_eq!(root, home.join(format!("{FOLDER_PREFIX}{OLDER}")));
    }

    /// The folder of the `--llvm-root` option decides on its own, whatever the list
    /// and whatever else the home folder holds.
    #[test]
    fn the_folder_the_llvm_root_option_names_wins_over_every_folder() {
        let home = temp_folder(HOME_FOLDER, "option-wins");
        install(&home, NEWER, &TOOLS);
        install(&home, OLDER, &TOOLS);
        install(&home, UNLISTED, &TOOLS);
        let named = home.join(format!("{FOLDER_PREFIX}{UNLISTED}"));
        let root = root_in(&home, &[NEWER, OLDER], Some(&named));
        assert_eq!(root, named);
    }

    /// An empty `--llvm-root` value names no folder, so the list still decides.
    /// `tools/mlir/env.ps1` reads its parameter the same way.
    #[test]
    fn an_empty_llvm_root_option_value_names_no_folder() {
        let home = temp_folder(HOME_FOLDER, "option-empty");
        install(&home, OLDER, &TOOLS);
        let root = root_in(&home, &[NEWER, OLDER], Some(Path::new("")));
        assert_eq!(root, home.join(format!("{FOLDER_PREFIX}{OLDER}")));
    }

    /// A release whose `bin` folder holds one tool and not the rest is not a
    /// toolchain: the run gets the next release of the list, and a run that names
    /// that folder with `--llvm-root` fails with a message that names the option.
    #[test]
    fn a_folder_without_every_tool_is_not_an_installed_release() {
        let home = temp_folder(HOME_FOLDER, "partial");
        install(&home, NEWER, &["mlir-opt"]);
        install(&home, OLDER, &TOOLS);
        let root = root_in(&home, &[NEWER, OLDER], None);
        assert_eq!(
            root,
            home.join(format!("{FOLDER_PREFIX}{OLDER}")),
            "the finder took a release that holds no llc, no FileCheck and no clang-format"
        );
        let partial = home.join(format!("{FOLDER_PREFIX}{NEWER}"));
        let message = llvm_root(Some(&home), &[NEWER, OLDER], Some(&partial))
            .expect_err("a folder of one tool is no toolchain");
        assert!(
            message.contains("--llvm-root") && message.contains(&partial.display().to_string()),
            "the message names neither the option nor the folder: {message}"
        );
    }

    /// The message of a run that finds nothing says which folders it looked in,
    /// which option can name another one, and which document explains the rest. It
    /// offers no folder that the list holds no place for.
    #[test]
    fn no_installed_release_reports_the_folders_the_finder_looked_for() {
        let home = temp_folder(HOME_FOLDER, "nothing");
        install(&home, UNLISTED, &TOOLS);
        let message = llvm_root(Some(&home), &[NEWER, OLDER], None)
            .expect_err("no release of the list is installed");
        for release in [NEWER, OLDER] {
            assert!(
                message.contains(&format!("{FOLDER_PREFIX}{release}")),
                "the message names no {release}: {message}"
            );
        }
        assert!(
            message.contains(&home.display().to_string()),
            "the message names no home folder: {message}"
        );
        assert!(
            message.contains("--llvm-root"),
            "the message names no option: {message}"
        );
        assert!(
            message.contains(DOC),
            "the message names no document: {message}"
        );
        assert!(
            !message.contains(&format!("{FOLDER_PREFIX}{UNLISTED}")),
            "the message offers a folder of a release no list holds: {message}"
        );
    }

    /// Without a home folder there is nothing to look in, and the message names the
    /// home folder and the option that replaces the search.
    #[test]
    fn no_home_folder_names_the_home_folder_and_the_root_option() {
        let message = llvm_root(None, &[OLDER], None).expect_err("there is no home folder");
        assert!(
            message.contains("home folder") && message.contains("--llvm-root"),
            "the message names neither the home folder nor the option: {message}"
        );
    }

    /// The finder searches the home folder of the system, which is an absolute folder
    /// of its own, so the release folders it joins to it are folders a run looks in
    /// rather than names it makes up.
    #[test]
    fn the_home_folder_a_run_searches_is_an_absolute_folder() {
        let home = std::env::home_dir().expect("the system names a home folder");
        assert!(
            home.is_absolute(),
            "{} is not an absolute folder",
            home.display()
        );
    }

    /// The start of the name of the temporary folder that stands for one CUDA toolkit
    /// folder of a test. [`toolkit`] makes the folder.
    const CUDA_FOLDER: &str = "sortnet-cuda-test";

    /// `toolkit` puts an executable file of every name of `tools` into the `bin`
    /// folder of the CUDA toolkit folder `folder`. An empty `tools` leaves the `bin`
    /// folder standing with no tool in it.
    fn toolkit(folder: &Path, tools: &[&str]) -> PathBuf {
        let bin = folder.join("bin");
        std::fs::create_dir_all(&bin)
            .unwrap_or_else(|e| panic!("{} is not creatable: {e}", bin.display()));
        for tool in tools {
            let exe = bin.join(format!("{tool}{}", std::env::consts::EXE_SUFFIX));
            std::fs::write(&exe, b"")
                .unwrap_or_else(|e| panic!("{} is not writable: {e}", exe.display()));
        }
        folder.to_path_buf()
    }

    /// The folder of the `--cuda-home` option is the toolkit of the run once its
    /// `bin` folder holds both tools, whatever else the machine holds.
    #[test]
    fn the_folder_the_cuda_home_option_names_is_the_toolkit_of_the_run() {
        let named = toolkit(&temp_folder(CUDA_FOLDER, "named"), &CUDA_TOOLS);
        let cuda = Cuda::find(Some(&named)).expect("the named folder holds both tools");
        assert_eq!(cuda.bin, named.join("bin"));
        assert!(cuda.holds_all(), "the toolkit of the run holds both tools");
    }

    /// The folder the `--cuda-home` option names wins over the search and is trusted
    /// no further than its own tools, so a folder of one tool or of none leaves the
    /// run with no toolkit even on a machine that holds one.
    #[test]
    fn a_named_folder_without_both_tools_leaves_the_run_with_no_toolkit() {
        let empty = toolkit(&temp_folder(CUDA_FOLDER, "named-none"), &[]);
        assert!(
            Cuda::find(Some(&empty)).is_none(),
            "a folder of no tool is no toolkit"
        );
        let one_tool = toolkit(&temp_folder(CUDA_FOLDER, "named-one"), &["ptxas"]);
        assert!(
            Cuda::find(Some(&one_tool)).is_none(),
            "a folder of one tool is no toolkit"
        );
    }

    /// An empty `--cuda-home` value names no folder, so the search still decides.
    /// `tools/mlir/env.ps1` reads its parameter the same way.
    #[test]
    fn an_empty_cuda_home_option_value_names_no_folder() {
        let found = |named: Option<&Path>| Cuda::find(named).map(|cuda| cuda.bin);
        assert_eq!(
            found(Some(Path::new(""))),
            found(None),
            "an empty value of the option changed the toolkit the search found"
        );
    }

    /// The search trusts a candidate folder only once its `bin` folder holds both
    /// tools, so a folder of one tool, such as the one `CUDA_PATH` names, falls to
    /// the next candidate.
    #[test]
    fn a_candidate_folder_that_holds_one_tool_falls_to_the_next_folder() {
        let partial = toolkit(&temp_folder(CUDA_FOLDER, "candidate-partial"), &["ptxas"]);
        let complete = toolkit(&temp_folder(CUDA_FOLDER, "candidate-complete"), &CUDA_TOOLS);
        let expected = complete.join("bin");
        let found = newest_of(&[partial, complete]).expect("the second candidate holds both");
        assert_eq!(found.bin, expected);
    }

    /// The numbers of a toolkit folder order the versions, also where the major versions have
    /// a different count of digits, and a folder without a version stands behind every version.
    #[test]
    fn the_numbers_of_a_toolkit_folder_order_the_versions() {
        let version = |name: &str| cuda_version(&Path::new("CUDA").join(name));
        assert_eq!(version("v12.9"), [12, 9]);
        assert!(version("v12.9") > version("v9.2"));
        assert!(version("v12.10") > version("v12.9"));
        assert!(version("v9.2") > version("cuda"));
    }

    /// `version` returns the three numbers of a release name, so a test compares
    /// two releases by their values and not by the order of their digits in the
    /// text, where `23.10.0` sits below `23.9.0`.
    fn version(release: &str) -> [u32; 3] {
        let fields: Vec<&str> = release.split('.').collect();
        assert_eq!(
            fields.len(),
            3,
            "{release} is not a release of major, minor and patch"
        );
        let mut numbers = [0u32; 3];
        for (number, field) in numbers.iter_mut().zip(&fields) {
            *number = field
                .parse()
                .unwrap_or_else(|e| panic!("{release} holds no number: {e}"));
        }
        numbers
    }

    /// The root of a toolchain is the folder above its `bin` folder, which is the
    /// folder a script joins its tool names to.
    #[test]
    fn the_root_of_a_toolchain_is_the_folder_above_its_bin_folder() {
        let root = Path::new("home").join("LLVM-1.2.3");
        let toolchain = Toolchain {
            bin: root.join("bin"),
        };
        assert_eq!(toolchain.root(), root);
    }

    /// The finder takes the first release of the list that the machine holds, so
    /// a line added below an older release would never be reached.
    #[test]
    fn the_list_of_accepted_releases_is_newest_first() {
        let releases = accepted_releases().expect("the release list of the project is readable");
        assert!(
            !releases.is_empty(),
            "{RELEASE_LIST} names no release, so no run finds a toolchain"
        );
        for pair in releases.windows(2) {
            assert!(
                version(&pair[0]) > version(&pair[1]),
                "{} sits above {} in {RELEASE_LIST}, which is newest first",
                pair[0],
                pair[1]
            );
        }
    }

    /// The file that names the releases holds one on a line, and a blank line or a
    /// line of comments names none, because both routes to the tools read those lines
    /// and have to reach the same releases in the same order
    /// (rule 9 of `docs/design-rules.md`).
    #[test]
    fn the_release_reader_drops_blanks_and_comments_and_keeps_the_order() {
        let text = "# the releases this project has run on\n\n23.2.0\n   \n23.1.6\n  # 22.1.0\n";
        assert_eq!(releases_of(text), ["23.2.0", "23.1.6"]);
    }
}
