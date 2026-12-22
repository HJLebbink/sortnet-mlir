//! `cargo xtask` runs the steps that a plain `cargo build` cannot. The commands
//! generate the sort functions and check the functions, test and time the
//! functions, lower one experiment, build the network files that the steps read,
//! and package the crate for crates.io (design decisions D7 and D8). The first
//! four steps need the LLVM toolchain.
//! `network`, `fetch` and `archive` need none, and sit here so that one command
//! line reaches everything the project builds.
//!
//! `clap` parses the command line and renders `--help` and every error in
//! color. The command list lives in [`cli`], and the flags of each command live
//! in that command's own module. Run `cargo xtask --help` for the commands, and
//! `cargo xtask <command> --help` for the flags of one.

mod archive;
mod bench;
mod bindings;
mod build_script;
mod cache;
mod catalog;
mod cli;
mod cost;
mod counts;
mod dialect;
mod dynamic;
mod files;
#[cfg(test)]
mod fixtures;
mod generation;
mod gpu;
mod ktop;
mod listing;
mod lower;
#[cfg(test)]
mod manual;
mod masks;
mod mca;
mod network;
mod package;
mod progress;
mod release;
mod search;
mod select;
mod test_mlir;
mod threads;
mod toolchain;
mod trips;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{CommandFactory, Parser};

use crate::cli::{Cli, Command};

fn main() -> ExitCode {
    // A bare `cargo xtask` is not an error: print the commands and succeed.
    // clap already handles `--help`, `-h`, `help` and every parse error, in
    // color, so only the case without a subcommand needs care.
    if std::env::args_os().nth(1).is_none() {
        let _ = Cli::command().print_help();
        println!();
        return ExitCode::SUCCESS;
    }
    let root = repository_root();
    let result = match Cli::parse().command {
        Command::Gen(args) => generation::write(&root, &args),
        Command::Fetch => archive::fetch(&root),
        Command::Archive => archive::pack(&root),
        Command::Search(args) => search::run(&root, &args),
        Command::TestMlir(args) => test_mlir::run(&root, &args),
        Command::Toolchain(args) => toolchain::print_root(args.llvm_root.as_deref()),
        Command::Bench(args) => bench::run(&root, &args),
        Command::Lower(args) => lower::run(&root, &args),
        Command::Network(command) => network::run(&root, command),
        Command::Package(args) => package::run(&root, &args),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            report(&message);
            ExitCode::FAILURE
        }
    }
}

/// `report` writes an error on stderr behind a red label. `anstream` keeps the
/// color for a terminal and leaves a plain line for a pipe or a file.
fn report(message: &str) {
    use anstream::eprintln;
    use sortnet_cli::ERROR;
    eprintln!("{ERROR}cargo xtask:{ERROR:#} {message}");
}

pub(crate) fn repository_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask sits in the repository root")
        .to_path_buf()
}

/// `shown` returns a path relative to the repository root with `/` between the
/// parts of the path, as the documentation writes paths.
pub(crate) fn shown(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

/// `target_dir` returns the folder cargo writes build output to, which the
/// environment names for a build run through `cargo xtask`. A relative
/// `CARGO_TARGET_DIR` counts from the folder the run started in, because that is
/// where cargo stood when cargo read the variable: cargo builds into
/// `<current folder>/<relative name>`, and a program that the run launches from a
/// different folder, such as a PowerShell started in the repository root, would
/// else look for the build in a folder cargo never wrote.
pub(crate) fn target_dir(root: &Path) -> PathBuf {
    match std::env::var_os("CARGO_TARGET_DIR") {
        Some(dir) => {
            let dir = PathBuf::from(dir);
            if dir.is_absolute() {
                dir
            } else {
                std::env::current_dir()
                    .unwrap_or_else(|_| root.to_path_buf())
                    .join(dir)
            }
        }
        None => root.join("target"),
    }
}

/// The file name that means standard input. The commands that read a network file
/// accept the name `-`, and read standard input when given no file, so a command
/// that prints to stdout can feed the next command:
/// `cargo xtask network matrix data/sort-004.txt -l 4 | cargo xtask lower -e u32`.
pub(crate) const STDIN_NAME: &str = "-";

/// `input_path` returns the file a command should read: the file the arguments
/// name, or [`STDIN_NAME`] when the arguments name none.
pub(crate) fn input_path(file: Option<PathBuf>) -> PathBuf {
    file.unwrap_or_else(|| PathBuf::from(STDIN_NAME))
}

/// `read_input` returns the text of the file at `path`, or the text piped in
/// on standard input when `path` is [`STDIN_NAME`].
pub(crate) fn read_input(path: &Path) -> Result<String, String> {
    if path.as_os_str() == STDIN_NAME {
        let mut text = String::new();
        std::io::Read::read_to_string(&mut std::io::stdin(), &mut text)
            .map_err(|e| format!("standard input: {e}"))?;
        return Ok(text);
    }
    files::read_file(path)
}
