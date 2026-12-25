//! The `cargo xtask` command line, in `clap`. clap owns the parsing and the
//! rendering of `--help` and of errors, and colors the output when the terminal
//! asks for color and the `NO_COLOR` convention allows color.
//!
//! The command list lives in [`Command`] below. The arguments of each
//! subcommand live in the module of the subcommand, beside the code that runs the
//! subcommand, so a command and the flags of the command change in one file.

use std::path::PathBuf;

use clap::{Parser, Subcommand};

use crate::{bench, generation, lower, network, package, search};

/// `Cli` is the whole command line. `cargo xtask` is an alias for
/// `cargo run --package xtask --` (`.cargo/config.toml`), so everything after
/// the alias reaches the parser.
#[derive(Parser)]
#[command(
    name = "cargo-xtask",
    bin_name = "cargo xtask",
    version,
    about = "the steps a plain cargo build cannot run: generate, test, time, lower, build networks, package",
    styles = sortnet_cli::styles()
)]
pub(crate) struct Cli {
    #[command(subcommand)]
    pub(crate) command: Command,
}

/// The subcommands. The line after each name is what `cargo xtask --help`
/// prints for the subcommand, and the full text of the subcommand is what
/// `cargo xtask <command> --help` prints.
#[derive(Subcommand)]
pub(crate) enum Command {
    /// Generate the MLIR, LLVM IR and assembly files
    ///
    /// Writes the stages of every sort function under `generated/`, from the
    /// `sortnet` op through the LLVM IR to the assembly, together with the
    /// tables `instruction-counts.md` and `selection.md`. Where a function has
    /// more than one candidate network, keep the candidate of the one ranking of
    /// design decision D22: a timing that `cargo xtask search` left in a search
    /// file, then the fewest memory trips, then the fewest cycles that `llvm-mca`
    /// models. The run times nothing.
    Gen(generation::Args),
    /// Download the generated files, without the LLVM toolchain
    ///
    /// Puts the published files in `generated/`, so that `cargo build` and
    /// `cargo test --workspace` need no LLVM toolchain. The digest in
    /// `tools/generated-files.txt` names the files, and the command checks the
    /// digest before the command replaces `generated/`. Run the command again after
    /// a `git pull`: a folder that already holds the published files stays.
    Fetch,
    /// Pack the generated files for `cargo xtask fetch`
    ///
    /// Writes the archive of the published files into `generated-files` in the cargo target
    /// folder and the digest into `tools/generated-files.txt`, and prints the command
    /// that uploads the archive. Commit the digest file with the change that altered
    /// the generated files.
    Archive,
    /// Time the candidate networks and write the search file of the processor
    ///
    /// Lowers every candidate network of every function through the same stages and
    /// the same cache as `gen` and times the candidates with the program
    /// `crates/tools/sortnet-select`, which assembles the candidates of a function
    /// under one name each and calls the candidates in the throughput mode of the
    /// benchmark (design decision D22). The winners go to `search/<processor>.csv`,
    /// which `cargo xtask gen` reads. A pair of a function and a CPU feature set
    /// whose timing still matches the candidate listings of the pair is not timed
    /// again; `--all` times every pair, and `--filter` narrows the run to the
    /// functions whose symbol matches a regular expression.
    Search(search::Args),
    /// Run the MLIR tests with FileCheck
    TestMlir(LlvmRoot),
    /// Print the folder of the LLVM and MLIR toolchain that a run uses
    ///
    /// Prints the folder that `gen` takes the tools from: the folder
    /// `--llvm-root` names, else the newest accepted release in the home folder (see
    /// `docs/development.md`). A script that needs a tool asks here instead of
    /// naming a release.
    Toolchain(LlvmRoot),
    /// Run the benchmarks and store their results
    Bench(bench::Args),
    /// Lower any network file and write the listings of the file
    ///
    /// Lowers a network of any kind through the same stages as `gen`, for
    /// experiments such as comparing two layouts. The stages and the listings
    /// go to a folder, and the run prints the instruction counts at every CPU
    /// feature set.
    Lower(lower::Args),
    /// Build and transform network files
    ///
    /// Builds a composed or matrix network, a Batcher merge or a selection
    /// network, and writes the network as a file in the format of `data/`, ready for
    /// `cargo xtask lower`. The constructions live in the network library, which is
    /// also what `gen` builds the sort functions from. The command needs no LLVM
    /// toolchain. Without `-o` a command prints the network, and the name
    /// `-` for a file argument reads standard input, so one command can pipe
    /// into the next.
    #[command(subcommand)]
    Network(network::Command),
    /// Build the sortnet-mlir package for crates.io
    Package(package::Args),
}

/// `LlvmRoot` is the `--llvm-root` option, which every command that runs a tool of
/// the LLVM and MLIR toolchain takes. One definition serves every command, so the
/// flag, the value name of the flag and the help text of the flag cannot drift from
/// one command to another.
#[derive(clap::Args, Default)]
pub(crate) struct LlvmRoot {
    /// The folder of the toolchain to run, such as the `LLVM-<release>` folder of the
    /// home folder. The `bin` folder of the toolchain needs every tool the command
    /// runs. Without the option, the newest accepted release of
    /// `tools/mlir/llvm-releases.txt` is used, as `docs/development.md` says.
    #[arg(long, value_name = "FOLDER")]
    pub(crate) llvm_root: Option<PathBuf>,
}

/// `CudaHome` is the `--cuda-home` option, which every command that locates a CUDA
/// toolkit takes. One definition serves every command, so the flag, the value name
/// of the flag and the help text of the flag cannot drift from one command to
/// another.
#[derive(clap::Args, Default)]
pub(crate) struct CudaHome {
    /// The folder of the CUDA toolkit whose two tools report what a kernel costs,
    /// such as `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4`. The
    /// `bin` folder of the toolkit needs `ptxas` and `cuobjdump`. Without the
    /// option, the newest toolkit the machine holds is looked for, and a machine
    /// that holds none still gets every PTX file, with a warning in place of the
    /// table of kernel counts.
    #[arg(long, value_name = "FOLDER")]
    pub(crate) cuda_home: Option<PathBuf>,
}
