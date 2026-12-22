//! `cargo xtask network` builds and transforms network files. Each command reads
//! files in the format of `data/README.md` and writes one back, except `draw`, which writes an SVG image. A result that promises
//! nothing gets the header `# Network for`; `matrix` proves its network as it
//! builds it and gets the header `# Sorting network for`, and `select` gets
//! `# Selection network for`. The result goes to stdout, or to the file that
//! `--out` names.
//!
//! A command that reads one network file takes it as its first argument. Given
//! no argument, or the name `-`, it reads the network from standard input, so
//! one command can pipe its result into the next.
//!
//! ```text
//! cargo xtask network parallel [FILE] --copies N --layout blocks|interleaved [--out FILE]
//! cargo xtask network merge-split [FILE] --merge MERGE_FILE [--out FILE]
//! cargo xtask network serial FILE FILE... [--out FILE]
//! cargo xtask network matrix [FILE] --lanes L [--out FILE]
//! cargo xtask network batcher --left L --right R [--out FILE]
//! cargo xtask network select --registers R --lanes L --top T [--out FILE]
//! cargo xtask network fewer-masks [FILE] [--out FILE]
//! cargo xtask network draw [FILE] [--lanes L] [--out FILE]
//! ```
//!
//! - `parallel` places `N` copies of the network side by side
//!   (`Network::parallel`). With `blocks`, copy `k` takes the positions from
//!   `k * n` on; with `interleaved`, it takes every `N`-th position from `k`
//!   on.
//! - `merge-split` turns every input of a network into a block, and every
//!   compare into the merge network in `MERGE_FILE` on two blocks
//!   (`Network::merge_split`). When the network sorts, the result sorts every
//!   input whose blocks are each sorted already.
//! - `serial` runs the networks one after another, on the same inputs
//!   (`Network::serial`). The layer counts add up.
//! - `matrix` builds a sorting network for R registers x L lanes, where R is
//!   the input count of the sorting network in `FILE` (`SortingNetwork::matrix`).
//!   That network sorts the columns, then bitonic merges join the lanes, as in
//!   x86-simd-sort. Every merge round is proved on the groups it joins before
//!   the network takes it, which is what lets the result be written as a sorting
//!   network of any size. The catalog of `gen` builds its wide functions the same
//!   way (design decision D1), so a file from this command can be lowered with
//!   `cargo xtask lower` and compared with the function of the library.
//! - `batcher` builds the merge network of a sorted part of `L` inputs and a
//!   sorted part of `R` inputs after it (`MergeNetwork::batcher`, Batcher's
//!   odd-even merge). Any two sizes work, and the network is proved before the
//!   command writes it.
//! - `select` builds a network that moves the `T` largest values of `R` registers
//!   of `L` lanes onto its output channels, in any order, and leaves the other
//!   values wherever the compares put them (`SortingNetwork::selection`). The
//!   values of one register fill its `L` lanes, and the largest values come out
//!   in the `T` highest lanes of the last register. The network that sorts one
//!   group of `T` positions comes from `data/sort-00T.txt`.
//! - `fewer-masks` keeps the layers and the depth of a sorting network and gives
//!   its layers as few different select masks as it can, by adding compares that
//!   never swap (`masks::share_masks`). A layer of a network at AVX-512 writes one
//!   mask register, which is one operation on the busiest port, and a compare
//!   inside a layer costs nothing beyond the shuffle that layer already does, so
//!   fewer masks means a quicker call. The command prints what the masks of the
//!   network cost to standard error, because the network itself goes to standard
//!   output.
//! - `draw` writes a network as an SVG image: one wire per input, two circles
//!   joined by a line per compare, one column per layer of the file, and a gray
//!   background behind every odd layer (`sortnet_draw::draw_layers`). With
//!   `--lanes L`, each register of `L` lanes, as `matrix` numbers them, gets a
//!   colored band and its number at the left.
//!
//! None of these commands runs a tool of the LLVM toolchain.

use std::num::NonZeroU16;
use std::path::{Path, PathBuf};

use clap::{Args, Subcommand, ValueEnum};
use sortnet_draw::Wires;
use sortnet_network::Layout;
use sortnet_network::MergeNetwork;
use sortnet_network::data::{self, DataFile, DataNetwork};

/// The commands of `cargo xtask network`. Each one calls a construction of the
/// network library, which is the same library `cargo xtask gen` builds the sort
/// functions from.
#[derive(Subcommand)]
pub(crate) enum Command {
    /// Place N copies of a network side by side
    Parallel(Parallel),
    /// Turn every compare of a network into a merge of two sorted blocks
    MergeSplit(MergeSplit),
    /// Run networks one after another on the same inputs
    Serial(Serial),
    /// Build the matrix network of R registers of L lanes (design decision D1)
    Matrix(Matrix),
    /// Build Batcher's odd-even merge of two sorted parts
    Batcher(Batcher),
    /// Move the T largest values of R registers of L lanes onto the top lanes
    Select(Select),
    /// Give the layers of a sorting network as few select masks as it can share
    FewerMasks(FewerMasks),
    /// Draw a network as an SVG image
    Draw(Draw),
}

/// `run` carries one `network` command to its construction.
pub(crate) fn run(root: &Path, command: Command) -> Result<(), String> {
    match command {
        Command::Parallel(args) => parallel(&args),
        Command::MergeSplit(args) => merge_split(&args),
        Command::Serial(args) => serial(&args),
        Command::Matrix(args) => matrix(&args),
        Command::Batcher(args) => batcher(&args),
        Command::Select(args) => select(root, &args),
        Command::FewerMasks(args) => fewer_masks(&args),
        Command::Draw(args) => draw(&args),
    }
}

/// Where the copies of `parallel` take their positions. The two names are the
/// two layouts of the library (design rule 4).
#[derive(ValueEnum, Clone, Copy)]
pub(crate) enum Placement {
    /// Copy k takes the neighbouring positions from k * n on.
    Blocks,
    /// Copy k takes every N-th position from k on.
    Interleaved,
}

impl Placement {
    /// `layout` returns the layout of the network library.
    fn layout(self) -> Layout {
        match self {
            Placement::Blocks => Layout::Blocks,
            Placement::Interleaved => Layout::Interleaved,
        }
    }
}

/// `count` reads a number of inputs, lanes or registers for an option.
fn count(text: &str) -> Result<NonZeroU16, String> {
    text.parse()
        .map_err(|_| format!("takes a number from 1 to 65535, not {text}"))
}

/// The file the result goes to, or stdout when the flag is absent.
#[derive(Args)]
struct Out {
    /// Where to write the result. The default is stdout.
    #[arg(short, long, value_name = "FILE")]
    out: Option<PathBuf>,
}

#[derive(Args)]
pub(crate) struct Parallel {
    /// The network file to copy. Without it, or with -, the network comes from
    /// standard input.
    file: Option<PathBuf>,
    /// How many copies to place side by side.
    #[arg(short, long, value_name = "N", value_parser = count)]
    copies: NonZeroU16,
    /// How the copies take their positions.
    #[arg(short, long, value_enum, value_name = "blocks|interleaved")]
    layout: Placement,
    #[command(flatten)]
    out: Out,
}

#[derive(Args)]
pub(crate) struct MergeSplit {
    /// The network file whose compares become merges. Without it, or with -,
    /// the network comes from standard input.
    file: Option<PathBuf>,
    /// The file of the merge network that replaces every compare.
    #[arg(short, long, value_name = "MERGE_FILE")]
    merge: PathBuf,
    #[command(flatten)]
    out: Out,
}

#[derive(Args)]
pub(crate) struct Serial {
    /// The network files, run in this order on the same inputs. At least two.
    #[arg(required = true, num_args = 2.., value_name = "FILE")]
    files: Vec<PathBuf>,
    #[command(flatten)]
    out: Out,
}

#[derive(Args)]
pub(crate) struct Matrix {
    /// The sorting network that sorts the columns of the matrix. Without it,
    /// or with -, the network comes from standard input.
    file: Option<PathBuf>,
    /// The lanes of one register, which the merges join.
    #[arg(short, long, value_name = "L", value_parser = count)]
    lanes: NonZeroU16,
    #[command(flatten)]
    out: Out,
}

#[derive(Args)]
pub(crate) struct Batcher {
    /// The inputs of the sorted part that comes first.
    #[arg(short, long, value_name = "L", value_parser = count)]
    left: NonZeroU16,
    /// The inputs of the sorted part that comes after it.
    #[arg(short, long, value_name = "R", value_parser = count)]
    right: NonZeroU16,
    #[command(flatten)]
    out: Out,
}

#[derive(Args)]
pub(crate) struct Select {
    /// The registers the values sit in.
    #[arg(short, long, value_name = "R", value_parser = count)]
    registers: NonZeroU16,
    /// The lanes of one register, each holding one value.
    #[arg(short, long, value_name = "L", value_parser = count)]
    lanes: NonZeroU16,
    /// How many of the largest values to move to the top.
    #[arg(short, long, value_name = "T", value_parser = count)]
    top: NonZeroU16,
    #[command(flatten)]
    out: Out,
}

#[derive(Args)]
pub(crate) struct FewerMasks {
    /// The sorting network whose layers share masks. Without it, or with -, the
    /// network comes from standard input.
    file: Option<PathBuf>,
    #[command(flatten)]
    out: Out,
}

#[derive(Args)]
pub(crate) struct Draw {
    /// The network file to draw. Without it, or with -, the network comes from
    /// standard input.
    file: Option<PathBuf>,
    /// The lanes of one register. The image gives each register a colored band.
    #[arg(short, long, value_name = "L", value_parser = count)]
    lanes: Option<NonZeroU16>,
    #[command(flatten)]
    out: Out,
}

/// `parallel` places copies of a network side by side.
fn parallel(args: &Parallel) -> Result<(), String> {
    let copies = args.copies;
    let layout = args.layout.layout();
    let input = crate::input_path(args.file.clone());
    let network = read(&input)?.network().clone();
    let composed = network
        .parallel(copies, layout)
        .map_err(|e| format!("{}: {e}", input.display()))?;
    let n = copies.get();
    let placement = match layout {
        Layout::Blocks => format!(
            "blocks: copy k takes {} neighbouring positions from k*{} on",
            network.inputs(),
            network.inputs()
        ),
        Layout::Interleaved => format!(
            "interleaved: copy k takes positions k, k+{n}, k+{} and so on",
            2 * u32::from(n)
        ),
    };
    let note = format!("{n} copies of {}, {placement}.", file_name(&input));
    emit(args.out.out.as_deref(), DataNetwork::Plain(composed), note)
}

/// `merge_split` replaces every compare of a network with a merge of two
/// blocks, and every input with a block.
fn merge_split(args: &MergeSplit) -> Result<(), String> {
    let merge_path = &args.merge;
    let DataNetwork::Merging(merge) = read(merge_path)? else {
        return Err(format!(
            "{} is not a merging network: its header must read # Merging network for",
            merge_path.display()
        ));
    };
    let input = crate::input_path(args.file.clone());
    let network = read(&input)?.network().clone();
    let split = network
        .merge_split(&merge)
        .map_err(|e| format!("{}: {e}", input.display()))?;
    let note = format!(
        "Merge-split of {} with {}: input i is the block of {} positions from {}*i on, and \
         each compare merges two blocks. The blocks must each be sorted already.",
        file_name(&input),
        file_name(merge_path),
        merge.left(),
        merge.left(),
    );
    emit(args.out.out.as_deref(), DataNetwork::Plain(split), note)
}

/// `serial` runs networks one after another on the same inputs.
fn serial(args: &Serial) -> Result<(), String> {
    let (first, rest) = args
        .files
        .split_first()
        .ok_or("serial needs at least two input files")?;
    let mut joined = read(first)?.network().clone();
    for path in rest {
        joined = joined
            .serial(read(path)?.network())
            .map_err(|e| format!("{}: {e}", path.display()))?;
    }
    let names: Vec<String> = args.files.iter().map(|path| file_name(path)).collect();
    let note = format!("{}, one after another.", names.join(", then "));
    emit(args.out.out.as_deref(), DataNetwork::Plain(joined), note)
}

/// `matrix` builds the matrix network of the columns in `FILE` over the lanes
/// of one register.
fn matrix(args: &Matrix) -> Result<(), String> {
    let lanes = args.lanes;
    let input = crate::input_path(args.file.clone());
    let DataNetwork::Sorting(columns) = read(&input)? else {
        return Err(format!(
            "{} is not a sorting network: its header must read # Sorting network for",
            input.display()
        ));
    };
    let sorting = columns
        .matrix(lanes)
        .map_err(|e| format!("{}: {e}", input.display()))?;
    let note = format!(
        "Matrix sort of {} registers x {lanes} lanes: position r*{lanes}+l is lane l of \
         register r. {} sorts the columns, then bitonic merges join the lanes.",
        columns.network().inputs(),
        file_name(&input),
    );
    emit(args.out.out.as_deref(), DataNetwork::Sorting(sorting), note)
}

/// `batcher` builds Batcher's odd-even merge of two sorted parts. The
/// construction needs the two sizes alone, so the command reads no file.
fn batcher(args: &Batcher) -> Result<(), String> {
    let (left, right) = (args.left, args.right);
    let merging = MergeNetwork::batcher(left, right)
        .map_err(|e| format!("batcher of {} and {} inputs: {e}", left.get(), right.get()))?;
    let part = |inputs: u16| format!("{inputs} input{}", if inputs == 1 { "" } else { "s" });
    let note = format!(
        "Batcher's odd-even merge of a sorted part of {} and a sorted part of {} after it.",
        part(left.get()),
        part(right.get()),
    );
    emit(args.out.out.as_deref(), DataNetwork::Merging(merging), note)
}

/// `select` builds the network that moves the largest values of a matrix of
/// registers onto its highest lanes. The sorter of one group comes from
/// `data/`, which `root` holds.
fn select(root: &Path, args: &Select) -> Result<(), String> {
    let (registers, lanes, top) = (args.registers, args.lanes, args.top);
    let name = format!("sort-{:03}.txt", top.get());
    let group_path = root.join("data").join(&name);
    let DataNetwork::Sorting(group) = read(&group_path)? else {
        return Err(format!(
            "{} is not a sorting network: keeping {} values needs a sorter of that many",
            group_path.display(),
            top.get()
        ));
    };
    let selection = group
        .selection(registers, lanes)
        .map_err(|e| format!("{}: {e}", name))?;
    let channels = selection
        .outputs()
        .iter()
        .map(|channel| channel.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let note = format!(
        "Selection of the {} largest of {} registers x {} lanes, the values of one register in \
         its {} lanes. The largest values come out in any order on channels {}, the {} highest \
         lanes of the last register.",
        top.get(),
        registers.get(),
        lanes.get(),
        lanes.get(),
        channels,
        top.get(),
    );
    emit(
        args.out.out.as_deref(),
        DataNetwork::Selecting(selection),
        note,
    )
}

/// `fewer_masks` gives the layers of a sorting network as few different select
/// masks as its free compares allow, in the same number of layers. The census of
/// the masks goes to standard error, because the network goes to standard output.
fn fewer_masks(args: &FewerMasks) -> Result<(), String> {
    let input = crate::input_path(args.file.clone());
    let DataNetwork::Sorting(sorting) = read(&input)? else {
        return Err(format!(
            "{} is not a sorting network: only a network that sorts has select masks to share",
            input.display()
        ));
    };
    let found = crate::masks::share_masks(sorting.network())
        .map_err(|e| format!("{}: {e}", crate::shown(&input)))?;
    let layers = found.network.network().layers().len();
    let census = format!(
        "{layers} layers share {} select masks, where the network read wrote {}; the search added \
         {} compares that never swap.",
        found.masks_after, found.masks_before, found.added
    );
    eprintln!("{}: {census}", file_name(&input));
    emit(
        args.out.out.as_deref(),
        DataNetwork::Sorting(found.network),
        census,
    )
}

/// `draw` writes a network as an SVG image.
fn draw(args: &Draw) -> Result<(), String> {
    let wires = match args.lanes {
        Some(lanes) => Wires::Registers { lanes },
        None => Wires::Plain,
    };
    let input = crate::input_path(args.file.clone());
    let network = read(&input)?;
    let layers: Vec<_> = network
        .network()
        .layers()
        .iter()
        .map(|layer| layer.pairs().to_vec())
        .collect();
    let image = sortnet_draw::draw_layers(&layers, wires)
        .map_err(|e| format!("{}: {e}", input.display()))?;
    match args.out.out.as_deref() {
        Some(path) => crate::files::write_file(&image, path),
        None => {
            print!("{image}");
            Ok(())
        }
    }
}

/// `read` reads the network at `path`, of any kind. The name `-` reads
/// standard input, so one command can pipe its output into another.
fn read(path: &Path) -> Result<DataNetwork, String> {
    let text = crate::read_input(path)?;
    let file = data::parse(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(file.network)
}

/// `file_name` returns the last part of `path`, for a note in the output. A
/// piped network has no file name, so the note names what it is instead.
fn file_name(path: &Path) -> String {
    if path.as_os_str() == crate::STDIN_NAME {
        return "standard input".to_string();
    }
    path.file_name().map_or_else(
        || path.display().to_string(),
        |name| name.to_string_lossy().into_owned(),
    )
}

/// `emit` writes `network` with `note` as a network file to `out`, or to
/// stdout. The header states the promise that the type of `network` carries,
/// and the writer wraps the remark to the file's line width.
fn emit(out: Option<&Path>, network: DataNetwork, note: String) -> Result<(), String> {
    let text = data::write(&DataFile {
        network,
        notes: vec![note],
    });
    match out {
        Some(path) => crate::files::write_file(text, path),
        None => {
            print!("{text}");
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::repository_root;

    fn out(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join("xtask-network");
        std::fs::create_dir_all(&dir).expect("the temporary folder can be made");
        dir.join(name)
    }

    fn data(name: &str) -> PathBuf {
        repository_root().join("data").join(name)
    }

    fn count(inputs: u16) -> NonZeroU16 {
        NonZeroU16::new(inputs).expect("a positive number of inputs")
    }

    fn out_arg(path: &Path) -> Out {
        Out {
            out: Some(path.to_path_buf()),
        }
    }

    /// The remark of a composed network names the network it read. A piped
    /// network has no file name, so the remark says what it is.
    #[test]
    fn a_remark_names_its_file_or_the_standard_input() {
        assert_eq!(file_name(Path::new("data/sort-004.txt")), "sort-004.txt");
        assert_eq!(file_name(Path::new("-")), "standard input");
    }

    /// The matrix file of `data/sort-004.txt` over 16 lanes, which is what four
    /// registers of sixteen lanes make, so it reads back as `sort-064.txt` does.
    #[test]
    fn matrix_writes_a_file_that_reads_back_as_a_sorting_network() {
        let out = out("sort-064.txt");
        matrix(&Matrix {
            file: Some(data("sort-004.txt")),
            lanes: count(16),
            out: out_arg(&out),
        })
        .expect("the matrix command writes its file");
        let file = data::read(&out).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
        let DataNetwork::Sorting(sorting) = file.network else {
            panic!("{} does not read back as a sorting network", out.display());
        };
        assert_eq!(sorting.network().inputs(), 64);
        assert!(
            file.notes
                .iter()
                .any(|note| note.starts_with("Matrix sort of 4 registers x 16 lanes")),
            "the note does not name the matrix shape: {:?}",
            file.notes
        );
    }

    #[test]
    fn batcher_writes_a_file_that_reads_back_as_the_same_merge() {
        let out = out("merge-024.txt");
        batcher(&Batcher {
            left: count(9),
            right: count(15),
            out: out_arg(&out),
        })
        .expect("the batcher command writes its file");
        let file = data::read(&out).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
        let DataNetwork::Merging(merging) = file.network else {
            panic!("{} does not read back as a merging network", out.display());
        };
        assert_eq!(
            merging,
            MergeNetwork::batcher(count(9), count(15)).expect("9 + 15")
        );
        assert_eq!(merging.left(), 9);
        assert_eq!(merging.right(), 15);
        assert!(
            file.notes
                .iter()
                .any(|note| note.starts_with("Batcher's odd-even merge of a sorted part of 9")),
            "the note does not name the construction: {:?}",
            file.notes
        );
    }

    #[test]
    fn select_writes_a_file_that_reads_back_as_the_same_selection() {
        let out = out("select-512.txt");
        select(
            &repository_root(),
            &Select {
                registers: count(32),
                lanes: count(16),
                top: count(8),
                out: out_arg(&out),
            },
        )
        .expect("the select command writes its file");
        let file = data::read(&out).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
        let DataNetwork::Selecting(selection) = file.network else {
            panic!(
                "{} does not read back as a selection network",
                out.display()
            );
        };
        assert_eq!(selection.network().inputs(), 512);
        assert_eq!(selection.top(), 8);
        assert_eq!(
            selection.outputs(),
            [504, 505, 506, 507, 508, 509, 510, 511]
        );
        assert!(
            file.notes
                .iter()
                .any(|note| note.starts_with("Selection of the 8 largest of 32 registers")),
            "the note does not name the construction: {:?}",
            file.notes
        );
    }

    #[test]
    fn draw_writes_one_wire_per_input_and_one_line_per_compare() {
        let out = out("sort-016.svg");
        draw(&Draw {
            file: Some(data("sort-016.txt")),
            lanes: None,
            out: out_arg(&out),
        })
        .expect("the draw command writes its file");
        let image =
            std::fs::read_to_string(&out).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
        assert!(
            image.starts_with("<?xml version='1.0' encoding='utf-8'?><!DOCTYPE svg><svg "),
            "{image}"
        );
        assert!(image.ends_with("</svg>"), "{image}");
        // The network holds 61 compares, each drawing one line, and its highest
        // input is 15, so the image draws 16 wires.
        assert_eq!(image.matches("m9 0V").count(), 61, "the file holds 61 CEs");
        assert_eq!(image.matches("M0 ").count(), 16);
    }
}
