//! Command lines that vary the files around the input, run on the `sort` of uutils and on
//! `ssort`.
//!
//! The tests of `random_lines.rs` vary the words of an input and the shape of its lines. These
//! tests leave those alone and vary the files that hold them: what the operands name, and where
//! the file of `-o` points. Every case draws one input shape, one way of naming the operands,
//! and one kind of file of `-o`, then compares the status, the bytes of standard output, the
//! bytes of every file the run writes, and the class of the message on standard error. The words
//! of two failures need not agree, because `clap` words a wrong command line for its own program
//! and a note of `-c` names the line as that program read it.
//!
//! The files a case can put in front of a run are these. An input that holds no byte, one of a
//! single byte that no newline ends, and one of a single line, each alone and each among other
//! files. The file of `-o` naming an input of the same run, a file that is not there yet, a
//! folder, a file with the bits 0444, a path below a file, and `/dev/null`; `-o` standing twice
//! on one command line, and `-o` together with `-c`, `-C` or `-m`. The operand `-` once or twice,
//! `--` before the operands, an operand that starts with `+`, and the position form `+1 -2` of
//! old `sort`. The list of `--files0-from` being empty, holding a name of no byte, naming a file
//! that is not there, and being `-` itself.
//!
//! Every choice comes from `Rng` of `sortnet-testkit`, the one seeded generator of the project
//! (`docs/design-rules.md` rule 12). The case with index `i` is a pure function of the seed of
//! its run and `i`, so a case that a report names returns when it is drawn again, whatever the
//! count of cases or the count of workers of the run that reports it.
//!
//! A report line starts with `OP|kind|index|locale`, so that a run of many cases can be sorted by
//! its kind, and every count of findings names the locale it was drawn in.

#![cfg(target_os = "linux")]

use std::collections::{BTreeMap, BTreeSet};
use std::thread;

use sortnet_testkit::Rng;

#[allow(dead_code, unreachable_pub)]
mod common;

use common::{
    Case, Expect, args_of,
    draw::{below, chance, pick},
    drift,
};

/// The seed every case of the default run draws from. A case mixes the seed with its index.
const SEED: u64 = 0x4F75_7446_696C_6573;

/// The seed of the second large run.
const SEED_B: u64 = 0x4F75_7446_696C_6574;

/// The count of command lines of the default run, each in both locales. The run ends well
/// inside five seconds at this count.
const CASES: usize = 400;

/// The count of command lines one ignored run draws, each in both locales.
const WIDE: usize = 3_000;

/// The workers one run spreads the cases over.
const WORKERS: usize = 8;

/// The reports one run prints for the hard kinds, while it counts all of them.
const MAX_PRINT: usize = 150;

/// The soft reports one run prints, while it counts all of them.
const MAX_SOFT_PRINT: usize = 20;

/// The locale every run uses first.
const LOCALE_C: &str = "C";

/// The other locale every run uses.
const LOCALE_UTF8: &str = "en_US.UTF-8";

/// The name of the file the harness hands the program as its standard input. A `-T` of this name
/// asks for a folder of temporary files that is a file instead.
const STDIN_NAME: &str = "STDIN";

/// The name of a file the case does not make, for a list of `--files0-from` that names a file
/// which is not there.
const NO_SUCH_FILE: &str = "op-nope.txt";

/// The name of the folder of `-T` that the case does not make.
const MISSING_FOLDER: &str = "op-noflow";

/// The count of lines of an input big enough that a run of a small `-S` reaches its temporary
/// files. Both programs keep an input of a few lines in memory whatever `-S` says, so only an
/// input of some size divides a run that asks for a folder from one that never asks.
const SPILL_LINES: usize = 4_000;

/// The orders of a whole line that shape a run, as the options name them. The empty word asks
/// for none, which is the order of the bytes. The orders of `-g`, `-h`, `-M`, `-V` and `-R`, and
/// the keys of `-k` and `-t`, are the work of the other test files.
const ORDERS: &[&str] = &["", "", "", "-z", "-c", "-C", "-m", "-r"];

/// The modifiers that stand beside an order, each drawn with the words that name it. One command
/// line may hold a modifier twice, which asks nothing new of either program.
const MODIFIERS: &[&[&str]] = &[
    &["-u", "--unique"],
    &["-s", "--stable"],
    &["-n", "--numeric-sort"],
    &["-r", "--reverse"],
    &["-z", "--zero-terminated"],
];

/// The lines an input may hold. No pool holds two lines that the byte order or `-n` calls equal,
/// and no merge part holds a line that another part holds, so the result of a drawn case has the
/// one answer both programs give and the whole of it is comparable.
const LINE_POOLS: &[&[&[u8]]] = &[
    &[b"a\n", b"b\n", b"c\n"],
    &[b"c\n", b"a\n", b"b\n"],
    &[b"bar\n", b"foo\n", b"baz\n"],
    &[b"10\n", b"2\n", b"30\n", b"1\n"],
    &[b"b\n", b"a\n"],
    &[b"zz\n", b"YY\n", b"aa\n", b"bb\n"],
];

/// The lines of a merge: sorted parts that follow one another, so that `-m` gets the input it
/// asks for. Every part holds lines none of the others holds.
const MERGE_POOLS: &[&[&[&[u8]]]] = &[
    &[&[b"a\n", b"c\n"], &[b"b\n", b"d\n"]],
    &[&[b"1\n", b"4\n"], &[b"2\n", b"5\n"], &[b"3\n", b"6\n"]],
    &[&[b"alpha\n", b"omega\n"], &[b"beta\n", b"zeta\n"]],
    &[&[b"a\n"], &[b"b\n"], &[b"c\n"], &[b"d\n"]],
];

/// The lines of an input whose operands name fields, as the position form of old `sort` does.
/// The second field of every line differs from that of every other line, because the position
/// form leaves no comparison of the whole line behind to fall back on, and lines of one second
/// field would stand in an order that neither program has to answer with.
const FIELD_POOLS: &[&[&[u8]]] = &[
    &[b"x 10 p\n", b"y 2 q\n", b"z 30 r\n"],
    &[b"n b m\n", b"o a k\n", b"p c j\n"],
];

/// The kinds of file of `-o` a case may name.
#[derive(Clone, Copy)]
enum Target {
    /// No `-o` at all: the result goes to standard output.
    None,
    /// A file that is not there yet.
    Absent,
    /// A file that already holds bytes and is no input of the run.
    Standing,
    /// The name of one of the inputs of the run.
    Input,
    /// A folder, which can hold no result.
    Folder,
    /// A file with the bits 0444, which no run may write.
    Unwritable,
    /// A path below a file, which is no folder.
    BelowFile,
    /// `/dev/null`, which takes every byte and keeps none.
    NullDevice,
}

/// How the case names its operands.
#[derive(Clone, Copy)]
enum Naming {
    /// The operands name the files of the case.
    Files,
    /// One operand of `-`, with the bytes of an input on standard input.
    Dash,
    /// Two operands of `-`, with the bytes of one input on standard input read twice.
    TwoDashes,
    /// `-` among the operands that name files.
    DashAmong,
    /// `--` before the operands.
    Separator,
    /// An operand that starts with `+`, as `+0` does.
    Plus,
    /// The position form `+1 -2` of old `sort`.
    Positions,
    /// The names come from the file of `--files0-from`.
    List,
}

/// The shape of the input a case reads.
#[derive(Clone, Copy)]
enum Shape {
    /// Nothing at all: no operand and no byte on standard input.
    Nothing,
    /// An empty file.
    EmptyFile,
    /// A file of one byte that no newline ends.
    LoneByte,
    /// A file of one line.
    OneLine,
    /// Several files, some of them empty.
    AmongEmpty,
    /// Lines out of order.
    Lines,
    /// Records that the zero byte ends.
    Zeroed,
    /// The sorted parts of a merge.
    Merge,
    /// Lines enough that a run of a small `-S` reaches its temporary files.
    Spill,
}

/// One drawn command line, with the files its folder needs.
struct Plan {
    args: Vec<String>,
    files: Vec<(Vec<u8>, Vec<u8>)>,
    readonlys: Vec<(Vec<u8>, Vec<u8>)>,
    folders: Vec<Vec<u8>>,
    /// The bytes to hand the program as its standard input. `None` gives it the empty file, which
    /// is what a run reads when nothing stands in front of it.
    stdin: Option<Vec<u8>>,
    expect: Expect,
    /// The shape of the input, the way of naming the operands and the kind of the file of `-o`,
    /// and then what else the case drew, so that a report names the whole draw.
    tags: Vec<&'static str>,
}

impl Plan {
    /// `case` returns the harness case of this plan, run in `locale`.
    fn case(&self, locale: &str) -> Case {
        let words: Vec<&str> = self.args.iter().map(String::as_str).collect();
        let mut case = match &self.stdin {
            Some(bytes) => Case::bytes(&words, bytes),
            None => Case::line(&words),
        };
        for (name, content) in &self.files {
            case = case.file(name, content);
        }
        for (name, content) in &self.readonlys {
            case = case.readonly(name, content);
        }
        for name in &self.folders {
            case = case.folder(name);
        }
        if locale != LOCALE_C {
            case = case.var("LC_ALL", locale);
        }
        case.expect(self.expect)
    }
}

/// `draw` returns the plan of index `index`, a pure function of `seed` and the index.
fn draw(index: u64, seed: u64) -> Plan {
    let mut rng = Rng::new(seed ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut plan = Plan {
        args: Vec::new(),
        files: Vec::new(),
        readonlys: Vec::new(),
        folders: Vec::new(),
        stdin: None,
        expect: Expect::Equal,
        tags: Vec::new(),
    };

    let order = *pick(&mut rng, ORDERS);
    let merge = order == "-m";
    let check = order == "-c" || order == "-C";
    let mut zeroed = order == "-z";
    if !order.is_empty() {
        plan.args.push(order.to_string());
    }

    // The naming decides the pool of lines before they are written, because the position form of
    // old sort reads fields and needs lines whose second field divides them.
    let naming = *pick(
        &mut rng,
        &[
            Naming::Files,
            Naming::Files,
            Naming::Files,
            Naming::Files,
            Naming::Dash,
            Naming::TwoDashes,
            Naming::DashAmong,
            Naming::Separator,
            Naming::Plus,
            Naming::Positions,
            Naming::List,
        ],
    );
    let fields = matches!(naming, Naming::Plus | Naming::Positions);

    for words in MODIFIERS {
        let letter = words[0];
        let asks = match letter {
            // A unique merge answers the count of lines a merge may take from each of the files,
            // which the order of its own does not fix, and a check of unique lines asks nothing
            // that a check alone does not ask.
            "-u" => !merge && !check && chance(&mut rng, 20),
            "-s" => chance(&mut rng, 15),
            "-n" => chance(&mut rng, 15),
            "-r" => order != "-r" && chance(&mut rng, 15),
            "-z" => !zeroed && chance(&mut rng, 12),
            _ => false,
        };
        if asks {
            plan.args.push(pick(&mut rng, words).to_string());
            zeroed |= letter == "-z";
        }
    }

    let shape = draw_shape(&mut rng, merge, zeroed, fields);
    let parts = fill_input(&mut rng, &mut plan, shape, fields);
    plan.tags.push(tag_of(shape));

    name_operands(&mut rng, &mut plan, &parts, naming);
    plan.tags.push(tag_of_naming(naming));

    draw_output(&mut rng, &mut plan, &parts, naming, check);

    // The options that shape the run. An input of a few lines stays in memory in both programs
    // whatever `-S` says, so a small `-S` stands only with the input big enough to reach the
    // temporary files. Such a run needs the folder it names to be there; the folder of `-T` that
    // is not there is the work of `random_lines.rs`, which compares it on its own.
    let spill = matches!(shape, Shape::Spill);
    if chance(&mut rng, 40) {
        let size = if spill {
            *pick(&mut rng, &["1K", "8K", "64K", "1K"])
        } else {
            *pick(&mut rng, &["1M", "8M", "50%", "1M"])
        };
        plan.args.push("-S".to_string());
        plan.args.push(size.to_string());
    }
    if chance(&mut rng, 20) {
        let folders: &[&str] = if spill {
            &[".", "op-t", "op-t/deep"]
        } else {
            &[".", "op-t", "op-t/deep", MISSING_FOLDER, STDIN_NAME]
        };
        let folder = *pick(&mut rng, folders);
        if folder.starts_with("op-t") {
            plan.folders.push(folder.as_bytes().to_vec());
        }
        plan.args.push("-T".to_string());
        plan.args.push(folder.to_string());
    }
    if chance(&mut rng, 25) {
        plan.args.push("--parallel".to_string());
        plan.args
            .push(pick(&mut rng, &["1", "2", "4", "8"]).to_string());
    }

    plan
}

/// `draw_shape` returns the shape of the input of the case. A merge always reads the sorted
/// parts, which are never empty. The input of [`SPILL_LINES`] lines holds digits of one field,
/// which every line of it shares, so it stands only where the operands name no fields: lines of
/// one field would stand in an order that neither program has to answer with.
fn draw_shape(rng: &mut Rng, merge: bool, zeroed: bool, fields: bool) -> Shape {
    if merge {
        return Shape::Merge;
    }
    if zeroed {
        return *pick(
            rng,
            &[
                Shape::Zeroed,
                Shape::Zeroed,
                Shape::Lines,
                Shape::EmptyFile,
                Shape::Nothing,
            ],
        );
    }
    let shapes: &[Shape] = if fields {
        &[
            Shape::Nothing,
            Shape::EmptyFile,
            Shape::LoneByte,
            Shape::OneLine,
            Shape::AmongEmpty,
            Shape::Lines,
            Shape::Lines,
        ]
    } else {
        &[
            Shape::Nothing,
            Shape::EmptyFile,
            Shape::LoneByte,
            Shape::OneLine,
            Shape::AmongEmpty,
            Shape::Lines,
            Shape::Lines,
            Shape::Lines,
            Shape::Spill,
        ]
    };
    *pick(rng, shapes)
}

/// `tag_of` names a shape in a report.
fn tag_of(shape: Shape) -> &'static str {
    match shape {
        Shape::Nothing => "nothing",
        Shape::EmptyFile => "empty-file",
        Shape::LoneByte => "one-byte",
        Shape::OneLine => "one-line",
        Shape::AmongEmpty => "among-empty",
        Shape::Lines => "lines",
        Shape::Zeroed => "zeroed",
        Shape::Merge => "merge",
        Shape::Spill => "spill",
    }
}

/// `tag_of_naming` names a way of naming the operands in a report.
fn tag_of_naming(naming: Naming) -> &'static str {
    match naming {
        Naming::Files => "files",
        Naming::Dash => "dash",
        Naming::TwoDashes => "two-dashes",
        Naming::DashAmong => "dash-among",
        Naming::Separator => "double-dash",
        Naming::Plus => "plus-operand",
        Naming::Positions => "position-form",
        Naming::List => "files0-from",
    }
}

/// `tag_of_target` names a kind of file of `-o` in a report.
fn tag_of_target(target: Target) -> &'static str {
    match target {
        Target::None => "no-o",
        Target::Absent => "o-absent",
        Target::Standing => "o-standing",
        Target::Input => "o-input",
        Target::Folder => "o-folder",
        Target::Unwritable => "o-unwritable",
        Target::BelowFile => "o-below-file",
        Target::NullDevice => "o-null-device",
    }
}

/// The bytes of one input of the case.
struct Given {
    bytes: Vec<u8>,
}

/// `fill_input` stages the files of the drawn shape and returns the bytes of each input, in the
/// order the operands name them.
fn fill_input(rng: &mut Rng, plan: &mut Plan, shape: Shape, fields: bool) -> Vec<Given> {
    let pool: &[&[&[u8]]] = if fields { FIELD_POOLS } else { LINE_POOLS };
    let mut inputs = Vec::new();
    match shape {
        Shape::Nothing => {}
        Shape::EmptyFile => inputs.push(Given { bytes: Vec::new() }),
        Shape::LoneByte => inputs.push(Given {
            bytes: b"7".to_vec(),
        }),
        Shape::OneLine => inputs.push(Given {
            bytes: pick(rng, pool)[0].to_vec(),
        }),
        Shape::AmongEmpty => {
            let lines = *pick(rng, pool);
            inputs.push(Given {
                bytes: lines[0].to_vec(),
            });
            inputs.push(Given { bytes: Vec::new() });
            if lines.len() > 1 {
                inputs.push(Given {
                    bytes: lines[1].to_vec(),
                });
            }
        }
        Shape::Lines => {
            let lines = *pick(rng, pool);
            let taken = 1 + below(rng, lines.len());
            let mut bytes = Vec::new();
            for line in &lines[..taken] {
                bytes.extend_from_slice(line);
            }
            inputs.push(Given { bytes });
        }
        Shape::Spill => inputs.push(Given {
            bytes: spill_lines(rng),
        }),
        Shape::Zeroed => {
            let lines = *pick(rng, pool);
            let mut bytes = Vec::new();
            for (number, line) in lines.iter().enumerate() {
                bytes.extend_from_slice(without_newline(line));
                let last = number + 1 == lines.len();
                // The last record of the list stands with or without the byte that ends it, which
                // is an input that no terminator closes.
                if !last || chance(rng, 50) {
                    bytes.push(0);
                }
            }
            inputs.push(Given { bytes });
        }
        Shape::Merge => {
            let parts = *pick(rng, MERGE_POOLS);
            let count = 1 + below(rng, parts.len());
            for part in &parts[..count] {
                let mut bytes = Vec::new();
                for line in *part {
                    bytes.extend_from_slice(line);
                }
                inputs.push(Given { bytes });
            }
        }
    }
    for (number, input) in inputs.iter().enumerate() {
        plan.files
            .push((file_name(number).as_bytes().to_vec(), input.bytes.clone()));
    }
    inputs
}

/// `without_newline` returns `line` with the newline that ends it taken away, if it ends with one.
fn without_newline(line: &[u8]) -> &[u8] {
    if line.last() == Some(&b'\n') {
        &line[..line.len() - 1]
    } else {
        line
    }
}

/// `spill_lines` returns `SPILL_LINES` lines of digits out of order, which is the input that
/// makes a run of a small `-S` ask for the folder of its temporary files.
fn spill_lines(rng: &mut Rng) -> Vec<u8> {
    let mut bytes = Vec::new();
    for index in 0..SPILL_LINES {
        let drawn = (index * 2_654_435_761 + below(rng, 8)) % 100_000;
        bytes.extend_from_slice(drawn.to_string().as_bytes());
        bytes.push(b'\n');
    }
    bytes
}

/// `file_name` returns the name of the input file of the case with number `number`.
fn file_name(number: usize) -> &'static str {
    [
        "op-a.txt", "op-b.txt", "op-c.txt", "op-d.txt", "op-e.txt", "op-f.txt",
    ][number % 6]
}

/// `name_operands` pushes the operands of the case. A check reads one operand, so the words about
/// the extra operand of a check stand in `uutils_sort.rs` and one operand stands here.
fn name_operands(rng: &mut Rng, plan: &mut Plan, parts: &[Given], naming: Naming) {
    let names: Vec<String> = (0..parts.len())
        .map(|number| file_name(number).to_string())
        .collect();
    match naming {
        Naming::Files | Naming::Separator | Naming::Plus | Naming::Positions => {
            if matches!(naming, Naming::Separator) {
                plan.args.push("--".to_string());
            } else if matches!(naming, Naming::Plus) {
                plan.args.push("+0".to_string());
            } else if matches!(naming, Naming::Positions) {
                plan.args.push("+1".to_string());
                plan.args.push("-2".to_string());
            }
            for name in &names {
                plan.args.push(name.clone());
            }
        }
        Naming::Dash => {
            plan.stdin = Some(concat(parts));
            plan.args.push("-".to_string());
        }
        Naming::TwoDashes => {
            plan.stdin = Some(concat(parts));
            plan.args.push("-".to_string());
            plan.args.push("-".to_string());
        }
        Naming::DashAmong => {
            plan.stdin = parts.last().map(|part| part.bytes.clone());
            plan.args.push("-".to_string());
            if let Some(name) = names.first() {
                plan.args.push(name.clone());
            }
        }
        Naming::List => {
            let mut list = Vec::new();
            for name in &names {
                list.extend_from_slice(name.as_bytes());
                list.push(0);
            }
            match below(rng, 6) {
                0 => list.clear(),
                1 => list.push(0),
                2 => {
                    list.clear();
                    list.extend_from_slice(NO_SUCH_FILE.as_bytes());
                    list.push(0);
                }
                3 => {
                    plan.stdin = Some(list.clone());
                    list.clear();
                }
                4 if !list.is_empty() => {
                    list.truncate(list.len() - 1);
                }
                _ => {}
            }
            plan.files.push((b"op-list.txt".to_vec(), list));
            if chance(rng, 50) {
                plan.args.push("--files0-from=op-list.txt".to_string());
            } else {
                plan.args.push("--files0-from".to_string());
                plan.args.push("op-list.txt".to_string());
            }
        }
    }
    let operands = plan
        .args
        .iter()
        .filter(|word| !word.starts_with('-') && !word.starts_with('+'))
        .count();
    if matches!(naming, Naming::Files | Naming::Separator) && operands > 1 {
        // Keep one operand of a check, which is the only count of operands it reads. The rest
        // stay files of the folder that the command line does not name.
        let last = plan.args.len() - 1;
        plan.args.remove(last);
    }
}

/// `concat` returns the bytes of every input of a run that reads them on standard input, one
/// behind the other.
fn concat(parts: &[Given]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for part in parts {
        bytes.extend_from_slice(&part.bytes);
    }
    bytes
}

/// `draw_output` pushes the option of `-o` and stages the file, folder or unreadable name it
/// names, and returns the kind of file it drew. A check answers `-o` with the words about the two
/// options that exclude each other, so a case of a check names the option only where the draw
/// wants those words.
fn draw_output(
    rng: &mut Rng,
    plan: &mut Plan,
    parts: &[Given],
    naming: Naming,
    check: bool,
) -> Target {
    let drawn = *pick(
        rng,
        &[
            Target::None,
            Target::Absent,
            Target::Absent,
            Target::Standing,
            Target::Input,
            Target::Folder,
            Target::Unwritable,
            Target::BelowFile,
            Target::NullDevice,
        ],
    );
    let named_by_stdin = matches!(
        naming,
        Naming::Dash | Naming::TwoDashes | Naming::DashAmong | Naming::List
    );
    let target = match drawn {
        Target::None => Target::None,
        Target::Input if parts.is_empty() || named_by_stdin => Target::Absent,
        Target::Folder | Target::Unwritable | Target::BelowFile | Target::NullDevice
            if check && !chance(rng, 15) =>
        {
            Target::None
        }
        other @ (Target::Absent
        | Target::Standing
        | Target::Input
        | Target::Folder
        | Target::Unwritable
        | Target::BelowFile
        | Target::NullDevice) => other,
    };
    plan.tags.push(tag_of_target(target));
    if matches!(target, Target::None) {
        return target;
    }
    let name = match target {
        Target::Absent | Target::Standing => "op-out.txt".to_string(),
        Target::Input => file_name(below(rng, parts.len())).to_string(),
        Target::Folder => "op-dir".to_string(),
        Target::Unwritable => "op-ro.txt".to_string(),
        Target::BelowFile if parts.is_empty() => "op-out.txt/deep".to_string(),
        Target::BelowFile => format!("{}/deep", file_name(below(rng, parts.len()))),
        Target::NullDevice => "/dev/null".to_string(),
        Target::None => String::new(),
    };
    match target {
        Target::Standing => plan
            .files
            .push((name.as_bytes().to_vec(), b"OLD\n".to_vec())),
        Target::Folder => plan.folders.push(name.as_bytes().to_vec()),
        Target::Unwritable => plan
            .readonlys
            .push((name.as_bytes().to_vec(), b"HELD\n".to_vec())),
        Target::BelowFile => {
            let above = name.split('/').next().unwrap_or_default().to_string();
            if !plan
                .files
                .iter()
                .any(|(file, _)| file.as_slice() == above.as_bytes())
            {
                plan.files
                    .push((above.as_bytes().to_vec(), b"x\n".to_vec()));
            }
        }
        Target::None | Target::Absent | Target::Input | Target::NullDevice => {}
    }
    plan.args
        .push(pick(rng, &["-o", "-o", "--output"]).to_string());
    plan.args.push(name.clone());
    if chance(rng, 20) {
        // The same name twice asks nothing new of either program. Another name is the sentence
        // about two output files.
        let other = if chance(rng, 50) {
            name
        } else {
            "op-second.txt".to_string()
        };
        plan.args.push(pick(rng, &["-o", "--output"]).to_string());
        plan.args.push(other);
        plan.tags.push("o-twice");
    }
    target
}

/// The findings one locale of one run collected.
#[derive(Default, Clone, Copy)]
struct Counts {
    hard: usize,
    soft: usize,
}

/// The differences one run collected.
struct Tally {
    kinds: BTreeMap<&'static str, usize>,
    /// The findings of each locale the run compared, so that every locale of every seed reports a
    /// count of its own.
    locales: BTreeMap<&'static str, Counts>,
    prints: Vec<String>,
    /// The wordings of the soft findings, with how often each one stands.
    soft_shapes: BTreeMap<String, usize>,
    /// The command line of the first case of every soft wording.
    soft_first: BTreeMap<String, String>,
    hard: usize,
    soft: usize,
}

impl Tally {
    /// `count` records one reported case of `locale`: its kind, its total, and its print while the
    /// run has room for it.
    fn count(&mut self, locale: &'static str, kind: &'static str, report: String) {
        *self.kinds.entry(kind).or_insert(0) += 1;
        if kind == "WordsText" {
            self.soft += 1;
            self.locales.entry(locale).or_default().soft += 1;
            let shape = words_shape(&report);
            *self.soft_shapes.entry(shape.clone()).or_insert(0) += 1;
            self.soft_first
                .entry(shape)
                .or_insert_with(|| args_of(&report));
            if self.soft <= MAX_SOFT_PRINT {
                self.prints.push(report);
            }
        } else {
            self.hard += 1;
            self.locales.entry(locale).or_default().hard += 1;
            if self.hard <= MAX_PRINT {
                self.prints.push(report);
            }
        }
    }
}

/// `words_shape` returns the messages on standard error of one report, joined by a tab, which is
/// the wording a soft finding differs in.
fn words_shape(report: &str) -> String {
    let mut shapes = Vec::new();
    let mut rest = report;
    while let Some(from) = rest.find("stderr \"") {
        let from = from + "stderr \"".len();
        let body = &rest[from..];
        let mut words = String::new();
        let mut taken = 0usize;
        let mut escaped = false;
        for (index, letter) in body.char_indices() {
            if escaped {
                words.push(letter);
                escaped = false;
                taken = index + letter.len_utf8();
                continue;
            }
            if letter == '\\' {
                words.push(letter);
                escaped = true;
                taken = index + letter.len_utf8();
                continue;
            }
            if letter == '"' {
                break;
            }
            words.push(letter);
            taken = index + letter.len_utf8();
        }
        shapes.push(words);
        rest = &rest[from + taken..];
    }
    shapes.join("\t")
}

/// `compare_drawn` draws the command lines of `seed`, runs each on both programs in both locales,
/// prints what differs, and asks that no hard difference stands.
fn compare_drawn(test: &str, seed: u64, cases: usize) {
    common::forget_missing_folder_runs();
    let locales = [LOCALE_C, LOCALE_UTF8];
    let workers = WORKERS.min(cases.max(1));
    let chunk = cases.div_ceil(workers);
    let parts: Vec<Vec<(&'static str, &'static str, String)>> = thread::scope(|scope| {
        let joins: Vec<_> = (0..workers)
            .map(|worker| {
                let from = (worker * chunk).min(cases);
                let to = (from + chunk).min(cases);
                scope.spawn(move || {
                    (from..to)
                        .flat_map(|index| run_case(index, seed, &locales))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        joins.into_iter().map(|join| join.join().unwrap()).collect()
    });
    let mut tally = Tally::new();
    for part in parts {
        for (locale, kind, line) in part {
            tally.count(locale, kind, line);
        }
    }
    println!("{test}: {cases} command lines in the locales {locales:?}, seed {seed:#x}");
    for locale in locales {
        let counts = tally.locales.get(locale).copied().unwrap_or_default();
        println!(
            "{test}: {locale}: {} hard and {} soft differences",
            counts.hard, counts.soft
        );
    }
    for (kind, count) in &tally.kinds {
        println!("{test}: {count} differences of kind {kind}");
    }
    println!(
        "{test}: {} runs were accepted where the reference dies on a signal after the words about \
         the folder of `-T`",
        common::missing_folder_runs()
    );
    for line in &tally.prints {
        println!("{line}");
    }
    for (shape, count) in &tally.soft_shapes {
        println!("{test}: {count} soft findings of one wording: {shape}");
        if let Some(args) = tally.soft_first.get(shape) {
            println!("{test}: first case of that wording: {args}");
        }
    }
    assert_eq!(
        tally.hard, 0,
        "{test}: the words of two failures are the soft findings, {0} of them, and stand in the OP \
         lines above; {test} asks for no hard difference and found {1} (the seed is {seed:#x})",
        tally.soft, tally.hard
    );
}

impl Tally {
    /// `new` returns a tally that has compared nothing yet.
    fn new() -> Tally {
        Tally {
            kinds: BTreeMap::new(),
            locales: BTreeMap::new(),
            prints: Vec::new(),
            soft_shapes: BTreeMap::new(),
            soft_first: BTreeMap::new(),
            hard: 0,
            soft: 0,
        }
    }
}

/// `run_case` compares both programs on case `index` of `seed` in every locale, and returns one
/// report for each difference it found, each with the locale it came from.
fn run_case(
    index: usize,
    seed: u64,
    locales: &[&'static str],
) -> Vec<(&'static str, &'static str, String)> {
    let plan = draw(index as u64, seed);
    let mut found = Vec::new();
    for &locale in locales {
        let case = plan.case(locale);
        if let Some(drift) = drift("operands", &case) {
            found.push((
                locale,
                drift.kind.name(),
                format!(
                    "OP|{}|{index}|{locale}|args={:?}|tags={:?}|stdin={}|files={:?}|{}",
                    drift.kind.name(),
                    plan.args,
                    plan.tags,
                    plan.stdin.as_deref().map_or_else(
                        || "none".to_string(),
                        |bytes| common::report_bytes(bytes, Some(200)),
                    ),
                    plan.files
                        .iter()
                        .map(|(name, bytes)| (
                            String::from_utf8_lossy(name).into_owned(),
                            common::report_bytes(bytes, Some(200)),
                        ))
                        .collect::<Vec<_>>(),
                    drift.report,
                ),
            ));
        }
    }
    found
}

#[test]
fn drawn_output_files_and_operands_answer_like_the_reference_in_the_two_locales() {
    compare_drawn(
        "drawn_output_files_and_operands_answer_like_the_reference_in_the_two_locales",
        SEED,
        CASES,
    );
}

#[test]
#[ignore = "a large count of command lines over the files around the input, run with --ignored \
            when a machine may spend an hour"]
fn many_drawn_output_files_and_operands_answer_like_the_reference_in_the_two_locales() {
    compare_drawn(
        "many_drawn_output_files_and_operands_answer_like_the_reference_in_the_two_locales",
        SEED,
        WIDE,
    );
}

#[test]
#[ignore = "a large count of command lines of another seed, run with --ignored when a machine may \
            spend an hour"]
fn many_drawn_output_files_and_operands_of_the_second_seed_answer_like_the_reference() {
    compare_drawn(
        "many_drawn_output_files_and_operands_of_the_second_seed_answer_like_the_reference",
        SEED_B,
        WIDE,
    );
}

/// The draw has to reach every corner of the files around the input, or a run of thousands of
/// command lines could pass on a corner it never entered.
#[test]
fn the_draw_reaches_every_input_shape_way_of_naming_and_kind_of_output_file() {
    let mut shapes = BTreeSet::new();
    let mut namings = BTreeSet::new();
    let mut outputs = BTreeSet::new();
    for index in 0..2_000_u64 {
        let plan = draw(index, SEED);
        let mut seen = plan.tags.iter().copied();
        shapes.insert(seen.next().unwrap_or_default());
        namings.insert(seen.next().unwrap_or_default());
        outputs.insert(seen.next().unwrap_or_default());
    }
    for shape in [
        "nothing",
        "empty-file",
        "one-byte",
        "one-line",
        "among-empty",
        "lines",
        "zeroed",
        "merge",
        "spill",
    ] {
        assert!(
            shapes.contains(shape),
            "no drawn case read an input of {shape}"
        );
    }
    for naming in [
        "files",
        "dash",
        "two-dashes",
        "dash-among",
        "double-dash",
        "plus-operand",
        "position-form",
        "files0-from",
    ] {
        assert!(
            namings.contains(naming),
            "no drawn case named its operands the way of {naming}"
        );
    }
    for target in [
        "o-absent",
        "o-standing",
        "o-input",
        "o-folder",
        "o-unwritable",
        "o-below-file",
        "o-null-device",
    ] {
        assert!(
            outputs.contains(target),
            "no drawn case wrote the result of `-o` to {target}"
        );
    }
}

/// The file of `-o` that is an input of the same run keeps the lines the run read: the name is
/// opened before the sort and emptied only once the result is written to it, so the lines have to
/// be read out of it first.
#[test]
fn the_file_of_o_that_is_an_input_holds_the_lines_the_run_read() {
    let cases = [
        Case::line(&["-o", "op-a.txt", "op-a.txt"]).file(b"op-a.txt", b"b\na\n"),
        Case::line(&["-o", "op-a.txt", "op-a.txt", "op-b.txt"])
            .file(b"op-a.txt", b"c\na\n")
            .file(b"op-b.txt", b"b\n"),
        Case::line(&["-o", "op-a.txt", "-"]).file(b"op-a.txt", b"q\n"),
        Case::line(&["-n", "-o", "op-a.txt", "op-a.txt"]).file(b"op-a.txt", b"10\n2\n30\n1\n"),
    ];
    common::check(
        "the_file_of_o_that_is_an_input_holds_the_lines_the_run_read",
        None,
        &cases,
    );
}

/// The file of `-o` is emptied only where a byte of the result reached it. A result of no byte
/// leaves the bytes that stood in the file standing. A merge writes the file it was given even
/// when every input holds no line, because its merge always hands the file to the writer.
#[test]
fn the_file_of_o_is_emptied_only_where_a_byte_of_the_result_reached_it() {
    let standing = |args: &[&str]| {
        Case::line(args)
            .file(b"op-a.txt", b"")
            .file(b"op-out.txt", b"OLD\n")
    };
    let cases = [
        standing(&["-o", "op-out.txt", "op-a.txt"]),
        standing(&["-o", "op-out.txt", "op-a.txt", "-S", "1"]),
        standing(&["-u", "-o", "op-out.txt", "op-a.txt"]),
        Case::line(&["-o", "op-out.txt", "nope.txt"]).file(b"op-out.txt", b"OLD\n"),
        Case::line(&["-o", "op-out.txt"]).file(b"op-out.txt", b"OLD\n"),
        Case::line(&["-m", "-o", "op-out.txt", "op-m1.txt", "op-m2.txt"])
            .file(b"op-m1.txt", b"")
            .file(b"op-m2.txt", b"")
            .file(b"op-out.txt", b"OLD\n"),
        Case::line(&["-m", "-u", "-o", "op-out.txt", "op-m1.txt", "op-m2.txt"])
            .file(b"op-m1.txt", b"")
            .file(b"op-m2.txt", b"")
            .file(b"op-out.txt", b"OLD\n"),
    ];
    common::check(
        "the_file_of_o_is_emptied_only_where_a_byte_of_the_result_reached_it",
        None,
        &cases,
    );
}

/// The file of `-o` that is a folder can hold no result, and a path below a file is no path to a
/// file either. `/dev/null` takes every byte of a result and keeps none of them.
#[test]
fn a_folder_a_path_below_a_file_and_the_null_device_answer_as_files_of_o() {
    let cases = [
        Case::line(&["-o", "op-dir", "op-a.txt"])
            .file(b"op-a.txt", b"b\na\n")
            .folder(b"op-dir"),
        Case::line(&["-m", "-o", "op-dir", "op-a.txt"])
            .file(b"op-a.txt", b"a\n")
            .folder(b"op-dir"),
        Case::line(&["-o", "op-a.txt/deep", "op-a.txt"]).file(b"op-a.txt", b"b\na\n"),
        Case::line(&["-o", "op-out.txt/deep/nope", "op-a.txt"]).file(b"op-a.txt", b"b\na\n"),
        Case::line(&["-o", "/dev/null", "op-a.txt"]).file(b"op-a.txt", b"b\na\n"),
    ];
    common::check(
        "a_folder_a_path_below_a_file_and_the_null_device_answer_as_files_of_o",
        None,
        &cases,
    );
}

/// A file of `-o` that no run may write is answered as the failed write it is, with the words of
/// the system that refused the open, and the file keeps the bytes it held.
#[test]
fn a_file_of_o_that_the_run_may_not_write_is_answered_as_a_failed_write() {
    let cases = [
        Case::line(&["-o", "op-ro.txt", "op-a.txt"])
            .file(b"op-a.txt", b"b\na\n")
            .readonly(b"op-ro.txt", b"HELD\n"),
        Case::line(&["-S", "1", "-o", "op-ro.txt", "op-a.txt"])
            .file(b"op-a.txt", b"b\na\n")
            .readonly(b"op-ro.txt", b"HELD\n"),
        Case::line(&["-m", "-o", "op-ro.txt", "op-a.txt", "op-b.txt"])
            .file(b"op-a.txt", b"a\n")
            .file(b"op-b.txt", b"b\n")
            .readonly(b"op-ro.txt", b"HELD\n"),
    ];
    common::check(
        "a_file_of_o_that_the_run_may_not_write_is_answered_as_a_failed_write",
        None,
        &cases,
    );
}

/// The two options that name a check and the file of the result exclude each other, and both
/// programs say so before they read a byte. A merge is not one of them: it writes its result like
/// any other run.
#[test]
fn the_check_of_a_command_line_that_names_a_file_of_the_result_is_refused() {
    let cases = [
        Case::line(&["-c", "-o", "op-out.txt", "op-a.txt"]).file(b"op-a.txt", b"a\nb\n"),
        Case::line(&["-C", "-o", "op-out.txt", "op-a.txt"]).file(b"op-a.txt", b"a\nb\n"),
        Case::line(&["-o", "op-out.txt", "-c", "op-a.txt"]).file(b"op-a.txt", b"b\na\n"),
        Case::line(&["-m", "-o", "op-out.txt", "op-a.txt", "op-b.txt"])
            .file(b"op-a.txt", b"a\n")
            .file(b"op-b.txt", b"b\n"),
    ];
    common::check(
        "the_check_of_a_command_line_that_names_a_file_of_the_result_is_refused",
        None,
        &cases,
    );
}

/// The list of `--files0-from` is read before an input is opened, so its own answer comes first:
/// no name at all, a name of no byte, a name that is not there, and the list of `-` itself, each
/// with the file of `-o` named on the same command line.
#[test]
fn the_list_of_files0_from_answers_before_the_input_is_read() {
    let cases = [
        Case::line(&["--files0-from=op-list.txt", "-o", "op-out.txt"])
            .file(b"op-list.txt", b"")
            .file(b"op-out.txt", b"OLD\n"),
        Case::line(&["--files0-from", "op-list.txt"]).file(b"op-list.txt", b"\0"),
        Case::line(&["--files0-from", "op-list.txt"])
            .file(b"op-list.txt", b"op-a.txt\0\0")
            .file(b"op-a.txt", b"a\n"),
        Case::line(&["--files0-from=op-list.txt"]).file(b"op-list.txt", b"nope.txt\0"),
        Case::bytes(&["--files0-from=-", "-o", "op-out.txt"], b"op-a.txt\0")
            .file(b"op-a.txt", b"b\na\n")
            .file(b"op-out.txt", b"OLD\n"),
        Case::bytes(&["--files0-from=-"], b"-\0"),
        Case::line(&["--files0-from=op-list.txt", "op-a.txt"])
            .file(b"op-list.txt", b"op-a.txt\0")
            .file(b"op-a.txt", b"b\na\n"),
    ];
    common::check(
        "the_list_of_files0_from_answers_before_the_input_is_read",
        None,
        &cases,
    );
}

/// The operand `-` reads the standard input, and `-` standing twice on one command line reads the
/// same stream twice. `--` before the operands leaves every word behind it a name.
#[test]
fn an_operand_of_dash_reads_the_standard_input_and_double_dash_leaves_the_rest_as_names() {
    let cases = [
        Case::bytes(&["-", "-"], b"b\na\n"),
        Case::bytes(&["-u", "-", "-"], b"a\na\nb\n"),
        Case::bytes(&["-", "op-a.txt"], b"c\n").file(b"op-a.txt", b"a\n"),
        Case::line(&["--", "op-a.txt"]).file(b"op-a.txt", b"b\na\n"),
        Case::line(&["--", "-"]).file(b"op-a.txt", b"b\na\n"),
        Case::bytes(&["--", "-"], b"b\na\n"),
        Case::line(&["-m", "--", "op-a.txt", "op-b.txt"])
            .file(b"op-a.txt", b"a\n")
            .file(b"op-b.txt", b"b\n"),
    ];
    common::check(
        "an_operand_of_dash_reads_the_standard_input_and_double_dash_leaves_the_rest_as_names",
        None,
        &cases,
    );
}

/// An operand that starts with `+` names fields and no file, as the position form of old `sort`
/// does. The lines of these cases hold three fields each, so that the field of `+1 -2` divides
/// them and the answer is the one both programs have to give.
#[test]
fn an_operand_that_starts_with_a_plus_names_fields_and_not_a_file() {
    let fields = [
        b"x 10 p\n".to_vec(),
        b"y 2 q\n".to_vec(),
        b"z 30 r\n".to_vec(),
    ];
    let joined: Vec<u8> = fields.iter().flatten().copied().collect();
    let cases = [
        Case::line(&["+0", "op-a.txt"]).file(b"op-a.txt", b"c\na\nb\n"),
        Case::line(&["+1", "-2", "op-a.txt"]).file(b"op-a.txt", &joined),
        Case::line(&["-n", "+1", "-2", "op-a.txt"]).file(b"op-a.txt", &joined),
        Case::line(&["+1", "-2", "op-a.txt", "op-b.txt"])
            .file(b"op-a.txt", b"x 10 p\n")
            .file(b"op-b.txt", b"y 2 q\n"),
        Case::line(&["-r", "+1", "-2", "op-a.txt"]).file(b"op-a.txt", &joined),
    ];
    common::check(
        "an_operand_that_starts_with_a_plus_names_fields_and_not_a_file",
        None,
        &cases,
    );
}

/// An input of no byte, an input of one byte that no newline ends, and an input of one line are
/// each read the same way whatever stands beside them, and each leaves the same result behind.
#[test]
fn an_input_of_no_byte_one_byte_or_one_line_answers_the_same_in_the_two_programs() {
    let cases = [
        Case::line(&["-o", "op-out.txt", "op-a.txt"])
            .file(b"op-a.txt", b"")
            .file(b"op-out.txt", b"OLD\n"),
        Case::line(&["--output", "op-out.txt", "op-a.txt"])
            .file(b"op-a.txt", b"7")
            .file(b"op-out.txt", b"OLD\n"),
        Case::line(&["op-a.txt", "op-b.txt"])
            .file(b"op-a.txt", b"one line\n")
            .file(b"op-b.txt", b""),
        Case::line(&["-c", "op-a.txt"]).file(b"op-a.txt", b"7"),
        Case::line(&["-C", "-z", "op-a.txt"]).file(b"op-a.txt", b"a\0b\0"),
        Case::line(&["-z", "op-a.txt"]).file(b"op-a.txt", b"a\nb\n"),
        Case::line(&["-u", "-s", "-o", "op-out.txt", "op-a.txt", "op-b.txt"])
            .file(b"op-a.txt", b"")
            .file(b"op-b.txt", b"a\na\nb\n"),
    ];
    common::check(
        "an_input_of_no_byte_one_byte_or_one_line_answers_the_same_in_the_two_programs",
        None,
        &cases,
    );
}
