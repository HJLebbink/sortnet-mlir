//! `ssort`, a replacement for the `sort` of uutils (design decision D30). This file
//! holds what only the program needs: the files, the messages and the exit statuses.
//! The sort and the work on lines are in `sortnet-strsort`, and the keys of the
//! orders other than the byte order are in `sortnet-textorder`.
//!
//! It sorts in the locale of the run, as the `sort` of uutils does: the collation of
//! `LC_COLLATE`, the two bytes of a number of `LC_NUMERIC` and the month names of
//! `LC_TIME` come from `sortnet-textorder`, which reads them the same way.
//!
//! The words of the messages and the order of the checks follow `uu_sort` 0.10.0
//! (`src/sort.rs` and `locales/en-US.ftl`, commit 28b6856d, MIT licence).
//!
//! The exit status is 0 for success. It is 1 for a line out of order, for a failed
//! write and for a missing or unknown value of an option. It is 2 for another error.

mod cli;
mod debug;
mod external;
mod keyed;
mod output;
mod refusal;
mod sizes;
mod spill;

use std::cmp::Ordering;
use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;
use std::process::ExitCode;
use std::thread;

use clap::Parser;
use sortnet_mlir::Order;
use sortnet_strsort::lines;
use sortnet_strsort::sorted_positions;
use sortnet_textorder::quote::{named, shown};
use sortnet_textorder::{SALT_LEN, salt_from_bytes};

use crate::cli::Cli;
use crate::debug::Marks;
use crate::keyed::Keyed;
use crate::output::{Output, Written};
use crate::spill::Reached;

/// The most threads a run without `--parallel` uses.
const DEFAULT_THREADS: usize = 8;

/// The most threads a run uses at all.
const MOST_THREADS: u64 = 256;

/// The bytes of input one thread is worth. The writing of a result is the first step of a
/// run to spread its work over threads, and it does so from 8192 positions; a line is two
/// bytes at its shortest, one byte and its terminator, so 16 KiB of text is the least an
/// input can hold and still give that step two threads' worth of positions. Half of it is
/// where a second thread starts to pay for itself, and every thread above that count
/// follows one share of the bytes read after it.
const BYTES_PER_THREAD: usize = 8192;

/// A sort whose unordered end is at most this part of the text sorts only that end.
const SHORT_END: usize = 64;

/// The status a shell reports for a program that writes into a closed pipe.
const CLOSED_PIPE: u8 = 141;

/// The count of bytes of a `--random-source` file that weighs, as in the reference. A
/// source that never ends, such as `/dev/urandom`, is read to this cap and no further.
const RANDOM_SOURCE_MAX: usize = 1024 * 1024;

/// The file the salt of `-R` comes from when `--random-source` names none.
const RANDOM_DEVICE: &str = "/dev/urandom";

/// The count of bytes one read of the random source asks for.
const RANDOM_READ: usize = 8192;

/// Why a run cannot go on.
pub(crate) enum Failure {
    /// The words to print behind the program name. The status is 2.
    Message(String),
    /// The words of a write that failed. The status is 1.
    Write(String),
    /// The reader of the output went away. The run ends without words.
    ClosedPipe,
}

/// What `-c`, `-C` and `--check` ask for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Check {
    Report,
    Quiet,
}

/// `reason` returns the words of the system for `error`, without the error number.
pub(crate) fn reason(error: &io::Error) -> String {
    let words = error.to_string();
    words
        .split(" (os error")
        .next()
        .unwrap_or_default()
        .to_string()
}

/// `usage` returns the failure of a wrong command line, which points to the help.
fn usage(program: &str, words: &str) -> Failure {
    Failure::Message(format!(
        "{words}\nTry '{program} --help' for more information."
    ))
}

/// `output_file` returns the file of `-o`. Naming two files is an error.
fn output_file(cli: &Cli) -> Result<Option<&Path>, Failure> {
    let first = cli.outputs.first();
    if cli.outputs.iter().any(|output| Some(output) != first) {
        return Err(Failure::Message(
            "multiple output files specified".to_string(),
        ));
    }
    Ok(first.map(Path::new))
}

/// `check_mode` returns the check the line asks for. The last of `-c` and `--check`
/// counts, and `-C` cannot join them.
fn check_mode(cli: &Cli) -> Result<Option<Check>, Failure> {
    let incompatible =
        |letters: &str| Failure::Message(format!("options '-{letters}' are incompatible"));
    if cli.check.is_some() && cli.check_silent {
        return Err(incompatible("cC"));
    }
    // The word may be any start of `diagnose-first`, `quiet` or `silent`.
    let word = cli.check.as_ref().and_then(|words| words.first());
    let mode = if cli.check_silent || word.is_some_and(|word| word.starts_with(['q', 's'])) {
        Some(Check::Quiet)
    } else {
        cli.check.as_ref().map(|_| Check::Report)
    };
    if let Some(mode) = mode
        && !cli.outputs.is_empty()
    {
        return Err(incompatible(if mode == Check::Quiet { "Co" } else { "co" }));
    }
    Ok(mode)
}

/// `named_in_a_check` returns the words a disorder note names `line` with: the number that
/// the whole of the line reads as, where it reads as one number from end to end, and the
/// bytes of the line otherwise. The reference names a line out of order by the number it
/// read out of the line, and it reads that number the way the `C` locale writes it, whatever
/// the locale of the run: `1.50` is named `1.5` in German too, and `1,5` keeps its bytes
/// there, where a comma splits a number.
fn named_in_a_check(line: &[u8]) -> String {
    std::str::from_utf8(line)
        .ok()
        .and_then(number_of_the_whole_line)
        .unwrap_or_else(|| String::from_utf8_lossy(line).into_owned())
}

/// `number_of_the_whole_line` returns the words of the number that `text` is from end to
/// end, or None when a byte of it stands outside the number. A number is written the
/// shortest way that reads back as itself, so `007.500` becomes `7.5` and `1E3` `1000`.
///
/// Two readings answer, and they differ for a zero only. Text of digits behind an optional
/// sign is a whole number, which knows no negative zero, so `-0` is named `0`. Any other
/// text is a float, which has a negative zero, so `-0.0` is named `-0`. A float past the
/// largest one an address holds becomes an infinity and one below the smallest becomes a
/// zero that keeps its sign, which is why `1e999` is named `inf` and `-1e-999999` `-0`.
fn number_of_the_whole_line(text: &str) -> Option<String> {
    let whole = match is_digits_behind_a_sign(text) {
        true => text.parse::<i128>().ok().map(|whole| whole as f64),
        false => None,
    };
    whole
        .or_else(|| text.parse::<f64>().ok())
        .map(|value| format!("{value}"))
}

/// `is_digits_behind_a_sign` answers whether `text` is one or more digits, with an optional
/// sign before them and nothing else.
fn is_digits_behind_a_sign(text: &str) -> bool {
    let digits = text.strip_prefix(['+', '-']).unwrap_or(text);
    !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit())
}

/// `named_in_a_message` returns the name of `file` as the words of a run write it. A name that is
/// a number is written as that number, which is how the reference writes the name `1.40` as `1.4`
/// and the name `+1.40` as `1.4` too: what a run names in these words is the number, not the bytes
/// a shell was typed with. Any other name keeps its bytes, between quotes only where a blank or a
/// special character asks for them.
pub(crate) fn named_in_a_message(file: &OsStr) -> String {
    let text = file.to_string_lossy();
    number_of_the_whole_line(&text).unwrap_or_else(|| shown(file))
}

/// `open` returns the input `file`, where `-` names standard input. A file that does
/// not open gives the message that starts with `opening`.
fn open(file: &OsStr, opening: &str) -> Result<Box<dyn Read>, Failure> {
    if file == "-" {
        return Ok(Box::new(io::stdin().lock()));
    }
    let open = File::open(file).map_err(|error| open_failed(opening, file, error))?;
    Ok(Box::new(open))
}

/// `open_failed` returns the failure of an input `file` that `error` stopped opening, with
/// the words of the system, the error number, and `opening` in front of the name.
fn open_failed(opening: &str, file: &OsStr, error: io::Error) -> Failure {
    Failure::Message(format!(
        "{opening}: {}: {}",
        named_in_a_message(file),
        reason(&error)
    ))
}

/// `read_failed` returns the failure of a read. Its words are those of the system,
/// with the error number.
fn read_failed(error: io::Error) -> Failure {
    Failure::Message(error.to_string())
}

/// The bytes one read of a run that keeps every line in memory takes from an input.
const READ_CHUNK: usize = 64 * 1024;

/// `read` appends the content of `file` to `text`, in asks of no more than [`READ_CHUNK`]
/// bytes. A read that covers a file cut short while it is read is answered by the system
/// from the file size it took when the read began, and the bytes it has not reached when
/// the cut lands can come back zeroed. The reference keeps its asks small, which is why
/// it is never seen to write such bytes; one whole-file ask makes the same answer likely.
/// Each ask lands in the spare room of `text` itself, so no byte is copied twice.
fn read(file: &OsStr, opening: &str, text: &mut Vec<u8>) -> Result<(), Failure> {
    let mut reader = open(file, opening)?;
    loop {
        let count = (&mut reader)
            .take(READ_CHUNK as u64)
            .read_to_end(text)
            .map_err(read_failed)?;
        if count == 0 {
            return Ok(());
        }
    }
}

/// `cannot_read` returns the failure of a read that `error` stopped, whose message names
/// the file that was read.
fn cannot_read(file: &OsStr, error: io::Error) -> Failure {
    open_failed("cannot read", file, error)
}

/// `read_files` appends the bytes of every input `file` to `text`, each of them ended by
/// `terminator`.
fn read_files(files: &[OsString], text: &mut Vec<u8>, terminator: u8) -> Result<(), Failure> {
    for file in files {
        let start = text.len();
        read(file, "cannot read", text)?;
        behind_a_terminator(text, start, terminator);
    }
    Ok(())
}

/// `behind_a_terminator` ends the bytes of one input by `terminator` where those bytes
/// wrote something and stopped without one, so that the last line of that input stands in
/// the text like every other line. `start` is where the bytes of that input begin.
fn behind_a_terminator(text: &mut Vec<u8>, start: usize, terminator: u8) {
    // The last line of a file ends there, with or without its terminator.
    if text.len() > start && text.last() != Some(&terminator) {
        text.push(terminator);
    }
}

/// `random_salt` returns the 16 bytes that `-R` draws its order from: the content of
/// the file of `--random-source`, or the bytes of the random device. Every byte of the
/// file weighs, so the same file gives the same order again.
fn random_salt(source: Option<&OsStr>) -> Result<[u8; SALT_LEN], Failure> {
    let path = source.unwrap_or(OsStr::new(RANDOM_DEVICE));
    let mut reader = open(path, "open failed")?;
    let mut content = Vec::new();
    let mut buffer = [0u8; RANDOM_READ];
    loop {
        let room = RANDOM_SOURCE_MAX - content.len();
        if room == 0 {
            break;
        }
        let count = reader
            .read(&mut buffer[..room.min(RANDOM_READ)])
            .map_err(|error| cannot_read(path, error))?;
        if count == 0 {
            break;
        }
        content.extend_from_slice(&buffer[..count]);
    }
    Ok(salt_from_bytes(&content))
}

/// `read_list` appends the bytes of the file of `--files0-from` to `names`. The list
/// stands in the words of a read that failed, which is what uutils has for it.
fn read_list(list: &OsStr, names: &mut Vec<u8>) -> Result<(), Failure> {
    open(list, "open failed")?
        .read_to_end(names)
        .map_err(|error| cannot_read(list, error))
        .map(drop)
}

/// `input_files` returns the files of the run: the operands, the names in the file of
/// `--files0-from`, or standard input.
fn input_files(cli: &Cli, program: &str) -> Result<Vec<OsString>, Failure> {
    let Some(list) = &cli.files0_from else {
        if cli.files.is_empty() {
            return Ok(vec![OsString::from("-")]);
        }
        return Ok(cli.files.clone());
    };
    if let Some(operand) = cli.files.first() {
        return Err(usage(
            program,
            &format!(
                "extra operand {}\nfile operands cannot be combined with --files0-from",
                named(operand)
            ),
        ));
    }
    let mut names = Vec::new();
    read_list(list, &mut names)?;
    // A last name without its zero byte counts too.
    if names.last().is_some_and(|&last| last != 0) {
        names.push(0);
    }
    let shown = shown(list);
    let files = lines::split(&names, 0, 1)
        .into_iter()
        .enumerate()
        .map(|(index, name)| match name {
            b"-" => Err(Failure::Message(
                "when reading file names from standard input, no file name of '-' allowed"
                    .to_string(),
            )),
            [] => Err(Failure::Message(format!(
                "{shown}:{}: invalid zero-length file name",
                index + 1
            ))),
            name => Ok(os_string(name)),
        })
        .collect::<Result<Vec<_>, _>>()?;
    if files.is_empty() {
        return Err(Failure::Message(format!("no input from {}", named(list))));
    }
    Ok(files)
}

/// `os_string` returns the file name that the bytes `name` spell.
fn os_string(name: &[u8]) -> OsString {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStringExt;
        OsString::from_vec(name.to_vec())
    }
    #[cfg(not(unix))]
    {
        OsString::from(String::from_utf8_lossy(name).into_owned())
    }
}

/// What the lines of a text are sorted by.
enum By<'a> {
    /// The keys that the compare of `keyed` reads out of every line.
    Keys(&'a Keyed),
    /// The bytes of the lines themselves, beside the place in the text of the first line
    /// that does not follow the line before it, or None for a text that already follows
    /// itself.
    Bytes(Option<usize>),
}

/// `out_of_order` answers whether `line` does not follow `before`, which is the order of
/// `order` turned around by `-r`, and with `unique` the answer equal for two lines that
/// hold the same bytes.
fn out_of_order(order: Order, unique: bool) -> impl Fn(&[u8], &[u8]) -> bool {
    let wrong = match order {
        Order::Ascending => Ordering::Greater,
        Order::Descending => Ordering::Less,
    };
    move |before, line| {
        let found = before.cmp(line);
        found == wrong || (unique && found == Ordering::Equal)
    }
}

/// `write_sorted` writes the lines of `text` in the order of `by` through `sink`. With
/// `unique`, only the first line of each group of equal lines stays.
fn write_sorted(
    sink: &mut dyn Write,
    text: &[u8],
    by: By<'_>,
    terminator: u8,
    order: Order,
    unique: bool,
    threads: usize,
) -> io::Result<()> {
    match by {
        By::Keys(keyed) => keyed.write_ordered(sink, text, terminator, unique, threads),
        By::Bytes(place) => {
            write_sorted_bytes(sink, text, place, terminator, order, unique, threads)
        }
    }
}

/// `write_sorted_bytes` writes the lines of `text` in their byte order through `sink`.
/// `place` is the place in `text` of the first line that does not follow the line before
/// it, or None for a text that already follows itself. With `unique`, each line stays once.
fn write_sorted_bytes(
    sink: &mut dyn Write,
    text: &[u8],
    place: Option<usize>,
    terminator: u8,
    order: Order,
    unique: bool,
    threads: usize,
) -> io::Result<()> {
    // An input that is already in order is the output.
    let Some(place) = place else {
        return sink.write_all(text);
    };
    let (ordered, end) = text.split_at(place);
    if end.len() <= text.len() / SHORT_END {
        let tail = lines::split(end, terminator, threads);
        let mut positions = sorted_positions(&tail, threads);
        if order == Order::Descending {
            positions.reverse();
        }
        let rest: Vec<(&[u8], &[u8])> = positions
            .iter()
            .map(|&position| (tail[position as usize], tail[position as usize]))
            .collect();
        // The head is written as it stands and every inserted line goes through the buffer
        // of the writer, so the merged text is never gathered in memory.
        return lines::write_inserted(sink, ordered, &rest, terminator, unique, |line, &other| {
            match order {
                Order::Ascending => line.cmp(other),
                Order::Descending => other.cmp(line),
            }
        });
    }
    let all = lines::split(text, terminator, threads);
    let mut positions = sorted_positions(&all, threads);
    // Equal lines hold the same bytes, so reversing them changes no output.
    if order == Order::Descending {
        positions.reverse();
    }
    if unique {
        positions.dedup_by_key(|position| all[*position as usize]);
    }
    lines::write_ordered(sink, &all, &positions, terminator, threads)
}

/// `default_threads` returns the count of threads a run that reads `bytes` starts when the
/// command line names no `--parallel`. The rule: one thread for each `BYTES_PER_THREAD`
/// share of the bytes read, never more than `cores` and never more than
/// `DEFAULT_THREADS`, and one thread for an input too small to fill two of them.
///
/// `cores` names the CPUs the process may run on, already held within the cap. It is asked
/// for only where its answer can change the count, so a run of a small input ends without
/// asking the machine anything. An input whose size is not to be had, standard input
/// behind a pipe for example, takes `cores`: the run has to be ready for the work it
/// cannot see.
fn default_threads(bytes: Option<usize>, cores: impl FnOnce() -> usize) -> usize {
    let Some(bytes) = bytes else {
        return cores();
    };
    let shares = bytes / BYTES_PER_THREAD;
    if shares < 2 {
        return 1;
    }
    if shares >= DEFAULT_THREADS {
        return DEFAULT_THREADS;
    }
    shares.min(cores())
}

/// `run` does what the command line asks for and returns the exit status. `arguments` are
/// the arguments the option parser was handed, and `rewritten` the pairs of the old
/// `+POS1 [-POS2]` form that the walk over the arguments rewrote.
fn run(
    cli: &Cli,
    program: &str,
    arguments: &[OsString],
    rewritten: &[sortnet_textorder::fields::RewrittenKey],
) -> Result<ExitCode, Failure> {
    let output = output_file(cli)?;
    let files = input_files(cli, program)?;
    if let Some(message) = cli.incompatible() {
        return Err(Failure::Message(message));
    }
    // The reference reads the sizes before it weighs the check options, so a line with a
    // size no parser reads and a check that excludes an option is refused for its size.
    let sizes = sizes::sizes(cli, program, &files)?;
    let check = check_mode(cli)?;
    if check.is_some()
        && let Some(extra) = files.get(1)
    {
        return Err(usage(
            program,
            &format!("extra operand {} not allowed with -c", named(extra)),
        ));
    }
    if let Some(words) = cli.separator_problem() {
        return Err(usage(program, &words));
    }
    // The keys are read before any file is opened, as in the reference, which answers a
    // wrong key definition before it looks at an input.
    let keys = keyed::keys(cli)?;
    // The reference asks for its folder of temporary files only once the two buffers it
    // reads its inputs into are both full. A run whose inputs end inside them never sees a
    // folder, so a name of `-T` that is not there costs nothing in such a run. A merge reads
    // no such buffer, but it goes to the same code as the merge of the reference, which marks
    // the lines it writes as they leave the heap. A `--debug` of a sort goes the same way: the
    // marking of the reference is nothing but the writer of its merge, so a run that spills
    // marks the lines of every pass, and only a run that stays in memory marks each line once.
    let reached = external::reached(cli, &sizes, &files);
    let external = cli.merge || reached != Reached::Stays;
    // uutils looks at every input before it reads one and before it makes the file of
    // `-o`, so a run that can do neither names the first input that cannot be opened. One
    // input asks for no separate look: its own read is the very open. A `--debug` takes
    // the look even for one input, because its notes come after the look and uutils writes
    // no note for an input it cannot read.
    if external || files.len() > 1 || cli.debug {
        for file in &files {
            open(file, "cannot read")?;
        }
    }
    let mut written = Output::open(output)?;
    // The notes on the command line go out before the first line is read, as in the
    // reference, which writes them while it still holds nothing.
    if cli.debug {
        debug::notes(program, cli, keys.as_deref(), arguments, rewritten);
    }
    // The locale is read here, once, before the threads of the run start: asking the C
    // library for the month names chooses the locale of the whole process. Only an order of
    // `-M` reads the month names, so a run that names no such order asks for none.
    let months = cli.modes().month || keyed::reads_month_names(keys.as_deref());
    let locale = sortnet_textorder::Locale::detect(months);
    let cores =
        || thread::available_parallelism().map_or(1, |count| count.get().min(DEFAULT_THREADS));
    let threads = cli.parallel.map_or_else(
        || default_threads(sizes.read, cores),
        |count| count.min(MOST_THREADS) as usize,
    );
    let order = if cli.reverse {
        Order::Descending
    } else {
        Order::Ascending
    };
    let terminator = cli.terminator();
    // The salt is drawn before any input is opened, as in the reference, which asks for
    // the file of `--random-source` before it looks at an input. A `-R` of one key draws
    // the same salt as a `-R` of the whole command.
    let salt = if cli.modes().random || keyed::draws_a_salt(keys.as_deref()) {
        Some(random_salt(cli.random_source.as_deref())?)
    } else {
        None
    };
    let keyed = Keyed::of(cli, &locale, keys.as_deref(), salt);
    // What `--debug` marks under each line goes together with the keys that order it, so
    // that a line always carries the marking of the very part its order read.
    let marks = cli
        .debug
        .then(|| Marks::of(cli, &locale, keys.as_deref(), salt));

    // Under `-m` uutils merges without looking at the order of the lines it takes, so a
    // `-c` of that run writes the merge and names no line out of order. The checks above
    // still answer, because they are about the command line and not about the lines.
    if let Some(check) = check.filter(|_| !cli.merge) {
        return checked(
            program, &files[0], &keyed, check, order, cli.unique, terminator,
        );
    }

    // The reference asks whether the program of `--compress-program` runs as part of the
    // run that reads the inputs, whether or not that run ever writes a temporary file. A
    // run that keeps every line in memory therefore owes the same words, which a merge
    // does not: the merge of the reference never asks.
    let compress = external::compressed(program, cli);
    let text = if external {
        // Every line a merge hands out of a `--debug` run carries its marking, of the last pass
        // and of every pass before it, which is how the reference writes what leaves its merge.
        // The marking goes with the order that read the line, so it is the one writer here.
        let draw = marks.as_ref().map(debug::marked);
        let print = draw
            .as_ref()
            .map(|draw| draw as &(dyn Fn(&mut dyn Write, &[u8]) -> io::Result<()> + Sync));
        let whole = external::run(
            cli,
            &files,
            output,
            &sizes,
            keyed.as_ref(),
            threads,
            compress,
            reached,
            print,
        )?;
        let Some(text) = whole else {
            return Ok(ExitCode::SUCCESS);
        };
        text
    } else {
        // The sizes of the inputs, where known, reserve the whole text at once, with room
        // for the terminator each file may lack.
        let mut text = Vec::with_capacity(sizes.read.map_or(0, |bytes| bytes + files.len()));
        read_files(&files, &mut text, terminator)?;
        text
    };
    // An input of the byte order that already follows itself is its own output, and the
    // asking reads the bytes of the input rather than the file the result goes to. Every
    // line of the text stands behind a terminator, and the bytes behind the last one are no
    // line, so the asking walks the text in place.
    let by = match &keyed {
        Some(keyed) => By::Keys(keyed),
        None => By::Bytes(lines::adjacent_disorder(
            &text,
            terminator,
            out_of_order(order, cli.unique),
        )),
    };
    written.write_sorted(
        |sink| write_sorted(sink, &text, by, terminator, order, cli.unique, threads),
        terminator,
        marks.as_ref().map_or(Written::Plain, Written::Marked),
    )?;
    Ok(ExitCode::SUCCESS)
}

/// `checked` answers the check of one input `file`: the `-c`, `-C` or `--check=WORD` of a
/// run that does not merge. The status of the run says what the words say, and `-c` alone
/// names the first line out of order.
fn checked(
    program: &str,
    file: &OsStr,
    keyed: &Option<Keyed>,
    check: Check,
    order: Order,
    unique: bool,
    terminator: u8,
) -> Result<ExitCode, Failure> {
    let input = open(file, "cannot read")?;
    // A read that fails after the open ends the checking where it stands, with no line out
    // of order named: the reference reads on a thread of its own that reports its failure to
    // no one, so a folder, a device that refuses a read or a file that breaks halfway reads
    // as a file that follows itself.
    let disorder = match keyed {
        None => lines::first_out_of_order(input, terminator, order, unique),
        Some(keyed) => keyed.first_disorder(input, terminator, unique),
    }
    .unwrap_or(None);
    let Some(disorder) = disorder else {
        return Ok(ExitCode::SUCCESS);
    };
    if check == Check::Report {
        // The status already says what the words say.
        let _ = writeln!(
            io::stderr(),
            "{program}: {}:{}: disorder: {}",
            named_in_a_message(file),
            disorder.number,
            named_in_a_check(&disorder.line)
        );
    }
    Ok(ExitCode::from(1))
}

fn main() -> ExitCode {
    // The arguments as the shell gave them, before the old form became `-k` definitions.
    let called: Vec<OsString> = std::env::args_os().collect();
    // The messages name the program as it was called, without its folder.
    let program = called
        .first()
        .and_then(|name| {
            let name = Path::new(name).file_name()?;
            Some(name.to_string_lossy().into_owned())
        })
        .unwrap_or_else(|| String::from("ssort"));
    // The old `+POS1 [-POS2]` form becomes a `-k` definition before the option parser reads
    // the arguments, as in the reference, which walks its arguments for that form first.
    let (arguments, rewritten) =
        sortnet_textorder::fields::rewrite_legacy_arguments(called.clone());
    let cli = match Cli::try_parse_from(&arguments) {
        Ok(cli) => cli,
        // The words of a refusal and the status of it both come from `refusal`, which words the
        // report the way the reference words it.
        Err(error) => return ExitCode::from(refusal::report(&error)),
    };
    // A merge or an external sort keeps its temporary files until the run ends, and a
    // signal must not leave them behind. The answers of uutils cover `SIGHUP`, `SIGINT`
    // and `SIGTERM`, and end the program with its status 2; `sortnet_extsort` installs
    // them with its first private folder, as `init_tmp_dir` of uutils does, so a run
    // that never spills has no handler, dies by the signal it was sent, and keeps the
    // descriptors an answer would need for its inputs.
    let code = ended(&cli, &program, &arguments, &rewritten);
    sortnet_extsort::remove_temporary_files();
    code
}

/// `ended` returns the status of the run, with the words uutils has for a failure.
/// `arguments` are the arguments the option parser was handed and `rewritten` the pairs of
/// the old `+POS1 [-POS2]` form that the walk over those arguments rewrote.
fn ended(
    cli: &Cli,
    program: &str,
    arguments: &[OsString],
    rewritten: &[sortnet_textorder::fields::RewrittenKey],
) -> ExitCode {
    let (words, status) = match run(cli, program, arguments, rewritten) {
        Ok(status) => return status,
        Err(Failure::ClosedPipe) => return ExitCode::from(CLOSED_PIPE),
        Err(Failure::Message(words)) => (words, 2),
        Err(Failure::Write(words)) => (words, 1),
    };
    eprintln!("{program}: {words}");
    ExitCode::from(status)
}

#[cfg(test)]
mod tests {
    use super::{
        BYTES_PER_THREAD, DEFAULT_THREADS, behind_a_terminator, default_threads, out_of_order,
    };
    use sortnet_mlir::Order;
    use sortnet_strsort::lines;

    /// `on` returns the count of threads a run of an input of `bytes` picks on a machine
    /// that offers `cores` of them.
    fn on(bytes: usize, cores: usize) -> usize {
        default_threads(Some(bytes), || cores)
    }

    #[test]
    fn an_input_below_two_shares_of_the_bytes_one_thread_is_worth_sorts_on_one() {
        for bytes in [0, 1, BYTES_PER_THREAD, 2 * BYTES_PER_THREAD - 1] {
            assert_eq!(on(bytes, DEFAULT_THREADS), 1, "{bytes} bytes");
        }
    }

    #[test]
    fn one_thread_more_is_started_for_each_share_of_the_bytes_read() {
        for shares in 2..DEFAULT_THREADS {
            let bytes = shares * BYTES_PER_THREAD;
            assert_eq!(on(bytes, DEFAULT_THREADS), shares, "{bytes} bytes");
        }
    }

    #[test]
    fn the_count_of_threads_never_passes_the_cap_of_a_run_without_the_option() {
        for shares in [DEFAULT_THREADS, DEFAULT_THREADS + 1, 10 * DEFAULT_THREADS] {
            let bytes = shares * BYTES_PER_THREAD;
            assert_eq!(on(bytes, DEFAULT_THREADS), DEFAULT_THREADS, "{bytes} bytes");
        }
    }

    #[test]
    fn the_count_of_threads_never_passes_the_cpus_the_process_may_run_on() {
        let bytes = 4 * BYTES_PER_THREAD;
        for cores in [1, 2, 3] {
            assert_eq!(on(bytes, cores), cores.min(4), "{cores} cpus");
        }
    }

    #[test]
    fn an_input_whose_size_is_not_to_be_had_is_ready_for_the_work_it_cannot_see() {
        assert_eq!(default_threads(None, || DEFAULT_THREADS), DEFAULT_THREADS);
        assert_eq!(default_threads(None, || 3), 3);
    }

    #[test]
    fn a_small_input_ends_without_asking_the_machine_for_its_cpus() {
        let asked = std::cell::Cell::new(false);
        let small = default_threads(Some(2 * BYTES_PER_THREAD - 1), || {
            asked.set(true);
            DEFAULT_THREADS
        });
        assert_eq!(small, 1);
        assert!(!asked.get(), "a run of one thread asks the machine nothing");
        default_threads(Some(2 * BYTES_PER_THREAD), || {
            asked.set(true);
            DEFAULT_THREADS
        });
        assert!(asked.get(), "a run that could start a second thread asks");
    }

    /// The bodies of the inputs of a run: none, an open line out of order, lines that
    /// follow one another, and lines with a repeat among them.
    const BODIES: [&[u8]; 4] = [b"", b"b\na", b"a\nb\n", b"m\nm\nl\n"];

    /// `text_of` returns the text a run makes of `bodies`: the bytes of each body behind
    /// the bytes before it, every body that wrote bytes ended by `terminator`.
    fn text_of(bodies: &[&[u8]], terminator: u8) -> Vec<u8> {
        let mut text = Vec::new();
        for body in bodies {
            let start = text.len();
            text.extend_from_slice(body);
            behind_a_terminator(&mut text, start, terminator);
        }
        text
    }

    #[test]
    fn the_text_a_run_makes_of_the_inputs_ends_with_the_terminator() {
        for terminator in [b'\n', 0] {
            let text = text_of(&BODIES, terminator);
            assert!(
                text.is_empty() || text.last() == Some(&terminator),
                "a text whose last byte is no terminator leaves an open line behind the \
                 last terminator for the check of the order"
            );
        }
    }

    /// `cuts` returns every place in `text` where a piece can end: the place before the
    /// first byte, every place behind a terminator, and the place behind the last byte. A
    /// piece of a text ends behind a terminator, so no piece cuts a line.
    fn cuts(text: &[u8], terminator: u8) -> Vec<usize> {
        let mut cuts = vec![0];
        cuts.extend(
            text.iter()
                .enumerate()
                .filter(|&(_, &byte)| byte == terminator)
                .map(|(at, _)| at + 1),
        );
        if cuts.last() != Some(&text.len()) {
            cuts.push(text.len());
        }
        cuts
    }

    #[test]
    fn the_place_of_the_line_out_of_order_is_the_same_at_every_cut_behind_a_terminator() {
        for terminator in [b'\n', 0] {
            let text = text_of(&BODIES, terminator);
            for order in [Order::Ascending, Order::Descending] {
                for unique in [false, true] {
                    let apart = out_of_order(order, unique);
                    let answer = lines::adjacent_disorder(&text, terminator, &apart);
                    let read = lines::first_out_of_order(&text[..], terminator, order, unique)
                        .expect("the bytes of a text are read without a failure")
                        .map(|found| found.offset as usize);
                    assert_eq!(answer, read, "{terminator:?}, {order:?}, unique {unique}");
                    for at in cuts(&text, terminator) {
                        let (head, tail) = text.split_at(at);
                        let found = match lines::adjacent_disorder(head, terminator, &apart) {
                            Some(place) => Some(place),
                            None => {
                                // The first line of the tail has no line before it within
                                // the tail, so the border asks that pair of its own.
                                let seam = match (
                                    lines::end_line(head, terminator),
                                    lines::first_line(tail, terminator),
                                ) {
                                    (Some(last), Some(first)) => apart(last, first),
                                    _ => false,
                                };
                                if seam {
                                    Some(at)
                                } else {
                                    lines::adjacent_disorder(tail, terminator, &apart)
                                        .map(|place| at + place)
                                }
                            }
                        };
                        assert_eq!(
                            found, answer,
                            "{terminator:?}, {order:?}, unique {unique}, cut at {at}"
                        );
                    }
                }
            }
        }
    }
}
