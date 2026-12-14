//! The orders that the bytes of two lines do not give. Each line gets a key from
//! `sortnet-textorder`, and the keys compare byte by byte. A `-k` list joins the key of
//! every selection into one key, so that the byte order of that one key is the order of
//! the list. `-V` has no key, because its order is not transitive. Its lines go into
//! [`Entry`] values that carry the runs of the line, [`kept_runs`] writes them, and the
//! compare asks those runs: only a pair the runs leave equal is asked of
//! `compare_version` over the bytes of both lines. The whole line of `-R` beside a filter
//! of `-d`, `-f` or `-i` has no key either: the filters call one pair of lines equal, while
//! the rank that orders the groups reads the line as the line stands, and the bytes of one
//! group differ. Such a run asks the compare of [`compare_random`] for every pair.
//!
//! The `-r` of the whole command turns the last resort of the whole line around, and the
//! keys that take the whole command over through [`Global`]. A key with an option letter of
//! its own keeps its own `-r`, which the bit inversion of that one part of the key does.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::io::{self, Read, Write};

use sortnet_mlir::Order;
use sortnet_strsort::lines::{self, Disorder};
use sortnet_strsort::{
    ordered, ordered_by_merging, ordered_by_partitioning, sorted_positions, sorted_positions_by,
};
use sortnet_textorder::fields::{Fields, Global, Key, Order as KeyOrder, Run};
use sortnet_textorder::{
    Compare, Locale, Options, SALT_LEN, WholeLine, append_key, append_whole_line, compare_random,
    compare_version, compare_whole_line_weights, file_ending, trim_blanks,
};

use crate::Failure;
use crate::SHORT_END;
use crate::cli::Cli;

/// The fewest lines one thread writes the entries of. A run of fewer lines than this times
/// the thread count writes them on fewer threads than that.
const ENTRIES_PER_THREAD: usize = 1 << 12;

/// The count of lines the sort of the reference finishes with an insertion sort, which is
/// `MAX_INSERTION` of `recurse` and of `par_mergesort` in `slice/sort.rs` of rayon 1.12. Both
/// the unstable sort of a plain command and the stable sort of `-s` or `-u` end a run of twenty
/// lines or fewer with `insertion_sort_shift_left`, so one walk over the pairs of such a run
/// answers the order, whatever the compare of the run says of a pair.
const INSERTION_SORTED: usize = 20;

/// One key of a `-k` list, with the options its selection is keyed with.
#[derive(Clone)]
struct Part {
    key: Key,
    /// The options of this key, or None for the order of `-V`, which has no key.
    options: Option<Options>,
}

/// What the key of one line is built from.
#[derive(Clone)]
enum Shape {
    /// The key of the whole line, as the options name it.
    Whole(Options),
    /// The keys of `-k`, whose keys join into the one key of the line.
    Joined(Vec<Part>),
    /// The keys of `-k`, one of which names `-V`: with no key of its own for that order,
    /// the keys of a pair of lines compare one after another instead of joining.
    Compared(Vec<Part>),
    /// The whole line of `-R` beside a filter of `-d`, `-f` or `-i`. That order has no key: the
    /// filters answer whether two lines are one group, and only a pair the filters leave apart
    /// goes to the rank, which reads the line as the line stands.
    Random {
        /// The options the compare of `-R` reads, whose filters pick the groups and whose salt
        /// picks the rank of a line.
        options: Options,
    },
    /// `compare_version` of the whole line, which has no key.
    Version {
        /// Whether the compare reads every line after the blanks that `-b` skips.
        blanks: bool,
    },
}

/// What the lines of one run compare by.
#[derive(Clone)]
pub(crate) struct Keyed {
    shape: Shape,
    /// The byte of `-t`, which cuts the selection of every key out of the line.
    separator: Option<u8>,
    /// How the bytes of the whole line decide between equal keys, or None to leave such
    /// lines in the order they came.
    tie: Option<WholeLine>,
    /// The order of the whole compare of the whole-line path. `Order::Descending` turns
    /// both the key and the tie around, which is what a `-r` of the whole command does to
    /// a command without `-k`. A `-k` list carries every `-r` in its own keys, so the
    /// order of such a run is always `Order::Ascending`.
    order: Order,
    /// The weight of the whole line of `-n` that stands before every compare of the run.
    weights: Weights,
    /// The sort that asks the pairs of the order of the run, for a run that no key orders.
    walk: Walk,
}

/// The sort that asks the pairs of the order of a run whose order no key holds: a run of the
/// order of `-V`, or of `-R` beside a filter. The order of such a run gives no single answer for
/// a circle of lines: where the sort leaves each line depends on the pairs the sort asks, so the
/// run writes the bytes of the reference only by asking the pairs that the reference asks.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Walk {
    /// [`ordered`] of `sortnet_strsort`, which is the sort of a run that asks no walk of the
    /// reference.
    Ordered,
    /// [`ordered_by_partitioning`], the walk of the unstable sort of the reference, which the
    /// reference calls when neither `-s` nor `-u` is on.
    Partitioning,
    /// [`ordered_by_merging`], the walk of the stable merge sort of the reference, which the
    /// reference calls with `-s` or `-u` on.
    Merging,
}

/// Whether the weight of the whole line of `-n` answers a pair of the run before its keys.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Weights {
    /// The run weighs no line: the mode of the whole command names no `-n`, so the number of
    /// the line and the bytes of the line answer every pair.
    None,
    /// Two weighed lines answer the pair, and the `-r` of the whole command is already in
    /// `Keyed::order`, which turns that answer with the rest of the compare.
    Kept,
    /// Two weighed lines answer the pair and turn with the `-r` of the whole command
    /// themselves, because `Keyed::order` turns nothing of the run: the keys of `-k` each
    /// carry their own `-r`, or `-s` or `-u` left no tie of the whole line behind the keys.
    Turned,
}

// The merge of an order that has keys builds them on the threads that fill its input
// buffers, so one `Keyed` stands behind every one of those threads and answers the same
// for all of them. The assertion fails the build if that ever stops being true.
const _: () = {
    const fn shares<T: Send + Sync>() {}
    shares::<Keyed>()
};

// The two keys of one compare of a `-k` list that holds a key of the order of `-V`, held
// between the compares of one thread, so that a compare of such a list builds its two keys
// in room that stands already.
thread_local! {
    static KEYS: RefCell<(Vec<u8>, Vec<u8>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

/// `Ends` holds what one piece of a text answers about its own order: the place in the
/// text where the piece starts, the keys of the two lines that stand at its ends, and the
/// place of the first line of it that does not follow the line before it. A piece with no
/// line of its own has neither key.
struct Ends {
    start: usize,
    first: Option<Vec<u8>>,
    last: Option<Vec<u8>>,
    found: Option<usize>,
}

/// The byte every byte of a line takes in a run of non-digits: `~` first, then the letters
/// in the order of their bytes, then the other bytes in theirs. Two runs read through this
/// table compare as the walk of `compare_version` compares them. A digit takes [`RUN_END`],
/// which no run of non-digits holds, so that a digit read at a place of a run cannot answer
/// for a `~`.
static RUN_OF: [u8; 256] = run_of_table();

/// The byte that closes a run of non-digits in [`RUN_OF`], which stands below every byte of
/// a run and above the byte of `~`, as the end of a run stands in the walk of
/// `compare_version`.
const RUN_END: u8 = 1;

/// The byte that `~` takes in [`RUN_OF`], below every other byte of a run and below
/// [`RUN_END`].
const TILDE: u8 = 0;

/// A run of non-digits with nothing in it, which is the run a line has for every place
/// behind its last byte, where the walk of `compare_version` still asks.
const EMPTY_RUN: &[u8] = &[RUN_END];

/// `run_of_table` builds [`RUN_OF`], the letters first and the other bytes behind them, both
/// in the order of their bytes.
const fn run_of_table() -> [u8; 256] {
    let mut table = [RUN_END; 256];
    table[b'~' as usize] = TILDE;
    let mut place = RUN_END + 1;
    let mut byte = 0usize;
    while byte < 256 {
        if is_letter(byte as u8) {
            table[byte] = place;
            place += 1;
        }
        byte += 1;
    }
    let mut byte = 0usize;
    while byte < 256 {
        let here = byte as u8;
        if !is_letter(here) && !is_digit(here) && here != b'~' {
            table[byte] = place;
            place += 1;
        }
        byte += 1;
    }
    table
}

/// `is_letter` tells whether `byte` is an ASCII letter, which the walk of `compare_version`
/// puts below every other byte of a run.
const fn is_letter(byte: u8) -> bool {
    (byte >= b'A' && byte <= b'Z') || (byte >= b'a' && byte <= b'z')
}

/// `is_digit` tells whether `byte` is an ASCII digit, which ends a run of non-digits.
const fn is_digit(byte: u8) -> bool {
    byte >= b'0' && byte <= b'9'
}

/// The forms the compare of `-V` answers before it walks a line, in the order it puts them:
/// the empty line, ".", "..", a line that starts with a dot, and every other line. A pair of
/// lines of different forms needs no walk at all, because the line of the lesser form comes
/// first.
type Form = u8;

/// `form_of` returns the form of `line`, which is the answer the compare of `-V` gives before
/// it looks at the rest of the line. `line` is the line as that compare sees it, so a `-b`
/// run hands over the line after its blanks.
fn form_of(line: &[u8]) -> Form {
    if line.is_empty() {
        0
    } else if line == b"." {
        1
    } else if line == b".." {
        2
    } else if line.starts_with(b".") {
        3
    } else {
        4
    }
}

/// The most bytes the runs of one line may fill. A line whose runs would be longer is left to
/// the walk of its own bytes.
const RUNS_CAPACITY: usize = 26;

/// The count of runs that no line holds, which is what [`kept_runs`] leaves behind for a line
/// it cannot write: one whose runs would be longer than [`RUNS_CAPACITY`], or whose run of
/// digits counts more than [`MOST_DIGITS`] digits.
const RUNS_UNHELD: u8 = u8::MAX;

/// The most digits of one run that [`kept_runs`] can count in its byte of a count.
const MOST_DIGITS: usize = u8::MAX as usize - 1;

/// `kept_runs` writes the runs of the part of `line` that `-V` keeps, after the dot it may
/// start with and before its file ending, and returns the count of bytes it wrote. A run of
/// non-digits becomes the bytes of [`RUN_OF`] with [`RUN_END`] behind it, and a run of digits
/// becomes its count of digits that count, the leading zeros left out, behind them. The order
/// of two of these writings is the order the walk of `compare_version` gives the two parts
/// they were made from, which is what lets a run compare two lines without walking them.
///
/// `line` is the line as the compare of `-V` sees it, so a `-b` run hands over the line after
/// its blanks. None comes back for the line the writing does not hold, whose pairs then go to
/// the walk.
fn kept_runs(line: &[u8], runs: &mut [u8; RUNS_CAPACITY]) -> Option<usize> {
    let rest = match form_of(line) {
        3 => &line[1..],
        0..=2 => return Some(0),
        _ => line,
    };
    let mut kept = &rest[..file_ending(line)];
    let mut filled = 0;
    while !kept.is_empty() {
        let digits = kept
            .iter()
            .position(|&byte| is_digit(byte))
            .unwrap_or(kept.len());
        if filled + digits + 1 > RUNS_CAPACITY {
            return None;
        }
        for index in 0..digits {
            runs[filled + index] = RUN_OF[usize::from(kept[index])];
        }
        runs[filled + digits] = RUN_END;
        filled += digits + 1;
        kept = &kept[digits..];
        let end = kept
            .iter()
            .position(|&byte| !is_digit(byte))
            .unwrap_or(kept.len());
        let first = kept[..end]
            .iter()
            .position(|&byte| byte != b'0')
            .unwrap_or(end);
        let counted = end - first;
        if counted > MOST_DIGITS || filled + 1 + counted > RUNS_CAPACITY {
            return None;
        }
        runs[filled] = counted as u8;
        runs[filled + 1..filled + 1 + counted].copy_from_slice(&kept[first..end]);
        filled += 1 + counted;
        kept = &kept[end..];
    }
    Some(filled)
}

/// `compare_kept` returns the order of two parts of lines that [`kept_runs`] wrote, which is
/// the order the walk of `compare_version` gives those parts. A line whose bytes are used up
/// answers for every run behind them with an empty one, as that walk does.
fn compare_kept(one: &[u8], two: &[u8]) -> Ordering {
    let (mut place_one, mut place_two) = (0, 0);
    loop {
        let (run_one, next_one) = next_run(one, place_one);
        let (run_two, next_two) = next_run(two, place_two);
        let found = run_one.cmp(run_two);
        if found != Ordering::Equal {
            return found;
        }
        let (count_one, digits_one, next_one) = next_digits(one, next_one);
        let (count_two, digits_two, next_two) = next_digits(two, next_two);
        let found = count_one
            .cmp(&count_two)
            .then_with(|| digits_one.cmp(digits_two));
        if found != Ordering::Equal {
            return found;
        }
        if next_one >= one.len() && next_two >= two.len() {
            return Ordering::Equal;
        }
        (place_one, place_two) = (next_one, next_two);
    }
}

/// `next_run` returns the run of non-digits that begins at `place` of `runs`, with the
/// [`RUN_END`] that closes it, and the place behind it. Runs whose bytes are used up have an
/// empty run, which is what the walk reads from a line it walked to the end of.
fn next_run(runs: &[u8], place: usize) -> (&[u8], usize) {
    let Some(rest) = runs.get(place..) else {
        return (EMPTY_RUN, place);
    };
    match rest.iter().position(|&byte| byte == RUN_END) {
        Some(end) => (&runs[place..place + end + 1], place + end + 1),
        // Every run of a writing that `kept_runs` returns ends with `RUN_END`, so a run
        // without one is the last bytes of the line and the line is behind them.
        None => (EMPTY_RUN, runs.len()),
    }
}

/// `next_digits` returns the count of digits that count, the digits themselves, and the place
/// behind the run of digits that begins at `place` of `runs`. Runs whose bytes are used up have
/// a run with no digit in it.
fn next_digits(runs: &[u8], place: usize) -> (u8, &[u8], usize) {
    let Some(&count) = runs.get(place) else {
        return (0, &[], place);
    };
    let behind = (place + 1 + usize::from(count)).min(runs.len());
    (count, &runs[place + 1..behind], behind)
}

/// What one line of a `-V` run carries through the sort. The sort moves these, so a
/// comparison asks its question of the two entries it is handed and reads no byte of the
/// text of the run between them: the answer that the bytes of a line give stands in the
/// entry, beside the place the line holds.
#[derive(Clone, Copy)]
struct Entry {
    /// The place of the line in the input, which the output is written in.
    position: u32,
    /// The form of the line: what the compare of `-V` answers before it walks one.
    form: Form,
    /// The count of bytes of `runs` that hold the runs of the line, or [`RUNS_UNHELD`] for a
    /// line whose runs the entry does not hold.
    held: u8,
    /// The runs of the part of the line that `-V` keeps, as `kept_runs` writes them, which
    /// order two lines as the walk over those bytes orders them.
    runs: [u8; RUNS_CAPACITY],
}

impl Entry {
    /// `of` returns the entry of `line`, which stands at `position` of the run. `blanks`
    /// asks for the line after the blanks that `-b` skips, which is the line that the
    /// compare of `-V` walks.
    fn of(line: &[u8], position: u32, blanks: bool) -> Self {
        let line = if blanks { trim_blanks(line) } else { line };
        let mut runs = [0; RUNS_CAPACITY];
        let held = kept_runs(line, &mut runs);
        Entry {
            position,
            form: form_of(line),
            held: held.map_or(RUNS_UNHELD, |count| count as u8),
            runs,
        }
    }
}

/// `global` returns the options of the whole command that a key without option letters
/// takes over.
fn global(cli: &Cli) -> Global {
    Global {
        order: cli.order(),
        ignore_leading_blanks: cli.ignore_leading_blanks,
        dictionary: cli.dictionary_order,
        ignore_case: cli.ignore_case,
        ignore_nonprinting: cli.ignore_nonprinting,
        reverse: cli.reverse,
    }
}

/// `parts` returns the keys of `keys`, each with the options its own selection is keyed
/// with. `run` holds the locale and the salt every key reads.
fn parts(keys: &[Key], run: &Run) -> Vec<Part> {
    keys.iter()
        .map(|key| Part {
            key: *key,
            options: key.options(run),
        })
        .collect()
}

/// `spans_the_whole_line` tells whether the `-k` arguments of `cli` name the one key whose
/// selection is the whole line: field one from its first character and no end. For that shape
/// the reference reads no field at all: it compares the line itself, or under a collation the
/// sort key of the whole line with the bytes of the line behind them in the order opposite to
/// theirs, and it returns there, so neither the separator of `-t` nor the last resort of the
/// whole line is reached. Sorting such a key list as a whole line writes what the reference
/// writes.
///
/// That shortest way looks at the shape of the key and at the letters that say what is
/// compared, and at nothing else: it reads no direction, so the direction of the whole command
/// is the only one it follows. The key is read from its own definition with an empty [`Global`]
/// so that only its own letters are seen: `-r` of such a key asks for the reverse order of the
/// key, which this way of the reference does not take.
///
/// The reference has two such ways: a plain one and one that folds the ASCII case. The plain way
/// asks that neither the key nor the command carries `-f`. The folding way asks that both carry
/// it. A key that spells no letter takes the letters of the whole command, so it always agrees.
/// Where the key and the command disagree on `-f`, the reference reads the key, and there the
/// `r` of the key turns the order around.
fn spans_the_whole_line(cli: &Cli) -> bool {
    let [definition] = &cli.keys[..] else {
        return false;
    };
    let own = sortnet_textorder::fields::parse_keys(&[definition.as_str()], &Global::default());
    let Ok([key]) = own.as_deref() else {
        return false;
    };
    let modes = cli.modes();
    key.to.is_none()
        && key.order == KeyOrder::Bytes
        && !key.dictionary
        && !key.ignore_nonprinting
        && key.from.field == 1
        && key.from.char == 1
        && !key.from.ignore_blanks
        && key.ignore_case == cli.ignore_case
        && !(modes.numeric
            || modes.human_numeric
            || modes.month
            || modes.general_numeric
            || modes.random
            || modes.version)
        && !cli.ignore_leading_blanks
        && !cli.dictionary_order
        && !cli.ignore_nonprinting
}

/// `weights` returns whether the weight of the whole line of `-n` answers the pairs of the
/// run, and whether the `-r` of the whole command turns that weight by itself. The reference
/// keeps the weight of every line of a run whose mode is `-n`, puts it before the keys of
/// `-k`, before the number of either line and before the bytes of the line, and turns it with
/// the `-r` of the whole command alone: no `-r` of a `-k` key reaches it.
///
/// Where the whole line is all that the run reads, the number of the line already answers
/// what the weight answers, wherever the locale writes a `.` between the whole part and the
/// fraction of a number: a line that holds the bytes of a number of the C language holds no
/// byte of grouping then, and the two readings put the same digit before the same digit. Only
/// a locale that writes another byte there needs the weight beside its number. Where a `-k`
/// key reads a piece of the line, the weight reads the whole line and can turn a pair around
/// whatever the locale writes, because the piece behind the weight can be equal for two lines
/// the weight tells apart.
fn weights(cli: &Cli, locale: &Locale, whole_line: bool, order: Order) -> Weights {
    if !cli.modes().numeric || (whole_line && locale.numbers.decimal_point == b'.') {
        return Weights::None;
    }
    if cli.reverse && order == Order::Ascending {
        Weights::Turned
    } else {
        Weights::Kept
    }
}

/// `walk` returns the sort that `cli` asks the pairs of the run: the walk of the reference behind
/// `par_sort_unstable_by`, the walk of the reference behind `par_sort_by`, or the merge of
/// `sortnet_strsort`. The reference takes `par_sort_by` with `-s` or `-u` on and
/// `par_sort_unstable_by` otherwise, and the two walks ask other pairs of an order that no key
/// gives: the order of `-V`, and the order of `-R` beside a filter. Of the runs that have no key
/// that holds the order, the run that weighs the whole line of `-n` keeps the merge of
/// `sortnet_strsort`, because the weight of the line answers a pair of such a run before any walk
/// of the reference is asked.
fn walk(cli: &Cli, weights: Weights, keys_hold_the_order: bool) -> Walk {
    if keys_hold_the_order {
        return Walk::Ordered;
    }
    if cli.stable || cli.unique {
        return match weights {
            Weights::None => Walk::Merging,
            Weights::Kept | Weights::Turned => Walk::Ordered,
        };
    }
    Walk::Partitioning
}

impl Keyed {
    /// `of` returns how `cli` compares lines, or None for the byte order of the whole
    /// line. `locale` names the collation, the two bytes of a number and the month names
    /// of the run. `keys` holds the keys of `-k`, and `salt` the 16 bytes that `-R` draws
    /// its order from; only the random order reads them.
    pub(crate) fn of(
        cli: &Cli,
        locale: &Locale,
        keys: Option<&[Key]>,
        salt: Option<[u8; SALT_LEN]>,
    ) -> Option<Keyed> {
        let run = Run {
            locale: locale.clone(),
            random_salt: salt.unwrap_or_default(),
        };
        let separator = cli.separator_byte();
        match keys {
            Some([_]) if spans_the_whole_line(cli) => Self::of_whole_line(cli, locale, salt),
            Some(keys) => {
                let built = parts(keys, &run);
                let compares = built.iter().any(|part| part.options.is_none());
                // The last resort of the reference: the bytes of the whole line, unless a
                // `-R` of the whole command, `-s` or `-u` leaves them out. A `-r` of the
                // whole command turns those bytes around; the keys are not turned, because
                // each of them carries its own `-r` or takes the one of the command.
                let tie = if cli.modes().random || cli.stable || cli.unique {
                    None
                } else if cli.reverse {
                    Some(WholeLine::Descending)
                } else {
                    Some(WholeLine::Ascending)
                };
                let shape = if compares {
                    Shape::Compared(built)
                } else {
                    Shape::Joined(built)
                };
                let weights = weights(cli, locale, false, Order::Ascending);
                Some(Keyed {
                    shape,
                    separator,
                    tie,
                    order: Order::Ascending,
                    weights,
                    // The keys of a list that holds a key of the order of `-V` compare one after
                    // the other, so no key holds the order of such a list and the run asks a walk.
                    walk: walk(cli, weights, !compares),
                })
            }
            None => Self::of_whole_line(cli, locale, salt),
        }
    }

    /// `of_whole_line` returns how the lines compare with no `-k` at all, which is by the
    /// whole line alone.
    fn of_whole_line(cli: &Cli, locale: &Locale, salt: Option<[u8; SALT_LEN]>) -> Option<Keyed> {
        let modes = cli.modes();
        let compare = if modes.numeric {
            Compare::Numeric
        } else if modes.human_numeric {
            Compare::HumanNumeric
        } else if modes.month {
            Compare::Month
        } else if modes.general_numeric {
            Compare::GeneralNumeric
        } else if modes.random {
            Compare::Random
        } else {
            Compare::Bytes
        };
        let options = Options {
            compare,
            ignore_leading_blanks: cli.ignore_leading_blanks,
            dictionary: cli.dictionary_order,
            ignore_case: cli.ignore_case,
            ignore_nonprinting: cli.ignore_nonprinting,
            reverse: false,
            locale: locale.clone(),
            random_salt: salt.unwrap_or_default(),
        };
        // The compare of `-V` comes last of the orders of the whole line, behind the
        // random order of `-R`, which `ModeFlags::to_order` also puts before `-V`.
        if modes.version && !modes.random {
            let tie = (!cli.stable && !cli.unique).then_some(WholeLine::Ascending);
            // The compare of `-V` reads the whole line itself, so no collation sort key
            // stands before those bytes and the tie is the plain byte order, which `-s` or
            // `-u` turns off. `-r` turns the whole compare around, tie included.
            let order = if cli.reverse {
                Order::Descending
            } else {
                Order::Ascending
            };
            let weights = weights(cli, locale, true, order);
            return Some(Keyed {
                shape: Shape::Version {
                    blanks: cli.ignore_leading_blanks,
                },
                // The compare of `-V` of the whole line reads no field of the line.
                separator: None,
                tie,
                order,
                weights,
                // The compare of `-V` of the whole line holds no key, so the run asks a walk.
                walk: walk(cli, weights, false),
            });
        }
        if !options.needs_key() {
            return None;
        }
        // `-R` beside a filter of `-d`, `-f` or `-i` has no key. The filters answer whether two
        // lines are one group, and only a pair the filters leave apart goes to the rank, which
        // reads the line as the line stands, so no byte string holds the order. Such a run asks
        // the compare of the reference, which is the way a run of `-V` is ordered, and `-r`
        // of the whole command turns the whole compare around.
        if options.compares_groups() {
            let order = if cli.reverse {
                Order::Descending
            } else {
                Order::Ascending
            };
            let weights = weights(cli, locale, true, order);
            return Some(Keyed {
                shape: Shape::Random { options },
                // The compare of a whole line reads no field of the line.
                separator: None,
                // The last resort of the reference is off as soon as the mode is the random one.
                tie: None,
                order,
                weights,
                // No key holds the order of such a run, so the run asks a walk.
                walk: walk(cli, weights, false),
            });
        }
        let tie = options.whole_line(cli.stable, cli.unique);
        // `-r` turns the comparison of whole lines around too, so with it the whole order
        // turns around. Without it, lines with equal keys keep their places, and only the
        // keys turn around.
        let (reverse_keys, order) = match (cli.reverse, tie) {
            (false, _) => (false, Order::Ascending),
            (true, Some(_)) => (false, Order::Descending),
            (true, None) => (true, Order::Ascending),
        };
        Some(Keyed {
            shape: Shape::Whole(Options {
                reverse: reverse_keys,
                ..options
            }),
            // The key of a whole line reads no field of the line.
            separator: None,
            tie,
            order,
            weights: weights(cli, locale, true, order),
            // A run of the key of the whole line keeps the merge walk. A key holds the
            // order of such a run, unless the run weighs the whole line of `-n`.
            walk: Walk::Ordered,
        })
    }

    /// `append` writes the key of `line` behind the bytes of `key`.
    pub(crate) fn append(&self, line: &[u8], key: &mut Vec<u8>) {
        self.append_keys(line, key);
        // No key starts another key, so the bytes behind it decide only between equal keys.
        if let Some(tie) = self.tie {
            append_whole_line(line, tie, key);
        }
    }

    /// `append_keys` writes the key bytes of `line`, without the bytes of the tie that
    /// `append` puts behind them.
    fn append_keys(&self, line: &[u8], key: &mut Vec<u8>) {
        match &self.shape {
            Shape::Whole(options) => append_key(options, line, key),
            Shape::Joined(built) | Shape::Compared(built) => {
                let mut fields = Fields::new(line, self.separator);
                for part in built {
                    let options = part
                        .options
                        .as_ref()
                        .expect("a key compared by its own compare builds no key");
                    append_key(options, part.key.selection_of(&mut fields), key);
                }
            }
            Shape::Version { .. } | Shape::Random { .. } => {
                unreachable!("an order that has no key asks the compare of two lines")
            }
        }
    }

    /// `compares_keys` says whether the merge compares the keys that `append` builds,
    /// which is the case for every order but `-V`, whole or of one key, but the whole line of
    /// `-R` beside a filter of `-d`, `-f` or `-i`, and but a run that weighs the whole line,
    /// whose pairs answer before any key is read.
    pub(crate) fn compares_keys(&self) -> bool {
        matches!(self.shape, Shape::Whole(_) | Shape::Joined(_)) && self.weights == Weights::None
    }

    /// `keys_descend` says whether the merge compares those keys from the last to the
    /// first, which is what `-r` does to an order that has a key.
    pub(crate) fn keys_descend(&self) -> bool {
        self.order == Order::Descending
    }

    /// `first_disorder` returns the first line of `reader` that does not follow the
    /// line before it. With `unique`, a line with the key of the line before it is out of
    /// order too.
    pub(crate) fn first_disorder(
        &self,
        reader: impl Read,
        terminator: u8,
        unique: bool,
    ) -> io::Result<Option<Disorder>> {
        if !self.compares_keys() {
            return lines::first_disorder(reader, terminator, |before, line| {
                let found = self.ordered(before, line);
                found == Ordering::Greater || (unique && found == Ordering::Equal)
            });
        }
        let lines_out_of_order = self.apart_lines(unique);
        lines::first_disorder(reader, terminator, lines_out_of_order)
    }

    /// `apart_lines` returns the answer of `out_of_order` for two neighbouring lines of a
    /// run that has a key: the order of their keys, which turns around with the `-r` of the
    /// whole command, and with `unique` the answer equal as well. One key stands in the
    /// answer at a time, so a text of a million lines holds two keys and not a million.
    fn apart_lines(&self, unique: bool) -> impl FnMut(&[u8], &[u8]) -> bool {
        let wrong = match self.order {
            Order::Ascending => Ordering::Greater,
            Order::Descending => Ordering::Less,
        };
        // `last` holds the key of the line before, once there was a call.
        let (mut last, mut key) = (Vec::new(), Vec::new());
        let mut started = false;
        move |before, line| {
            if !started {
                self.append(before, &mut last);
                started = true;
            }
            key.clear();
            self.append(line, &mut key);
            let found = last.cmp(&key);
            std::mem::swap(&mut last, &mut key);
            found == wrong || (unique && found == Ordering::Equal)
        }
    }

    /// `apart_keys` tells whether two keys that stand beside each other are out of order,
    /// which is the question of the place between two pieces of a text.
    fn apart_keys(&self, unique: bool) -> impl Fn(&[u8], &[u8]) -> bool {
        let wrong = match self.order {
            Order::Ascending => Ordering::Greater,
            Order::Descending => Ordering::Less,
        };
        move |one, two| {
            let found = one.cmp(two);
            found == wrong || (unique && found == Ordering::Equal)
        }
    }

    /// `write_ordered` writes the lines of `text` through `sink`, each ended by
    /// `terminator`, in the order this run gives its lines. With `unique`, only the first
    /// line of every group of equal keys stays.
    ///
    /// The order of a run that has a key is the byte order of one key, which is a whole
    /// order and not only an answer between neighbours: a text whose neighbouring keys
    /// ascend is already in order, and a text whose unordered end is short needs the sort
    /// of that end alone. Asking costs the key of one line at a time, where the sort of
    /// the whole text costs a key for every line, beside the lines, the places and the
    /// sort of them all.
    pub(crate) fn write_ordered(
        &self,
        sink: &mut dyn Write,
        text: &[u8],
        terminator: u8,
        unique: bool,
        threads: usize,
    ) -> io::Result<()> {
        if self.compares_keys() {
            if let Some(place) = self.first_disorder_of(text, terminator, unique, threads) {
                let end = &text[place..];
                if end.len() <= text.len() / SHORT_END {
                    return self.write_short_end(sink, text, end, terminator, unique, threads);
                }
            } else {
                // An input that follows itself is its own output.
                return sink.write_all(text);
            }
        }
        let all = lines::split(text, terminator, threads);
        let positions = self.positions(&all, unique, threads);
        lines::write_ordered(sink, &all, &positions, terminator, threads)
    }

    /// `first_disorder_of` returns the place of the first line of `text` that does not
    /// follow the line before it, or None when every line follows the line before it. With
    /// `unique`, a line with the key of the line before it is out of order too.
    ///
    /// Every piece of `text` takes a thread of its own, which reads through its piece with
    /// the key of one line at a time and keeps the keys of the two lines that stand at its
    /// ends. The place between two pieces is asked of the key behind the one and the key
    /// before the other, so no piece ever builds the key of a line that its neighbour holds
    /// and no piece needs a table of keys.
    ///
    /// A piece that finds a line out of order within itself keeps neither key, because no
    /// place behind that line decides anything. Its own first line still stands before it,
    /// so the caller asks that one key, of the piece that holds the disorder and of no
    /// piece before it.
    fn first_disorder_of(
        &self,
        text: &[u8],
        terminator: u8,
        unique: bool,
        threads: usize,
    ) -> Option<usize> {
        let pieces = lines::parts(text, terminator, threads);
        let mut starts = Vec::with_capacity(pieces.len());
        let mut place = 0;
        for piece in &pieces {
            starts.push((*piece, place));
            place += piece.len();
        }
        let ends = lines::map_parts(&starts, |&(piece, start)| {
            let found = lines::adjacent_disorder(piece, terminator, self.apart_lines(unique))
                .map(|at| start + at);
            // The two keys of the ends are only asked of a piece that holds its own order,
            // so a text that is out of order never pays for the key of its last line.
            let (first, last) = if found.is_some() {
                (None, None)
            } else {
                (
                    lines::first_line(piece, terminator).map(|line| self.key(line)),
                    lines::end_line(piece, terminator).map(|line| self.key(line)),
                )
            };
            Ends {
                start,
                first,
                last,
                found,
            }
        });
        let apart = self.apart_keys(unique);
        let mut before: Option<&[u8]> = None;
        for (number, end) in ends.iter().enumerate() {
            // A piece that holds a line out of order keeps no key of its own first line,
            // and that line stands before the line the piece holds, so the place between it
            // and the piece before is asked of a key built here.
            let first_of_its_own = match (before, &end.first) {
                (Some(_), None) => {
                    lines::first_line(starts[number].0, terminator).map(|line| self.key(line))
                }
                _ => None,
            };
            let first = end.first.as_deref().or(first_of_its_own.as_deref());
            if let (Some(before), Some(first)) = (before, first)
                && apart(before, first)
            {
                return Some(end.start);
            }
            if let Some(found) = end.found {
                return Some(found);
            }
            if end.last.is_some() {
                // A piece with no line of its own leaves the line behind the one before it
                // to the place between that piece's predecessor and its successor.
                before = end.last.as_deref();
            }
        }
        None
    }

    /// `key` returns the key of `line` on its own, for a compare that holds no table.
    fn key(&self, line: &[u8]) -> Vec<u8> {
        let mut key = Vec::new();
        self.append(line, &mut key);
        key
    }

    /// `write_short_end` writes `text` through `sink`: the head of it, whose lines already
    /// follow this order, with the lines of `end` at their places among them and behind it,
    /// each ended by `terminator`. The head is written as it stands, and only the lines a
    /// search visits take a key of their own. With `unique`, only the first line of every
    /// group of equal keys stays.
    fn write_short_end(
        &self,
        sink: &mut dyn Write,
        text: &[u8],
        end: &[u8],
        terminator: u8,
        unique: bool,
        threads: usize,
    ) -> io::Result<()> {
        let head = &text[..text.len() - end.len()];
        let tail = lines::split(end, terminator, threads);
        let mut built = lines::build(&tail, threads, |line, key| self.append(line, key));
        let keys = built.strings();
        let positions = self.key_positions(&keys, unique, threads);
        let rest: Vec<(&[u8], &[u8])> = positions
            .iter()
            .map(|&position| (tail[position as usize], keys[position as usize]))
            .collect();
        // The key of the line a place is asked of. A search reads the same line several
        // times, so one buffer holds the key between the questions of one search.
        let mut probe = Vec::new();
        lines::write_inserted(sink, head, &rest, terminator, unique, |line, &key| {
            probe.clear();
            self.append(line, &mut probe);
            self.turn(probe[..].cmp(key))
        })
    }

    /// `positions` returns the positions of `all` in the order this run gives its lines. With
    /// `unique`, only the first line of each group of equal keys stays.
    pub(crate) fn positions(&self, all: &[&[u8]], unique: bool, threads: usize) -> Vec<u64> {
        match self.shape {
            Shape::Whole(_) | Shape::Joined(_) if self.compares_keys() => {
                self.keyed_positions(all, threads, unique)
            }
            Shape::Version { .. } => self.version_positions(all, threads, unique),
            // The pairs of a run that weighs the whole line answer before any key, so no
            // table of keys stands behind that run either.
            Shape::Whole(_) | Shape::Joined(_) => self.ordered_positions(all, threads, unique),
            Shape::Compared(_) => self.ordered_positions(all, threads, unique),
            // The rank of `-R` beside a filter orders the groups and nothing else, so the pairs
            // of such a run go to the compare, as the pairs of a `-V` run do.
            Shape::Random { .. } if all.len() <= INSERTION_SORTED => {
                self.random_positions(all, unique)
            }
            // A longer run takes the walk of the reference that `walk` names: the partitioning
            // sort without `-s` and `-u`, and the merge sort with `-s` or `-u`.
            Shape::Random { .. } => self.ordered_positions(all, threads, unique),
        }
    }

    /// `keyed_positions` returns the positions of `all` in the order of their keys. With
    /// `unique`, only the first line of each key stays.
    fn keyed_positions(&self, all: &[&[u8]], threads: usize, unique: bool) -> Vec<u64> {
        let mut built = lines::build(all, threads, |line, key| self.append(line, key));
        let keys = built.strings();
        self.key_positions(&keys, unique, threads)
    }

    /// `key_positions` returns the places of `keys` in the order of this run. With `unique`,
    /// only the first line of every group of equal keys stays.
    fn key_positions(&self, keys: &[&[u8]], unique: bool, threads: usize) -> Vec<u64> {
        let mut positions = sorted_positions(keys, threads);
        if self.order == Order::Descending {
            positions.reverse();
        }
        if unique {
            positions.dedup_by_key(|position| keys[*position as usize]);
        }
        positions
    }

    /// `version_positions` returns the positions of `all` in the order of `-V` of the whole
    /// line. Every line goes into an entry that carries the runs the compare needs, and
    /// `sortnet-strsort` orders those entries, so a compare asks the two entries it is handed
    /// and reads nothing else. A pair the runs do not answer reads its own two lines, which is
    /// why the text stays where it is: the lines are never copied into the order of the sort.
    /// With `unique`, only the first line of every group stays.
    fn version_positions(&self, all: &[&[u8]], threads: usize, unique: bool) -> Vec<u64> {
        // The place of the line stands in an entry as a `u32`. A run of more lines
        // than that count orders its positions by the bytes of the lines, which is
        // the same order with a wider place.
        if all.len() > u32::MAX as usize {
            return self.ordered_positions(all, threads, unique);
        }
        let blanks = self.reads_blanks();
        let part = (all.len() / threads.max(1)).max(ENTRIES_PER_THREAD);
        let parts: Vec<(&[&[u8]], usize)> = all
            .chunks(part)
            .enumerate()
            .map(|(number, chunk)| (chunk, number * part))
            .collect();
        let mut entries: Vec<Entry> = lines::map_parts(&parts, |&(chunk, first)| {
            chunk
                .iter()
                .enumerate()
                .map(|(offset, &line)| Entry::of(line, (first + offset) as u32, blanks))
                .collect::<Vec<_>>()
        })
        .into_iter()
        .flatten()
        .collect();
        match self.walk {
            Walk::Ordered => ordered(&mut entries, threads, |one, two| {
                self.turn(self.ordered_entries(all, one, two))
            }),
            Walk::Partitioning => {
                ordered_by_partitioning(&mut entries, threads, |one, two| {
                    self.turn(self.ordered_entries(all, one, two)) == Ordering::Less
                });
            }
            Walk::Merging => ordered_by_merging(&mut entries, threads, |one, two| {
                self.turn(self.ordered_entries(all, one, two)) == Ordering::Less
            }),
        }
        if unique {
            entries.dedup_by(|one, two| self.ordered_entries(all, one, two) == Ordering::Equal);
        }
        entries
            .into_iter()
            .map(|entry| u64::from(entry.position))
            .collect()
    }

    /// `ordered_entries` returns the ascending order of two lines of a `-V` run by what their
    /// entries carry: the form of the line, then the runs of the part `-V` keeps of it. A pair
    /// the runs answer needs no byte of either line. A pair they leave equal is a pair whose
    /// kept parts answer equal in the order of `-V`, and the two lines answer that themselves:
    /// the reference keeps the file endings of two lines whose kept parts are the very bytes,
    /// and the last resort of the whole line stands behind both of those.
    fn ordered_entries(&self, all: &[&[u8]], one: &Entry, two: &Entry) -> Ordering {
        let found = one.form.cmp(&two.form);
        if found != Ordering::Equal {
            return found;
        }
        if one.held != RUNS_UNHELD && two.held != RUNS_UNHELD {
            let found = compare_kept(
                &one.runs[..one.held as usize],
                &two.runs[..two.held as usize],
            );
            if found != Ordering::Equal {
                return found;
            }
        }
        self.ordered_lines(all[one.position as usize], all[two.position as usize])
    }

    /// `ordered_positions` returns the positions of `all` in the order of a compare that no
    /// key holds: that of a key list holding a key of the order of `-V`, that of `-V` of the
    /// whole line for a run too long for the place an entry holds, or that of `-R` beside a
    /// filter for a run of more than twenty lines. The lines of such a run have no key to sort
    /// on, so `sortnet-strsort` orders the lines with the compare alone, by the walk that `walk`
    /// names. With `unique`, only the first line of every group stays.
    fn ordered_positions(&self, all: &[&[u8]], threads: usize, unique: bool) -> Vec<u64> {
        let compares = |one: u64, two: u64| self.ordered(all[one as usize], all[two as usize]);
        let mut positions: Vec<u64> = match self.walk {
            Walk::Ordered => sorted_positions_by(all.len(), threads, compares),
            Walk::Partitioning => {
                let mut positions: Vec<u64> = (0..all.len() as u64).collect();
                ordered_by_partitioning(&mut positions, threads, |one, two| {
                    compares(*one, *two) == Ordering::Less
                });
                positions
            }
            Walk::Merging => {
                let mut positions: Vec<u64> = (0..all.len() as u64).collect();
                ordered_by_merging(&mut positions, threads, |one, two| {
                    compares(*one, *two) == Ordering::Less
                });
                positions
            }
        };
        if unique {
            positions.dedup_by(|one, two| compares(*one, *two) == Ordering::Equal);
        }
        positions
    }

    /// `random_positions` returns the positions of `all` in the order that the sort of the
    /// reference gives the lines of `-R` beside a filter of `-d`, `-f` or `-i`.
    ///
    /// The compare of such a run is not transitive: two lines of one group answer equal, and the
    /// two lines of that pair answer apart once a line of another group stands between the two.
    /// The order of a compare that is not transitive is the order one walk over the pairs leaves
    /// behind, and the walk of the reference for a run of at most [`INSERTION_SORTED`] lines is
    /// `insertion_sort_shift_left` of rayon, which both sorts of `sort_by` reach before any
    /// partition or any merge. The shift of that walk moves one line leftwards while the line
    /// stands before a line of the part that stands already, which no merge of two sorted runs
    /// gives.
    ///
    /// With `unique`, only the first line of every group stays, as `print_sorted` of the reference
    /// drops a line whose neighbour calls the line equal.
    fn random_positions(&self, all: &[&[u8]], unique: bool) -> Vec<u64> {
        let compares = |one: u64, two: u64| self.ordered(all[one as usize], all[two as usize]);
        let mut positions: Vec<u64> = (0..all.len() as u64).collect();
        for place in 1..positions.len() {
            let moved = positions[place];
            let mut behind = place;
            while behind > 0 && compares(moved, positions[behind - 1]) == Ordering::Less {
                positions[behind] = positions[behind - 1];
                behind -= 1;
            }
            positions[behind] = moved;
        }
        if unique {
            positions.dedup_by(|one, two| compares(*one, *two) == Ordering::Equal);
        }
        positions
    }

    /// `reads_blanks` tells whether the compare of `-V` reads every line after its blanks.
    fn reads_blanks(&self) -> bool {
        matches!(self.shape, Shape::Version { blanks: true })
    }

    /// `ordered` returns the order of two whole lines of a compare that no key holds, with
    /// the `-r` of the whole command turned in. The merge compares lines with this where
    /// `compares_keys` is false.
    pub(crate) fn ordered(&self, a: &[u8], b: &[u8]) -> Ordering {
        self.turn(self.ordered_lines(a, b))
    }

    /// `ordered_lines` returns the ascending order of two whole lines of a compare that no key
    /// holds, which is the compare of the reference: `-V` of what `-b` leaves of the line, with
    /// the last resort of the whole line behind it, or the keys of a list that holds a key of
    /// the order of `-V`, or the keys of a run that weighed both lines first. The `-r` of the
    /// whole command is not in it: a run that orders entries turns what this returns for the
    /// pair, where it hands the compare over to `sortnet-strsort`. The weight of the whole line
    /// of `-n` is the one part that turns itself, which `Weights::Turned` names.
    fn ordered_lines(&self, a: &[u8], b: &[u8]) -> Ordering {
        if self.weights != Weights::None {
            // The weight of the whole line answers for a pair of two weighed lines before the
            // keys of `-k`, before the number of either line and before the bytes of either
            // line, whatever the locale of the run writes between the two parts of a number.
            if let Some(found) = compare_whole_line_weights(a, b) {
                return match self.weights {
                    Weights::Turned => found.reverse(),
                    Weights::Kept | Weights::None => found,
                };
            }
        }
        match &self.shape {
            Shape::Version { .. } => {
                let (one, two) = self.read(a, b);
                self.with_tie(compare_version(one, two), a, b)
            }
            Shape::Compared(_) => self.compared_keys(a, b),
            // No tie of the whole line stands behind the compare of `-R`: the reference answers
            // equal for the last resort as soon as the mode is the random one.
            Shape::Random { options } => compare_random(options, a, b),
            Shape::Whole(options) => {
                self.keyed_pairs(a, b, |line, key| append_key(options, line, key))
            }
            Shape::Joined(_) => self.keyed_pairs(a, b, |line, key| self.append_keys(line, key)),
        }
    }

    /// `keyed_pairs` returns the ascending order of two whole lines by the key bytes that
    /// `keys` builds for each of them, with the last resort of the whole line behind those
    /// bytes. The two keys stand in the room of the thread that asks, so a run that orders its
    /// lines by a compare builds two keys for a pair and no table of keys for the run.
    fn keyed_pairs(&self, a: &[u8], b: &[u8], keys: impl Fn(&[u8], &mut Vec<u8>)) -> Ordering {
        let found = KEYS.with(|held| {
            let (first, second) = &mut *held.borrow_mut();
            first.clear();
            second.clear();
            keys(a, first);
            keys(b, second);
            (**first).cmp(&**second)
        });
        self.with_tie(found, a, b)
    }

    /// `turn` puts the `-r` of the whole command over an order that was found ascending.
    fn turn(&self, found: Ordering) -> Ordering {
        match self.order {
            Order::Ascending => found,
            Order::Descending => found.reverse(),
        }
    }

    /// `read` returns the two lines the compare of `-V` sees, which is after the blanks
    /// that `-b` skips.
    fn read<'a>(&self, a: &'a [u8], b: &'a [u8]) -> (&'a [u8], &'a [u8]) {
        if self.reads_blanks() {
            (trim_blanks(a), trim_blanks(b))
        } else {
            (a, b)
        }
    }

    /// `with_tie` puts the last resort of the whole line behind a compare of what the keys
    /// name, and turns it around with the `-r` of the whole command.
    fn with_tie(&self, found: Ordering, a: &[u8], b: &[u8]) -> Ordering {
        match self.tie {
            Some(WholeLine::Ascending) => found.then_with(|| a.cmp(b)),
            Some(WholeLine::Descending) => found.then_with(|| b.cmp(a)),
            None => found,
        }
    }

    /// `compared_keys` returns the order of two lines by the keys of `-k`, one key after the
    /// other, for the list that holds a key of the order of `-V`. That order has no key, so
    /// its two selections compare with `compare_version`; every other key has a key of its
    /// own. A key with an option letter of its own takes its `-r` into its own part.
    fn compared_keys(&self, a: &[u8], b: &[u8]) -> Ordering {
        let Shape::Compared(built) = &self.shape else {
            unreachable!("only a key list compares its keys one after another")
        };
        let mut one = Fields::new(a, self.separator);
        let mut two = Fields::new(b, self.separator);
        for part in built {
            match &part.options {
                Some(options) => {
                    let found = KEYS.with(|held| {
                        let (first, second) = &mut *held.borrow_mut();
                        first.clear();
                        second.clear();
                        append_key(options, part.key.selection_of(&mut one), first);
                        append_key(options, part.key.selection_of(&mut two), second);
                        (**first).cmp(&**second)
                    });
                    if found != Ordering::Equal {
                        return found;
                    }
                }
                None => {
                    let found = compare_version(
                        part.key.selection_of(&mut one),
                        part.key.selection_of(&mut two),
                    );
                    if found != Ordering::Equal {
                        return if part.key.reverse {
                            found.reverse()
                        } else {
                            found
                        };
                    }
                }
            }
        }
        self.with_tie(Ordering::Equal, a, b)
    }
}

/// `keys` returns the keys of the `-k` list of `cli`, or None when the command names none.
/// The words of a wrong definition are those of the reference, and so is the status.
pub(crate) fn keys(cli: &Cli) -> Result<Option<Vec<Key>>, Failure> {
    if cli.keys.is_empty() {
        return Ok(None);
    }
    let definitions: Vec<&str> = cli.keys.iter().map(String::as_str).collect();
    sortnet_textorder::fields::parse_keys(&definitions, &global(cli))
        .map(Some)
        .map_err(|error| Failure::Message(error.message().to_string()))
}

/// `draws_a_salt` tells whether the keys of `keys` name the order of `-R`, which draws its
/// order from the random device or from the file of `--random-source`.
pub(crate) fn draws_a_salt(keys: Option<&[Key]>) -> bool {
    keys.is_some_and(|keys| keys.iter().any(|key| key.order == KeyOrder::Random))
}

/// `reads_month_names` tells whether a key of `keys` names the order of `-M`, which is the
/// only order that reads the month names of the locale.
pub(crate) fn reads_month_names(keys: Option<&[Key]>) -> bool {
    keys.is_some_and(|keys| keys.iter().any(|key| key.order == KeyOrder::Month))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sortnet_testkit::Rng;
    use sortnet_testkit::timing::SEED;

    /// The lines that put the order of `-V` apart, beside the lines next to them in the forms
    /// the compare answers on.
    const MARKED: [&[u8]; 14] = [
        b"",
        b".",
        b"..",
        b".tar",
        b"..tar",
        b".1",
        b"a1.tar",
        b"a01.tar",
        b"a1.gz",
        b"~1",
        b"a~",
        b"0",
        b"00",
        b"1.2.3.4.5.6.7.8.9.0.tar.gz",
    ];

    /// The bytes a drawn line is made of: digits, letters, the dot of a file ending, the `~`
    /// that stands below every byte, and blanks for `-b`.
    const ALPHABET: &[u8] = b"0123456789abcXZ.-~ \t";

    /// `drawn` returns `count` lines of `ALPHABET`, of every length from none to one longer
    /// than the runs of an entry hold, beside the lines of [`MARKED`] and the lines whose one
    /// run of digits passes what a byte can count.
    fn drawn(count: usize, rng: &mut Rng) -> Vec<Vec<u8>> {
        let lines: Vec<Vec<u8>> = (0..count)
            .map(|_| {
                let length = rng.next_u64() % (RUNS_CAPACITY as u64 + 4);
                (0..length)
                    .map(|_| ALPHABET[rng.next_u64() as usize % ALPHABET.len()])
                    .collect()
            })
            .collect();
        let long = |digits: usize, last: char| format!("{}{last}.tar", "0".repeat(digits));
        let too_long: Vec<Vec<u8>> = [MOST_DIGITS - 1, MOST_DIGITS, MOST_DIGITS + 1, 400]
            .into_iter()
            .flat_map(|digits| [long(digits, '1'), long(digits, '0'), long(digits, '9')])
            .map(|line| line.into_bytes())
            .collect();
        lines
            .into_iter()
            .chain(MARKED.iter().copied().map(<[u8]>::to_vec))
            .chain(too_long)
            .collect()
    }

    /// `answer_of_runs` returns what the runs of two lines say of their order, or None when
    /// they leave the pair to the walk of the bytes of both lines. `blanks` is the `-b` of the
    /// run.
    fn answer_of_runs(one: &[u8], two: &[u8], blanks: bool) -> Option<Ordering> {
        let (one, two) = if blanks {
            (trim_blanks(one), trim_blanks(two))
        } else {
            (one, two)
        };
        let (one_form, two_form) = (form_of(one), form_of(two));
        if one_form != two_form {
            return Some(one_form.cmp(&two_form));
        }
        let (mut runs_one, mut runs_two) = ([0; RUNS_CAPACITY], [0; RUNS_CAPACITY]);
        let (Some(one), Some(two)) = (kept_runs(one, &mut runs_one), kept_runs(two, &mut runs_two))
        else {
            return None;
        };
        let found = compare_kept(&runs_one[..one], &runs_two[..two]);
        (found != Ordering::Equal).then_some(found)
    }

    /// What the compare of `-V` says of a pair of lines, the tie of the whole line aside,
    /// which the caller of the compare adds and the runs never hold.
    fn answer_of_the_walk(one: &[u8], two: &[u8], blanks: bool) -> Ordering {
        let (one, two) = if blanks {
            (trim_blanks(one), trim_blanks(two))
        } else {
            (one, two)
        };
        compare_version(one, two)
    }

    /// Every pair of lines that the runs of the entries answer comes out as the walk over the
    /// bytes of both lines answers it, whatever the `-b` of the run.
    #[test]
    fn the_runs_of_an_entry_answer_a_pair_as_the_walk_over_both_lines_does() {
        let mut rng = Rng::new(SEED);
        let lines = drawn(400, &mut rng);
        for one in &lines {
            for two in &lines {
                for blanks in [false, true] {
                    let Some(found) = answer_of_runs(one, two, blanks) else {
                        continue;
                    };
                    let wanted = answer_of_the_walk(one, two, blanks);
                    assert_eq!(
                        found,
                        wanted,
                        "{} vs {}, blanks {blanks}, seed {SEED:#x}",
                        String::from_utf8_lossy(one),
                        String::from_utf8_lossy(two),
                    );
                }
            }
        }
    }

    /// The order the runs give is not transitive, which is why no key holds it and why a pair
    /// the runs leave unanswered stays with the walk.
    #[test]
    fn three_lines_of_equal_runs_are_not_all_equal_to_each_other() {
        let kept = |line: &[u8]| {
            let mut runs = [0; RUNS_CAPACITY];
            kept_runs(line, &mut runs).map(|count| runs[..count].to_vec())
        };
        assert_eq!(
            kept(b"a1.tar"),
            kept(b"a01.tar"),
            "the runs read the leading zero of a version for nothing"
        );
        assert_eq!(
            kept(b"a01.tar"),
            kept(b"a1.gz"),
            "the runs read the leading zero of a version for nothing"
        );
        assert_eq!(
            answer_of_the_walk(b"a1.tar", b"a01.tar", false),
            Ordering::Equal,
            "the endings of the two are as the other two are"
        );
        assert_eq!(
            answer_of_the_walk(b"a1.gz", b"a1.tar", false),
            Ordering::Less,
            "the pair that keeps its endings is apart, and the gzip below the tar"
        );
    }

    /// A run that orders every line by the key of the whole line, as the plain options of
    /// the C locale build it.
    fn whole_line(order: Order) -> Keyed {
        Keyed {
            shape: Shape::Whole(Options {
                locale: Locale::default(),
                ..Default::default()
            }),
            separator: None,
            tie: Some(WholeLine::Ascending),
            order,
            weights: Weights::None,
            walk: Walk::Ordered,
        }
    }

    /// The place of the first terminated line whose key is behind the key of the line
    /// before it, as a walk of the whole text line by line answers it: None where every
    /// line follows, and the bytes behind the last terminator are no line.
    fn place_behind(run: &Keyed, text: &[u8], unique: bool) -> Option<usize> {
        let apart = run.apart_keys(unique);
        let mut before: Option<Vec<u8>> = None;
        let mut start = 0;
        while let Some(found) = text[start..].iter().position(|&byte| byte == b'\n') {
            let end = start + found;
            let key = run.key(&text[start..end]);
            if let Some(previous) = &before
                && apart(previous, &key)
            {
                return Some(start);
            }
            before = Some(key);
            start = end + 1;
        }
        None
    }

    /// The order check answers the same place wherever its pieces are cut: a line that
    /// stands behind the line before it is found at the start of a piece as surely as in
    /// the middle of one. The texts are well past the size where a piece stands on a thread
    /// of its own, so the cuts of the check fall at every kind of place.
    #[test]
    fn the_order_check_answers_the_same_place_wherever_its_pieces_are_cut() {
        let lines: Vec<Vec<u8>> = (0..40_000)
            .map(|number| format!("{number:08}").into_bytes())
            .collect();
        let text_of = |lines: &[Vec<u8>], open: Option<&[u8]>| -> Vec<u8> {
            let mut text = Vec::new();
            for line in lines {
                text.extend_from_slice(line);
                text.push(b'\n');
            }
            text.extend_from_slice(open.unwrap_or_default());
            text
        };
        let changed = |at: usize, line: &[u8]| {
            let mut lines = lines.clone();
            lines[at] = line.to_vec();
            lines
        };
        let folded = {
            let mut lines = lines.clone();
            lines[20_000] = lines[19_999].clone();
            lines
        };
        let texts = [
            text_of(&lines, None),
            text_of(&lines, Some(b"00000000")),
            text_of(&changed(0, b"zzzzzzzz"), None),
            text_of(&changed(20_000, b"00000000"), None),
            text_of(&changed(39_999, b"00000000"), None),
            text_of(&changed(39_999, b"00000000"), Some(b"zzzzzzzz")),
            text_of(&folded, None),
        ];
        for order in [Order::Ascending, Order::Descending] {
            let run = whole_line(order);
            for unique in [false, true] {
                for text in &texts {
                    for threads in [1, 3, 8] {
                        assert_eq!(
                            run.first_disorder_of(text, b'\n', unique, threads),
                            place_behind(&run, text, unique),
                            "{} bytes on {threads} threads, unique {unique}, {order:?}",
                            text.len()
                        );
                    }
                }
            }
        }
    }

    /// What the short way writes is what the sort of the same text writes, for a text whose
    /// every line ends with the terminator, which is the text the reader hands the sort:
    /// proving the order of the lines only skips the work over the lines that already
    /// follow one another, and a skip never changes the text. The short end of a text is
    /// sorted on its own and merged into the rest line by line, and the fold of `unique`
    /// holds across the place where the two meet.
    #[test]
    fn the_short_way_writes_what_the_sort_of_the_same_text_writes() {
        let lines: Vec<Vec<u8>> = (0..40_000)
            .map(|number| format!("{number:08}").into_bytes())
            .collect();
        let text_of = |lines: &[Vec<u8>]| -> Vec<u8> {
            let mut text = Vec::new();
            for line in lines {
                text.extend_from_slice(line);
                text.push(b'\n');
            }
            text
        };
        let changed = |at: usize, line: &[u8]| {
            let mut lines = lines.clone();
            lines[at] = line.to_vec();
            lines
        };
        let folded = {
            let mut lines = lines.clone();
            lines[20_000] = lines[19_999].clone();
            lines
        };
        let small: Vec<Vec<u8>> = [b"b", b"a", b"a", b"c"]
            .iter()
            .map(|&line| line.to_vec())
            .collect();
        let texts = [
            text_of(&lines),
            text_of(&changed(0, b"zzzzzzzz")),
            text_of(&changed(1, b"zzzzzzzz")),
            text_of(&changed(20_000, b"00000000")),
            text_of(&changed(39_999, b"00000000")),
            text_of(&changed(39_990, b"00000000")),
            text_of(&folded),
            text_of(&small),
            Vec::new(),
        ];
        for order in [Order::Ascending, Order::Descending] {
            let run = whole_line(order);
            for unique in [false, true] {
                for text in &texts {
                    for threads in [1, 8] {
                        let mut written = Vec::new();
                        run.write_ordered(&mut written, text, b'\n', unique, threads)
                            .unwrap();
                        let all = lines::split(text, b'\n', threads);
                        let positions = run.positions(&all, unique, threads);
                        let mut wanted = Vec::new();
                        lines::write_ordered(&mut wanted, &all, &positions, b'\n', threads)
                            .unwrap();
                        assert_eq!(
                            written,
                            wanted,
                            "{} bytes on {threads} threads, unique {unique}, {order:?}",
                            text.len()
                        );
                    }
                }
            }
        }
    }
}
