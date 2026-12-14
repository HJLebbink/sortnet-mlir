//! The marking of `--debug`: the part of each sorted line that an order reads, and the
//! notes about the command line that the reference prints before it sorts.
//!
//! The line comes first, with its tabs written as `>`, and one line of marking follows it
//! for every selector of the run: the underlines of the parts that decide, or `^ no match
//! for key` where a selector reads nothing. A last line of underlines marks the whole line
//! when a last-resort compare of the whole line is in use, which is what an order other
//! than the byte order, or a filter of `-b`, `-d`, `-f` or `-i`, leaves standing.
//!
//! What an order reads is `sortnet_textorder::read_range`, the same part of the line its
//! key is built from. This module only writes.
//!
//! The words of the notes and the order of the checks follow `uu_sort` 0.10.0
//! (`src/sort.rs` and `locales/en-US.ftl`, commit 28b6856d, MIT licence). A run that keeps
//! every line in memory writes the marking after the sort, over the line it wrote. A run that
//! goes through temporary files writes the marking as the lines leave its merge, which is what
//! the reference does: the marks of one pass of such a merge are the lines of the pass after
//! it, so a line of a many-passed run carries the marks of every pass under it.

use std::cell::RefCell;
use std::ffi::OsString;
use std::io::{self, Write};

use sortnet_strsort::lines;
use sortnet_textorder::fields::{
    Fields, Key, KeyPosition, LegacyPosition, Order, RewrittenKey, Run,
};
use sortnet_textorder::{Compare, Locale, Options, SALT_LEN, read_range};

use crate::cli::Cli;

/// The words under a selector that reads no part of the line.
const NO_MATCH: &[u8] = b"^ no match for key";

/// The byte that stands for a tab in the copy of the line that is written.
const SHOWN_TAB: u8 = b'>';

/// The bytes of one block that [`repeat`] writes at a time, which takes an indent or a
/// marking no longer than a block down to one write of the sink.
const MARK_BLOCK: usize = 256;

/// The indent before a marking, in blocks of [`MARK_BLOCK`] spaces.
const SPACES: [u8; MARK_BLOCK] = [b' '; MARK_BLOCK];

/// The marking under a part of a line, in blocks of [`MARK_BLOCK`] underscores.
const UNDERLINES: [u8; MARK_BLOCK] = [b'_'; MARK_BLOCK];

// The copy of a marked line whose tabs are written as [`SHOWN_TAB`], held between the lines
// of one thread, so that the marking of a line costs no allocation of its own. A line
// without a tab is written as it stands and leaves the buffer alone.
thread_local! {
    static SHOWN: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// One selector of the run: the key that cuts its selection out of a line, and the
/// options that say which part of that selection the order reads.
struct Selector {
    key: Key,
    options: Options,
}

/// What one run marks.
pub(crate) struct Marks {
    /// The selectors in the order of `-k`, or the one selector of the whole line.
    selectors: Vec<Selector>,
    /// The byte of `-t`, which cuts the selection of every selector out of the line.
    separator: Option<u8>,
    /// Whether the whole line is underlined behind the selectors, because a last-resort
    /// compare of the whole line decides between the lines of equal keys.
    last_resort: bool,
}

impl Marks {
    /// `of` returns what `cli` marks on every line it writes. `locale` names the order of
    /// the text, the two bytes of a number and the month names, `keys` holds the keys of
    /// `-k`, and `salt` the bytes that `-R` draws its order from.
    pub(crate) fn of(
        cli: &Cli,
        locale: &Locale,
        keys: Option<&[Key]>,
        salt: Option<[u8; SALT_LEN]>,
    ) -> Marks {
        let run = Run {
            locale: locale.clone(),
            random_salt: salt.unwrap_or_default(),
        };
        let selectors = selector_keys(cli, keys)
            .into_iter()
            .map(|key| Selector {
                key,
                options: marking(&key, &run),
            })
            .collect::<Vec<_>>();
        let last_resort = last_resort(cli, &selectors);
        Marks {
            selectors,
            separator: cli.separator_byte(),
            last_resort,
        }
    }

    /// `write_line` writes one line and the marking under it. `shown` holds the copy of a
    /// line whose tabs are written as [`SHOWN_TAB`], which a line without a tab leaves
    /// unused.
    fn write_line(
        &self,
        writer: &mut dyn Write,
        line: &[u8],
        shown: &mut Vec<u8>,
    ) -> io::Result<()> {
        if line.contains(&b'\t') {
            shown.clear();
            shown.extend(
                line.iter()
                    .map(|&byte| if byte == b'\t' { SHOWN_TAB } else { byte }),
            );
            writer.write_all(shown)?;
        } else {
            writer.write_all(line)?;
        }
        writer.write_all(b"\n")?;
        let mut fields = Fields::new(line, self.separator);
        for selector in &self.selectors {
            let selection = selector.key.selection_range_of(&mut fields);
            let marked = read_range(&selector.options, &line[selection.clone()]);
            let start = selection.start + marked.start;
            let end = selection.start + marked.end;
            let indent = count_bytes(&line[..start]);
            repeat(writer, &SPACES, indent)?;
            if start == end {
                writer.write_all(NO_MATCH)?;
            } else {
                repeat(writer, &UNDERLINES, count_bytes(&line[start..end]))?;
            }
            writer.write_all(b"\n")?;
        }
        if self.last_resort {
            if line.is_empty() {
                writer.write_all(NO_MATCH)?;
            } else {
                repeat(writer, &UNDERLINES, line.len())?;
            }
            writer.write_all(b"\n")?;
        }
        Ok(())
    }
}

/// `marked` returns how the merge of a `--debug` run writes one line: the line itself with
/// its tabs written as `>`, a newline behind it, and the marking under it. This is what the
/// reference writes for a line of a merge, which `Line::write` of `sort.rs` does as the line
/// leaves the heap: the byte that ended the line the run read asks for nothing, because the
/// marked line always ends with a newline.
pub(crate) fn marked(marks: &Marks) -> impl Fn(&mut dyn Write, &[u8]) -> io::Result<()> + Sync {
    move |writer, line| {
        SHOWN.with(|held| {
            let mut shown = held.borrow_mut();
            marks.write_line(writer, line, &mut shown)
        })
    }
}

/// `write` writes the sorted `text` with the marking of `marks` under every line. The text
/// holds the whole result, each line of it ended by `terminator`.
pub(crate) fn write(
    writer: &mut impl Write,
    text: &[u8],
    terminator: u8,
    marks: &Marks,
) -> io::Result<()> {
    let mut shown: Vec<u8> = Vec::new();
    let mut rest = text;
    while let Some(line) = lines::first_line(rest, terminator) {
        marks.write_line(writer, line, &mut shown)?;
        // A line as long as the piece behind it is the bytes behind the last terminator:
        // they are a line of their own, and nothing follows them.
        if rest.get(line.len()) != Some(&terminator) {
            return Ok(());
        }
        rest = &rest[line.len() + 1..];
    }
    Ok(())
}

/// `repeat` writes `count` copies of `mark`, a block of [`MARK_BLOCK`] of them at a time.
fn repeat(writer: &mut dyn Write, block: &[u8], count: usize) -> io::Result<()> {
    for _ in 0..count / block.len() {
        writer.write_all(block)?;
    }
    let rest = count % block.len();
    if rest > 0 {
        writer.write_all(&block[..rest])?;
    }
    Ok(())
}

/// `count_bytes` counts the bytes of `line` that are not the zero byte, because a zero
/// byte in the marked part of a line is often dropped before the marking is read.
fn count_bytes(line: &[u8]) -> usize {
    line.iter().filter(|&&byte| byte != 0).count()
}

/// `selector_keys` returns the selectors the run reads: the keys of `-k` in their order, or,
/// when the command names none, the one key that reads the whole line with the options of
/// the whole command upon it, as the reference builds it.
pub(crate) fn selector_keys(cli: &Cli, keys: Option<&[Key]>) -> Vec<Key> {
    match keys {
        Some(keys) => keys.to_vec(),
        None => vec![whole_line_key(cli)],
    }
}

/// `whole_line_key` returns the key of the whole line, with the options of the whole
/// command upon it, as the reference builds its one selector for a run of no `-k`.
fn whole_line_key(cli: &Cli) -> Key {
    Key {
        from: KeyPosition {
            field: 1,
            char: 1,
            ignore_blanks: cli.ignore_leading_blanks,
        },
        to: None,
        order: cli.order(),
        dictionary: cli.dictionary_order,
        ignore_case: cli.ignore_case,
        ignore_nonprinting: cli.ignore_nonprinting,
        reverse: cli.reverse,
    }
}

/// `marking` returns the options that say which part of a selection the marking underlines.
/// The selection already stands where the key puts it, blanks and all, so the options here
/// only name the order that reads it. The order of `-V` has no key of its own; it reads the
/// whole selection, which is the part the byte order reads too, so the byte options mark for
/// it.
fn marking(key: &Key, run: &Run) -> Options {
    key.options(run).unwrap_or(Options {
        compare: Compare::Bytes,
        ignore_leading_blanks: false,
        dictionary: false,
        ignore_case: false,
        ignore_nonprinting: false,
        reverse: false,
        locale: run.locale.clone(),
        random_salt: run.random_salt,
    })
}

/// `last_resort` says whether the whole line is underlined behind the selectors. The
/// reference does it for a run whose lines are ordered by anything but their plain bytes,
/// unless the random order or `-s` or `-u` leaves the lines of equal keys in the order they
/// came. A run of no `-k` whose one selector reads the whole line in the plain byte order
/// with no filter of its own has no such compare either, and marks the line once.
fn last_resort(cli: &Cli, selectors: &[Selector]) -> bool {
    if cli.modes().random || cli.stable || cli.unique {
        return false;
    }
    cli.dictionary_order
        || cli.ignore_leading_blanks
        || cli.ignore_case
        || cli.ignore_nonprinting
        || cli.order() != Order::Bytes
        || !selectors
            .last()
            .is_some_and(|last| plain_whole_line(&last.key))
}

/// `plain_whole_line` says whether the key is the one that reads the whole line in its
/// plain byte order, which is what the reference compares by and marks with no selector of
/// its own in place.
fn plain_whole_line(key: &Key) -> bool {
    key.to.is_none()
        && key.order == Order::Bytes
        && !key.dictionary
        && !key.ignore_case
        && !key.ignore_nonprinting
        && !key.reverse
        && key.from.field == 1
        && key.from.char == 1
        && !key.from.ignore_blanks
}

/// `ObsolescentKey` names one pair of the old `+POS1 [-POS2]` form that the one walk
/// over the arguments rewrote, written the way the note writes it: the pair itself and
/// the `-k` definition to suggest in its place.
struct ObsolescentKey {
    /// The place of the key among the keys of the run, from one.
    number: usize,
    /// The pair as the reference names it.
    pair: String,
    /// The `-k` definition to write in its place.
    replacement: String,
}

/// `obsolescent_keys` returns one note for every pair of the old `+POS1 [-POS2]` form that
/// the run turns into a `-k` key. `processed` are the arguments the option parser was
/// handed, and `rewritten` holds the pairs the walk over the arguments rewrote, as
/// [`sortnet_textorder::fields::rewrite_legacy_arguments`] hands them over.
///
/// The reference counts the keys of the run over the arguments the option parser sees, so
/// that a note names the place the pair took among the keys of the run.
fn obsolescent_keys(processed: &[OsString], rewritten: &[RewrittenKey]) -> Vec<ObsolescentKey> {
    let numbers = key_numbers(processed, rewritten);
    rewritten
        .iter()
        .zip(numbers)
        .filter_map(|(pair, number)| {
            Some(ObsolescentKey {
                number: number?,
                pair: pair_name(&pair.from, pair.to.as_ref()),
                replacement: replacement_name(&pair.from, pair.to.as_ref()),
            })
        })
        .collect()
}

/// `key_numbers` walks the arguments the option parser was handed, counting the keys of the
/// run in their order, and returns for each rewritten pair the place its key took. A pair
/// whose `-k` argument the walk never reaches as a key has no place, because the run writes
/// no note for a key it does not read.
fn key_numbers(processed: &[OsString], rewritten: &[RewrittenKey]) -> Vec<Option<usize>> {
    let mut numbers = vec![None; rewritten.len()];
    let mut number = 0usize;
    let mut at = 0usize;
    while at < processed.len() {
        let argument = &processed[at];
        if argument.as_os_str() == "--" {
            break;
        }
        let text = argument.to_string_lossy();
        let key = if argument.as_os_str() == "-k" || argument.as_os_str() == "--key" {
            let one = at + 1 < processed.len();
            at += usize::from(one) + 1;
            one
        } else if text.strip_prefix("-k").is_some_and(|spec| !spec.is_empty())
            || text
                .strip_prefix("--key=")
                .is_some_and(|spec| !spec.is_empty())
        {
            at += 1;
            true
        } else {
            at += 1;
            false
        };
        if key {
            number += 1;
            // The walk of the reference counts a key and then looks at the argument behind the
            // place the count reached, which is the one word the pair became.
            for (index, pair) in rewritten.iter().enumerate() {
                if pair.argument == at - 1 {
                    numbers[index] = Some(number);
                }
            }
        }
    }
    numbers
}

/// `pair_name` returns the pair as the reference names it in the note: both ends with their
/// sign, or, where the command names no end, the field number of the start alone.
fn pair_name(from: &LegacyPosition, to: Option<&LegacyPosition>) -> String {
    match to {
        Some(to) => format!("+{} -{}", from.field, to.field),
        None => format!("{}", from.field),
    }
}

/// `replacement_name` returns the `-k` definition the note suggests: the field of the start
/// one further, and behind a comma the field that holds the end.
fn replacement_name(from: &LegacyPosition, to: Option<&LegacyPosition>) -> String {
    let start = from.field.saturating_add(1);
    match to {
        Some(to) => {
            // A zero end character names the end of the field, so the field number stands as
            // it is; zero itself is no field, and the number is kept within the fields there are.
            let end = if to.char == 0 {
                to.field.max(1)
            } else {
                to.field.saturating_add(1)
            };
            format!("{start},{end}")
        }
        None => start.to_string(),
    }
}

/// `notes` writes what the reference writes under `--debug` before it sorts: the note on
/// the order of the text, then the notes on the keys and on the options that decide nothing.
/// `program` is the name the run is called by and `keys` holds the keys of `-k`.
/// `arguments` are the arguments the option parser was handed, and `rewritten` holds the
/// pairs of the old `+POS1 [-POS2]` form the walk over the arguments rewrote.
pub(crate) fn notes(
    program: &str,
    cli: &Cli,
    keys: Option<&[Key]>,
    arguments: &[OsString],
    rewritten: &[RewrittenKey],
) {
    let say = |words: String| eprintln!("{program}: {words}");
    if sortnet_textorder::collation_failed() {
        say("failed to set locale".to_string());
    }
    match sortnet_textorder::collating_name() {
        Some(name) => say(format!(
            "text ordering performed using \u{2018}{name}\u{2019} sorting rules"
        )),
        None => say("text ordering performed using simple byte comparison".to_string()),
    }
    let specified = keys.is_some();
    let selectors = selector_keys(cli, keys);
    let obsolescent = obsolescent_keys(arguments, rewritten);
    for (number, key) in selectors.iter().enumerate() {
        if let Some(pair) = obsolescent.iter().find(|pair| pair.number == number + 1) {
            say(format!(
                "obsolescent key '{}' used; consider '-k {}' instead",
                pair.pair, pair.replacement
            ));
        }
        if zero_width(key) {
            say(format!(
                "key {} has zero width and will be ignored",
                number + 1
            ));
            continue;
        }
        if specified && spans_fields(key) {
            say(format!(
                "key {} is numeric and spans multiple fields",
                number + 1
            ));
        } else if specified && leading_blanks_significant(key) {
            say(format!(
                "leading blanks are significant in key {}; consider also specifying 'b'",
                number + 1
            ));
        }
    }
    let numeric = selectors.iter().any(|key| {
        matches!(
            key.order,
            Order::Numeric | Order::HumanNumeric | Order::GeneralNumeric
        )
    });
    if numeric {
        notes_on_separator(cli, &say);
    }
    let ignored = ignored_options(cli, &selectors);
    if ignored.len() == 1 {
        say(format!("option '-{ignored}' is ignored"));
    } else if ignored.len() > 1 {
        say(format!("options '-{ignored}' are ignored"));
    }
    let last_resort_off = cli.modes().random || cli.stable || cli.unique;
    if cli.reverse && !selectors.iter().any(|key| key.reverse) && !last_resort_off {
        say("option '-r' only applies to last-resort comparison".to_string());
    }
}

/// `notes_on_separator` writes what the reference writes when a number is read: a note on
/// the byte of `-t` that a number also reads, and the note on the byte between the whole
/// part and the fraction, which a separator that is that very byte has just said.
fn notes_on_separator(cli: &Cli, say: &impl Fn(String)) {
    let mut decimal_said = false;
    if let Some(separator) = cli.separator_byte() {
        let read = |what: &str| {
            say(format!(
                "field separator '{}' is treated as {what} in numbers",
                separator as char
            ))
        };
        match separator {
            b'.' => {
                read("a decimal point");
                decimal_said = true;
            }
            b'-' => read("a minus sign"),
            b'+' => read("a plus sign"),
            _ => {}
        }
    }
    if !decimal_said {
        say("numbers use '.' as a decimal point in this locale".to_string());
    }
}

/// `ignored_options` returns the letters of the options of the whole command that no key
/// reads, in the order the reference collects them. A `-r` with no key of its own turns the
/// last-resort compare of the whole line around instead, and is only a lost option when that
/// compare is off.
fn ignored_options(cli: &Cli, selectors: &[Key]) -> String {
    let modes = cli.modes();
    let used = |order: Order| selectors.iter().any(|key| key.order == order);
    let any = |read: fn(&Key) -> bool| selectors.iter().any(read);
    let mut letters = String::new();
    let blanks = any(|key| key.from.ignore_blanks);
    let reverse = any(|key| key.reverse);
    let dictionary = any(|key| key.dictionary);
    let case = any(|key| key.ignore_case);
    let printing = any(|key| key.ignore_nonprinting);
    for (given, read, letter) in [
        (cli.ignore_leading_blanks, blanks, 'b'),
        (cli.dictionary_order, dictionary, 'd'),
        (cli.ignore_case, case, 'f'),
        (cli.ignore_nonprinting, printing, 'i'),
        (modes.general_numeric, used(Order::GeneralNumeric), 'g'),
        (modes.human_numeric, used(Order::HumanNumeric), 'h'),
        (modes.month, used(Order::Month), 'M'),
        (modes.numeric, used(Order::Numeric), 'n'),
        (modes.random, used(Order::Random), 'R'),
    ] {
        if given && !read {
            letters.push(letter);
        }
    }
    let last_resort_off = cli.modes().random || cli.stable || cli.unique;
    if cli.reverse && !reverse && last_resort_off {
        letters.push('r');
    }
    if modes.version && !used(Order::Version) {
        letters.push('V');
    }
    letters
}

/// `zero_width` says whether the end of the key stands before its start, which leaves the
/// key with nothing to read.
fn zero_width(key: &Key) -> bool {
    let Some(to) = &key.to else {
        return false;
    };
    if to.field < key.from.field {
        return true;
    }
    if to.field == key.from.field {
        return to.char != 0 && to.char < key.from.char;
    }
    false
}

/// `spans_fields` says whether a key that reads a number reaches behind the field its start
/// stands in, which no number of one field can fill.
fn spans_fields(key: &Key) -> bool {
    if !matches!(
        key.order,
        Order::Numeric | Order::HumanNumeric | Order::GeneralNumeric
    ) {
        return false;
    }
    key.to.as_ref().is_none_or(|to| to.field > key.from.field)
}

/// `leading_blanks_significant` says whether the key reads the blanks before its start in
/// the byte order, which the run that means to skip them should have asked for `b`.
fn leading_blanks_significant(key: &Key) -> bool {
    key.order == Order::Bytes && !key.from.ignore_blanks
}

#[cfg(test)]
mod tests {
    use super::{ObsolescentKey, obsolescent_keys};
    use sortnet_textorder::fields::rewrite_legacy_arguments;
    use std::ffi::OsString;

    /// The name a run of the program is called by, which stands before the arguments of a
    /// test as it stands before the arguments of a real run.
    const CALLED: &str = "ssort";

    /// `argv` returns the arguments `arguments` behind the name the run is called by.
    fn argv<'a>(arguments: &[&'a str]) -> Vec<&'a str> {
        let mut all = vec![CALLED];
        all.extend(arguments);
        all
    }

    /// `notes_of` returns one entry per pair of the old form that the run of `arguments`
    /// reads as a key: the place of that key among the keys of the run, the pair as the note
    /// names it, and the `-k` definition the note suggests.
    fn notes_of(arguments: &[&str]) -> Vec<(usize, String, String)> {
        let given: Vec<OsString> = arguments.iter().map(OsString::from).collect();
        let (processed, rewritten) = rewrite_legacy_arguments(given);
        note_strings(obsolescent_keys(&processed, &rewritten))
    }

    /// `note_strings` returns the three parts of each note of `notes`.
    fn note_strings(notes: Vec<ObsolescentKey>) -> Vec<(usize, String, String)> {
        notes
            .into_iter()
            .map(|note| (note.number, note.pair, note.replacement))
            .collect()
    }

    /// The note of a pair that stands at the place `number` among the keys of the run.
    fn note(number: usize, pair: &str, replacement: &str) -> (usize, String, String) {
        (number, pair.to_string(), replacement.to_string())
    }

    #[test]
    fn a_pair_names_the_key_it_became_and_the_definition_to_write_in_its_place() {
        assert_eq!(
            notes_of(&argv(&["+0", "-1", "input.txt"])),
            [note(1, "+0 -1", "1,1")]
        );
        assert_eq!(
            notes_of(&argv(&["+1.2", "-2.3", "input.txt"])),
            [note(1, "+1 -2", "2,3")]
        );
        assert_eq!(
            notes_of(&argv(&["+0", "-0", "input.txt"])),
            [note(1, "+0 -0", "1,1")]
        );
    }

    #[test]
    fn a_start_without_its_end_names_the_key_of_its_own_field_alone() {
        assert_eq!(notes_of(&argv(&["+0", "input.txt"])), [note(1, "0", "1")]);
        assert_eq!(notes_of(&argv(&["+1", "input.txt"])), [note(1, "1", "2")]);
        assert_eq!(notes_of(&argv(&["+0.5", "input.txt"])), [note(1, "0", "1")]);
    }

    #[test]
    fn arguments_that_are_no_pair_of_the_old_form_name_no_key() {
        for arguments in [
            vec!["+0", "-1."],
            vec!["+0.", "-1"],
            vec!["+x", "-1"],
            vec!["+"],
            vec!["-1"],
        ] {
            assert_eq!(notes_of(&argv(&arguments)), [], "{arguments:?}");
        }
    }

    #[test]
    fn a_pair_behind_the_double_dash_is_a_file_and_names_no_key() {
        assert_eq!(notes_of(&argv(&["--", "+0", "-1", "input.txt"])), []);
        assert_eq!(
            notes_of(&argv(&["+0", "-1", "input.txt", "--"])),
            [note(1, "+0 -1", "1,1")]
        );
    }

    #[test]
    fn the_note_names_the_place_of_the_pair_among_the_keys_of_the_run() {
        assert_eq!(
            notes_of(&argv(&["-k", "1,1", "+0", "-1", "input.txt"])),
            [note(2, "+0 -1", "1,1")]
        );
        assert_eq!(
            notes_of(&argv(&["+0", "-1", "-k", "1,1", "input.txt"])),
            [note(1, "+0 -1", "1,1")]
        );
        assert_eq!(
            notes_of(&argv(&["-k2,2", "+0", "-1", "input.txt"])),
            [note(2, "+0 -1", "1,1")]
        );
        assert_eq!(
            notes_of(&argv(&["--key=2,2", "+0", "-1", "input.txt"])),
            [note(2, "+0 -1", "1,1")]
        );
        assert_eq!(
            notes_of(&argv(&["+0", "-1", "+1", "-2", "input.txt"])),
            [note(1, "+0 -1", "1,1"), note(2, "+1 -2", "2,2")]
        );
        assert_eq!(
            notes_of(&argv(&["+1", "-2", "-k", "3,3", "+4", "-5", "input.txt"])),
            [note(1, "+1 -2", "2,2"), note(3, "+4 -5", "5,5")]
        );
    }
}
