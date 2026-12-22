//! Reads and writes the network files in `data/`. `data/README.md` describes
//! the format. This module is the only code that reads or writes it
//! (`docs/code-style.md` section 3).
//!
//! Reading a file gives a `SortingNetwork`, a `MergeNetwork` or a
//! `SelectionNetwork` without a proof. The promise rests on the source of the
//! file, and the test suite checks every file in `data/`. A file whose header
//! starts with `# Network for` gives a plain `Network`, which promises nothing;
//! the `cargo xtask network` commands write such files.

use std::fmt::Write as _;
use std::path::Path;

use crate::error::{Count, DataError, ParseError, ParseProblem};
use crate::kinds::{MergeNetwork, SelectionNetwork, SortingNetwork};
use crate::network::{Layer, Network, pairs_of};
use crate::select;

/// The content of one network file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataFile {
    /// The network, with the promise that its kind states.
    pub network: DataNetwork,
    /// The comment lines after the header, without their `# ` prefix. For a
    /// merging network, the line that states the two parts is not a note:
    /// the writer makes it from the network.
    pub notes: Vec<String>,
}

/// The network of a file, by kind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DataNetwork {
    /// A file `sort-NNN.txt`.
    Sorting(SortingNetwork),
    /// A file `merge-NNN.txt`.
    Merging(MergeNetwork),
    /// A network without a promise, such as the output of a tool that
    /// places copies of a network side by side. Its header reads `# Network for ...`, and it has no
    /// file name of its own in `data/`.
    Plain(Network),
    /// A file `select-NNN.txt`, which states the channels that hold the largest
    /// values on the line after its header.
    Selecting(SelectionNetwork),
}

impl DataNetwork {
    /// `network` returns the network without its promise.
    pub fn network(&self) -> &Network {
        match self {
            DataNetwork::Sorting(sorting) => sorting.network(),
            DataNetwork::Merging(merging) => merging.network(),
            DataNetwork::Plain(network) => network,
            DataNetwork::Selecting(selection) => selection.network(),
        }
    }

    fn kind(&self) -> Kind {
        match self {
            DataNetwork::Sorting(_) => Kind::Sorting,
            DataNetwork::Merging(_) => Kind::Merging,
            DataNetwork::Plain(_) => Kind::Plain,
            DataNetwork::Selecting(_) => Kind::Selecting,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Sorting,
    Merging,
    Plain,
    Selecting,
}

impl Kind {
    /// `header_prefix` returns the start of the header line, up to the input
    /// count.
    fn header_prefix(self) -> &'static str {
        match self {
            Kind::Sorting => "# Sorting network for ",
            Kind::Merging => "# Merging network for ",
            Kind::Plain => "# Network for ",
            Kind::Selecting => "# Selection network for ",
        }
    }
}

/// The file name prefixes of the kinds that have files in `data/`.
const FILE_PREFIXES: [(Kind, &str); 3] = [
    (Kind::Sorting, "sort-"),
    (Kind::Merging, "merge-"),
    (Kind::Selecting, "select-"),
];

/// `file_forms` returns the file names the reader above accepts, in words: for
/// example `sort-NNN.txt, merge-NNN.txt or select-NNN.txt`. A message that tells
/// a reader how to name a file takes them from here, so the advice cannot name
/// fewer forms than the reader reads.
pub(crate) fn file_forms() -> String {
    let forms: Vec<String> = FILE_PREFIXES
        .iter()
        .map(|(_, prefix)| format!("{prefix}NNN.txt"))
        .collect();
    let Some((last, rest)) = forms.split_last() else {
        return String::new();
    };
    if rest.is_empty() {
        return last.clone();
    }
    format!("{} or {}", rest.join(", "), last)
}

/// A written remark is at most this wide behind the `# ` of the line. [`wrap`] breaks a
/// longer remark at spaces, never inside a word.
const REMARK_WIDTH: usize = 80 - "# ".len();

/// `wrap` breaks `text` at spaces into lines of at most `width` characters. A word
/// longer than the width stays whole on a line of its own. An empty text gives one
/// empty line.
pub fn wrap(text: &str, width: usize) -> Vec<String> {
    let mut lines = Vec::new();
    let mut line = String::new();
    for word in text.split_whitespace() {
        if !line.is_empty() && line.len() + 1 + word.len() > width {
            lines.push(std::mem::take(&mut line));
        }
        if !line.is_empty() {
            line.push(' ');
        }
        line.push_str(word);
    }
    lines.push(line);
    lines
}

/// `read` reads the network file at `path`. Besides the checks of [`parse`],
/// it fails when the file name is not `sort-NNN.txt`, `merge-NNN.txt` or
/// `select-NNN.txt`, or when the name states another kind or input count than
/// the header.
pub fn read(path: &Path) -> Result<DataFile, DataError> {
    let (kind, inputs) = name_facts(path).ok_or_else(|| DataError::FileName {
        path: path.to_path_buf(),
    })?;
    let text = std::fs::read_to_string(path).map_err(|source| DataError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let file = parse(&text).map_err(|source| DataError::Parse {
        path: path.to_path_buf(),
        source,
    })?;
    if file.network.kind() != kind || file.network.network().inputs() != inputs {
        return Err(DataError::NameMismatch {
            path: path.to_path_buf(),
        });
    }
    Ok(file)
}

/// `name_facts` returns the kind and the input count that a file name such as
/// `sort-016.txt` states, or `None` for any other name.
///
/// A sorting network may carry one lowercase word after its digits, as in
/// `sort-006-masks.txt`. The word names what that second network of the size
/// optimizes, and it leaves the kind and the input count as they are.
fn name_facts(path: &Path) -> Option<(Kind, u16)> {
    let name = path.file_name()?.to_str()?.strip_suffix(".txt")?;
    FILE_PREFIXES.into_iter().find_map(|(kind, prefix)| {
        let rest = name.strip_prefix(prefix)?;
        let digits = match rest.split_once('-') {
            None => rest,
            Some((digits, word))
                if kind == Kind::Sorting
                    && !word.is_empty()
                    && word.bytes().all(|b| b.is_ascii_lowercase()) =>
            {
                digits
            }
            Some(_) => return None,
        };
        let all_digits = !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit());
        all_digits
            .then(|| digits.parse().ok())
            .flatten()
            .map(|n| (kind, n))
    })
}

/// `parse` reads the text of a network file. It fails when the header is
/// missing or its counts differ from the network, when a line is neither a
/// comment nor a layer, when a layer breaks a rule of the network shape, when a
/// merging network does not state its two parts, or when a selection network
/// does not state its output channels.
pub fn parse(text: &str) -> Result<DataFile, ParseError> {
    let mut lines = text.lines().enumerate().map(|(i, line)| (i + 1, line));
    let at = |line: usize| move |problem: ParseProblem| ParseError { line, problem };

    let (_, first) = lines.next().unwrap_or((1, ""));
    let header = parse_header(first).ok_or_else(|| at(1)(ParseProblem::Header))?;

    let left = match header.kind {
        Kind::Sorting | Kind::Plain | Kind::Selecting => None,
        Kind::Merging => {
            let (_, second) = lines.next().unwrap_or((2, ""));
            let left =
                parse_split(second, header.inputs).ok_or_else(|| at(2)(ParseProblem::Split))?;
            Some(left)
        }
    };
    let outputs = match header.kind {
        Kind::Sorting | Kind::Plain | Kind::Merging => None,
        Kind::Selecting => {
            let (_, second) = lines.next().unwrap_or((2, ""));
            let channels = parse_outputs(second).ok_or_else(|| at(2)(ParseProblem::Outputs))?;
            Some(
                select::channels(channels, header.inputs)
                    .map_err(|_| at(2)(ParseProblem::Outputs))?,
            )
        }
    };

    let mut notes = Vec::new();
    let mut layers = Vec::new();
    for (number, line) in lines {
        if let Some(note) = line.strip_prefix('#') {
            notes.push(note.strip_prefix(' ').unwrap_or(note).to_string());
        } else if !line.trim().is_empty() {
            let pairs = parse_layer(line).ok_or_else(|| at(number)(ParseProblem::Layer))?;
            let pairs = pairs_of(pairs).map_err(|e| at(number)(e.into()))?;
            layers.push(Layer::new(header.inputs, pairs).map_err(|e| at(number)(e.into()))?);
        }
    }

    let network = Network::from_layers(header.inputs, layers);
    for (count, stated, actual) in [
        (Count::Compares, header.compares, network.compare_count()),
        (Count::Layers, header.layers, network.layers().len()),
    ] {
        if stated != actual {
            return Err(at(1)(ParseProblem::Count {
                count,
                header: stated,
                actual,
            }));
        }
    }

    let network = match (header.kind, left, outputs) {
        (Kind::Sorting, _, _) => DataNetwork::Sorting(SortingNetwork::trusted(network)),
        (Kind::Merging, Some(left), _) => {
            DataNetwork::Merging(MergeNetwork::trusted(network, left))
        }
        (Kind::Merging, None, _) => unreachable!("a merging header always reads its split line"),
        (Kind::Selecting, _, Some(outputs)) => {
            DataNetwork::Selecting(SelectionNetwork::trusted(network, outputs))
        }
        (Kind::Selecting, _, None) => {
            unreachable!("a selection header always reads its channel line")
        }
        (Kind::Plain, _, _) => DataNetwork::Plain(network),
    };
    Ok(DataFile { network, notes })
}

struct Header {
    kind: Kind,
    inputs: u16,
    compares: usize,
    layers: usize,
}

/// `parse_header` reads a line such as
/// `# Sorting network for 4 inputs, 5 CEs, 3 layers.`, or the same with
/// `Merging network`, `Selection network` or `Network` at the start. Singular
/// and plural words are both accepted.
fn parse_header(line: &str) -> Option<Header> {
    let (kind, rest) = [Kind::Sorting, Kind::Merging, Kind::Plain, Kind::Selecting]
        .into_iter()
        .find_map(|kind| {
            line.strip_prefix(kind.header_prefix())
                .map(|rest| (kind, rest))
        })?;
    let mut parts = rest.strip_suffix('.')?.split(", ");
    let mut number = |words: [&str; 2]| -> Option<usize> {
        let (count, word) = parts.next()?.split_once(' ')?;
        words.contains(&word).then(|| count.parse().ok()).flatten()
    };
    let inputs = number(["input", "inputs"])?;
    let compares = number(["CE", "CEs"])?;
    let layers = number(["layer", "layers"])?;
    if parts.next().is_some() {
        return None;
    }
    Some(Header {
        kind,
        inputs: u16::try_from(inputs).ok()?,
        compares,
        layers,
    })
}

/// `parse_split` reads the line
/// `# Inputs 0 to A and inputs B to C must each be sorted already.` and
/// returns the size of the first part, `A + 1`. Both parts must be non-empty
/// and together cover the inputs.
fn parse_split(line: &str, inputs: u16) -> Option<u16> {
    let rest = line
        .strip_prefix("# Inputs 0 to ")?
        .strip_suffix(" must each be sorted already.")?;
    let (last_left, rest) = rest.split_once(" and inputs ")?;
    let (first_right, last) = rest.split_once(" to ")?;
    let (last_left, first_right, last): (u16, u16, u16) = (
        last_left.parse().ok()?,
        first_right.parse().ok()?,
        last.parse().ok()?,
    );
    let left = last_left.checked_add(1)?;
    (first_right == left && last.checked_add(1) == Some(inputs) && left < inputs).then_some(left)
}

/// `parse_outputs` reads the line
/// `# Outputs 2,3 hold the 2 largest values, in any order.` and returns the
/// channels that hold the largest values. The count in the line must be the
/// number of channels listed. The caller checks that they are positions of the
/// network.
fn parse_outputs(line: &str) -> Option<Vec<u16>> {
    let rest = line
        .strip_prefix("# Outputs ")?
        .strip_suffix(", in any order.")?;
    let (list, rest) = rest.split_once(" hold the ")?;
    let (count, values) = rest.split_once(" largest ")?;
    (values == "values" && !count.is_empty() && count.bytes().all(|b| b.is_ascii_digit()))
        .then(|| {
            let channels = list
                .split(',')
                .map(|channel| channel.trim().parse().ok())
                .collect::<Option<Vec<u16>>>()?;
            (count.parse::<usize>().ok()? == channels.len()).then_some(channels)
        })
        .flatten()
}

/// `parse_layer` reads a line such as `[(0,2),(1,3)]` into its number pairs.
/// Blanks anywhere are ignored. An empty layer `[]` gives no pairs, which the
/// caller rejects.
fn parse_layer(line: &str) -> Option<Vec<(u16, u16)>> {
    let compact: String = line.chars().filter(|c| !c.is_whitespace()).collect();
    let inner = compact.strip_prefix('[')?.strip_suffix(']')?;
    if inner.is_empty() {
        return Some(Vec::new());
    }
    inner
        .strip_prefix('(')?
        .strip_suffix(')')?
        .split("),(")
        .map(|pair| {
            let (lo, hi) = pair.split_once(',')?;
            Some((lo.parse().ok()?, hi.parse().ok()?))
        })
        .collect()
}

/// `layer_text` returns the line one layer is written as: every pair of the layer
/// in its parentheses, separated by commas, the whole list in brackets, with no
/// space. The generator writes the same line into the network attribute of a
/// stage-1 file, so this module owns it with the rest of the format
/// (`docs/code-style.md` section 3).
pub fn layer_text(layer: &Layer) -> String {
    let mut text = String::from("[");
    for (at, pair) in layer.pairs().iter().enumerate() {
        let comma = if at == 0 { "" } else { "," };
        // A String takes every write.
        let _ = write!(text, "{comma}({},{})", pair.lo(), pair.hi());
    }
    text.push(']');
    text
}

/// `write` returns the text of a network file. Reading that text with
/// [`parse`] gives back the same `DataFile`. A remark longer than
/// [`REMARK_WIDTH`] comes back as one note per line it was wrapped to.
pub fn write(file: &DataFile) -> String {
    let network = file.network.network();
    let plural = |count: usize, one: &str, many: &str| {
        format!("{count} {}", if count == 1 { one } else { many })
    };
    let mut text = format!(
        "{}{}, {}, {}.\n",
        file.network.kind().header_prefix(),
        plural(usize::from(network.inputs()), "input", "inputs"),
        plural(network.compare_count(), "CE", "CEs"),
        plural(network.layers().len(), "layer", "layers"),
    );
    if let DataNetwork::Merging(merging) = &file.network {
        // Writing to a String cannot fail.
        let _ = writeln!(
            text,
            "# Inputs 0 to {} and inputs {} to {} must each be sorted already.",
            merging.left() - 1,
            merging.left(),
            network.inputs() - 1,
        );
    }
    if let DataNetwork::Selecting(selection) = &file.network {
        let channels: Vec<String> = selection
            .outputs()
            .iter()
            .map(|channel| channel.to_string())
            .collect();
        // Writing to a String cannot fail.
        let _ = writeln!(
            text,
            "# Outputs {} hold the {} largest values, in any order.",
            channels.join(","),
            selection.top(),
        );
    }
    for note in &file.notes {
        for line in wrap(note, REMARK_WIDTH) {
            let _ = writeln!(text, "# {line}");
        }
    }
    for layer in network.layers() {
        let _ = writeln!(text, "{}", layer_text(layer));
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::Pair;

    /// The invariant `wrap` keeps: a line, its `# ` prefix included, never
    /// exceeds the width, and no word is broken.
    #[test]
    fn long_remarks_wrap_at_spaces_within_the_width() {
        let note = "Two 64-input sorters followed by a Batcher odd-even merge \
                    (credit Bert Dobbelaere).";
        let lines = wrap(note, REMARK_WIDTH);
        assert!(lines.len() > 1, "the remark needs more than one line");
        for line in &lines {
            assert!(line.len() <= REMARK_WIDTH, "{line}");
        }
        assert_eq!(lines.join(" "), note);
        assert!(
            lines
                .iter()
                .all(|line| line.split(' ').all(|w| w.len() <= REMARK_WIDTH)),
            "no line breaks a word"
        );
    }

    #[test]
    fn short_and_empty_remarks_stay_one_line() {
        assert_eq!(
            wrap("2 copies of sort-004.txt", REMARK_WIDTH),
            ["2 copies of sort-004.txt"]
        );
        assert_eq!(wrap("", REMARK_WIDTH), [""]);
        assert_eq!(wrap("   ", REMARK_WIDTH), [""]);
    }

    /// A word alone wider than the line stays whole: the width is a target,
    /// and breaking a word would garble the remark.
    #[test]
    fn a_word_wider_than_the_line_stays_whole() {
        let word = "x".repeat(REMARK_WIDTH + 10);
        assert_eq!(wrap(&word, REMARK_WIDTH), [word.as_str()]);
    }

    /// The advice for a wrong file name names every form `name_facts` accepts,
    /// so a reader is never told to rename a good file to another kind.
    #[test]
    fn the_file_name_advice_names_every_form_the_reader_accepts() {
        let advice = file_forms();
        for (kind, prefix) in FILE_PREFIXES {
            let form = format!("{prefix}NNN.txt");
            assert!(advice.contains(&form), "{advice} leaves out {form}");
            let name = format!("{prefix}004.txt");
            let stated = name_facts(Path::new(&name));
            assert_eq!(
                stated,
                Some((kind, 4)),
                "{name} is a form the advice offers"
            );
        }
        assert!(
            !file_forms().contains("NNN.txt, NNN.txt"),
            "a kind without a file of its own is not offered: {}",
            file_forms()
        );
    }

    /// A second network of a size has the plain name and one lowercase word. The
    /// word changes neither the kind nor the input count, and no other form of
    /// word is a name.
    #[test]
    fn a_sorting_network_may_carry_a_lowercase_word_after_its_digits() {
        let facts = |name: &str| name_facts(Path::new(name));
        assert_eq!(facts("sort-006-masks.txt"), Some((Kind::Sorting, 6)));
        assert_eq!(facts("sort-056-layers.txt"), Some((Kind::Sorting, 56)));
        for name in [
            "sort-006-.txt",
            "sort-006-Masks.txt",
            "sort-006-masks-two.txt",
            "sort-006-2masks.txt",
            "sort--masks.txt",
            "merge-008-masks.txt",
            "select-008-masks.txt",
        ] {
            assert_eq!(facts(name), None, "{name} is not a name of a file");
        }
    }

    /// The line `layer_text` writes is the line `parse_layer` reads back, which is
    /// what the generator relies on when it writes that line into the network
    /// attribute of a stage-1 file (`docs/design-rules.md` rule 9).
    #[test]
    fn the_line_of_a_layer_reads_back_as_its_pairs() {
        let pairs = vec![Pair::new(0, 2).unwrap(), Pair::new(1, 3).unwrap()];
        let layer = Layer::new(4, pairs.clone()).unwrap();
        assert_eq!(layer_text(&layer), "[(0,2),(1,3)]");
        assert_eq!(
            parse_layer(&layer_text(&layer)).unwrap(),
            pairs
                .iter()
                .map(|pair| (pair.lo(), pair.hi()))
                .collect::<Vec<_>>()
        );
    }
}
