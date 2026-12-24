//! Picks one network among the candidates of a function at one CPU feature set, and
//! writes the table `generated/selection.md` that shows every choice (design
//! decision D22).
//!
//! [`crate::cost::rank`] picks the candidate. The cycles the model of `llvm-mca`
//! measures are one key of that ranking, behind the memory trips. The model is part of
//! the toolchain, so two runs make the same choice and the generated files stay a pure
//! function of the source (`docs/design-rules.md` rule 8).
//!
//! `cargo xtask search` times the candidates of a processor and writes the winners
//! into the search file of that processor, `search/<processor>.csv`, which is
//! checked in. Every search file is a source of the generator: `cargo xtask gen`
//! keeps a timed winner as long as its candidates are the same networks. The
//! fingerprint of their listings tells whether the times still hold.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use sortnet_testkit::{FNV_BASIS, fnv1a};

use crate::bench::file_name;
use crate::catalog::Form;
use crate::cost::{self, Cost};
use crate::generation::{self, Comment, banner};
use crate::listing::Align;

/// The folder of the search files, one per processor, that `cargo xtask search`
/// writes and `cargo xtask gen` reads.
pub(crate) const SEARCH_DIR: &str = "search";

/// The end of the name of every search file.
const SEARCH_SUFFIX: &str = ".csv";

/// The columns of a search file. The network comes last, so that its words
/// may hold any character, a comma too. The `align` column holds the ask of the
/// assembler, in bytes, that the timed listing stood at.
const HEADER: &str =
    "function,feature_set,form,candidate,method,align,min_ns,kept,fingerprint,network";

/// One timed listing of one candidate network: the candidate it belongs to, the
/// ordering method that wrote it, the start that the listing stood at, the words that
/// name the network, and the time of the listing per call.
#[derive(Clone, Debug)]
pub(crate) struct TimedRow {
    /// The index of the candidate network, in the order of the candidates of the
    /// generator.
    pub(crate) candidate: usize,
    /// The ordering method that wrote the timed listing.
    pub(crate) method: generation::Method,
    /// The start that the timed listing was asked to stand at.
    pub(crate) align: Align,
    /// The fastest time per call of the listing, in nanoseconds.
    pub(crate) ns: f64,
    /// The candidate network in words, for the reader of the file.
    pub(crate) network: String,
}

/// The timings of the candidate listings of one function at one CPU feature set and in
/// one form: one row per listing of every candidate, in the order of
/// [`crate::generation::Method::ALL`] and then of [`Align::ALL`] within a candidate.
#[derive(Clone)]
pub(crate) struct Timed {
    /// Every timed listing, in the order the timing program was given them.
    pub(crate) rows: Vec<TimedRow>,
    /// The index of the kept row.
    pub(crate) kept: usize,
    /// The fingerprint of the candidate listings that were timed.
    pub(crate) fingerprint: String,
}

impl Timed {
    /// `winner` returns the kept row when this timing is of `count` listings whose
    /// listings have `fingerprint`, which means that it timed the listings of today.
    pub(crate) fn winner(&self, fingerprint: &str, count: usize) -> Option<usize> {
        (self.fingerprint == fingerprint && self.rows.len() == count).then_some(self.kept)
    }

    /// `stale_winners` returns the rows of today that hold the network a timing kept,
    /// for a timing whose listings changed after the timing, when the rows of today
    /// stand on the same networks as the timed rows. A change of the listings that
    /// keeps the networks, such as another order of the steps or another calling
    /// convention, changes the time of every listing alike, so the timed network stays a
    /// better choice than the choice of the model until the next timing (design decision
    /// D22). Today's list may hold several rows of one network, such as the two routes of
    /// the lowering of design decision D5 and the four ordering methods of one network,
    /// and the static rule of that decision chooses among the rows this returns. The
    /// answer names no ordering method of its own: the timings of the methods are the
    /// thing that no longer describes the code in front of us, so only the claim that
    /// survived, that this network is the fast one, is kept. A timing whose fingerprint
    /// still matches, which [`Timed::winner`] answers for, is the case where the measured
    /// method does say something, and there the method is kept. The words of a search
    /// file are prose that a later wording may change, so [`same_network`] compares the
    /// files of `data/` that the words name.
    ///
    /// `networks` names today's rows in the order
    /// [`crate::generation::FeatureSetBuild::timed_rows`] writes them, so an answer is a
    /// row of today's list and not a position in the file.
    pub(crate) fn stale_winners(&self, networks: &[&str]) -> Vec<usize> {
        let timed_covers = self.rows.iter().all(|row| {
            networks
                .iter()
                .any(|today| same_network(&row.network, today))
        });
        let today_covers = networks.iter().all(|today| {
            self.rows
                .iter()
                .any(|row| same_network(&row.network, today))
        });
        if !timed_covers || !today_covers {
            return Vec::new();
        }
        let winner = &self.rows[self.kept].network;
        (0..networks.len())
            .filter(|&index| same_network(winner, networks[index]))
            .collect()
    }
}

/// The words that mark a candidate with the pass option `share-select-masks`, in the table
/// of the choices and in a search file.
pub(crate) const SHARED_MASKS: &str = "with shared select masks";

/// `same_network` tells whether the words `timed` and `today` of two candidates name the
/// same files of `data/` in the same order and agree on the shared select masks, which
/// is what makes two candidates of one function at one feature set one network.
fn same_network(timed: &str, today: &str) -> bool {
    let files = |words: &str| -> Vec<String> {
        words
            .split_whitespace()
            .filter(|word| word.starts_with("data/"))
            .map(|word| {
                word.trim_end_matches(|c: char| !c.is_ascii_alphanumeric())
                    .to_string()
            })
            .collect()
    };
    files(timed) == files(today) && timed.contains(SHARED_MASKS) == today.contains(SHARED_MASKS)
}

/// The names of one timing: the symbol of a function, the name of a CPU feature set, and the
/// name of a form. The first three columns of a search file hold the names.
pub(crate) type TimingKey = (String, String, String);

/// `timing_key` returns the key of the timing of `function` at `feature_set` in `form`.
pub(crate) fn timing_key(function: &str, feature_set: &str, form: &str) -> TimingKey {
    (
        function.to_string(),
        feature_set.to_string(),
        form.to_string(),
    )
}

/// The timings of the search files. Each form of a function keeps a separate winner.
pub(crate) type TimedWinners = BTreeMap<TimingKey, Timed>;

/// The search file that holds each timing of [`TimedWinners`], as a path from the root of the
/// repository.
pub(crate) type Origins = BTreeMap<TimingKey, String>;

/// `holds` tells whether a search file times `function` at `feature_set` in any
/// form. A run of the generator lowers every candidate of such a pair, because a
/// timing of one form names the candidates of every form.
pub(crate) fn holds(timed: &TimedWinners, function: &str, feature_set: &str) -> bool {
    timed
        .keys()
        .any(|(named, named_set, _)| named == function && named_set == feature_set)
}

/// The choice among the candidates of one function at one CPU feature set, for the
/// table `generated/selection.md`.
pub(crate) struct Choice {
    pub(crate) function: String,
    /// The feature set as the documentation names it, such as `AVX-512`.
    pub(crate) feature_set: &'static str,
    /// Each candidate in words, with the cycles one call of its listing costs
    /// in the `llvm-mca` model, at a feature set that has a model.
    pub(crate) candidates: Vec<(String, Option<f64>)>,
    /// The fastest time per call of each candidate, when a search file
    /// holds a timing that still matches the candidates.
    pub(crate) times: Option<Vec<f64>>,
    /// The index of the kept candidate in `candidates`.
    pub(crate) kept: usize,
}

/// `timed_choice` returns the row of `costs` to keep after a timing. Each cost holds the
/// counts of its listing and the time the timing gave it. [`crate::cost::rank`] decides
/// the rows: a listing that costs the processor [`crate::cost::MARGIN`] times the fastest
/// of them stands behind that one, and the counts decide the rows that the times leave
/// alike. Two runs of one row differ by 3% to 19% on an idle machine (design decision D9),
/// so a choice between two rows inside that band would be a choice of noise, and the counts
/// say which of them the generator would have kept without any timing at all. An empty list
/// answers zero, which is the row a run that timed nothing keeps.
pub(crate) fn timed_choice(costs: &[Cost]) -> usize {
    cost::pick(costs).unwrap_or(0)
}

/// `fingerprint` returns the 64-bit FNV-1a hash of the listings, each followed
/// by a zero byte, as 16 hexadecimal digits. A change in any listing, or in
/// the order of the listings, changes the hash, and the search files keep the
/// hash.
pub(crate) fn fingerprint<'a>(listings: impl IntoIterator<Item = &'a str>) -> String {
    let hash = listings.into_iter().fold(FNV_BASIS, |hash, listing| {
        fnv1a(fnv1a(hash, listing.as_bytes()), &[0])
    });
    format!("{hash:016x}")
}

/// `search_file` returns the path of the search file of processor
/// `cpu`, relative to the repository root, such as
/// `search/xeon-w5-2455x.csv`.
pub(crate) fn search_file(cpu: &str) -> String {
    format!("{SEARCH_DIR}/{}{SEARCH_SUFFIX}", file_name(cpu))
}

/// `read_timed` reads every search file. Two files that both time one
/// function at one feature set in one form are an error, because the generator could
/// not tell which winner to keep.
pub(crate) fn read_timed(root: &Path) -> Result<TimedWinners, String> {
    read_with_origins(root).map(|(winners, _)| winners)
}

/// `read_with_origins` returns the answer of [`read_timed`], and the file of every timing.
pub(crate) fn read_with_origins(root: &Path) -> Result<(TimedWinners, Origins), String> {
    let Ok(entries) = std::fs::read_dir(root.join(SEARCH_DIR)) else {
        return Ok((TimedWinners::new(), Origins::new()));
    };
    let mut names: Vec<String> = entries
        .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
        .filter(|name| name.ends_with(SEARCH_SUFFIX))
        .collect();
    names.sort();
    let mut winners = TimedWinners::new();
    let mut origins = Origins::new();
    for name in names {
        let file = format!("{SEARCH_DIR}/{name}");
        let text = crate::files::read_file(&root.join(&file))?;
        for (key, timed) in parse_timed(&text).map_err(|e| format!("{file}: {e}"))? {
            if let Some(earlier) = origins.insert(key.clone(), file.clone()) {
                return Err(format!(
                    "{earlier} and {file} both time {} at {} in the {} form. Delete the rows \
                     from one of them.",
                    key.0, key.1, key.2
                ));
            }
            winners.insert(key, timed);
        }
    }
    Ok((winners, origins))
}

/// `check_origins` fails when a file other than `own` times a row of `to_time`. A search that
/// wrote such a row into `own` too would leave two timings of one listing, which
/// [`read_timed`] refuses, so the search stops before the first timing.
pub(crate) fn check_origins(
    origins: &Origins,
    own: &str,
    to_time: &[TimingKey],
) -> Result<(), String> {
    let mut elsewhere = to_time
        .iter()
        .filter_map(|key| Some((key, origins.get(key).filter(|file| *file != own)?)));
    let Some(((function, feature_set, form), file)) = elsewhere.next() else {
        return Ok(());
    };
    Err(format!(
        "{file} times {} of the {} rows that this run would write to {own}, such as {function} \
         at {feature_set} in the {form} form. One file alone may time a row. Delete the rows \
         from {file}, or name other functions with --filter.",
        elsewhere.count() + 1,
        to_time.len()
    ))
}

/// `needs_timing` tells whether `cargo xtask search` times the candidates of one form of
/// one function at one CPU feature set again. A triple that no search file names has no
/// timed winner at all, and a triple whose entry carries another fingerprint was timed on
/// other listings, so both await a timing. An entry that carries the fingerprint of the
/// listings of today already answers which listing wins, so its rows stay in the file.
pub(crate) fn needs_timing(
    timings: &TimedWinners,
    function: &str,
    feature_set: &str,
    form: &str,
    fingerprint: &str,
    candidates: usize,
) -> bool {
    timings
        .get(&timing_key(function, feature_set, form))
        .is_none_or(|timed| timed.winner(fingerprint, candidates).is_none())
}

/// `merge_timings` returns the text of the search file that times the triples of
/// `timings` and keeps every other row of `text` as the file holds it. Only the rows
/// of a re-timed triple move: the rows that the run left alone keep their bytes, the
/// `min_ns` of a row included, so a run over three functions does not rewrite the
/// rows of the other thousand. An empty `text` is the file that does not exist yet.
///
/// The rows of one function at one feature set in one form stand together, and the
/// triples follow one another in the order of the three names, the order of the keys of
/// [`TimedWinners`].
pub(crate) fn merge_timings(text: &str, timings: &TimedWinners) -> Result<String, String> {
    // The rows of every triple of the file, keyed by the three first columns of a row.
    let mut blocks: BTreeMap<TimingKey, Vec<String>> = BTreeMap::new();
    if !text.is_empty() {
        for (index, line) in rows_of_file(text)?.enumerate() {
            let problem = |what: &str| format!("line {}: {what}: {line}", index + 2);
            let fields: Vec<&str> = line.splitn(4, ',').collect();
            let &[function, feature_set, form, _] = fields.as_slice() else {
                return Err(problem("a row of fewer than four columns"));
            };
            blocks
                .entry((
                    function.to_string(),
                    feature_set.to_string(),
                    form.to_string(),
                ))
                .or_default()
                .push(line.to_string());
        }
    }
    for (key, timed) in timings {
        blocks.insert(key.clone(), rows(key, timed).collect());
    }
    let mut merged = format!("{HEADER}\n");
    for rows in blocks.values() {
        for row in rows {
            // Writing to a String cannot fail.
            let _ = writeln!(merged, "{row}");
        }
    }
    Ok(merged)
}

/// `rows_of_file` returns the lines of the search file `text` behind the header line, which
/// has to be [`HEADER`].
fn rows_of_file(text: &str) -> Result<impl Iterator<Item = &str>, String> {
    let mut lines = text.lines();
    if lines.next() == Some(HEADER) {
        Ok(lines)
    } else {
        Err(format!("the first line is not {HEADER}"))
    }
}

/// `rows` returns the lines that one function at one feature set in one form occupies in
/// a search file: one line per timed listing and ask, in the order the run timed them,
/// with the kept listing marked.
fn rows<'a>(key: &'a TimingKey, timed: &'a Timed) -> impl Iterator<Item = String> + 'a {
    timed.rows.iter().enumerate().map(move |(index, row)| {
        let mark = if index == timed.kept { "yes" } else { "" };
        format!(
            "{},{},{},{},{},{},{ns:.3},{mark},{},{network}",
            key.0,
            key.1,
            key.2,
            row.candidate,
            row.method.word(),
            row.align.word(),
            timed.fingerprint,
            ns = row.ns,
            network = row.network,
        )
    })
}

/// `parse_timed` reads the text of one search file.
fn parse_timed(text: &str) -> Result<TimedWinners, String> {
    // The kept index of each triple, while its rows are read.
    let mut kept: BTreeMap<TimingKey, Option<usize>> = BTreeMap::new();
    let mut winners: TimedWinners = BTreeMap::new();
    for (index, line) in rows_of_file(text)?.enumerate() {
        let problem = |what: &str| format!("line {}: {what}: {line}", index + 2);
        let fields: Vec<&str> = line.splitn(10, ',').collect();
        let &[
            function,
            feature_set,
            form,
            candidate,
            method,
            align,
            ns,
            mark,
            fingerprint,
            network,
        ] = fields.as_slice()
        else {
            return Err(problem("not ten columns"));
        };
        let form = Form::from_name(form).map_err(|_| problem("no form of a function"))?;
        let key = timing_key(function, feature_set, form.name());
        let candidate: usize = candidate
            .parse()
            .map_err(|_| problem("no candidate index"))?;
        let method = generation::Method::from_word(method).map_err(|_| problem("no method"))?;
        let align = Align::from_word(align).ok_or_else(|| problem("no ask of a listing"))?;
        let timed = winners.entry(key.clone()).or_insert_with(|| Timed {
            rows: Vec::new(),
            kept: 0,
            fingerprint: fingerprint.to_string(),
        });
        if timed.fingerprint != fingerprint {
            return Err(problem("another fingerprint than the rows before"));
        }
        // The rows of one candidate network follow one another, in the order of the
        // ordering methods and of the asks within each method.
        if let Some(before) = timed.rows.last() {
            if candidate < before.candidate {
                return Err(problem("a candidate out of order"));
            }
            if candidate == before.candidate
                && generation::timed_row_order(method, align)
                    <= generation::timed_row_order(before.method, before.align)
            {
                return Err(problem(
                    "a row out of the order of the methods and the asks, or twice",
                ));
            }
        }
        let at = timed.rows.len();
        let kept = kept.entry(key).or_default();
        match (mark, *kept) {
            ("yes", None) => *kept = Some(at),
            ("yes", Some(_)) => return Err(problem("a second kept candidate")),
            ("", _) => {}
            _ => return Err(problem("the kept column is neither yes nor empty")),
        }
        timed.rows.push(TimedRow {
            candidate,
            method,
            align,
            ns: ns.parse().map_err(|_| problem("no time"))?,
            network: network.to_string(),
        });
    }
    for (key, index) in kept {
        let Some(index) = index else {
            return Err(format!(
                "{} at {} in the {} form keeps no candidate",
                key.0, key.1, key.2
            ));
        };
        if let Some(timed) = winners.get_mut(&key) {
            timed.kept = index;
        }
    }
    Ok(winners)
}

/// `table` returns the text of `generated/selection.md`.
pub(crate) fn table(choices: &[Choice]) -> String {
    let mut text = banner(Comment::Html, None);
    text.push_str(
        "\n\
         # Network selection\n\
         \n\
         Each row is one candidate network of a function at one CPU feature set, for\n\
         every function and feature set with more than one candidate (design decision\n\
         D22). `cargo xtask gen` keeps the candidate that the one ranking of the\n\
         generator puts first: the fewest memory trips, and among those the fewest\n\
         cycles per call that `llvm-mca` models on the CPU of the feature set. A\n\
         feature set that holds no model chooses by the counts alone. A function that\n\
         `cargo xtask search` timed keeps the winner of the search file instead, as\n\
         long as the candidates are the same networks.\n\
         \n\
         Each form of a function keeps a winner of its own, because the forms run\n\
         different code over one network. The row of a form names the listing of that\n\
         form, such as `sortnet_sort_u32_64_asc_multi_avx2`, and stands only where the\n\
         form keeps another candidate than the aligned form of the function. The two\n\
         forms of the drop-in sorters that the drop-in plan of design decision D21 ties\n\
         to the aligned form never get such a row: the pointer form and the parts form\n\
         of a plain or a key-value sort always sort the network of the aligned form.\n\
         \n\
         The rows of the feature set `NEON and SVE2` name the Arm listing that the\n\
         package ships for one form of a function. Both Arm feature sets lower the\n\
         same 128-bit networks, so a pair whose modelled cycles are equal has\n\
         one listing, and the slower of two different listings goes unwritten.\n\
         The `Sve2` token then calls the NEON listing (design decision D23).\n\
         \n\
         | Function | FeatureSet | Network | llvm-mca cycles per call | Measured ns per call | Kept |\n\
         | -------- | ---------- | ------- | ------------------------ | -------------------- | ---- |\n",
    );
    for choice in choices {
        for (index, (network, cycles)) in choice.candidates.iter().enumerate() {
            let cycles = cycles.map_or(String::new(), |cycles| format!("{cycles:.2}"));
            let time = choice
                .times
                .as_ref()
                .map_or(String::new(), |times| format!("{:.3}", times[index]));
            let kept = match (index == choice.kept, &choice.times) {
                (false, _) => "",
                (true, None) => "yes",
                (true, Some(_)) => "yes, by timing",
            };
            // Writing to a String cannot fail.
            let _ = writeln!(
                text,
                "| `{}` | {} | {network} | {cycles} | {time} | {kept} |",
                choice.function, choice.feature_set
            );
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The cost of a timed listing of `trips` memory trips and `ns` nanoseconds per call,
    /// at a feature set the model holds none for.
    fn timed(trips: usize, ns: f64) -> Cost {
        Cost {
            trips,
            cycles: None,
            instructions: 0,
            shares: false,
            time: Some(ns),
        }
    }

    /// A timed listing takes the choice from the counts only when it is at least
    /// 5% faster, so that noise does not flip a choice, and among the listings that
    /// come out alike the one with the fewest memory trips wins.
    #[test]
    fn timing_overrules_the_counts_only_by_five_percent() {
        let alike = || {
            [
                timed(0, 10.0),
                timed(0, 10.4),
                timed(0, 10.5),
                timed(0, 12.0),
            ]
        };
        assert_eq!(timed_choice(&alike()[..2]), 0, "4% is noise");
        assert_eq!(timed_choice(&[alike()[0], alike()[2]]), 0, "5% is a gain");
        assert_eq!(
            timed_choice(&[alike()[0], alike()[3]]),
            0,
            "the static choice is fastest"
        );
        let fewer_trips = [timed(0, 10.0), timed(1, 9.6), timed(2, 20.0)];
        assert_eq!(
            timed_choice(&fewer_trips),
            0,
            "the listing 4% faster than the fastest pays one trip more"
        );
        assert_eq!(
            timed_choice(&[timed(0, 10.6), timed(1, 10.0), timed(2, 20.0)]),
            1,
            "the fastest of them pays the trip, and the other is not equally fast"
        );
    }

    /// The fingerprint changes with any listing and with their order, and it
    /// keeps its format, because the search files store it.
    #[test]
    fn the_fingerprint_follows_every_listing() {
        assert_eq!(fingerprint([""]), "af63bd4c8601b7df");
        let ab = fingerprint(["a", "b"]);
        assert_eq!(ab, fingerprint(["a", "b"]));
        assert_ne!(ab, fingerprint(["b", "a"]));
        assert_ne!(ab, fingerprint(["ab", ""]));
    }

    /// The timed listings of two candidates of one function in one form, the second
    /// candidate faster.
    fn timings() -> TimedWinners {
        let timed = Timed {
            rows: vec![
                row(
                    0,
                    "matrix of 2 registers of 16 values from data/sort-002.txt",
                    12.0,
                ),
                row(1, "data/sort-017.txt", 8.0),
            ],
            kept: 1,
            fingerprint: fingerprint(["one", "two"]),
        };
        TimedWinners::from([(
            timing_key("sortnet_sort_u32_17_asc", "avx512", "aligned"),
            timed,
        )])
    }

    /// One timed listing of the plain method and the widest ask of the candidate
    /// `candidate`.
    fn row(candidate: usize, network: &str, ns: f64) -> TimedRow {
        TimedRow {
            candidate,
            method: generation::Method::Plain,
            align: Align::WIDE,
            ns,
            network: network.to_string(),
        }
    }

    /// A search file starts with its fixed header, holds one row per timed listing in
    /// the order the generator gave them, and reads back as the timing it was written
    /// from (`docs/design-rules.md` rule 9).
    #[test]
    fn a_search_file_reads_back_its_timing() {
        let text = merge_timings("", &timings()).unwrap();
        let fingerprint = fingerprint(["one", "two"]);
        assert_eq!(
            text,
            format!(
                "{HEADER}\n\
                 sortnet_sort_u32_17_asc,avx512,aligned,0,plain,64,12.000,,{fingerprint},matrix \
                 of 2 registers of 16 values from data/sort-002.txt\n\
                 sortnet_sort_u32_17_asc,avx512,aligned,1,plain,64,8.000,yes,{fingerprint},data/sort-017.txt\n"
            )
        );
        let read = parse_timed(&text).unwrap();
        let timed = &read[&timing_key("sortnet_sort_u32_17_asc", "avx512", "aligned")];
        assert_eq!(timed.kept, 1);
        assert_eq!(
            timed.rows.iter().map(|row| row.ns).collect::<Vec<_>>(),
            [12.0, 8.0]
        );
        assert_eq!(timed.rows[1].network, "data/sort-017.txt");
        assert_eq!(timed.rows[1].method, generation::Method::Plain);
        assert_eq!(timed.rows[1].align, Align::WIDE);
    }

    /// A file whose function keeps no listing, or two, or lists them out of order,
    /// cannot say which listing to generate, so reading it fails.
    #[test]
    fn a_search_file_keeps_exactly_one_candidate_per_function() {
        let row = |candidate: usize, method: &str, kept: &str| {
            format!(
                "sortnet_sort_u32_17_asc,avx512,aligned,{candidate},{method},64,8.000,{kept},00,a, b\n"
            )
        };
        let none = format!("{HEADER}\n{}{}", row(0, "plain", ""), row(1, "plain", ""));
        assert!(parse_timed(&none).is_err());
        let two = format!(
            "{HEADER}\n{}{}",
            row(0, "plain", "yes"),
            row(1, "plain", "yes")
        );
        assert!(parse_timed(&two).is_err());
        let swapped = format!(
            "{HEADER}\n{}{}",
            row(1, "plain", "yes"),
            row(0, "plain", "")
        );
        assert!(parse_timed(&swapped).is_err());
        let twice = format!("{HEADER}\n{}{}", row(0, "plain", ""), row(0, "ordered", ""));
        assert!(
            parse_timed(&twice).is_err(),
            "no candidate keeps two listings"
        );
        let back = format!("{HEADER}\n{}{}", row(0, "ordered", ""), row(0, "plain", ""));
        assert!(
            parse_timed(&back).is_err(),
            "the methods follow one another"
        );
        let fine = format!(
            "{HEADER}\n{}{}",
            row(0, "plain", ""),
            row(1, "plain", "yes")
        );
        let read = parse_timed(&fine).unwrap();
        assert_eq!(read.values().next().unwrap().rows[0].network, "a, b");
    }

    /// The timed winner counts only for the listings it timed: the same fingerprint
    /// and the same number of rows.
    #[test]
    fn a_timed_winner_counts_only_for_the_candidates_it_timed() {
        let timed = timings();
        let timed = timed.values().next().unwrap();
        let fingerprint = fingerprint(["one", "two"]);
        assert_eq!(timed.winner(&fingerprint, 2), Some(1));
        assert_eq!(timed.winner("0000000000000000", 2), None);
        assert_eq!(timed.winner(&fingerprint, 3), None);
        let _ = timed;
    }

    /// The timings of one listing of one function, timed on the listings with the
    /// given `fingerprint`.
    fn one_candidate(fingerprint: &str) -> Timed {
        Timed {
            rows: vec![row(0, "data/sort-017.txt", 8.0)],
            kept: 0,
            fingerprint: fingerprint.to_string(),
        }
    }

    /// The timings of the two candidates of one function, the second one faster,
    /// timed on the listings with the given `fingerprint`.
    fn two_candidates(fingerprint: &str) -> Timed {
        Timed {
            rows: vec![
                row(0, "data/sort-016.txt", 9.5),
                row(1, "data/sort-017.txt", 7.25),
            ],
            kept: 1,
            fingerprint: fingerprint.to_string(),
        }
    }

    /// A search run times a row whose entry is missing and a row whose entry no
    /// longer matches the candidate listings, and leaves a row whose entry matches
    /// them (design decision D22).
    #[test]
    fn a_missing_entry_and_a_stale_entry_are_timed_and_a_matching_entry_is_kept() {
        let function = "sortnet_sort_u32_17_asc";
        let feature_set = "avx512";
        let held = fingerprint(["one", "two"]);
        let timed = timings();
        assert!(
            !needs_timing(&timed, function, feature_set, "aligned", &held, 2),
            "an entry of the listings of today already names the winner"
        );
        assert!(
            needs_timing(
                &timed,
                function,
                feature_set,
                "aligned",
                &fingerprint(["one"]),
                2
            ),
            "an entry of another listing says nothing about these listings"
        );
        assert!(
            needs_timing(&timed, function, feature_set, "aligned", &held, 3),
            "an entry that timed another number of listings says nothing about these"
        );
        assert!(
            needs_timing(&timed, function, "avx2", "aligned", &held, 2),
            "the entry of another feature set says nothing about this feature set"
        );
        assert!(
            needs_timing(&timed, function, feature_set, "multi", &held, 2),
            "the entry of another form says nothing about this form"
        );
        assert!(
            needs_timing(
                &TimedWinners::new(),
                function,
                feature_set,
                "aligned",
                &held,
                2
            ),
            "a row that no search file names has no winner yet"
        );
    }

    /// A search run that times one row again writes the rows of that row and keeps
    /// the rows of every other row as the file holds them, byte for byte. A row with
    /// no entry yet joins the file among the rows in the order of the three names.
    #[test]
    fn a_search_run_rewrites_only_the_rows_of_the_pairs_it_timed() {
        let before = TimedWinners::from([
            (
                timing_key("sortnet_sort_u32_16_asc", "avx2", "aligned"),
                two_candidates(&fingerprint(["a", "b"])),
            ),
            (
                timing_key("sortnet_sort_u32_17_asc", "avx2", "aligned"),
                one_candidate("0000000000000000"),
            ),
        ]);
        let text = merge_timings("", &before).unwrap();
        let fresh = TimedWinners::from([
            (
                timing_key("sortnet_sort_u32_17_asc", "avx2", "aligned"),
                one_candidate(&fingerprint(["one", "two"])),
            ),
            (
                timing_key("sortnet_sort_u32_18_asc", "avx2", "aligned"),
                one_candidate(&fingerprint(["one", "two"])),
            ),
        ]);
        let merged = merge_timings(&text, &fresh).unwrap();
        let held = format!(
            "sortnet_sort_u32_16_asc,avx2,aligned,1,plain,64,7.250,yes,{},data/sort-017.txt",
            fingerprint(["a", "b"])
        );
        assert!(
            merged.contains(&held),
            "the untouched row changed: {merged}"
        );
        assert!(
            merged.ends_with(&format!(
                "sortnet_sort_u32_18_asc,avx2,aligned,0,plain,64,8.000,yes,{},data/sort-017.txt\n",
                fingerprint(["one", "two"])
            )),
            "the row with no entry before stands last: {merged}"
        );
        assert_eq!(merged.lines().count(), 5, "one row per listing: {merged}");
    }

    /// One file alone may time a row, so a search that would time a row of another file fails,
    /// and a row of the search's own file and a new row pass.
    #[test]
    fn a_search_stops_before_a_row_that_another_file_times() {
        let key = |function| timing_key(function, "avx2", "aligned");
        let own = "search/own.csv";
        let origins = Origins::from([
            (key("mine"), own.to_string()),
            (key("theirs"), "search/other.csv".to_string()),
        ]);
        assert_eq!(
            check_origins(&origins, own, &[key("mine"), key("new")]),
            Ok(())
        );
        let problem = check_origins(&origins, own, &[key("mine"), key("theirs")]).unwrap_err();
        assert!(
            problem.starts_with("search/other.csv times 1 of the 2 rows"),
            "{problem}"
        );
    }

    /// A search run that times nothing leaves the file as it stands, so the run can
    /// hold its write when the machine times no candidate at all.
    #[test]
    fn a_search_run_that_times_nothing_leaves_the_file_as_it_was() {
        let text = merge_timings("", &timings()).unwrap();
        assert_eq!(merge_timings(&text, &TimedWinners::new()).unwrap(), text);
        assert_eq!(
            merge_timings("", &timings()).unwrap(),
            text,
            "the file that does not exist yet starts at its header"
        );
        assert!(
            merge_timings("function,feature_set\n", &TimedWinners::new()).is_err(),
            "a file that does not start at the header of the format is no search file"
        );
    }

    /// Every search file of the repository is the text that [`merge_timings`] writes for
    /// the timings of the file, byte for byte (`docs/design-rules.md` rule 9).
    #[test]
    fn every_checked_in_search_file_reads_back_the_rows_it_holds() {
        let dir = crate::repository_root().join(SEARCH_DIR);
        let names: Vec<String> = crate::files::files_below(&dir, &["csv"])
            .unwrap_or_default()
            .into_iter()
            .filter_map(|path| Some(path.file_name()?.to_string_lossy().into_owned()))
            .collect();
        assert!(!names.is_empty(), "{SEARCH_DIR}/ holds no search file");
        for name in names {
            let text = std::fs::read_to_string(dir.join(&name)).unwrap();
            let merged = merge_timings(&text, &TimedWinners::new()).unwrap();
            assert_eq!(merged, text, "{name} is not the text the writer makes");
        }
    }

    /// A timing whose listings changed keeps its network while the rows of today hold
    /// the same networks: under other words, in another order, or with several rows of
    /// one network, which is what the two routes of the lowering of design decision D5
    /// and the four ordering methods give. The timing keeps nothing once the networks
    /// differ, and the answer names no ordering method of its own.
    #[test]
    fn a_stale_timing_keeps_its_network_while_the_networks_stay() {
        let timings = timings();
        let timed = timings.values().next().unwrap();
        let matrix = "matrix of 2 registers of 16 values from data/sort-002.txt";
        let data = "data/sort-017.txt";
        assert_eq!(timed.stale_winners(&[matrix, data]), [1]);
        let reworded = [
            "the matrix network of 2 registers of 16 values from data/sort-002.txt (design \
             decision D1)",
            data,
        ];
        assert_eq!(timed.stale_winners(&reworded), [1]);
        assert_eq!(
            timed.stale_winners(&[data, matrix]),
            [0],
            "today's rows come in the other order"
        );
        let routes = [matrix, data, "data/sort-017.txt, with the tracked lowering"];
        assert_eq!(
            timed.stale_winners(&routes),
            [1, 2],
            "the two routes of one network are two rows of the timed network"
        );
        let methods = [matrix, data, data, data];
        assert_eq!(
            timed.stale_winners(&methods),
            [1, 2, 3],
            "every ordering method of the timed network is a row of it"
        );
        assert!(
            timed.stale_winners(&[matrix]).is_empty(),
            "a listing of today that the timing never saw is no timing of these rows"
        );
        let shared = [matrix, &format!("{data}, {SHARED_MASKS}")[..]];
        assert!(
            timed.stale_winners(&shared).is_empty(),
            "a shared select mask sets a network apart"
        );
    }

    /// The table lists every candidate on a row of its own, prints the cycles
    /// with two decimals so that two runs print the same text, and marks the
    /// kept candidate. The separator line has as many cells as the header
    /// (`docs/design-rules.md` rule 9).
    #[test]
    fn the_table_marks_the_kept_candidate() {
        let choice = Choice {
            function: "sortnet_sort_u32_17_asc".to_string(),
            feature_set: "AVX-512",
            candidates: vec![
                ("matrix".to_string(), Some(48.9612)),
                ("data/sort-017.txt".to_string(), Some(24.9)),
            ],
            times: None,
            kept: 1,
        };
        let text = table(&[choice]);
        let header = "| Function | FeatureSet | Network | llvm-mca cycles per call | Measured ns per call | Kept |";
        let separator = text
            .lines()
            .skip_while(|line| *line != header)
            .nth(1)
            .unwrap();
        assert_eq!(separator.matches('|').count(), header.matches('|').count());
        assert!(text.ends_with(
            "| `sortnet_sort_u32_17_asc` | AVX-512 | matrix | 48.96 |  |  |\n\
             | `sortnet_sort_u32_17_asc` | AVX-512 | data/sort-017.txt | 24.90 |  | yes |\n"
        ));
    }

    /// A timed choice shows the times and says that timing chose it; a feature set
    /// without a model leaves the cycles empty.
    #[test]
    fn the_table_shows_a_timed_choice() {
        let choice = Choice {
            function: "sortnet_sort_u32_17_asc".to_string(),
            feature_set: "AVX2",
            candidates: vec![("matrix".to_string(), None), ("data".to_string(), None)],
            times: Some(vec![9.5, 12.25]),
            kept: 0,
        };
        assert!(table(&[choice]).ends_with(
            "| `sortnet_sort_u32_17_asc` | AVX2 | matrix |  | 9.500 | yes, by timing |\n\
             | `sortnet_sort_u32_17_asc` | AVX2 | data |  | 12.250 |  |\n"
        ));
    }
}
