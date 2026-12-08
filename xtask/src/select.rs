//! Picks one network among the candidates of a function at one CPU feature set, and
//! writes the table `generated/selection.md` that shows every choice (design
//! decision D22).
//!
//! The static selection keeps the candidate whose listing `llvm-mca` models
//! with the fewest cycles per call. The model is part of the toolchain, so two
//! runs make the same choice and the generated files stay a pure function of
//! the source (`docs/design-rules.md` rule 8).
//!
//! The dynamic selection times the candidates on this machine and writes the
//! winners into the selection file of the processor,
//! `bench/results/<processor>-selection.csv`, which is checked in. Every
//! selection file is a source of the generator: a static run keeps a timed
//! winner as long as its candidates stay the same. The fingerprint of their
//! listings tells whether they did.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use crate::bench::{RESULTS_DIR, file_name};
use crate::generation::{Comment, banner};

/// How `cargo xtask gen` picks among the candidates of a function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Selection {
    /// By the `llvm-mca` model, apart from the timed winners of the
    /// selection files.
    Static,
    /// By timing every candidate on this machine first.
    Dynamic,
}

/// A timed candidate replaces the static choice only when the static choice
/// takes at least this many times as long. Two runs of one row differ by 3% to
/// 19% on an idle machine (design decision D9), so a smaller gap is noise.
const MARGIN: f64 = 1.05;

/// The end of the name of every selection file.
const SELECTION_SUFFIX: &str = "-selection.csv";

/// The columns of a selection file. The network comes last, so that its words
/// may hold any character, a comma too.
const HEADER: &str = "function,feature_set,candidate,min_ns,kept,fingerprint,network";

/// The timing of the candidates of one function at one CPU feature set, in the
/// order of the generator's candidates.
pub(crate) struct Timed {
    /// Each candidate in words, for the reader of the file.
    pub(crate) networks: Vec<String>,
    /// The fastest time per call of each candidate, in nanoseconds.
    pub(crate) times: Vec<f64>,
    /// The index of the kept candidate.
    pub(crate) kept: usize,
    /// The fingerprint of the candidate listings that were timed.
    pub(crate) fingerprint: String,
}

impl Timed {
    /// `winner` returns the kept candidate and the time of every candidate,
    /// when this timing is of `count` candidates whose listings have
    /// `fingerprint`, which means that it timed the candidates of today.
    pub(crate) fn winner(&self, fingerprint: &str, count: usize) -> Option<(usize, &[f64])> {
        (self.fingerprint == fingerprint && self.times.len() == count)
            .then_some((self.kept, self.times.as_slice()))
    }
}

/// The timings of the selection files, by function and feature set name.
pub(crate) type TimedWinners = BTreeMap<(String, String), Timed>;

/// The choice among the candidates of one function at one CPU feature set, for the
/// table `generated/selection.md`.
pub(crate) struct Choice {
    pub(crate) function: String,
    /// The feature set as the documentation names it, such as `AVX-512`.
    pub(crate) feature_set: &'static str,
    /// Each candidate in words, with the cycles one call of its listing costs
    /// in the `llvm-mca` model, at a feature set that has a model.
    pub(crate) candidates: Vec<(String, Option<f64>)>,
    /// The fastest time per call of each candidate, when a selection file
    /// holds a timing that still matches the candidates.
    pub(crate) times: Option<Vec<f64>>,
    /// The index of the kept candidate in `candidates`.
    pub(crate) kept: usize,
}

/// `fastest` returns the index of the smallest value. On a tie it returns the
/// earlier index, so the network of the rule, which comes first, stays.
pub(crate) fn fastest(values: &[f64]) -> usize {
    let mut best = 0;
    for (index, &value) in values.iter().enumerate() {
        if value < values[best] {
            best = index;
        }
    }
    best
}

/// `timed_choice` returns the candidate to keep after timing: the fastest
/// one when the static choice takes at least [`MARGIN`] times as long, and the
/// static choice otherwise.
pub(crate) fn timed_choice(times: &[f64], static_choice: usize) -> usize {
    let best = fastest(times);
    if times[static_choice] >= times[best] * MARGIN {
        best
    } else {
        static_choice
    }
}

/// `fingerprint` returns the 64-bit FNV-1a hash of the listings, each followed
/// by a zero byte, as 16 hexadecimal digits. A change in any listing, or in
/// their order, changes it. The hash is written out here rather than taken
/// from the standard library, whose hash may change between Rust releases, and
/// the selection files keep it.
pub(crate) fn fingerprint<'a>(listings: impl IntoIterator<Item = &'a str>) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for listing in listings {
        for &byte in listing.as_bytes().iter().chain(&[0]) {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    format!("{hash:016x}")
}

/// `selection_file` returns the path of the selection file of processor
/// `cpu`, relative to the repository root, such as
/// `bench/results/xeon-w5-2455x-selection.csv`.
pub(crate) fn selection_file(cpu: &str) -> String {
    format!("{RESULTS_DIR}/{}{SELECTION_SUFFIX}", file_name(cpu))
}

/// `read_timed` reads every selection file. Two files that both time one
/// function at one feature set are an error, because the generator could not tell
/// which winner to keep.
pub(crate) fn read_timed(root: &Path) -> Result<TimedWinners, String> {
    let Ok(entries) = std::fs::read_dir(root.join(RESULTS_DIR)) else {
        return Ok(TimedWinners::new());
    };
    let mut names: Vec<String> = entries
        .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
        .filter(|name| name.ends_with(SELECTION_SUFFIX))
        .collect();
    names.sort();
    let mut winners = TimedWinners::new();
    let mut origins: BTreeMap<(String, String), String> = BTreeMap::new();
    for name in names {
        let file = format!("{RESULTS_DIR}/{name}");
        let text = std::fs::read_to_string(root.join(&file)).map_err(|e| format!("{file}: {e}"))?;
        for (key, timed) in parse_timed(&text).map_err(|e| format!("{file}: {e}"))? {
            if let Some(earlier) = origins.insert(key.clone(), file.clone()) {
                return Err(format!(
                    "{earlier} and {file} both time {} at {}. Delete the rows from one of them.",
                    key.0, key.1
                ));
            }
            winners.insert(key, timed);
        }
    }
    Ok(winners)
}

/// `parse_timed` reads the text of one selection file.
fn parse_timed(text: &str) -> Result<TimedWinners, String> {
    let mut lines = text.lines();
    if lines.next() != Some(HEADER) {
        return Err(format!("the first line is not {HEADER}"));
    }
    // The kept index of each function and feature set, while its rows are read.
    let mut kept: BTreeMap<(String, String), Option<usize>> = BTreeMap::new();
    let mut winners = TimedWinners::new();
    for (index, line) in lines.enumerate() {
        let problem = |what: &str| format!("line {}: {what}: {line}", index + 2);
        let fields: Vec<&str> = line.splitn(7, ',').collect();
        let [
            function,
            feature_set,
            candidate,
            ns,
            mark,
            fingerprint,
            network,
        ] = fields.as_slice()
        else {
            return Err(problem("not seven columns"));
        };
        let key = (function.to_string(), feature_set.to_string());
        let timed = winners.entry(key.clone()).or_insert_with(|| Timed {
            networks: Vec::new(),
            times: Vec::new(),
            kept: 0,
            fingerprint: fingerprint.to_string(),
        });
        if candidate.parse() != Ok(timed.times.len()) {
            return Err(problem("a candidate out of order"));
        }
        if timed.fingerprint != *fingerprint {
            return Err(problem("another fingerprint than the rows before"));
        }
        let kept = kept.entry(key).or_default();
        match (*mark, *kept) {
            ("yes", None) => *kept = Some(timed.times.len()),
            ("yes", Some(_)) => return Err(problem("a second kept candidate")),
            ("", _) => {}
            _ => return Err(problem("the kept column is neither yes nor empty")),
        }
        timed
            .times
            .push(ns.parse().map_err(|_| problem("no time"))?);
        timed.networks.push(network.to_string());
    }
    for (key, index) in kept {
        let Some(index) = index else {
            return Err(format!("{} at {} keeps no candidate", key.0, key.1));
        };
        if let Some(timed) = winners.get_mut(&key) {
            timed.kept = index;
        }
    }
    Ok(winners)
}

/// `timed_file` returns the text of a selection file: one row per candidate
/// of each timed function and feature set, in the order of `timings`.
pub(crate) fn timed_file(timings: &TimedWinners) -> String {
    let mut text = format!("{HEADER}\n");
    for ((function, feature_set), timed) in timings {
        for (index, (network, ns)) in timed.networks.iter().zip(&timed.times).enumerate() {
            let mark = if index == timed.kept { "yes" } else { "" };
            // Writing to a String cannot fail.
            let _ = writeln!(
                text,
                "{function},{feature_set},{index},{ns:.3},{mark},{},{network}",
                timed.fingerprint
            );
        }
    }
    text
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
         D22). `cargo xtask gen` keeps the candidate with the fewest cycles per\n\
         call that `llvm-mca` models on the CPU of the feature set. A feature set without a\n\
         model keeps the first candidate, the network of the rule of plan\n\
         decision D1. A function timed by `cargo xtask gen --dynamic-select`\n\
         keeps the winner of its selection file instead, as long as its\n\
         candidates stay the same.\n\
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

    /// The fewest cycles win, wherever they stand.
    #[test]
    fn the_fewest_cycles_win() {
        assert_eq!(fastest(&[48.96, 24.9]), 1);
        assert_eq!(fastest(&[24.9, 48.96]), 0);
        assert_eq!(fastest(&[50.0]), 0);
    }

    /// On a tie the first candidate, the network of the rule, stays, so the
    /// code changes only for a modelled gain.
    #[test]
    fn a_tie_keeps_the_first_candidate() {
        assert_eq!(fastest(&[30.0, 30.0]), 0);
    }

    /// A timed candidate replaces the static choice only when it is at least
    /// 5% faster, so that noise does not flip a choice.
    #[test]
    fn timing_overrules_the_model_only_by_five_percent() {
        assert_eq!(timed_choice(&[10.0, 10.4], 1), 1, "4% is noise");
        assert_eq!(timed_choice(&[10.0, 10.5], 1), 0, "5% is a gain");
        assert_eq!(
            timed_choice(&[10.0, 12.0], 0),
            0,
            "the static choice is fastest"
        );
    }

    /// The fingerprint changes with any listing and with their order, and it
    /// keeps its format, because the selection files store it.
    #[test]
    fn the_fingerprint_follows_every_listing() {
        assert_eq!(fingerprint([""]), "af63bd4c8601b7df");
        let ab = fingerprint(["a", "b"]);
        assert_eq!(ab, fingerprint(["a", "b"]));
        assert_ne!(ab, fingerprint(["b", "a"]));
        assert_ne!(ab, fingerprint(["ab", ""]));
    }

    /// A timing of two candidates of one function, the second one faster.
    fn timings() -> TimedWinners {
        let timed = Timed {
            networks: vec![
                "matrix of 2 registers of 16 values from data/sort-002.txt".to_string(),
                "data/sort-017.txt".to_string(),
            ],
            times: vec![12.0, 8.0],
            kept: 1,
            fingerprint: fingerprint(["one", "two"]),
        };
        TimedWinners::from([(
            ("sortnet_sort_u32_17_asc".to_string(), "avx512".to_string()),
            timed,
        )])
    }

    /// A selection file starts with its fixed header, holds one row per
    /// candidate in candidate order, and reads back as the timing it was
    /// written from (`docs/design-rules.md` rule 9).
    #[test]
    fn a_selection_file_reads_back_its_timing() {
        let text = timed_file(&timings());
        let fingerprint = fingerprint(["one", "two"]);
        assert_eq!(
            text,
            format!(
                "function,feature_set,candidate,min_ns,kept,fingerprint,network\n\
                 sortnet_sort_u32_17_asc,avx512,0,12.000,,{fingerprint},matrix of 2 registers of 16 values from data/sort-002.txt\n\
                 sortnet_sort_u32_17_asc,avx512,1,8.000,yes,{fingerprint},data/sort-017.txt\n"
            )
        );
        let read = parse_timed(&text).unwrap();
        let timed = &read[&("sortnet_sort_u32_17_asc".to_string(), "avx512".to_string())];
        assert_eq!(timed.kept, 1);
        assert_eq!(timed.times, [12.0, 8.0]);
        assert_eq!(timed.networks[1], "data/sort-017.txt");
    }

    /// A file whose function keeps no candidate, or two, or lists them out of
    /// order, cannot say which listing to generate, so reading it fails.
    #[test]
    fn a_selection_file_keeps_exactly_one_candidate_per_function() {
        let row = |index: usize, kept: &str| {
            format!("sortnet_sort_u32_17_asc,avx512,{index},8.000,{kept},00,a, b\n")
        };
        let none = format!("{HEADER}\n{}{}", row(0, ""), row(1, ""));
        assert!(parse_timed(&none).is_err());
        let two = format!("{HEADER}\n{}{}", row(0, "yes"), row(1, "yes"));
        assert!(parse_timed(&two).is_err());
        let swapped = format!("{HEADER}\n{}{}", row(1, "yes"), row(0, ""));
        assert!(parse_timed(&swapped).is_err());
        let fine = format!("{HEADER}\n{}{}", row(0, ""), row(1, "yes"));
        let read = parse_timed(&fine).unwrap();
        assert_eq!(read.values().next().unwrap().networks[0], "a, b");
    }

    /// The timed winner counts only for the candidates it timed: the same
    /// fingerprint and the same number of candidates.
    #[test]
    fn a_timed_winner_counts_only_for_the_candidates_it_timed() {
        let timings = timings();
        let timed = timings.values().next().unwrap();
        let fingerprint = fingerprint(["one", "two"]);
        assert_eq!(
            timed.winner(&fingerprint, 2),
            Some((1, [12.0, 8.0].as_slice()))
        );
        assert_eq!(timed.winner("0000000000000000", 2), None);
        assert_eq!(timed.winner(&fingerprint, 3), None);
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
