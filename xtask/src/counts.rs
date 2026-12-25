//! Counts the instructions of each listing and writes the table
//! [`generated/instruction-counts.md`](../generated/instruction-counts.md), so
//! that a change in the count shows in review. `cargo xtask
//! lower` prints the same counts to the terminal with [`plain_table`], which
//! aligns the columns for a text screen instead of writing markdown.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::generation::{Arch, Comment, FEATURE_SETS, StandsIn, banner, delegation};

/// The instruction counts of one listing.
#[derive(Default)]
pub(crate) struct Counts {
    pub(crate) function: String,
    pub(crate) feature_set: &'static str,
    total: usize,
    min_max: usize,
    shuffles: usize,
    blends_masks: usize,
    /// The memory trips of the listing ([`trips`]), which show where a function needs more
    /// registers than the feature set has. Design decision D18 reads the number for the
    /// carried vector: a key and the value beside the key take two registers of a layer.
    stack: usize,
    /// The cycles one call costs in the `llvm-mca` model, or `None` for a
    /// feature set that is not modelled.
    mca_cycles: Option<f64>,
    /// How the listing of another feature set stands in for the row, or `None` for the
    /// listing that the feature set itself lowers.
    stands_in: Option<StandsIn>,
}

impl Counts {
    /// `of` counts the instructions of `listing`, without the final `ret`, into the columns that
    /// the instruction names of `arch` decide.
    pub(crate) fn of(
        function: &str,
        feature_set: &'static str,
        listing: &str,
        arch: Arch,
    ) -> Counts {
        let mut counts = Counts {
            function: function.to_string(),
            feature_set,
            ..Counts::default()
        };
        for line in instruction_lines(listing) {
            let mnemonic = line.split_whitespace().next().unwrap_or_default();
            if mnemonic == "ret" {
                continue;
            }
            counts.total += 1;
            if is_trip(line) {
                counts.stack += 1;
            }
            match column(mnemonic, line, arch) {
                Column::MinMax => counts.min_max += 1,
                Column::Shuffles => counts.shuffles += 1,
                Column::BlendsMasks => counts.blends_masks += 1,
                Column::Other => {}
            }
        }
        counts
    }

    /// `with_mca_cycles` returns the counts and the cycles one call costs in the
    /// `llvm-mca` model of the listing the counts came from.
    pub(crate) fn with_mca_cycles(mut self, cycles: f64) -> Counts {
        self.mca_cycles = Some(cycles);
        self
    }

    /// `cells` returns the cells of the row of the counts, in the order of the header of
    /// [`rows_table`]. `unmodelled` is the cell of the cycles of a feature set that is not
    /// modelled. The last cell is empty for the listing of the feature set itself.
    fn cells(&self, unmodelled: &str) -> [String; ROW_CELLS] {
        let other = self.total - self.min_max - self.shuffles - self.blends_masks;
        let cycles = self.mca_cycles.map(|cycles| format!("{cycles:.2}"));
        [
            self.function.clone(),
            self.feature_set.to_string(),
            self.total.to_string(),
            self.min_max.to_string(),
            self.shuffles.to_string(),
            self.blends_masks.to_string(),
            other.to_string(),
            self.stack.to_string(),
            cycles.unwrap_or_else(|| unmodelled.to_string()),
            self.stands_in.map_or("", mark).to_string(),
        ]
    }

    /// `standing_in` returns the counts with the row marked as one whose listing
    /// another feature set lowered. Under [`StandsIn::Call`] the bindings call the NEON
    /// listing of the function (design decision D23), and under [`StandsIn::Rename`] the
    /// AVX-512 feature set runs the 256-bit code of the AVX2 listing (design decision D27).
    pub(crate) fn standing_in(mut self, policy: StandsIn) -> Counts {
        self.stands_in = Some(policy);
        self
    }
}

/// The cycles one call of each listing costs in the `llvm-mca` model, by listing
/// name. The picker of the drop-in sort reads the numbers to choose the size a
/// slice goes to (design decision D21).
pub(crate) struct ModelledCycles {
    cycles: BTreeMap<String, f64>,
}

/// The cells a row of [`rows_table`] holds, and the number of the cell that names
/// the listing, of the cell that names the CPU feature set of the listing, and of
/// the cell that holds the cycles of one call. A row line splits on `|` into the
/// cells with an empty piece in front of the first and behind the last
/// (`docs/design-rules.md` rule 9).
const LISTING_COLUMN: usize = 1;
const FEATURE_SET_COLUMN: usize = 2;
const CYCLES_COLUMN: usize = 9;
const ROW_CELLS: usize = 10;

impl ModelledCycles {
    /// `of_table` returns the cycles of every row of `table` whose feature set cell
    /// names `feature_set`. A row whose cycles cell is empty, which an unmodelled
    /// feature set writes, joins no entry, so a caller that needs the cost of such a
    /// listing is left to say which listing the caller misses.
    pub(crate) fn of_table(table: &str, feature_set: &str) -> ModelledCycles {
        let mut cycles = BTreeMap::new();
        for line in table.lines().filter(|line| line.starts_with("| `")) {
            let cells: Vec<&str> = line.split('|').map(str::trim).collect();
            if cells.len() != ROW_CELLS + 2 || cells[FEATURE_SET_COLUMN] != feature_set {
                continue;
            }
            let Ok(cost) = cells[CYCLES_COLUMN].parse::<f64>() else {
                continue;
            };
            cycles.insert(cells[LISTING_COLUMN].trim_matches('`').to_string(), cost);
        }
        ModelledCycles { cycles }
    }

    /// `of_listing` returns the cycles one call of `listing` costs, or `None` where
    /// no model measured the listing.
    pub(crate) fn of_listing(&self, listing: &str) -> Option<f64> {
        self.cycles.get(listing).copied()
    }
}

/// `mark` returns the cell of the "Listing" column for the row of the feature
/// set that runs another feature set's listing under the policy `policy`. The row
/// of such a feature set names the listing that stands in for the feature set
/// (design decisions D23 and D27), and `docs/design-rules.md` rule 9 pins the
/// cell. Every feature set that runs one names the cell of the feature set, so a
/// row without a mark is a mistake in [`FEATURE_SETS`] and not a case a caller
/// handles.
fn mark(policy: StandsIn) -> &'static str {
    FEATURE_SETS
        .iter()
        .find_map(|feature_set| delegation(feature_set, policy))
        .map(|delegate| delegate.mark)
        .expect("a feature set that takes another one's listing names the cell of it")
}

/// The counted column of one instruction.
enum Column {
    MinMax,
    Shuffles,
    BlendsMasks,
    Other,
}

/// The parts of an x86 mnemonic that say the instruction moves values between
/// positions of a vector.
const X86_SHUFFLES: [&str; 5] = ["perm", "shuf", "unpck", "align", "broadcast"];

/// The start of an AArch64 mnemonic that says the instruction moves values
/// between positions of a vector: the interleave, transpose and unzip forms, the
/// byte extract, the table lookup, the bit reverse, and the forms that build a
/// vector out of a value or a lane.
const ARM_SHUFFLES: [&str; 9] = [
    "zip", "uzp", "trn", "ext", "tbl", "rev", "dup", "ins", "tbx",
];

/// The start of an AArch64 mnemonic that says the instruction picks between two
/// vectors, or builds what picks between the two vectors: the bit select and the
/// two operand orders of the bit select, the predicate select, the compare that
/// writes a predicate or a mask, and the predicate moves.
const ARM_MASKS: [&str; 15] = [
    "bsl", "bit", "bif", "sel", "cmh", "cmg", "cml", "cme", "cmn", "cmp", "ptrue", "pntrue",
    "pfalse", "pmove", "ptest",
];

/// `column` returns the counted column of one instruction. `mnemonic` is the first
/// word of the instruction and `line` the whole line, whose operands tell the move
/// of a single lane from the move of a whole register.
fn column(mnemonic: &str, line: &str, arch: Arch) -> Column {
    if mnemonic.contains("min") || mnemonic.contains("max") {
        return Column::MinMax;
    }
    match arch {
        Arch::X86 => {
            if X86_SHUFFLES.iter().any(|part| mnemonic.contains(part)) {
                return Column::Shuffles;
            }
            if mnemonic.contains("blend") || mnemonic.starts_with('k') {
                return Column::BlendsMasks;
            }
        }
        Arch::Arm => {
            if ARM_SHUFFLES.iter().any(|part| mnemonic.starts_with(*part))
                || lane_move(mnemonic, line)
            {
                return Column::Shuffles;
            }
            if ARM_MASKS.iter().any(|part| mnemonic.starts_with(*part)) {
                return Column::BlendsMasks;
            }
        }
    }
    Column::Other
}

/// `lane_move` is true for the `mov` that names a lane, which moves one value
/// between two positions. The `mov` of a whole register only copies the whole
/// register, like the x86 move of a vector, which the table counts as other.
fn lane_move(mnemonic: &str, line: &str) -> bool {
    mnemonic == "mov" && line.contains('[')
}

/// `is_trip` tells whether one instruction line is a memory trip: a store of a value because
/// the registers are full, or a load that brings such a value back. `llc` marks every trip
/// with a comment that ends in "Spill" or "Reload", on x86 and on Arm alike, a load folded
/// into another instruction included. The saves and loads of the registers that the calling
/// convention keeps for the caller carry the same marks, and count as trips too. The mark
/// tells a trip where the address does not: a listing reaches the stack through general
/// registers as well as through the stack pointer (design decision D6).
fn is_trip(line: &str) -> bool {
    line.contains(" Spill") || line.contains(" Reload")
}

/// `instruction_lines` returns each instruction line of `listing`: a line that
/// starts with a blank, followed by a lowercase word that is not a directive.
pub(crate) fn instruction_lines(listing: &str) -> impl Iterator<Item = &str> {
    listing.lines().filter(|line| {
        line.starts_with([' ', '\t'])
            && line
                .split_whitespace()
                .next()
                .is_some_and(|word| word.starts_with(|c: char| c.is_ascii_lowercase()))
    })
}

/// `trips` returns the memory trips of `listing`: the lines of [`is_trip`].
pub(crate) fn trips(listing: &str) -> usize {
    instruction_lines(listing)
        .filter(|line| is_trip(line))
        .count()
}

/// `instructions` returns how many instructions `listing` holds, without the final
/// `ret`, which is the number the "Instructions" column of the table shows. The
/// choice among the candidates of a function reads the number of the listing that
/// `llc` wrote, before `listing::clean_for` renames the listing and zeroes a
/// padding register.
pub(crate) fn instructions(listing: &str) -> usize {
    instruction_lines(listing)
        .filter(|line| line.split_whitespace().next() != Some("ret"))
        .count()
}

/// `table` returns the text of `generated/instruction-counts.md`.
pub(crate) fn table(rows: &[Counts]) -> String {
    let mut text = banner(Comment::Html, None);
    text.push_str(
        "\n\
         # Instruction counts\n\
         \n\
         The instructions of each lowered listing, without the final `ret`.\n\
         \"Min or max\" does the compares. \"Shuffles\" moves values between\n\
         positions. \"Blends and masks\" picks between the minimum and the maximum.\n\
         \"Other\" holds the loads, the stores, the constant loads and the register\n\
         saves.\n\
         The \"Stack\" column counts the memory trips of design decision D5: a store of\n\
         a value that finds no register, or a load that brings the value back. The key-value\n\
         family of design decision D18 is watched there: a key and the carried value\n\
         take two registers of a layer, and a function that spilled costs more per call\n\
         than the instruction count of the function says.\n\
         The \"llvm-mca cycles per call\" column holds the cycles that `llvm-mca`\n\
         models for repeated calls, not a measured time. The table of\n\
         `xtask/src/generation/feature_sets.rs` names the CPU model of each feature set,\n\
         and a feature set without a model has an empty cell.\n\
         The \"Listing\" column names the listing that stands in for the row. An\n\
         empty cell means the feature set's own listing. `NEON used` marks a row of the\n\
         SVE2 feature set whose listing the generator does not write, because the model\n\
         gives that listing no fewer cycles than the NEON listing of the form, or\n\
         because the NEON listing takes less time on a Cortex-X925. The\n\
         `Sve2` token calls the NEON listing of that function, which is enough:\n\
         every CPU with SVE2 has NEON (design decision D23). The row keeps the\n\
         counts of the listing that would stand in that feature set.\n\
         \n",
    );
    text.push_str(&rows_table(rows));
    text
}

/// `rows_table` returns the markdown table of `rows`: the header line of the table,
/// the separator line and one line per listing. Only a modelled feature set has a
/// cell of cycles; the others leave that cell empty.
pub(crate) fn rows_table(rows: &[Counts]) -> String {
    let mut text = String::from(
        "| Function | FeatureSet | Instructions | Min or max | Shuffles | Blends and masks | Other | \
         Stack | llvm-mca cycles per call | Listing |\n\
         | -------- | ---------- | ------------ | ---------- | -------- | ---------------- | ----- | \
         ----- | ---------------------- | ------- |\n",
    );
    for row in rows {
        let [function, cells @ ..] = row.cells("");
        // Writing to a String cannot fail.
        let _ = writeln!(text, "| `{function}` | {} |", cells.join(" | "));
    }
    text
}

/// `plain_table` returns an aligned text table of `rows` for a terminal. Unlike
/// [`rows_table`], which writes the checked-in markdown file, `plain_table` pads
/// every column to the widest cell of the column, right-aligns the numbers, prints
/// the name of a function once at the head of the rows of the function, and shows a
/// dash where a feature set is not modelled. The columns of the table are the
/// columns of [`rows_table`], under short headers sized for a narrow screen:
/// `Instr` instructions, `Min/Max` compares, `Shuf` shuffles, `Blend` blends and
/// masks, `Stack` the memory trips, `cyc/call` the modelled cycles, and `Listing`
/// the listing that stands in for the row.
pub(crate) fn plain_table(rows: &[Counts]) -> String {
    let headers = [
        "Function",
        "FeatureSet",
        "Instr",
        "Min/Max",
        "Shuf",
        "Blend",
        "Other",
        "Stack",
        "cyc/call",
        "Listing",
    ];
    let mut lines = vec![headers.map(String::from)];
    let mut named = "";
    for row in rows {
        let mut cells = row.cells("-");
        if named == row.function {
            cells[0].clear();
        }
        named = &row.function;
        lines.push(cells);
    }
    let width: [usize; ROW_CELLS] = std::array::from_fn(|column| {
        let widths = lines.iter().map(|cells| cells[column].chars().count());
        widths.max().unwrap_or(0)
    });
    lines.insert(1, width.map(|width| "-".repeat(width)));
    let mut text = String::new();
    for cells in &lines {
        let padded = cells.iter().zip(width).enumerate();
        let padded: Vec<String> = padded
            .map(|(column, (cell, width))| match column {
                // The function, the feature set and the listing are words. Every other
                // column is a number.
                0 | 1 | 9 => format!("{cell:<width$}"),
                _ => format!("{cell:>width$}"),
            })
            .collect();
        text += &(padded.join("  ") + "\n");
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One layer of a network and the load that feeds the layer: a shuffle, two
    /// compares and a move, which is enough to fill every counted column.
    const LAYER: &str = "\tvpermd\tzmm0, zmm1, zmm2\n\
                         \tvpminsd\tzmm3, zmm0, zmm1\n\
                         \tvpmaxsd\tzmm4, zmm3, zmm1\n\
                         \tvmovdqa64\tzmm5, zmmword ptr [rcx]\n\
                         \tret\n";

    /// `columns` returns the four counted columns of the Arm listing `listing`, in the order
    /// of the table: the compares, the shuffles, the blends and masks, and the rest.
    fn columns(listing: &str) -> [String; 4] {
        let counts = Counts::of("sortnet_sort_u32_16_asc", "NEON", listing, Arch::Arm);
        let [_, _, _, min_max, shuffles, blends, other, ..] = counts.cells("");
        [min_max, shuffles, blends, other]
    }

    /// Every instruction of an Arm listing counts in one column: the compares of the network,
    /// at the element width of NEON and in the predicated form of SVE2; the moves of values
    /// between positions; the instructions that pick between the minimum and the maximum, or
    /// build what picks; and the rest, which holds the loads, the stores, the address
    /// arithmetic and the SVE prefix of a predicated instruction.
    #[test]
    fn an_arm_instruction_counts_in_the_column_of_its_work() {
        for (column, mnemonics) in [
            "smin smax umin umax",
            "zip1 zip2 uzp1 uzp2 trn1 trn2 ext tbl rev64 dup ins",
            "bsl bit bif sel cmhi cmgt cmhs cmge cmp ptrue pmove",
            "ldr add addvl movprfx mov eor ushr ldp stp",
        ]
        .into_iter()
        .enumerate()
        {
            let mut wanted = [0; 4];
            wanted[column] = mnemonics.split(' ').count();
            let lines = mnemonics.split(' ');
            let listing: String = lines.map(|word| format!("\t{word}\tv0, v1\n")).collect();
            assert_eq!(columns(&listing), wanted.map(|count| count.to_string()));
        }
        // The move of one lane moves a value between positions. The move of a whole register
        // copies the register, and the brackets of a load hold an address and no lane.
        let moves = "\tmov\tv0.s[3], v1.s[0]\n\tmov\tv1.16b, v19.16b\n\tldp\tq0, q1, [x0]\n\tret\n";
        assert_eq!(columns(moves), ["0", "1", "0", "2"]);
    }

    /// The table of the listings: the separator line has as many cells as the header, the
    /// cycles have two decimals, a feature set without a model leaves the cell of the cycles
    /// empty, and the last cell names the listing that stands in for the row. The picker of
    /// the drop-in sort reads the cycles back: a row of the named feature set answers with
    /// the number of the row, and a row without cycles, a row of another feature set and a
    /// line with fewer cells answer with nothing (`docs/design-rules.md` rule 9).
    #[test]
    fn the_rows_of_the_table_read_back() {
        let table = rows_table(&[
            Counts::of("timed", "AVX-512", LAYER, Arch::X86).with_mca_cycles(1387.4504),
            Counts::of("plain", "AVX-512", LAYER, Arch::X86),
            Counts::of("used", "SVE2", LAYER, Arch::Arm)
                .standing_in(StandsIn::Call)
                .with_mca_cycles(20.5),
        ]) + "| `short` | AVX-512 | 3.5 |\n";
        let lines: Vec<&str> = table.lines().collect();
        let header = "| Other | Stack | llvm-mca cycles per call | Listing |";
        assert!(lines[0].ends_with(header), "{table}");
        let cells = |line: &str| line.matches('|').count();
        assert_eq!((cells(lines[0]), cells(lines[1])), (11, 11), "{table}");
        let rows = [
            "| `timed` | AVX-512 | 4 | 2 | 1 | 0 | 1 | 0 | 1387.45 |  |",
            "| `plain` | AVX-512 | 4 | 2 | 1 | 0 | 1 | 0 |  |  |",
            "| `used` | SVE2 | 4 | 2 | 0 | 0 | 2 | 0 | 20.50 | NEON used |",
        ];
        assert_eq!(lines[2..5], rows);
        let cycles = ModelledCycles::of_table(&table, "AVX-512");
        let read = ["timed", "plain", "used", "short"].map(|name| cycles.of_listing(name));
        assert_eq!(read, [Some(1387.45), None, None, None]);
    }

    /// The terminal table pads every column to the width of the column, so every
    /// line is the same length; the table prints the function name once over the
    /// feature sets of one network, and a dash where `llvm-mca` did not model a
    /// feature set.
    #[test]
    fn the_plain_table_aligns_its_columns_and_names_a_function_once() {
        let name = "sortnet_sort_u32_16_asc";
        let counts: Vec<Counts> = ["AVX-512", "AVX2", "SSE4.2"]
            .into_iter()
            .map(|feature_set| {
                let counts = Counts::of(name, feature_set, LAYER, Arch::X86);
                if feature_set == "AVX-512" {
                    counts.with_mca_cycles(18.46)
                } else {
                    counts
                }
            })
            .collect();
        let table = plain_table(&counts);
        let mut lines = table.lines();
        let header = lines.next().unwrap();
        let separator = lines.next().unwrap();
        let body: Vec<&str> = lines.collect();

        assert_eq!(body.len(), 3);
        assert_eq!(table.matches(name).count(), 1, "the name reads once");
        // An unmodelled feature set reads as a single dash in the cycles column, not a
        // zero that could pass for a fast call.
        assert!(
            body[1].trim_end().ends_with('-'),
            "unmodelled AVX2: {}",
            body[1]
        );
        let width = header.chars().count();
        assert_eq!(width, separator.chars().count());
        for row in &body {
            assert_eq!(width, row.chars().count(), "row is not aligned: {row}");
        }
    }
}
