//! Counts the instructions of each listing and writes the table
//! [`generated/instruction-counts.md`](../generated/instruction-counts.md), so
//! that a change in the count shows in review. `cargo xtask
//! lower` prints the same counts to the terminal with [`plain_table`], which
//! aligns the columns for a text screen instead of writing markdown.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::generation::{Arch, Comment, FEATURE_SETS, StandsIn, banner, delegation};

/// Whether the listing behind a row is the one the crate builds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Listing {
    /// The listing of the row's own feature set, which `cargo xtask gen` writes.
    Own,
    /// The row of a feature set whose listing is not written: the bindings call the
    /// NEON listing of the function instead, because the model does not make
    /// this feature set's listing the faster of the two Arm listings
    /// (design decision D23).
    NeonUsed,
    /// The row of the AVX-512 feature set whose listing is the AVX2 listing of the
    /// function, compiled under the AVX-512 name: the model makes the 256-bit
    /// code, which runs on two ports of the CPU, clearly cheaper than the
    /// 512-bit code, which runs on one (design decision D27).
    Avx2Used,
}

/// The instruction counts of one listing.
pub(crate) struct Counts {
    pub(crate) function: String,
    pub(crate) feature_set: &'static str,
    total: usize,
    min_max: usize,
    shuffles: usize,
    blends_masks: usize,
    /// The moves that leave a value on the stack, which the register allocator
    /// counts against the registers a function needs. Design decision D18 reads this
    /// number for the carried vector: a key and its value together take two
    /// registers of a layer, and where they no longer fit, they land here.
    stack: usize,
    /// The cycles one call costs in the `llvm-mca` model, or `None` for a
    /// feature set that is not modelled.
    mca_cycles: Option<f64>,
    /// Whether the listing of this row is the one the feature set itself lowers.
    listing: Listing,
}

impl Counts {
    /// `of` counts the instructions of `listing`, without the final `ret`, as
    /// the instructions of `arch` name them.
    pub(crate) fn of(
        function: &str,
        feature_set: &'static str,
        listing: &str,
        arch: Arch,
    ) -> Counts {
        let mut counts = Counts {
            function: function.to_string(),
            feature_set,
            total: 0,
            min_max: 0,
            shuffles: 0,
            blends_masks: 0,
            stack: 0,
            mca_cycles: None,
            listing: Listing::Own,
        };
        for line in instruction_lines(listing) {
            let mnemonic = line.split_whitespace().next().unwrap_or_default();
            if mnemonic == "ret" {
                continue;
            }
            counts.total += 1;
            if spills(line, arch) {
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

    /// `with_mca_cycles` returns these counts and the cycles one call costs in
    /// the `llvm-mca` model of the listing they came from.
    pub(crate) fn with_mca_cycles(mut self, cycles: f64) -> Counts {
        self.mca_cycles = Some(cycles);
        self
    }

    /// `with_neon_listing` returns these counts with the row marked as one
    /// whose listing the crate does not build: the bindings of that feature set call
    /// the NEON listing of the function (design decision D23).
    pub(crate) fn with_neon_listing(mut self) -> Counts {
        self.listing = Listing::NeonUsed;
        self
    }

    /// `with_avx2_listing` returns these counts with the row marked as one
    /// whose listing the AVX2 feature set compiled: the AVX-512 feature set runs the
    /// 256-bit code because the model makes it the faster of the two
    /// (design decision D27).
    pub(crate) fn with_avx2_listing(mut self) -> Counts {
        self.listing = Listing::Avx2Used;
        self
    }
}

/// The cycles one call of each listing costs in the `llvm-mca` model, by listing
/// name. The picker of the drop-in sort reads these numbers to choose the size a
/// slice goes to (design decision D21).
pub(crate) struct ModelledCycles {
    cycles: BTreeMap<String, f64>,
}

/// The cells a row of [`rows_table`] holds, and the number of the cell that names the
/// listing, of the one that names its CPU feature set, and of the one that holds the
/// cycles of one call. A row line splits on `|` into these cells with an empty piece
/// in front of the first and behind the last (`docs/design-rules.md` rule 9).
const LISTING_COLUMN: usize = 1;
const FEATURE_SET_COLUMN: usize = 2;
const CYCLES_COLUMN: usize = 9;
const ROW_CELLS: usize = 10;

impl ModelledCycles {
    /// `of_table` returns the cycles of every row of `table` whose feature set cell
    /// names `feature_set`. A row whose cycles cell is empty, which an unmodelled
    /// feature set writes, joins no entry, so a caller that needs the cost of such a
    /// listing is left to say which listing it misses.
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

    /// `of_listing` returns the cycles one call of `listing` costs, or `None` where no
    /// model measured it.
    pub(crate) fn of_listing(&self, listing: &str) -> Option<f64> {
        self.cycles.get(listing).copied()
    }
}

/// `listing_words` returns the cell of the "Listing" column: empty for the
/// feature set's own listing, and the mark of the feature set whose listing stands
/// in for it otherwise. [`Listing::NeonUsed`] is the row of the feature set that
/// runs the other listing by calling it, [`Listing::Avx2Used`] the row of the one
/// that runs it under its own name.
fn listing_words(listing: Listing) -> &'static str {
    match listing {
        Listing::Own => "",
        Listing::NeonUsed => mark(StandsIn::Call),
        Listing::Avx2Used => mark(StandsIn::Rename),
    }
}

/// `mark` returns the cell that [`listing_words`] writes for the row of the feature
/// set that runs another feature set's listing under the policy `policy`. The row of
/// such a feature set names the listing that stands in for it (design decisions D23
/// and D27), and `docs/design-rules.md` rule 9 pins the cell. Every feature set that
/// runs one names its own cell, so a row without a mark is a mistake in
/// [`FEATURE_SETS`] and not a case a caller handles.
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
/// vectors, or builds what picks between them: the bit select and its two
/// operand orders, the predicate select, the compare that writes a predicate or a
/// mask, and the predicate moves.
const ARM_MASKS: [&str; 15] = [
    "bsl", "bit", "bif", "sel", "cmh", "cmg", "cml", "cme", "cmn", "cmp", "ptrue", "pntrue",
    "pfalse", "pmove", "ptest",
];

/// `column` returns the counted column of one instruction. `mnemonic` is its
/// first word and `line` the whole line, whose operands tell the move of a
/// single lane from the move of a whole register.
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
/// between two positions. The `mov` of a whole register only copies it, like the
/// x86 move of a vector, which the table counts as other.
fn lane_move(mnemonic: &str, line: &str) -> bool {
    mnemonic == "mov" && line.contains('[')
}

/// `spills` tells whether one instruction line moves a value to or from the stack.
/// The register allocator leaves a value there when the function needs more of them
/// than it has registers, which is what design decision D18 reads to decide where the
/// keys and their carried values stop fitting. Its operand names the stack pointer
/// between brackets: `ptr [rsp + #64]` of an x86 listing and the framed `[sp, #16]`
/// of an Arm one.
fn spills(line: &str, arch: Arch) -> bool {
    match arch {
        Arch::X86 => line.contains("[rsp"),
        Arch::Arm => line.contains("[sp"),
    }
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

/// `instructions` returns how many instructions `listing` holds, without the final
/// `ret`, which is the number the "Instructions" column of the table shows. The
/// choice among the candidates of a function reads this number of the listing
/// `llc` wrote, before `listing::clean` renames it and zeroes a padding register.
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
         The instructions of each checked-in listing, without the final `ret`.\n\
         \"Min or max\" does the compares. \"Shuffles\" moves values between\n\
         positions. \"Blends and masks\" picks between the minimum and the maximum.\n\
         \"Other\" holds the loads, the stores, the constant loads and the register\n\
         saves.\n\
         The \"Stack\" column counts the moves that leave a value on the stack, where\n\
         the register allocator puts a value it has no register for. The key-value\n\
         family of design decision D18 is watched there: a key and the value carried\n\
         beside it take two registers of a layer, and a function that spilled costs\n\
         more per call than its instruction count says.\n\
         The \"llvm-mca cycles per call\" column holds the cycles that `llvm-mca`\n\
         models for repeated calls on the CPU the feature set is modelled with, not a\n\
         measured time: a Sapphire Rapids at the x86 feature sets and a Cortex-X925 at\n\
         the Arm feature sets.\n\
         The \"Listing\" column names the listing that stands in for the row. An\n\
         empty cell means the feature set's own listing. `NEON used` marks a row of the\n\
         SVE2 feature set whose listing the generator does not write, because the model\n\
         does not make it faster than the NEON listing of the same form. The\n\
         `Sve2` token calls the NEON listing of that function, which is enough:\n\
         every CPU with SVE2 has NEON (design decision D23). The row keeps the\n\
         counts of the listing that would stand in that feature set.\n\
         \n",
    );
    text.push_str(&rows_table(rows));
    text
}

/// `rows_table` returns the markdown table of `rows`: its header line, its
/// separator line and one line per listing. Only a modelled feature set has a cell
/// of cycles; the others leave that cell empty.
pub(crate) fn rows_table(rows: &[Counts]) -> String {
    let mut text = String::from(
        "| Function | FeatureSet | Instructions | Min or max | Shuffles | Blends and masks | Other | \
         Stack | llvm-mca cycles per call | Listing |\n\
         | -------- | ---------- | ------------ | ---------- | -------- | ---------------- | ----- | \
         ----- | ---------------------- | ------- |\n",
    );
    for row in rows {
        let other = row.total - row.min_max - row.shuffles - row.blends_masks;
        let cycles = row
            .mca_cycles
            .map_or(String::new(), |cycles| format!("{cycles:.2}"));
        // Writing to a String cannot fail.
        let _ = writeln!(
            text,
            "| `{}` | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
            row.function,
            row.feature_set,
            row.total,
            row.min_max,
            row.shuffles,
            row.blends_masks,
            other,
            row.stack,
            cycles,
            listing_words(row.listing),
        );
    }
    text
}

/// `plain_table` returns an aligned text table of `rows` for a terminal.
/// Unlike [`rows_table`], which writes the checked-in markdown file, it pads
/// every column to its widest cell, right-aligns the numbers, prints a
/// function's name once at the head of its rows, and shows a dash where a feature set
/// is not modelled. Its columns are those of [`rows_table`], under short headers
/// sized for a narrow screen: `Instr` instructions, `Min/Max` compares, `Shuf`
/// shuffles, `Blend` blends and masks, `Stack` the moves to the stack, `cyc/call`
/// the modelled cycles, and `Listing` the listing that stands in for the row.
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
    // The function and the feature set name the row; every other column is a number.
    let right_align = [
        false, false, true, true, true, true, true, true, true, false,
    ];

    // One row of cells per listing, with the function name blanked on a repeat.
    let mut body: Vec<[String; 10]> = Vec::with_capacity(rows.len());
    let mut named: Option<&str> = None;
    for row in rows {
        let other = row.total - row.min_max - row.shuffles - row.blends_masks;
        let cycles = row
            .mca_cycles
            .map_or_else(|| "-".to_string(), |cycles| format!("{cycles:.2}"));
        let function = if named == Some(row.function.as_str()) {
            String::new()
        } else {
            named = Some(&row.function);
            row.function.clone()
        };
        body.push([
            function,
            row.feature_set.to_string(),
            row.total.to_string(),
            row.min_max.to_string(),
            row.shuffles.to_string(),
            row.blends_masks.to_string(),
            other.to_string(),
            row.stack.to_string(),
            cycles,
            listing_words(row.listing).to_string(),
        ]);
    }

    // The width of a column is the header or its widest cell.
    let mut width = headers.map(str::len);
    for cells in &body {
        for (column, cell) in cells.iter().enumerate() {
            width[column] = width[column].max(cell.chars().count());
        }
    }
    let line = |cells: &[String; 10]| {
        cells
            .iter()
            .enumerate()
            .map(|(column, cell)| {
                let fill = " ".repeat(width[column].saturating_sub(cell.chars().count()));
                if right_align[column] {
                    format!("{fill}{cell}")
                } else {
                    format!("{cell}{fill}")
                }
            })
            .collect::<Vec<_>>()
            .join("  ")
    };

    let mut text = String::new();
    let _ = writeln!(text, "{}", line(&headers.map(String::from)));
    let dashes: [String; 10] = std::array::from_fn(|column| "-".repeat(width[column]));
    let _ = writeln!(text, "{}", dashes.join("  "));
    for cells in &body {
        let _ = writeln!(text, "{}", line(cells));
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One layer of a network and the load that feeds it: a shuffle, two
    /// compares and a move, which is enough to fill every counted column.
    const LAYER: &str = "\tvpermd\tzmm0, zmm1, zmm2\n\
                         \tvpminsd\tzmm3, zmm0, zmm1\n\
                         \tvpmaxsd\tzmm4, zmm3, zmm1\n\
                         \tvmovdqa64\tzmm5, zmmword ptr [rcx]\n\
                         \tret\n";

    /// `columns` returns the four counted columns of `listing`, in the order of
    /// the table: the compares, the shuffles, the blends and masks, and the rest.
    fn columns(arch: Arch, listing: &str) -> (usize, usize, usize, usize) {
        let counts = Counts::of("sortnet_sort_u32_16_asc", "SSE4.2", listing, arch);
        (
            counts.min_max,
            counts.shuffles,
            counts.blends_masks,
            counts.total - counts.min_max - counts.shuffles - counts.blends_masks,
        )
    }

    /// The min and max of an Arm listing are the compares of the network, at the
    /// element width of NEON and in the predicated form of SVE2.
    #[test]
    fn an_arm_compare_counts_as_a_min_or_a_max() {
        let listing = "\tsmin\tv1.16b, v1.16b, v2.16b\n\
                       \tsmax\tv3.16b, v1.16b, v2.16b\n\
                       \tumin\tv4.8h, v4.8h, v5.8h\n\
                       \tumax\tv5.8h, v4.8h, v5.8h\n\
                       \tumin\tz0.d, p0/m, z0.d, z1.d\n\
                       \tumax\tz1.d, p0/m, z0.d, z1.d\n";
        assert_eq!(columns(Arch::Arm, listing), (6, 0, 0, 0));
    }

    /// The shuffles of an Arm listing move values between positions: the
    /// interleave, unzip and transpose forms, the byte extract, the table
    /// lookup, the bit reverse, the broadcast, the lane insert, and the move of
    /// one lane.
    #[test]
    fn an_arm_shuffle_counts_as_a_shuffle() {
        let listing = "\tzip1\tv0.16b, v1.16b, v2.16b\n\
                       \tzip2\tv1.16b, v1.16b, v2.16b\n\
                       \tuzp1\tv2.16b, v3.16b, v4.16b\n\
                       \tuzp2\tv3.16b, v3.16b, v4.16b\n\
                       \ttrn1\tv4.8h, v5.8h, v6.8h\n\
                       \ttrn2\tv5.8h, v5.8h, v6.8h\n\
                       \text\tv6.16b, v7.16b, v8.16b, #8\n\
                       \ttbl\tv7.16b, {v8.16b}, v9.16b\n\
                       \trev64\tv8.16b, v9.16b\n\
                       \tdup\tv9.2d, x1\n\
                       \tins\tv0.s[1], v1.s[2]\n\
                       \tmov\tv0.s[3], v1.s[0]\n";
        assert_eq!(columns(Arch::Arm, listing), (0, 12, 0, 0));
    }

    /// The blends and masks of an Arm listing pick between the minimum and the
    /// maximum, or build what picks with them: the bit select in its three
    /// operand orders, the predicate select, the compare that writes a predicate,
    /// and the predicate moves.
    #[test]
    fn an_arm_blend_or_mask_counts_as_a_blend_or_a_mask() {
        let listing = "\tbsl\tv0.16b, v1.16b, v2.16b\n\
                       \tbit\tv1.16b, v2.16b, v3.16b\n\
                       \tbif\tv2.16b, v3.16b, v4.16b\n\
                       \tsel\tz0.d, z1.d, p0/m, z2.d\n\
                       \tcmhi\tv16.2d, v3.2d, v1.2d\n\
                       \tcmgt\tv17.2d, v1.2d, v3.2d\n\
                       \tcmhs\tv18.2d, v2.2d, v0.2d\n\
                       \tcmge\tv19.2d, v2.2d, v0.2d\n\
                       \tcmp\tz0.d, p0/m, z1.d, z2.d\n\
                       \tptrue\tp0.d, #0\n\
                       \tpmove\tp0.d, p1/m, p2.d\n";
        assert_eq!(columns(Arch::Arm, listing), (0, 0, 11, 0));
    }

    /// The rest of an Arm listing is other: the loads and stores, the address
    /// arithmetic, the copy of a whole register, and the SVE prefix that copies a
    /// source into the destination of a predicated instruction. A move of a whole
    /// register copies it and moves no value between positions.
    #[test]
    fn the_rest_of_an_arm_listing_counts_as_other() {
        let listing = "\tldr\tq8, [x8, :lo12:.Lsortnet_sort_u64_16_asc_LCPI0_0]\n\
                       \tadd\tsp, sp, #16\n\
                       \taddvl\tsp, sp, #-32\n\
                       \tmovprfx\tz16, z3\n\
                       \tmov\tv1.16b, v19.16b\n\
                       \tmov\tx0, x1\n\
                       \teor\tv2.16b, v2.16b, v3.16b\n\
                       \tushr\tv3.2d, v3.2d, #1\n\
                       \tldp\tq0, q1, [x0]\n";
        assert_eq!(columns(Arch::Arm, listing), (0, 0, 0, 9));
    }

    /// An Arm listing puts every instruction of one layer into exactly one of the
    /// four columns, so the four columns hold the whole count and the last one
    /// cannot fall below zero.
    #[test]
    fn an_arm_listing_puts_every_instruction_in_one_column() {
        let listing = "\tldp\tq0, q1, [x0]\n\
                       \tcmhi\tv16.2d, v3.2d, v1.2d\n\
                       \tbsl\tv16.16b, v1.16b, v3.16b\n\
                       \tbif\tv1.16b, v3.16b, v17.16b\n\
                       \tsmin\tv1.16b, v1.16b, v2.16b\n\
                       \text\tv6.16b, v7.16b, v8.16b, #8\n\
                       \tstp\tq1, q0, [x0]\n\
                       \tret\n";
        assert_eq!(columns(Arch::Arm, listing), (1, 1, 3, 2));
    }

    /// The three last columns are the stack moves, the cycles and the listing that
    /// stands in for the row, and the separator line has the same number of cells
    /// (`docs/design-rules.md` rule 9).
    #[test]
    fn the_listing_column_follows_the_cycles_column() {
        let table = rows_table(&[]);
        let mut lines = table.lines();
        let header = lines.next().unwrap();
        let separator = lines.next().unwrap();
        assert!(
            header.ends_with("| Other | Stack | llvm-mca cycles per call | Listing |"),
            "{header}"
        );
        assert_eq!(header.matches('|').count(), 11);
        assert_eq!(header.matches('|').count(), separator.matches('|').count());
    }

    /// A row whose SVE2 listing the generator does not write says which listing
    /// stands in for it; every other row leaves that cell empty
    /// (`docs/design-rules.md` rule 9).
    #[test]
    fn a_row_whose_listing_is_not_written_names_the_listing_that_stands_in() {
        let own = Counts::of("sortnet_sort_u64_16_asc", "SVE2", LAYER, Arch::Arm);
        let used = Counts::of("sortnet_sort_u32_16_asc", "SVE2", LAYER, Arch::Arm)
            .with_neon_listing()
            .with_mca_cycles(20.5);
        let table = rows_table(&[own, used]);
        let rows: Vec<&str> = table.lines().skip(2).collect();
        assert!(
            rows[0].ends_with("|  |  |"),
            "an own listing marks no cell: {}",
            rows[0]
        );
        assert!(
            rows[1].ends_with("| 20.50 | NEON used |"),
            "a row whose listing is not written: {}",
            rows[1]
        );
    }

    /// A modelled feature set prints its cycles with two decimals, so two runs that
    /// model the same number of cycles print the same text.
    #[test]
    fn a_modelled_feature_set_prints_two_decimals() {
        let counts = Counts::of("sortnet_sort_u32_16_asc", "AVX-512", LAYER, Arch::X86)
            .with_mca_cycles(1387.4504);
        assert!(rows_table(&[counts]).ends_with("| 4 | 2 | 1 | 0 | 1 | 0 | 1387.45 |  |\n"));
    }

    /// A feature set that is not modelled leaves the cycles cell empty rather than
    /// writing a zero that reads as a fast call.
    #[test]
    fn an_unmodelled_feature_set_leaves_the_cycles_cell_empty() {
        let counts = Counts::of("sortnet_sort_u32_16_asc", "AVX2", LAYER, Arch::X86);
        assert!(rows_table(&[counts]).ends_with("| 4 | 2 | 1 | 0 | 1 | 0 |  |  |\n"));
    }

    /// The terminal table pads every column to its width, so every line is the
    /// same length; it prints the function name once over the feature sets of one
    /// network, and a dash where `llvm-mca` did not model a feature set.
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

    /// The picker of the drop-in sort reads the cost of a listing out of the table
    /// above: a row of the named feature set answers with its number, a row whose
    /// cycles cell is empty answers with nothing, and the row of another feature set
    /// never stands in for one (`docs/design-rules.md` rule 9).
    #[test]
    fn the_cycles_of_a_row_read_back_from_the_table() {
        let rows = [
            Counts::of("sortnet_sort_u32_16_asc_ptr", "AVX-512", LAYER, Arch::X86)
                .with_mca_cycles(18.46),
            Counts::of("sortnet_sort_u32_20_asc_ptr", "AVX-512", LAYER, Arch::X86),
            Counts::of("sortnet_sort_u32_24_asc_ptr", "AVX2", LAYER, Arch::X86)
                .with_mca_cycles(9.0),
        ];
        let cycles = ModelledCycles::of_table(&rows_table(&rows), "AVX-512");
        assert_eq!(
            cycles.of_listing("sortnet_sort_u32_16_asc_ptr"),
            Some(18.46)
        );
        assert_eq!(cycles.of_listing("sortnet_sort_u32_20_asc_ptr"), None);
        assert_eq!(cycles.of_listing("sortnet_sort_u32_24_asc_ptr"), None);
    }

    /// A line that holds fewer cells than a row holds is read as no row, so a run
    /// never reads a cost out of a line it did not write as one.
    #[test]
    fn a_line_without_the_cells_of_a_row_is_no_row() {
        let table = "| `sortnet_sort_u32_16_asc_ptr` | AVX-512 | short |\n";
        assert_eq!(
            ModelledCycles::of_table(table, "AVX-512").of_listing("sortnet_sort_u32_16_asc_ptr"),
            None
        );
    }
}
