//! Times the drop-in sort against the two sorts a caller would otherwise reach for:
//! Rust's own unstable sort and the vector library of the architecture. The library is
//! Intel's x86-simd-sort on x86-64 and the `VQSort` of Google Highway on AArch64. The row
//! of the drop-in sort is the library call a program makes, not a copy of the code of the
//! call, and the drop-in sort picks the CPU feature set of the processor as a program
//! that calls the sort finds the feature set.
//!
//! One row of the table is one implementation, one element type, one size, one shape
//! of the input and one order. A row prints the fastest, the middle, the mean and the
//! standard deviation of `--repetitions` timed blocks, in nanoseconds per sort, then the
//! spread of the blocks, the nanoseconds one value costs, and a note. A row whose
//! slowest block takes more than a quarter more time than the fastest carries the note
//! `not measured`, because a machine that was busy throughout says nothing about the
//! code. The library sorts ascending alone, so the library has no row of the descending
//! order.
//!
//! The shape of the input says what the array holds before the sort runs: values drawn
//! from the whole range, values drawn from a few distinct ones, the array the reference
//! sort left in order, that array reversed, or that array with a few values swapped. A
//! sort that looks at the input before the sort splits the input is fast on the ordered
//! shapes and slow on the rest, so the shape belongs to the row.
//!
//! A timed block sorts many arrays of one row, each array drawn from a separate seed, so
//! a block averages over inputs rather than timing one input again and again. The seeds of
//! the arrays follow from `--seed`, so the three sorts of one row sort identical arrays.
//!
//! The arrays are the whole sort: no array is copied into an aligned buffer first,
//! and no array starts at a 64-byte boundary, which is what a caller hands the
//! drop-in sort.
//!
//! `cargo xtask bench --dropin` runs the program pinned to one logical processor, stores
//! the rows, and writes the tables of the drop-in sort in `README.md`. `--help` lists the
//! options, each a comma-separated list or one number.

use std::hint::black_box;

use clap::Parser;
use clap::builder::RangedU64ValueParser;

use sortnet_mlir::{Order, SortElement, sort_unstable_with_order};
use sortnet_testkit::{Element, Rng, order_word, timing};

use crate::args::positive;
use crate::library::{self, Sorts, Token};
use crate::longlist::{ORDERS, Shared, TYPES, one_of, report_columns, run_with_stack};
use crate::shape::{Shape, drawn};
use crate::{by_length, by_type};

/// What one row calls.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Row {
    /// The drop-in sort of the library.
    Dropin,
    /// Rust's own unstable sort.
    Rust,
    /// The vector library of the architecture, which sorts ascending only.
    Library,
}

impl Row {
    /// `word` is the name of the row in the table.
    fn word(self) -> &'static str {
        match self {
            Row::Dropin => "dropin",
            Row::Rust => "rust-sort_unstable",
            Row::Library => library::WORD,
        }
    }
}

/// `ROWS` holds the rows of the table, in the order the rows print.
const ROWS: [Row; 3] = [Row::Dropin, Row::Rust, Row::Library];

/// `SHAPES` holds the shapes of the table, in the order the shapes print.
const SHAPES: [Shape; 5] = [
    Shape::Random,
    Shape::FewDifferent,
    Shape::Sorted,
    Shape::Reversed,
    Shape::NearlySorted,
];

/// The element types `--types` can name: every type the drop-in sort takes. A run without the
/// option times the types of [`TYPES`].
const DROP_IN_TYPES: [&str; 10] = [
    "u8", "i8", "u16", "i16", "u32", "i32", "f32", "u64", "i64", "f64",
];

/// Times the drop-in sort against Rust's unstable sort and the vector library of the
/// architecture.
#[derive(Parser)]
struct Settings {
    /// The sizes of the arrays, each a size the program holds an array for.
    #[arg(long, value_delimiter = ',', default_values_t = [
        513usize, 640, 1_000, 2_000, 2_500, 3_000, 3_500, 4_000, 5_000, 10_000, 100_000,
        1_000_000,
    ])]
    sizes: Vec<usize>,
    /// The element types.
    #[arg(long, value_delimiter = ',', value_parser = DROP_IN_TYPES, default_values = TYPES)]
    types: Vec<String>,
    /// The shapes of the arrays.
    #[arg(long, value_delimiter = ',', value_parser = one_of(&SHAPES, Shape::word),
          default_value = "random")]
    shapes: Vec<Shape>,
    /// The orders of each shape.
    #[arg(long, value_delimiter = ',', value_parser = one_of(&ORDERS, order_word),
          default_values = ORDERS.map(order_word))]
    orders: Vec<Order>,
    /// The rows of each size.
    #[arg(long, value_delimiter = ',', value_parser = one_of(&ROWS, Row::word),
          default_values = ROWS.map(Row::word))]
    rows: Vec<Row>,
    /// The timed blocks of one row.
    #[arg(long, default_value_t = 31, value_parser = positive())]
    repetitions: usize,
    /// The bytes the stack moves down before the run times a row. The place of the stack
    /// decides which loads and stores of a sort cross a page.
    #[arg(long, value_name = "BYTES", default_value_t = 0,
          value_parser = RangedU64ValueParser::<usize>::new().range(..=MOST_OFFSET))]
    stack_offset: usize,
    #[command(flatten)]
    shared: Shared,
}

/// The largest value of `--stack-offset`: 1 MiB, a small part of the stack of the run.
const MOST_OFFSET: u64 = 1 << 20;

/// The bytes of one memory page.
const PAGE: usize = 4096;

/// `lowered` calls `run` with the stack at least `bytes` bytes below the first page boundary
/// under the stack of the caller. Windows starts the stack of a thread at a random place of
/// a page, so only a distance from a page boundary gives two processes one place.
fn lowered(bytes: usize, run: &mut dyn FnMut()) {
    let top = 0u8;
    let boundary = black_box(&raw const top).addr() & !(PAGE - 1);
    lower(boundary - bytes, run);
}

/// `lower` calls `run` once the stack stands at or below the address `place`. Until then
/// `lower` calls `lower` again, and every call takes one more frame of the stack.
#[inline(never)]
fn lower(place: usize, run: &mut dyn FnMut()) {
    let here = 0u8;
    if black_box(&raw const here).addr() <= place {
        run();
    } else {
        lower(place, run);
    }
    // The frame has to stand until the call returns, so the call is no jump that would give
    // the frame back.
    black_box(&here);
}

/// The program of a run: the token of the library and the settings.
struct Table {
    library: Option<Token>,
    settings: Settings,
}

impl Table {
    /// `call` sorts `values` with `row` in `order`. Rust's own sort answers ascending,
    /// so the descending row sorts ascending and reverses the answer, which is what a
    /// caller of Rust's sort does.
    fn call<T: Element + SortElement + Sorts>(&self, row: Row, order: Order, values: &mut [T]) {
        match row {
            Row::Dropin => sort_unstable_with_order(values, order),
            Row::Rust => {
                T::reference(values);
                if let Order::Descending = order {
                    values.reverse();
                }
            }
            Row::Library => Sorts::sort(self.library.expect("the library exists"), values),
        }
    }

    /// `timed` times one row and prints the row. Every array of a timed block comes from
    /// [`drawn`] with a separate seed, outside the timed time, so the row holds the sort alone.
    /// The seeds follow from the seed of the run, so the three sorts of one size, one
    /// shape and one order sort identical arrays.
    ///
    /// The check of a row draws values that every sort orders the same way, so that a row is
    /// held to a promise the row can make: `random` hands the floats every bit pattern there
    /// is, and two sorts that disagree about where NaN belongs are both sorted.
    fn timed<T: Element + SortElement + Sorts, const SIZE: usize>(
        &self,
        element: &str,
        row: Row,
        shape: Shape,
        order: Order,
    ) {
        let (order_name, shape_name) = (order_word(order), shape.word());
        let columns = format!("{element},{SIZE},{shape_name},{},{order_name}", row.word());
        if row == Row::Library && !self.library.is_some_and(T::supported) {
            println!(
                "{columns},,,,,,,'not measured': {} has no sort here",
                row.word()
            );
            return;
        }
        let seed = self.settings.shared.seed;
        if self.settings.shared.check {
            let checked =
                timing::check(&mut Rng::new(seed), order, SIZE, |mut values: [T; SIZE]| {
                    self.call(row, order, &mut values);
                    values
                });
            assert!(checked.is_ok(), "{columns} is not sorted, seed {seed:#X}");
        }
        let mut seeds = Rng::new(seed);
        let mut fill =
            |values: &mut [T; SIZE], _: &mut Rng| *values = drawn(seeds.next_u64(), shape);
        let mut timed_sort = |values: &mut [T; SIZE]| self.call(row, order, values);
        let mut times = timing::throughput(
            self.settings.repetitions,
            [T::zero_one(false); SIZE],
            &mut fill,
            &mut timed_sort,
        );
        let report = timing::report(&mut times, &columns, "");
        println!("{columns},{}", report_columns(&report, SIZE as u32));
    }

    /// `walk` times every row of one element type at every size, every order and every
    /// shape of the run. The array of a size is a type, so the sizes are named here and
    /// nowhere else.
    fn walk<T: Element + SortElement + Sorts>(&self, element: &str) {
        for &size in &self.settings.sizes {
            by_length!(size, "values", SIZE => self.sizes::<T, SIZE>(element);
                3, 12, 16, 24, 32, 128, 513, 640, 1_000, 2_000, 2_500, 3_000, 3_500, 4_000, 5_000,
                10_000, 100_000, 1_000_000);
        }
    }

    /// `sizes` times every row of one size.
    fn sizes<T: Element + SortElement + Sorts, const SIZE: usize>(&self, element: &str) {
        for &order in &self.settings.orders {
            for &shape in &self.settings.shapes {
                for &row in &self.settings.rows {
                    // The library answers the ascending order alone.
                    if row != Row::Library || order == Order::Ascending {
                        self.timed::<T, SIZE>(element, row, shape, order);
                    }
                }
            }
        }
    }

    /// `run` walks the types that the settings name.
    fn run(&self) {
        for name in &self.settings.types {
            by_type!(name, T => self.walk::<T>(name); u8, i8, u16, i16, u32, i32, f32, u64, i64, f64);
        }
    }
}

/// The columns the program prints.
const HEADER: &str = "element,size,shape,implementation,order,min_ns,median_ns,\
                      mean_ns,sd_ns,spread,ns_per_value,note";

/// `start` reads the command line, times the rows and prints the table.
pub fn start() {
    let table = Table {
        library: Token::detect(),
        settings: Settings::parse(),
    };
    println!("{HEADER}");
    let offset = table.settings.stack_offset;
    // The largest array of a row is a million values of 8 bytes, and the check and the timing of
    // a row hold several such arrays in the stack of the thread.
    run_with_stack(192 << 20, move || lowered(offset, &mut || table.run()));
}

#[cfg(test)]
mod tests {

    use super::*;

    /// A lowered run stands at least the asked bytes below the page boundary under the caller,
    /// and less than one page lower than asked, wherever in a page the caller stands. So
    /// offsets below one page give different places, and one offset gives one place.
    #[test]
    fn a_lowered_run_stands_the_asked_bytes_below_a_page_boundary() {
        for start in [0, 700, 3_000] {
            for bytes in [0, 100, 1_000, 4_000] {
                lowered(start, &mut || {
                    let caller = 0u8;
                    let boundary = black_box(&raw const caller).addr() & !(PAGE - 1);
                    let mut place = 0;
                    lowered(bytes, &mut || {
                        let inner = 0u8;
                        place = black_box(&raw const inner).addr();
                    });
                    // The frames of the test may stand on two sides of a boundary, and the
                    // last frame may pass the next boundary, so the distance below the
                    // asked place counts around a page.
                    let below = (boundary.abs_diff(place) + PAGE - bytes) % PAGE;
                    assert!(
                        place < boundary && below < PAGE / 4,
                        "{bytes} asked bytes stand {below} bytes too low"
                    );
                });
            }
        }
    }

    /// `--types` names every type the drop-in sort takes, and a run without the option times
    /// the types that the split takes above the largest generated size.
    #[test]
    fn the_types_option_names_every_type_of_the_drop_in_sort() {
        let types = |words: &[&str]| {
            Settings::try_parse_from(std::iter::once("longsort").chain(words.iter().copied()))
                .map(|settings| settings.types)
                .map_err(|error| error.to_string())
        };
        let every = DROP_IN_TYPES.join(",");
        assert_eq!(types(&["--types", every.as_str()]).unwrap(), DROP_IN_TYPES);
        assert_eq!(types(&[]).unwrap(), TYPES);
        assert!(types(&["--types", "f16"]).is_err());
    }

    /// The header line names the twelve columns a row prints, in the order the row prints the
    /// columns, because a spreadsheet and the reader of a stored table read the line
    /// (rule 9 of `docs/design-rules.md`).
    #[test]
    fn the_header_line_names_the_columns_a_row_prints() {
        assert_eq!(
            HEADER,
            "element,size,shape,implementation,order,min_ns,median_ns,mean_ns,sd_ns,spread,\
             ns_per_value,note"
        );
    }
}
