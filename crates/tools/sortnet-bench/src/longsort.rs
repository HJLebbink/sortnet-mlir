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

use sortnet_mlir::{Order, SortElement, sort};
use sortnet_testkit::timing;
use sortnet_testkit::{Element, Rng, expected, order_word};

use crate::by_length;
use crate::longlist;
use crate::shape::{Shape, drawn};

use longlist::{Shared, TYPES, one_of, report_columns, run_with_stack};

use library::{Sorts, Token};

/// The vector library of x86-64: Intel's x86-simd-sort, which `build.rs` compiles on
/// x86-64 alone.
#[cfg(sortnet_asm_x86)]
mod library {
    pub(super) use crate::xss::{Xss as Token, XssElement as Sorts};

    /// The `implementation` column of a row of the library.
    pub(super) const WORD: &str = "x86-simd-sort";

    /// `detect` returns the token of the library, which asks the AVX-512 token because
    /// the build of the library uses AVX-512 instructions too.
    pub(super) fn detect() -> Option<Token> {
        Token::detect(sortnet_mlir::Avx512::detect())
    }
}

/// The vector library of AArch64: the `VQSort` of Google Highway, which `build.rs`
/// compiles only against a checkout of the library.
#[cfg(all(sortnet_asm_arm, highway_vqsort))]
mod library {
    pub(super) use crate::vqsort::{Vqsort as Token, VqsortElement as Sorts};

    /// The `implementation` column of a row of the library.
    pub(super) const WORD: &str = "highway-vqsort";

    /// `detect` returns the token of the library, which asks the NEON token because the
    /// build of the library uses NEON instructions too.
    pub(super) fn detect() -> Option<Token> {
        Token::detect(sortnet_mlir::Neon::detect())
    }
}

/// An AArch64 build without the checkout of Google Highway holds no library, so `detect`
/// finds no token and the rows of the library print as not measured.
#[cfg(all(sortnet_asm_arm, not(highway_vqsort)))]
mod library {
    /// The token of a library that the build does not hold, which `detect` never returns.
    #[derive(Clone, Copy)]
    pub(super) struct Token;

    /// The sorts of a library that the build does not hold.
    pub(super) trait Sorts: Sized {
        /// `supported` answers no for every type.
        fn supported(token: Token) -> bool;
        /// `sort` never runs, because `supported` answers no.
        fn sort(token: Token, values: &mut [Self]);
    }

    impl<T> Sorts for T {
        fn supported(_: Token) -> bool {
            false
        }

        fn sort(_: Token, _: &mut [Self]) {
            unreachable!("a library that the build does not hold sorts no type");
        }
    }

    /// The `implementation` column of a row of the library.
    pub(super) const WORD: &str = "highway-vqsort";

    /// `detect` finds no library, because the build holds none.
    pub(super) fn detect() -> Option<Token> {
        None
    }
}

/// The stack of the run. The largest array of a row is a million values of 8 bytes, and
/// the array of a row stands in the stack of the thread that times it, so the thread
/// needs far more of it than the default.
const STACK: usize = 64 << 20;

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

/// The rows of the table, in the order they print.
const ROWS: [Row; 3] = [Row::Dropin, Row::Rust, Row::Library];

/// The shapes of the table, in the order they print.
const SHAPES: [Shape; 5] = [
    Shape::Random,
    Shape::FewDifferent,
    Shape::Sorted,
    Shape::Reversed,
    Shape::NearlySorted,
];

/// The two orders a row can ask for.
const ORDERS: [Order; 2] = [Order::Ascending, Order::Descending];

/// The element types `--types` can name: every type the drop-in sort takes. A run without the
/// option times the types of [`TYPES`].
const DROP_IN_TYPES: [&str; 10] = [
    "u8", "i8", "u16", "i16", "u32", "i32", "f32", "u64", "i64", "f64",
];

/// Times the drop-in sort against Rust's unstable sort and the vector library of the
/// architecture.
#[derive(Parser)]
struct Settings {
    /// The sizes of the arrays, each a size this program holds an array for.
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
    #[arg(long, default_value_t = 31)]
    repetitions: usize,
    /// The bytes the stack moves down before the run times a row. The place of the stack
    /// decides which loads and stores of a sort cross a page.
    #[arg(long, value_name = "BYTES", default_value_t = 0,
          value_parser = RangedU64ValueParser::<usize>::new().range(..=MOST_OFFSET))]
    stack_offset: usize,
    #[command(flatten)]
    shared: Shared,
}

/// The largest value of `--stack-offset`: 1 MiB, a small part of [`STACK`].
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
    fn call<T: Element + SortElement + Sorts, const SIZE: usize>(
        &self,
        row: Row,
        order: Order,
        values: &mut [T; SIZE],
    ) {
        match row {
            Row::Dropin => sort(values, order),
            Row::Rust => {
                T::reference(values);
                if let Order::Descending = order {
                    values.reverse();
                }
            }
            Row::Library => Sorts::sort(self.library.expect("the library exists"), values),
        }
    }

    /// `timed` times one row and prints the row. `check` holds the input the row is
    /// checked on and the answer the reference sort gives that input in `order`, or is
    /// `None` for a run without checks. Every array of a timed block comes from [`drawn`]
    /// with a separate seed, outside the timed time, so the row holds the sort alone.
    /// The seeds follow from the seed of the run, so the three sorts of one size, one
    /// shape and one order sort identical arrays.
    fn timed<T: Element + SortElement + Sorts, const SIZE: usize>(
        &mut self,
        element: &str,
        row: Row,
        shape: Shape,
        order: Order,
        check: Option<(&[T], &[T])>,
    ) {
        if row == Row::Library && !self.library.is_some_and(T::supported) {
            println!(
                "{element},{SIZE},{},{},{},,,,,,,'not measured': {} has no sort here",
                shape.word(),
                row.word(),
                order_word(order),
                row.word(),
            );
            return;
        }
        let repetitions = self.settings.repetitions;
        if let Some((input, wanted)) = check {
            let mut values: [T; SIZE] = std::array::from_fn(|_| T::zero_one(false));
            values.copy_from_slice(input);
            self.call(row, order, &mut values);
            let agrees = values.iter().zip(wanted).all(|(&a, &b)| T::same(a, b));
            assert!(
                agrees,
                "{} values of {element} are not sorted by {} in {order:?}",
                SIZE,
                row.word(),
            );
        }
        let empty: [T; SIZE] = std::array::from_fn(|_| T::zero_one(false));
        let mut seeds = Rng::new(self.settings.shared.seed);
        let mut fill =
            |values: &mut [T; SIZE], _: &mut Rng| *values = drawn(seeds.next_u64(), shape);
        let mut timed_sort = |values: &mut [T; SIZE]| self.call(row, order, values);
        let mut times = timing::throughput(repetitions, empty, &mut fill, &mut timed_sort);
        let name = format!("{element} {} {SIZE} {}", shape.word(), order_word(order));
        let report = timing::report(&mut times, &name, "");
        println!(
            "{element},{SIZE},{},{},{},{}",
            shape.word(),
            row.word(),
            order_word(order),
            report_columns(&report, SIZE as u32),
        );
    }
}

/// `walk` times every row of one element type at every size, every shape and every
/// order of the run. The array of a size is a type, so the sizes are named here and
/// nowhere else.
fn walk<T: Element + SortElement + Sorts>(table: &mut Table, element: &str) {
    let wanted = table.settings.sizes.clone();
    for &size in &wanted {
        by_length!(size, "values", SIZE => sizes::<T, SIZE>(table, element);
            3, 12, 16, 24, 32, 128, 513, 640, 1_000, 2_000, 2_500, 3_000, 3_500, 4_000, 5_000,
            10_000, 100_000, 1_000_000);
    }

    /// `sizes` times every row of one size. The check draws values that every sort orders
    /// the same way, so that a row is held to a promise the row can make: `random` hands the
    /// floats every bit pattern there is, and two sorts that disagree about where NaN
    /// belongs are both sorted. The arrays a row times come from `drawn`, which draws the
    /// whole range of the type rather than the ordinary values of a check.
    fn sizes<T: Element + SortElement + Sorts, const SIZE: usize>(
        table: &mut Table,
        element: &str,
    ) {
        let rows = table.settings.rows.clone();
        let shapes = table.settings.shapes.clone();
        let orders = table.settings.orders.clone();
        let seed = table.settings.shared.seed;
        let input: Option<Vec<T>> = table.settings.shared.check.then(|| {
            let mut draw = Rng::new(seed);
            (0..SIZE).map(|_| T::ordinary(&mut draw)).collect()
        });
        for order in orders {
            let wanted = input.as_ref().map(|input| expected(input, order));
            let check = input.as_deref().zip(wanted.as_deref());
            for &shape in &shapes {
                for &row in &rows {
                    // The library answers the ascending order alone.
                    if row == Row::Library && order == Order::Descending {
                        continue;
                    }
                    table.timed::<T, SIZE>(element, row, shape, order, check);
                }
            }
        }
    }
}

/// `run` walks the ten types the drop-in sort takes, in the order of their width.
fn run(table: &mut Table) {
    let names = table.settings.types.clone();
    for name in names {
        match name.as_str() {
            "u8" => walk::<u8>(table, "u8"),
            "i8" => walk::<i8>(table, "i8"),
            "u16" => walk::<u16>(table, "u16"),
            "i16" => walk::<i16>(table, "i16"),
            "u32" => walk::<u32>(table, "u32"),
            "i32" => walk::<i32>(table, "i32"),
            "f32" => walk::<f32>(table, "f32"),
            "u64" => walk::<u64>(table, "u64"),
            "i64" => walk::<i64>(table, "i64"),
            "f64" => walk::<f64>(table, "f64"),
            other => panic!("unknown type {other}"),
        }
    }
}

/// The columns the program prints.
const HEADER: &str = "element,size,shape,implementation,order,min_ns,median_ns,\
                      mean_ns,sd_ns,spread,ns_per_value,note";

/// `start` reads the command line, times the rows and prints the table.
pub fn start() {
    let settings = Settings::parse();
    let offset = settings.stack_offset;
    let mut table = Table {
        library: library::detect(),
        settings,
    };
    println!("{HEADER}");
    // The arrays of the rows stand in the stack of this thread, so it needs a large one.
    run_with_stack(STACK, move || lowered(offset, &mut || run(&mut table)));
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

    /// The header line names the twelve columns a row prints, in the order the row prints
    /// them, because a spreadsheet and the reader of a stored table read the line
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
