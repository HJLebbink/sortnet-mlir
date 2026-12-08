//! Times the long-list sort of the drop-in against the two sorts a caller would
//! otherwise reach for: Rust's own unstable sort and Intel's x86-simd-sort. Every
//! row of this table is above the largest generated size, 512 values, and the row
//! of the drop-in sort is the library call a program makes, not a copy of its code.
//!
//! One row of the table is one implementation, one element type, one size, one shape
//! of the input and one order. A row prints the fastest and the middle of
//! `--repetitions` timed blocks, the spread of those blocks, the nanoseconds one value
//! costs, and a note. A row whose blocks differ by a fifth or more carries the note
//! `not measured`, because a machine that was busy throughout says nothing about the
//! code. x86-simd-sort sorts ascending alone, so it has no row of the descending order.
//!
//! The shape of the input says what the array holds before the sort runs it: values
//! drawn from the whole range, values drawn from a few distinct ones, the array the
//! reference sort left in order, or that array reversed. A sort that looks at its
//! input before it splits is fast on the two ordered shapes and slow on the rest, so
//! the shape belongs to the row.
//!
//! The arrays are the whole sort: no array is copied into an aligned buffer first,
//! and no array starts at a 64-byte boundary, which is what a caller hands the
//! drop-in sort.
//!
//! Run it pinned, on the logical processor the timings of this repository always
//! name, and three times, keeping the fastest block of each row:
//!
//! ```text
//! powershell -NoProfile -Command \
//!   "[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity=[IntPtr]524288; \
//!    [System.Diagnostics.Process]::GetCurrentProcess().PriorityClass='High'; \
//!    cargo +<toolchain> run --release --bin longsort -- --repetitions 31"
//! ```
//!
//! # Options
//!
//! * `--sizes=513,640,1000,2000,2500,3000,3500,4000,5000,10000,100000,1000000` — the
//!   sizes to time, which must all be sizes this program holds an array for.
//! * `--types=u32,i32,f32,u64,i64,f64` — the element types to time.
//! * `--shapes=random,few-different,sorted,reversed` — the shapes of the input to
//!   time. Every size of the run is timed with every shape of the run.
//! * `--repetitions=31` — the timed blocks of one row.
//! * `--seed=0x5EED`: the seed a row draws its values from, a decimal number or a
//!   hexadecimal one that starts with `0x`. The check of a row and the array it times both
//!   draw from it, so one command times other arrays. The default is the seed every run
//!   starts from, so two runs of one command check and time the same values.
//! * `--rows=dropin,rust-sort_unstable,x86-simd-sort` — the rows to time.
//! * `--no-check` — skip the check that an implementation sorts what it was given before
//!   it is timed, which is what design decision D9 asks of a timed row.

use std::env;

use sortnet_mlir::{Avx512, Order, SortElement, sort};
use sortnet_testkit::timing;
use sortnet_testkit::{Element, Rng, expected, sorted};

#[macro_use]
#[path = "longlist.rs"]
mod longlist;

use longlist::{Shared, listed, note, reference_order, run_with_stack, words};

#[allow(
    unsafe_code,
    reason = "the library of the baseline is a C archive whose calls are C functions"
)]
#[allow(
    dead_code,
    reason = "the key-value and the argsort calls of that library belong to the other \
              benchmark, which includes the same module"
)]
#[path = "xss.rs"]
mod xss;

use xss::{Xss, XssElement};

/// The stack of the run. The largest array of a row is a million values of 8 bytes, and
/// the array of a row stands in the stack of the thread that times it, so the thread
/// needs far more of it than the default.
const STACK: usize = 64 << 20;

/// What one row calls.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Row {
    /// The drop-in sort of the library, which is the long-list sort above the largest
    /// generated size.
    Dropin,
    /// Rust's own unstable sort.
    Rust,
    /// Intel's x86-simd-sort, which sorts ascending only.
    Xss,
}

impl Row {
    /// `word` is the name of the row in the table.
    fn word(self) -> &'static str {
        match self {
            Row::Dropin => "dropin",
            Row::Rust => "rust-sort_unstable",
            Row::Xss => "x86-simd-sort",
        }
    }
}

/// The rows of the table, in the order they print.
const ROWS: [Row; 3] = [Row::Dropin, Row::Rust, Row::Xss];

/// What the array holds before the sort runs it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape {
    /// Values drawn from the whole range of the type.
    Random,
    /// Values drawn from a few distinct ones, so that copies are common.
    FewDifferent,
    /// The array the reference sort left in ascending order.
    Sorted,
    /// That array reversed.
    Reversed,
}

impl Shape {
    /// `word` is the name of the shape in the table.
    fn word(self) -> &'static str {
        match self {
            Shape::Random => "random",
            Shape::FewDifferent => "few-different",
            Shape::Sorted => "sorted",
            Shape::Reversed => "reversed",
        }
    }
}

/// The shapes of the table, in the order they print.
const SHAPES: [Shape; 4] = [
    Shape::Random,
    Shape::FewDifferent,
    Shape::Sorted,
    Shape::Reversed,
];

/// The settings of one run.
struct Settings {
    sizes: Vec<usize>,
    types: Vec<String>,
    shapes: Vec<Shape>,
    rows: Vec<Row>,
    /// The options the three long tables share: the timed blocks, the seed and the check.
    shared: Shared,
}

impl Settings {
    /// `from_args` reads the options above out of `arguments`.
    fn from_args(arguments: impl Iterator<Item = String>) -> Settings {
        let mut sizes = vec![
            513usize, 640, 1_000, 2_000, 2_500, 3_000, 3_500, 4_000, 5_000, 10_000, 100_000,
            1_000_000,
        ];
        let mut types = vec![
            "u32".to_owned(),
            "i32".to_owned(),
            "f32".to_owned(),
            "u64".to_owned(),
            "i64".to_owned(),
            "f64".to_owned(),
        ];
        let mut shapes = vec![Shape::Random];
        let mut rows = ROWS.to_vec();
        let mut shared = Shared::new(31);
        for argument in arguments {
            let (name, value) = argument.split_once('=').unwrap_or((argument.as_str(), ""));
            match name {
                "--sizes" => {
                    sizes = listed(value).expect("every size is a number");
                }
                "--types" => types = listed(value).expect("every type is a name"),
                "--shapes" => shapes = words(value, "--shapes", &SHAPES, Shape::word, "shape"),
                "--rows" => rows = words(value, "--rows", &ROWS, Row::word, "row"),
                other => {
                    if !shared.option(other, value) {
                        panic!("unknown option {other}");
                    }
                }
            }
        }
        Settings {
            sizes,
            types,
            shapes,
            rows,
            shared,
        }
    }
}

/// The program of a run: the token of the baseline and the settings.
struct Table {
    xss: Option<Xss>,
    settings: Settings,
}

impl Table {
    /// `call` sorts `values` with `row` in `order`. Rust's own sort answers ascending,
    /// so the descending row sorts ascending and reverses the answer, which is what a
    /// caller of it does.
    fn call<T: Element + SortElement + XssElement, const SIZE: usize>(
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
            Row::Xss => XssElement::sort(self.xss.expect("the baseline ran"), values),
        }
    }

    /// `timed` times one row and prints it. `check` holds the input the row is checked on
    /// and the answer the reference sort gives it in `order`, or is `None` for a run without
    /// checks. `timed_array` is the array the row times. The fill of the array is untimed,
    /// so the row holds the sort alone.
    fn timed<T: Element + SortElement + XssElement, const SIZE: usize>(
        &mut self,
        element: &str,
        row: Row,
        shape: Shape,
        order: Order,
        check: Option<(&[T], &[T])>,
        timed_array: &[T; SIZE],
    ) {
        let xss = self.xss.expect("the baseline ran");
        if row == Row::Xss && !T::supported(xss) {
            println!(
                "{element},{SIZE},{},{},,,,'not measured': x86-simd-sort has no sort here",
                shape.word(),
                row.word()
            );
            return;
        }
        let repetitions = self.settings.shared.repetitions;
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
        let mut fill = |values: &mut [T; SIZE], _: &mut Rng| *values = *timed_array;
        let mut timed_sort = |values: &mut [T; SIZE]| self.call(row, order, values);
        let mut times = timing::throughput(repetitions, empty, &mut fill, &mut timed_sort);
        let name = format!("{element} {} {SIZE} {order:?}", shape.word());
        let report = timing::report(&mut times, &name, "");
        println!(
            "{element},{SIZE},{},{},{order:?},{:.0},{:.0},{:.2},{:.3},{}",
            shape.word(),
            row.word(),
            report.fastest,
            report.middle,
            report.spread,
            report.fastest / f64::from(SIZE as u32),
            note(&report),
        );
    }
}

/// `drawn` returns the array a row times: `SIZE` values of `T` drawn from `seed` in the
/// shape the row names, so that every row of one element type, one size and one shape
/// times the array of its own seed. The two ordered shapes leave the array reading in the
/// order their names say.
fn drawn<T: Element, const SIZE: usize>(seed: u64, shape: Shape) -> [T; SIZE] {
    let mut rng = Rng::new(seed);
    match shape {
        Shape::Random => std::array::from_fn(|_| T::random(&mut rng)),
        Shape::FewDifferent => std::array::from_fn(|_| T::small(&mut rng)),
        Shape::Sorted => sorted(&mut rng, sortnet_testkit::Order::Ascending, T::random),
        Shape::Reversed => sorted(&mut rng, sortnet_testkit::Order::Descending, T::random),
    }
}

/// `walk` times every row of one element type at every size and every shape of the
/// run, in both orders. The array of a size is a type, so the sizes are named here and
/// nowhere else.
fn walk<T: Element + SortElement + XssElement>(table: &mut Table, element: &str) {
    let wanted = table.settings.sizes.clone();
    for &size in &wanted {
        by_length!(size, "values", SIZE => sizes::<T, SIZE>(table, element);
            513, 640, 1_000, 2_000, 2_500, 3_000, 3_500, 4_000, 5_000, 10_000, 100_000,
            1_000_000);
    }

    /// `sizes` times every row of one size. The check draws values that every sort orders
    /// the same way, so that a row is held to a promise the row can make: `random` hands the
    /// floats every bit pattern there is, and two sorts that disagree about where NaN
    /// belongs are both sorted. The array a row times comes from `drawn`, which draws the
    /// whole range of the type rather than the ordinary values of a check. Each draw starts
    /// from the seed of the run, so every row of one size and one shape checks one input and
    /// times one array, drawn once for all of them.
    fn sizes<T: Element + SortElement + XssElement, const SIZE: usize>(
        table: &mut Table,
        element: &str,
    ) {
        let rows = table.settings.rows.clone();
        let shapes = table.settings.shapes.clone();
        let seed = table.settings.shared.seed;
        let input: Option<Vec<T>> = table.settings.shared.check.then(|| {
            let mut draw = Rng::new(seed);
            (0..SIZE).map(|_| T::ordinary(&mut draw)).collect()
        });
        for order in [Order::Ascending, Order::Descending] {
            let wanted = input
                .as_ref()
                .map(|input| expected(input, reference_order(order)));
            let check = input.as_deref().zip(wanted.as_deref());
            for &shape in &shapes {
                let timed_array = drawn::<T, SIZE>(seed, shape);
                for &row in &rows {
                    // x86-simd-sort answers the ascending order alone.
                    if row == Row::Xss && order == Order::Descending {
                        continue;
                    }
                    table.timed::<T, SIZE>(element, row, shape, order, check, &timed_array);
                }
            }
        }
    }
}

/// `run` walks the ten types the drop-in sort takes, in the order of their width.
fn run(mut table: Table) {
    let names = table.settings.types.clone();
    for name in names {
        match name.as_str() {
            "u8" => walk::<u8>(&mut table, "u8"),
            "i8" => walk::<i8>(&mut table, "i8"),
            "u16" => walk::<u16>(&mut table, "u16"),
            "i16" => walk::<i16>(&mut table, "i16"),
            "u32" => walk::<u32>(&mut table, "u32"),
            "i32" => walk::<i32>(&mut table, "i32"),
            "f32" => walk::<f32>(&mut table, "f32"),
            "u64" => walk::<u64>(&mut table, "u64"),
            "i64" => walk::<i64>(&mut table, "i64"),
            "f64" => walk::<f64>(&mut table, "f64"),
            other => panic!("unknown type {other}"),
        }
    }
}

pub(super) fn start() {
    let settings = Settings::from_args(env::args().skip(1));
    let token = Avx512::detect().expect("the long-list sort needs the AVX-512 feature set");
    let xss = Xss::detect(Some(token));
    let table = Table { xss, settings };
    println!("element,size,shape,implementation,order,min_ns,median_ns,spread,ns_per_value,note");
    // The arrays of the rows stand in the stack of this thread, so it needs a large one.
    run_with_stack(STACK, move || run(table));
}

#[cfg(test)]
mod tests {
    use sortnet_testkit::timing::SEED;

    use super::*;

    /// The array a row times comes from the seed of the run: one seed draws one array, a
    /// second run of that seed draws the same one, and another seed draws another.
    #[test]
    fn the_timed_array_of_a_row_comes_from_the_seed_of_the_run() {
        let first = drawn::<u32, 64>(SEED, Shape::Random);
        let again = drawn::<u32, 64>(SEED, Shape::Random);
        let other = drawn::<u32, 64>(SEED + 1, Shape::Random);
        assert!(
            first.iter().zip(&again).all(|(&one, &two)| one == two),
            "seed {SEED:#X} drew two arrays of 64 values of u32 that differ"
        );
        assert!(
            !first.iter().zip(&other).all(|(&one, &two)| one == two),
            "seed {SEED:#X} and seed {:#X} drew the same 64 values of u32",
            SEED + 1
        );
    }

    /// The two ordered shapes draw an array that already reads in the order their names
    /// say, which is the array a caller hands a sort that has sorted it before.
    #[test]
    fn the_ordered_shapes_draw_an_array_that_reads_in_their_order() {
        let sorted = drawn::<u32, 64>(SEED, Shape::Sorted);
        assert!(
            sorted.windows(2).all(|pair| pair[0] <= pair[1]),
            "the sorted shape drew 64 values of u32 that do not read in order"
        );
        let reversed = drawn::<u32, 64>(SEED, Shape::Reversed);
        assert!(
            reversed.windows(2).all(|pair| pair[0] >= pair[1]),
            "the reversed shape drew 64 values of u32 that do not read in the other order"
        );
    }

    /// The two ordered shapes hold the values of the random shape of the same seed, in the
    /// order the reference sort gives them, so the three shapes of one seed time the same
    /// values.
    #[test]
    fn the_ordered_shapes_hold_the_random_values_of_their_seed() {
        ordered_shapes_hold_the_random_values::<u32, 64>();
        ordered_shapes_hold_the_random_values::<f64, 1_000>();
    }

    /// `ordered_shapes_hold_the_random_values` checks that rule for `N` values of `T`.
    fn ordered_shapes_hold_the_random_values<T: Element, const N: usize>() {
        let random = drawn::<T, N>(SEED, Shape::Random);
        for (shape, order) in [
            (Shape::Sorted, sortnet_testkit::Order::Ascending),
            (Shape::Reversed, sortnet_testkit::Order::Descending),
        ] {
            let wanted = expected(&random, order);
            let ordered = drawn::<T, N>(SEED, shape);
            assert!(
                ordered.iter().zip(&wanted).all(|(&a, &b)| T::same(a, b)),
                "the {} shape of {N} values does not hold the random values of seed {SEED:#X} \
                 in order",
                shape.word(),
            );
        }
    }
}
