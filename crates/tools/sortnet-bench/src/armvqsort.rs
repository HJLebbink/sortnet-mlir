//! Times the drop-in sorts of the `sortnet-mlir` crate on Arm against the two sorts a
//! caller would otherwise reach for on AArch64: Rust's `sort_unstable` and
//! Google Highway's `VQSort` (design decision D23, and the release rule of design decision
//! D25).
//!
//! One row of the table is one implementation, one element type, one length, one shape of
//! the input, one order and one family. A row prints the mean and the sample standard
//! deviation of `--repetitions` timed blocks beside the fastest and the middle block, the
//! spread of the blocks, and a note. A row whose blocks differ by a quarter or more
//! carries the note `not measured`, because a machine that was busy throughout says nothing
//! about the code. `VQSort` sorts ascending alone, so `VQSort` has no row of the descending order.
//!
//! The shape of the input says what the array holds before the sort runs: values drawn
//! from the whole range, values drawn from a few distinct ones, the array the reference sort
//! left in order, or the ordered array reversed. A sort that looks at the input before the
//! sort splits is fast on the two ordered shapes and slow on the rest, so the shape belongs
//! to the row.
//!
//! Every implementation of one length, one shape, one order and one family sorts an equal
//! array, because each draw of the rows starts from the seed of the run.
//!
//! The rows of the two Arm feature sets time the listing of the feature set at the size of
//! the listing, which is what the drop-in sort calls on a processor that runs the feature
//! set. The row of the drop-in sort is the library call a program makes: the array is the
//! whole call, neither copied into an aligned buffer first nor started at a 64-byte boundary.
//!
//! `--table` reads the rows that the runs of three processes printed and answers the
//! question the table is there for. `--table` pools the repetitions that the three processes
//! took for one row, picks the fastest baseline of every row of one kind, and prints one
//! table per element type with a verdict beside each row. The baselines that the verdict
//! reads are the sorts of the other libraries, `rust-sort_unstable` and `highway-vqsort`,
//! because design decision D25 names the two sorts; the two Arm listings print beside the
//! row and never decide a verdict, since the two listings are the library that the drop-in
//! calls. The verdict is `slower` when the row of the project takes more than 3 %
//! and more than three standard deviations more time than that baseline, and `ok` otherwise.
//! The sentence beside a verdict names both times and says which of the two sorts takes less
//! time than the other. A row with the note `not measured` adds no repetition. One repetition
//! alone has no standard deviation, so a verdict needs two repetitions of a row. The verdict is
//! `not measured` when the row of the project has fewer, or when one baseline has fewer and no
//! other baseline makes the row `slower`.
//!
//! Run the program pinned to the big core and three times, so that every row holds the
//! repetitions of three processes:
//!
//! ```text
//! taskset -c 5 target/release/armvqsort --repetitions 5 > arm-1.csv
//! ```
//!
//! ```text
//! target/release/armvqsort --table arm-1.csv arm-2.csv arm-3.csv
//! ```
//!
//! `--help` lists the options, each a comma-separated list or one number.

use std::collections::BTreeMap;
use std::path::PathBuf;

use clap::Parser;

use sortnet_mlir::{
    Aligned, BF16, F16, KvKey, N64, Order, SortElement, sort_kv_unstable_with_order,
    sort_unstable_with_order,
};
use sortnet_testkit::carried::{kept_every_pair, position, position_of};
use sortnet_testkit::timing;
use sortnet_testkit::{Element, Rng, agree, expected, order_word};

use sortnet_bench::args::positive;
use sortnet_bench::longlist::{ORDERS, Shared, TYPES, note, one_of, run_with_stack};
use sortnet_bench::pair::Carried;
use sortnet_bench::shape::{Shape, drawn};
use sortnet_bench::vqsort::{Vqsort, VqsortElement};
use sortnet_bench::{by_length, by_type};

/// The stack of the run. The longest array of a row holds a million values of 16 bytes, and
/// the array of a row and the copies of the array that one timed block holds stand in the
/// stack of the thread that times the row, so the thread needs far more than the default.
const STACK: usize = 1 << 30;

/// The percentages a verdict rests on: the row of the project is `slower` only when the row
/// takes more than the percent below more time than the fastest rival of the row, beside the
/// spread rule of [`SD_MARGIN`].
const SLOWER_PERCENT: f64 = 3.0;

/// The multiple of the standard deviation that separates a row from the fastest rival of the row.
const SD_MARGIN: f64 = 3.0;

/// The generated sizes of the project, from 2 to 512 values. A listing exists at the
/// sizes of the list alone, and the drop-in sort reaches every size of the list.
const SIZES: [usize; 30] = [
    2, 4, 6, 8, 10, 12, 16, 17, 20, 24, 26, 28, 32, 34, 40, 44, 48, 52, 56, 64, 96, 128, 160, 192,
    224, 256, 320, 384, 448, 512,
];

/// The lengths above the largest generated size, which the split rounds of the drop-in sort
/// sort. The shortest length of the list is the first count that no listing holds.
const LONG_SIZES: [usize; 6] = [1_000, 2_000, 5_000, 10_000, 100_000, 1_000_000];

/// The mode that every row times: many independent arrays, one after the other. Both rivals
/// of the table look at their input, so the latency mode would hand every call after the
/// first an array that the call before left sorted.
const MODE: &str = "throughput";

/// The shapes of the table, in the order of the printed rows.
const SHAPES: [Shape; 4] = [
    Shape::Random,
    Shape::FewDifferent,
    Shape::Sorted,
    Shape::Reversed,
];

/// The family a row belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Family {
    /// The plain sort of design decision D21.
    Plain,
    /// The key-value sort of design decision D18.
    KeyValue,
}

impl Family {
    /// `word` is the name of the family in the `family` column of a row.
    fn word(self) -> &'static str {
        match self {
            Family::Plain => "plain",
            Family::KeyValue => "key-value",
        }
    }
}

/// The families of the table, in the order of the printed rows.
const FAMILIES: [Family; 2] = [Family::Plain, Family::KeyValue];

/// The code that a row times.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Row {
    /// The drop-in sort of the crate, which is the subject of the release rule.
    Dropin,
    /// The listing of the NEON feature set at the size of the listing.
    Neon,
    /// The listing of the SVE2 feature set at the size of the listing.
    Sve2,
    /// Rust's own unstable sort.
    Rust,
    /// Google Highway's `VQSort`, which sorts ascending alone.
    Vqsort,
    /// The key-value drop-in sort of the crate.
    KvDropin,
    /// Rust's comparison sort of `(key, value)` pairs.
    KvRust,
}

impl Row {
    /// `word` is the name of the row in the `implementation` column. The two listings keep
    /// the names that `bench/results/<cpu>.csv` gives the listings.
    fn word(self) -> &'static str {
        match self {
            Row::Dropin => "sortnet-sort",
            Row::Neon => "sortnet-neon",
            Row::Sve2 => "sortnet-sve2",
            Row::Rust => "rust-sort_unstable",
            Row::Vqsort => "highway-vqsort",
            Row::KvDropin => "sortnet-kv",
            Row::KvRust => "rust-sort_unstable_by_key-pairs",
        }
    }

    /// `family` is the family that the row belongs to.
    fn family(self) -> Family {
        match self {
            Row::Dropin | Row::Neon | Row::Sve2 | Row::Rust | Row::Vqsort => Family::Plain,
            Row::KvDropin | Row::KvRust => Family::KeyValue,
        }
    }

    /// `of` returns the row that `word` names in the `implementation` column.
    fn of(word: &str) -> Option<Row> {
        ROWS.into_iter().find(|row| row.word() == word)
    }

    /// `baseline` returns whether the row is one of the sorts of another library that design
    /// decision D25 names as the baseline of a release: `sort_unstable` of Rust, or the
    /// `VQSort` of Google Highway. The two Arm listings are not a baseline: the listings
    /// are the library that the drop-in calls, printed beside the row to show what the listing
    /// alone costs, and so the listings never decide a verdict.
    fn baseline(self) -> bool {
        matches!(self, Row::Rust | Row::Vqsort | Row::KvRust)
    }
}

/// The rows of the table, in the order of the printed rows.
const ROWS: [Row; 7] = [
    Row::Dropin,
    Row::Neon,
    Row::Sve2,
    Row::Rust,
    Row::Vqsort,
    Row::KvDropin,
    Row::KvRust,
];

/// Times the drop-in sorts of the crate against Rust's sort and Google Highway's `VQSort`.
#[derive(Parser)]
struct Settings {
    /// The lengths at or below the largest generated size.
    #[arg(long, value_delimiter = ',', default_values_t = SIZES.to_vec())]
    sizes: Vec<usize>,
    /// The lengths above the largest generated size, which the split rounds sort.
    #[arg(long = "long-sizes", value_delimiter = ',', default_values_t = LONG_SIZES.to_vec())]
    long_sizes: Vec<usize>,
    /// The element types.
    #[arg(long, value_delimiter = ',', value_parser = TYPES, default_values = TYPES)]
    types: Vec<String>,
    /// The shapes of the arrays.
    #[arg(long, value_delimiter = ',', value_parser = one_of(&SHAPES, Shape::word),
          default_values = SHAPES.map(Shape::word))]
    shapes: Vec<Shape>,
    /// The orders that a row sorts in. `highway-vqsort` answers the ascending order alone.
    #[arg(long, value_delimiter = ',', value_parser = one_of(&ORDERS, order_word),
          default_values = ORDERS.map(order_word))]
    orders: Vec<Order>,
    /// The families of the rows.
    #[arg(long, value_delimiter = ',', value_parser = one_of(&FAMILIES, Family::word),
          default_values = FAMILIES.map(Family::word))]
    families: Vec<Family>,
    /// The code that the rows time.
    #[arg(long, value_delimiter = ',', value_parser = one_of(&ROWS, Row::word),
          default_values = ROWS.map(Row::word))]
    rows: Vec<Row>,
    /// The timed blocks of one row.
    #[arg(long, default_value_t = timing::REPETITIONS, value_parser = positive())]
    repetitions: usize,
    /// Read the rows that earlier runs printed and print the verdict tables instead of
    /// timing anything.
    #[arg(long, num_args = 1.., value_name = "CSV")]
    table: Vec<PathBuf>,
    /// The implementations that the verdict of `--table` judges: the drop-in sorts of the
    /// crate, one per family. A row of a family whose implementation is absent from the
    /// list prints no verdict.
    #[arg(long, value_delimiter = ',', default_values = ["sortnet-sort", "sortnet-kv"],
          value_name = "NAME")]
    ours: Vec<String>,
    #[command(flatten)]
    shared: Shared,
}

/// The columns that name a row beside the length.
#[derive(Clone, Copy)]
struct Named<'a> {
    element: &'a str,
    row: Row,
    shape: Shape,
    order: Order,
}

impl Named<'_> {
    /// `columns` returns the first seven columns of the printed row of `size` values.
    fn columns(self, size: usize) -> String {
        format!(
            "{},{size},{},{},{},{},{MODE}",
            self.element,
            self.shape.word(),
            order_word(self.order),
            self.row.family().word(),
            self.row.word(),
        )
    }
}

/// The columns that a timed run prints. `--table` reads the line back by position.
const HEADER: &str = "element,size,shape,order,family,implementation,mode,reps,mean_ns,sd_ns,\
                      min_ns,median_ns,spread,ns_per_value,note";

impl Settings {
    /// `wants` tells whether the run times a row of `row` at `size` of `element`. A listing
    /// row exists at a generated size alone, because no listing of the project holds another
    /// length.
    fn wants(&self, element: &str, row: Row, size: usize) -> bool {
        let named = self.rows.contains(&row)
            && self.families.contains(&row.family())
            && self.types.iter().any(|name| name == element);
        let listing = matches!(row, Row::Neon | Row::Sve2);
        let reached = !listing && self.long_sizes.contains(&size);
        named && (self.sizes.contains(&size) || reached)
    }

    /// `timed` times one row of `A` and prints the row. `empty` is one array holding no value,
    /// `fill` writes the array that the row times into one array, and `sort` is the code
    /// timed. The fill of the array is untimed, so the row holds the sort alone.
    fn timed<A: Copy>(
        &self,
        named: Named<'_>,
        size: usize,
        empty: A,
        mut fill: impl FnMut(&mut A),
        mut sort: impl FnMut(&mut A),
    ) {
        let mut draw = |values: &mut A, _: &mut Rng| fill(values);
        let mut times = timing::throughput(self.repetitions, empty, &mut draw, &mut sort);
        let columns = named.columns(size);
        let report = timing::report(&mut times, &columns, "");
        println!(
            "{columns},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.4},{}",
            self.repetitions,
            report.mean,
            report.sd,
            report.fastest,
            report.middle,
            report.spread,
            report.mean / size as f64,
            note(&report),
        );
    }

    /// `unsorted` prints the row of an implementation that answers nothing on the machine,
    /// so that the table holds the row and says why the time of the row is missing. The length
    /// column holds a zero, because the row timed no array.
    fn unsorted(&self, named: Named<'_>, reason: &str) {
        let (columns, repetitions) = (named.columns(0), self.repetitions);
        println!("{columns},{repetitions},,,,,,,not measured: {reason}");
    }
}

/// `checked` times one row when the run asks for the row. The sort of the row first runs on
/// the input of the check, and the run stops when the answer differs from the answer of the
/// reference sort, because the time of a wrong sort means nothing.
fn checked<T: Element, const SIZE: usize>(
    run: &Settings,
    named: Named<'_>,
    check: Option<(&[T], &[T])>,
    array: &[T; SIZE],
    mut sort: impl FnMut(&mut [T; SIZE]),
) {
    if !run.wants(named.element, named.row, SIZE) {
        return;
    }
    if let Some((input, wanted)) = check {
        let mut values = *array;
        values.copy_from_slice(input);
        sort(&mut values);
        let columns = named.columns(SIZE);
        assert!(
            agree(&values, wanted),
            "the values of {columns} are not sorted"
        );
    }
    let timed_array = *array;
    let empty = [T::zero_one(false); SIZE];
    run.timed(named, SIZE, empty, |place| *place = timed_array, sort);
}

/// `walk_plain` times the rows of the plain family of `T` at every length, every shape and
/// every order of the run. The check draws values that every sort orders the same way, so
/// that a row is held to a promise that the row can make: `random` hands the floats every
/// bit pattern there is, and two sorts that disagree about where NaN belongs are both
/// sorted. The array that a row times comes from `drawn`, which draws the whole range of the
/// type rather than the ordinary values of a check.
fn walk_plain<T>(run: &Settings, element: &str)
where
    T: Element + SortElement + VqsortElement,
{
    for size in wanted_sizes(run, element, Family::Plain) {
        eprintln!("{element} {size}");
        by_length!(size, "values", SIZE => plain::<T, SIZE>(run, element);
            2, 4, 6, 8, 10, 12, 16, 17, 20, 24, 26, 28, 32, 34, 40, 44, 48, 52, 56, 64, 96,
            128, 160, 192, 224, 256, 320, 384, 448, 512, 1_000, 2_000, 5_000, 10_000, 100_000,
            1_000_000);
    }

    /// `plain` times every plain row of one length of one type.
    fn plain<T, const SIZE: usize>(run: &Settings, element: &str)
    where
        T: Element + SortElement + VqsortElement,
    {
        let seed = run.shared.seed;
        let input: Option<Vec<T>> = run.shared.check.then(|| {
            let mut draw = Rng::new(seed);
            (0..SIZE).map(|_| T::ordinary(&mut draw)).collect()
        });
        for &order in &run.orders {
            let wanted = input.as_ref().map(|input| expected(input, order));
            let check = input.as_deref().zip(wanted.as_deref());
            for &shape in &run.shapes {
                let array = drawn::<T, SIZE>(seed, shape);
                let named = |row| Named {
                    element,
                    row,
                    shape,
                    order,
                };
                checked(run, named(Row::Dropin), check, &array, |values| {
                    sort_unstable_with_order(values, order)
                });
                checked(run, named(Row::Rust), check, &array, |values| {
                    T::reference(values);
                    if let Order::Descending = order {
                        values.reverse();
                    }
                });
                if run.wants(element, Row::Vqsort, SIZE) && order == Order::Ascending {
                    match Vqsort::detect() {
                        Some(token) if <T as VqsortElement>::supported(token) => {
                            checked(run, named(Row::Vqsort), check, &array, |values| {
                                <T as VqsortElement>::sort(token, values)
                            });
                        }
                        _ => run.unsorted(
                            named(Row::Vqsort),
                            "the library was not built, or the processor does not run it",
                        ),
                    }
                }
            }
        }
    }
}

/// `wanted_sizes` returns the lengths at which the run times a row of `family`, shortest
/// first. The two listing rows decide no length here, because [`listings`] times the listing
/// rows by the generated functions.
fn wanted_sizes(run: &Settings, element: &str, family: Family) -> Vec<usize> {
    let rows = ROWS.into_iter().filter(|row| row.family() == family);
    let rows: Vec<Row> = rows
        .filter(|row| !matches!(row, Row::Neon | Row::Sve2))
        .collect();
    let sizes = SIZES.into_iter().chain(LONG_SIZES);
    sizes
        .filter(|&size| rows.iter().any(|&row| run.wants(element, row, size)))
        .collect()
}

/// `sort_pairs` orders the pairs by their key in `order`, which is what a caller of two
/// slices does with Rust's comparison sort: one comparison of the two keys moves the whole
/// pair. A float key compares as `total_cmp` compares two floats (design decision D3).
fn sort_pairs<Key: KvKey, Value: Copy, const SIZE: usize>(
    pairs: &mut [(Key, Value); SIZE],
    order: Order,
) {
    pairs.sort_unstable_by(|one, two| {
        let apart = Key::ordered_by(&one.0, &two.0);
        if order == Order::Ascending {
            apart
        } else {
            apart.reverse()
        }
    });
}

/// `walk_kv` times the rows of the key-value family of one pair of types at every length,
/// every shape and every order of the run. The value of each place holds the place that the
/// key of the value entered at, which is the argsort input of design decision D18, so every row can
/// be checked: the keys come out as the reference sort leaves the keys, and the key that stands
/// at a place is the key that the value there names.
fn walk_kv<Key>(run: &Settings, element: &str)
where
    Key: Element + KvKey<Value: Carried>,
{
    for size in wanted_sizes(run, element, Family::KeyValue) {
        eprintln!("{element} {size} key-value");
        by_length!(size, "pairs", SIZE => pairs::<Key, SIZE>(run, element);
            2, 4, 6, 8, 10, 12, 16, 17, 20, 24, 26, 28, 32, 34, 40, 44, 48, 52, 56, 64, 96,
            128, 160, 192, 224, 256, 320, 384, 448, 512, 1_000, 2_000, 5_000, 10_000, 100_000,
            1_000_000);
    }

    /// `pairs` times every key-value row of one count of pairs of one pair of types.
    fn pairs<Key, const SIZE: usize>(run: &Settings, element: &str)
    where
        Key: Element + KvKey<Value: Carried>,
    {
        let seed = run.shared.seed;
        let input: Option<[Key; SIZE]> = run.shared.check.then(|| {
            let mut draw = Rng::new(seed);
            std::array::from_fn(|_| Key::ordinary(&mut draw))
        });
        let places: [Key::Value; SIZE] = std::array::from_fn(position);
        for &order in &run.orders {
            for &shape in &run.shapes {
                let keys = drawn::<Key, SIZE>(seed, shape);
                let named = |row| Named {
                    element,
                    row,
                    shape,
                    order,
                };
                checked_pairs(
                    run,
                    named(Row::KvDropin),
                    input.as_ref(),
                    &keys,
                    |&keys| (keys, places),
                    |(keys, carried)| sort_kv_unstable_with_order(keys, carried, order),
                    |&(keys, carried)| (keys, carried.map(position_of)),
                );
                checked_pairs(
                    run,
                    named(Row::KvRust),
                    input.as_ref(),
                    &keys,
                    |keys| -> [(Key, Key::Value); SIZE] {
                        std::array::from_fn(|at| (keys[at], places[at]))
                    },
                    |pairs| sort_pairs(pairs, order),
                    |pairs| {
                        (
                            pairs.map(|(key, _)| key),
                            pairs.map(|(_, value)| position_of(value)),
                        )
                    },
                );
            }
        }
    }
}

/// `checked_pairs` is [`checked`] for a key-value row. `join` puts keys beside the positions of
/// the keys, in the form `A` that the sort of the row takes, and `split` returns the keys and
/// the positions of a sorted `A`.
fn checked_pairs<Key: Element, A: Copy, const SIZE: usize>(
    run: &Settings,
    named: Named<'_>,
    input: Option<&[Key; SIZE]>,
    keys: &[Key; SIZE],
    join: impl Fn(&[Key; SIZE]) -> A,
    mut sort: impl FnMut(&mut A),
    split: impl Fn(&A) -> ([Key; SIZE], [usize; SIZE]),
) {
    if !run.wants(named.element, named.row, SIZE) {
        return;
    }
    if let Some(input) = input {
        let mut check = join(input);
        sort(&mut check);
        let (sorted, entered) = split(&check);
        let wanted = expected(input, named.order);
        let columns = named.columns(SIZE);
        assert!(
            kept_every_pair(input, &wanted, Some(&sorted), entered),
            "the keys of {columns} are not sorted beside the values"
        );
    }
    let pairs = join(keys);
    let empty = join(&[Key::zero_one(false); SIZE]);
    run.timed(named, SIZE, empty, |place| *place = pairs, sort);
}

/// `sort_functions!` is the list of `generated/rust/sort_functions.rs`: one function per
/// generated sort function, timing the listing of each Arm feature set of that function at
/// the size of the function. Each timed function stands alone, because LLVM needs over ten
/// minutes to optimize one function that holds all of the listings.
macro_rules! sort_functions {
    ($($method:ident, $ty:ty, $n:literal, $order:ident, [$($feature_set:ident),* $(,)?],
      $drop_in:ident;)*) => {
        $(
            fn $method(run: &Settings) {
                let element = stringify!($ty);
                // A function whose listings all stand on the other architecture uses
                // neither the name nor the array of the body.
                let _ = element;
                for &shape in &run.shapes {
                    let array = Aligned(drawn::<$ty, $n>(run.shared.seed, shape));
                    let _ = &array;
                    $(sortnet_testkit::offer_at!($feature_set, on_target listing_row!(
                        run, $n, (element, shape, Order::$order), $method, &array
                    ));)*
                }
            }
        )*

        /// Every generated sort function of both architectures: the name, the element type,
        /// the size and the order of the function, and the function.
        const FUNCTIONS: &[(&str, &str, usize, Order, fn(&Settings))] =
            &[$((stringify!($method), stringify!($ty), $n, Order::$order, $method)),*];
    };
}

/// `listing_row!` is the handler of the table of `offer_at!` for one listing row, which stands
/// where the processor runs the feature set of the listing.
macro_rules! listing_row {
    ($token:path, $word:ident, $run:expr, $n:literal,
     ($element:expr, $shape:expr, $order:expr), $method:ident, $array:expr) => {
        let row = Row::of(concat!("sortnet-", stringify!($word)));
        let row = row.expect("an Arm feature set has a row");
        if let Some(token) = <$token>::detect().filter(|_| $run.wants($element, row, $n)) {
            let named = Named {
                element: $element,
                row,
                shape: $shape,
                order: $order,
            };
            let timed_array = *$array;
            $run.timed(
                named,
                $n,
                Aligned([sortnet_testkit::Element::zero_one(false); $n]),
                |place| *place = timed_array,
                |values| token.$method(values),
            );
        }
    };
}

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/sort_functions.rs"
));

/// `walk` walks the families of every type that the settings name, in the order of the
/// settings. One type follows the other, so a run that is stopped leaves the types before the
/// stop complete.
fn walk(run: &Settings) {
    for name in &run.types {
        by_type!(name, T => walk_type::<T>(run, name); u32, i32, f32, u64, i64, f64);
    }
}

/// `walk_type` times the families of the settings for the element type `T`, named
/// `element`: the plain drop-in rows and the listing rows, then the key-value rows.
fn walk_type<T>(run: &Settings, element: &str)
where
    T: Element + SortElement + VqsortElement + KvKey<Value: Carried>,
{
    if run.families.contains(&Family::Plain) {
        walk_plain::<T>(run, element);
        listings(run, element);
    }
    if run.families.contains(&Family::KeyValue) {
        walk_kv::<T>(run, element);
    }
}

/// `listings` times the listing rows of `element`, one generated function after the other. The
/// walk of the run calls `listings` once for each element type, so one call leaves out the
/// functions of every other type.
fn listings(run: &Settings, element: &str) {
    for &(name, sorted, size, order, function) in FUNCTIONS {
        if sorted == element && listing_of_type(run, sorted, size, order) {
            eprintln!("{name}");
            function(run);
        }
    }
}

/// `listing_of_type` tells whether the run times the listing rows of a generated function that
/// sorts `size` values of `element` in `order`.
fn listing_of_type(run: &Settings, element: &str, size: usize, order: Order) -> bool {
    run.orders.contains(&order)
        && (run.wants(element, Row::Neon, size) || run.wants(element, Row::Sve2, size))
}

/// The mean, the sample standard deviation and the count of samples that `--table` pooled
/// for one row.
#[derive(Default)]
struct Pooled {
    mean: f64,
    sd: f64,
    samples: usize,
}

impl Pooled {
    /// `text` returns the mean and the deviation as a cell of the table prints the two.
    fn text(&self) -> String {
        match self.samples {
            0 => "not measured".to_owned(),
            _ => timing::mean_and_sd(self.mean, self.sd),
        }
    }
}

/// `pool` returns the mean and the sample standard deviation of the repetitions that the
/// runs of several processes took for one row. Each process prints a mean and a spread of the
/// process, and the two formulas below join the means and the spreads into the mean and the
/// spread of every sample together. The deviation of one sample is not a number.
fn pool(samples: &[Sample]) -> Pooled {
    let total: usize = samples.iter().map(|(_, count)| *count).sum();
    if total == 0 {
        return Pooled::default();
    }
    let mean = samples
        .iter()
        .map(|(report, count)| report.mean * *count as f64)
        .sum::<f64>()
        / total as f64;
    let spread = samples
        .iter()
        .map(|(report, count)| {
            let count = *count as f64;
            let apart = report.mean - mean;
            (count - 1.0).max(0.0) * report.sd * report.sd + count * apart * apart
        })
        .sum::<f64>();
    Pooled {
        mean,
        sd: (spread / (total - 1) as f64).sqrt(),
        samples: total,
    }
}

/// The report of one printed line, and the count of repetitions behind the report.
type Sample = (timing::Report, usize);

/// The rows that `--table` read: the five columns that name a row, and beside each such key
/// the implementation column with the mean, the spread and the count of repetitions that
/// each printed line of that row carries. An implementation whose lines all carry the note
/// `not measured` has an empty list.
type Read = BTreeMap<String, BTreeMap<String, Vec<Sample>>>;

/// `rows_of` reads the printed rows of `files`. A line whose times are not numbers, such as
/// the line of a row that the machine could not time, is left out.
fn rows_of(files: &[PathBuf]) -> Result<Read, String> {
    let mut table = Read::new();
    for file in files {
        let text = std::fs::read_to_string(file)
            .map_err(|error| format!("{}: {error}", file.display()))?;
        for (key, implementation, sample) in text.lines().filter_map(read_row) {
            let row = table.entry(key).or_default();
            row.entry(implementation).or_default().extend(sample);
        }
    }
    Ok(table)
}

/// `read_row` returns the key of `line`, the implementation and the report of the line, or
/// `None` for a line that holds no row, such as the header or a row that nothing timed. A line
/// with the note `not measured` has no report, because a busy machine took the times.
fn read_row(line: &str) -> Option<(String, String, Option<Sample>)> {
    let column: Vec<&str> = line.split(',').collect();
    if column.len() < HEADER.split(',').count() {
        return None;
    }
    let field = |name: &str| column[header_position(name)];
    let numbers = [
        field("mean_ns"),
        field("sd_ns"),
        field("min_ns"),
        field("median_ns"),
    ];
    let [Ok(mean), Ok(sd), Ok(fastest), Ok(middle)] = numbers.map(|text| text.parse::<f64>())
    else {
        return None;
    };
    let reps = field("reps").parse::<usize>().ok()?;
    let spread = field("spread").parse().ok().unwrap_or(0.0);
    // The deviation of a single repetition is not a number. The row still holds one sample, and
    // `pool` takes the deviation from the samples of the other processes.
    let sd = if reps == 1 { 0.0 } else { sd };
    if !(mean.is_finite() && mean > 0.0 && sd.is_finite() && sd >= 0.0) {
        return None;
    }
    let report = timing::Report {
        fastest,
        middle,
        mean,
        sd,
        spread,
    };
    let implementation = header_position("implementation");
    Some((
        column[..implementation].join(","),
        column[implementation].to_owned(),
        field("note").is_empty().then_some((report, reps)),
    ))
}

/// `header_position` returns the place of the column `name` in [`HEADER`], so a reader of a
/// row finds each column by name (rule 9 of `docs/design-rules.md`).
fn header_position(name: &str) -> usize {
    HEADER
        .split(',')
        .position(|heading| heading == name)
        .unwrap_or_else(|| panic!("HEADER names no column {name}"))
}

/// The answer that `--table` prints beside one row of the project.
enum Verdict {
    /// The row of the project takes no more time than the fastest rival of the row than the
    /// two margins allow.
    Ok,
    /// The row of the project takes more time than the fastest rival of the row by both
    /// margins.
    Slower {
        /// The fastest rival, named as the `implementation` column of the rival names the rival.
        rival: String,
        /// The time of the row of the project, in nanoseconds per sort.
        ours: f64,
        /// The time of the fastest rival, in nanoseconds per sort.
        theirs: f64,
        /// Three times the standard deviation that separates the two means.
        margin: f64,
    },
    /// The run holds no rival of the row, so nothing can be said.
    Missing,
    /// The project or one rival has no two times of a quiet machine, so nothing can be said.
    Unmeasured,
}

impl Verdict {
    /// `text` returns the words of the verdict in the last column of the table. The percentage
    /// is a share of the time of the project, because the sentence says how much less time the
    /// rival takes.
    fn text(&self) -> String {
        match self {
            Verdict::Ok => "ok".to_owned(),
            Verdict::Missing => "no rival".to_owned(),
            Verdict::Unmeasured => "not measured".to_owned(),
            Verdict::Slower {
                rival,
                ours,
                theirs,
                margin,
            } => format!(
                "**slower**: {rival} takes {:.1} % less time than ours, {theirs:.2} ns against \
                 {ours:.2} ns, 3 sd = {margin:.2}",
                (ours - theirs) / ours * 100.0
            ),
        }
    }
}

/// `verdict` answers the question that the table is there for: does the row of the project
/// take more time than the fastest rival, by more than 3 % and more than three standard
/// deviations? The standard deviation of the difference of two means is the root of the two
/// variances added together, which is the spread that a reader cannot rule out between two
/// rows.
///
/// One sample has no standard deviation, so the question needs two samples of each row. A rival
/// with fewer samples could be the fastest rival, so the row is `Ok` only when every rival has
/// two samples. A row that takes more time than a measured rival by both margins is `Slower` in
/// any case.
fn verdict(ours: &Pooled, rivals: &[(&str, &Pooled)]) -> Verdict {
    if rivals.is_empty() {
        return Verdict::Missing;
    }
    let fastest = rivals
        .iter()
        .filter(|(_, row)| row.samples > 1)
        .min_by(|(_, one), (_, two)| one.mean.total_cmp(&two.mean));
    let Some((rival, theirs)) = fastest.filter(|_| ours.samples > 1) else {
        return Verdict::Unmeasured;
    };
    let sd = (ours.sd * ours.sd + theirs.sd * theirs.sd).sqrt();
    let percent = (ours.mean - theirs.mean) / theirs.mean * 100.0;
    if percent > SLOWER_PERCENT && ours.mean - theirs.mean > SD_MARGIN * sd {
        Verdict::Slower {
            rival: (*rival).to_owned(),
            ours: ours.mean,
            theirs: theirs.mean,
            margin: SD_MARGIN * sd,
        }
    } else if rivals.iter().any(|(_, row)| row.samples < 2) {
        Verdict::Unmeasured
    } else {
        Verdict::Ok
    }
}

/// `print_tables` prints one table per element type: the row of the project, the baselines
/// that design decision D25 names, the listings of the two Arm feature sets that the drop-in
/// calls, and the verdict that the baselines alone decide.
fn print_tables(table: &Read, ours: &[String]) {
    let mut last = String::new();
    for (key, implementations) in table {
        let columns: Vec<&str> = key.split(',').collect();
        let pooled = |name: &str| implementations.get(name).map(|rows| pool(rows));
        let Some(ours_row) = ours.iter().find_map(|name| pooled(name)) else {
            continue;
        };
        // A name that no row of the program prints is a library from outside the project,
        // so the name counts as a baseline; only the two Arm listings of the project stand
        // beside the row as context.
        let others = implementations
            .iter()
            .filter(|(name, _)| !ours.contains(name))
            .map(|(name, samples)| (name.clone(), pool(samples)));
        let (listings, baselines): (Vec<(String, Pooled)>, Vec<_>) =
            others.partition(|(name, _)| Row::of(name).is_some_and(|row| !row.baseline()));
        let bound: Vec<(&str, &Pooled)> =
            baselines.iter().map(|(name, row)| (&**name, row)).collect();
        let element = columns[0];
        if element != last {
            println!();
            println!("## {element}");
            println!();
            println!(
                "| Length | Shape | Order | Family | Ours, ns | Baselines, ns | Listings, ns \
                 | Verdict |"
            );
            println!(
                "| ------ | ----- | ----- | ------ | -------- | ------------- | ------------ \
                 | ------- |"
            );
            last = element.to_owned();
        }
        let names = |rows: &[(String, Pooled)]| {
            rows.iter()
                .map(|(name, row)| format!("{name} {}", row.text()))
                .collect::<Vec<_>>()
                .join(", ")
        };
        println!(
            "| {} | {} | {} | {} | {} ({}) | {} | {} | {} |",
            columns[1],
            columns[2],
            columns[3],
            columns[4],
            ours_row.text(),
            ours_row.samples,
            names(&baselines),
            names(&listings),
            verdict(&ours_row, &bound).text(),
        );
    }
}

/// Times the drop-in sorts of the crate at the two Arm feature sets against Rust's sort and
/// Google Highway's VQSort, and prints the verdict tables of the rows that a run printed.
pub(super) fn start() {
    let settings = Settings::parse();
    if !settings.table.is_empty() {
        match rows_of(&settings.table) {
            Ok(table) => print_tables(&table, &settings.ours),
            Err(problem) => {
                eprintln!("armvqsort: {problem}");
                std::process::exit(1);
            }
        }
        return;
    }
    println!("{HEADER}");
    // The arrays of the rows stand in the stack of the thread of the run, so the thread needs
    // a large stack.
    run_with_stack(STACK, move || walk(&settings));
}

#[cfg(test)]
mod tests {
    use std::fmt::Debug;

    use super::*;

    /// A row is `slower` only when the row takes more than 3 % and more than three standard
    /// deviations more time than the fastest rival of the row, so a rival that is a hair faster
    /// keeps the verdict `ok`, and a rival that is far faster does not.
    #[test]
    fn a_verdict_needs_both_the_percent_and_the_spread_margin() {
        let row = |mean, sd| Pooled {
            mean,
            sd,
            samples: 15,
        };
        let (ours, near, fast) = (row(100.0, 1.0), row(97.0, 0.1), row(60.0, 0.5));
        assert!(
            matches!(verdict(&ours, &[("highway-vqsort", &near)]), Verdict::Ok),
            "a rival that is faster inside three standard deviations is no slower row"
        );
        assert!(
            matches!(
                verdict(&ours, &[("highway-vqsort", &fast), ("rust-sort_unstable", &near)]),
                Verdict::Slower { rival, .. } if rival == "highway-vqsort"
            ),
            "a rival that takes two thirds of the time of the row makes the row slower"
        );
        assert!(
            matches!(verdict(&ours, &[]), Verdict::Missing),
            "a row with no rival answers nothing"
        );
        // The rival without a time could be the fastest, so a near rival decides nothing. A rival
        // that takes less time by both margins decides the row all the same.
        let busy = pool(&[]);
        let rivals = [("highway-vqsort", &busy), ("rust-sort_unstable", &near)];
        assert_eq!(verdict(&ours, &rivals).text(), "not measured");
        let rivals = [("highway-vqsort", &busy), ("rust-sort_unstable", &fast)];
        assert!(matches!(verdict(&ours, &rivals), Verdict::Slower { .. }));
        assert_eq!(busy.text(), "not measured");
        assert_eq!(verdict(&busy, &rivals[1..]).text(), "not measured");
        // One repetition says nothing about the spread, on either side of the compare.
        let once = pool(&[(timing::Report::of(&mut [60.0]), 1)]);
        assert_eq!(once.text(), "60.00 ± NaN");
        let rivals = [("highway-vqsort", &once)];
        assert_eq!(verdict(&ours, &rivals).text(), "not measured");
        assert_eq!(
            verdict(&once, &[("highway-vqsort", &near)]).text(),
            "not measured"
        );
        // 60 ns against 100 ns is 40 % less time, and not the 67 % that 100 ns lies above 60 ns.
        let text = verdict(&ours, &[("highway-vqsort", &fast)]).text();
        assert!(text.contains("takes 40.0 % less time than ours"), "{text}");
    }

    /// Pooling three processes of one row keeps every sample: the mean of equal means is that
    /// mean, and the count of samples is the sum of the three counts.
    #[test]
    fn pooling_keeps_every_sample_of_the_three_processes() {
        let one = timing::Report {
            fastest: 9.0,
            middle: 10.0,
            mean: 10.0,
            sd: 1.0,
            spread: 1.1,
        };
        let pooled = pool(&[(one, 5), (one, 5), (one, 5)]);
        assert_eq!(pooled.samples, 15);
        assert!((pooled.mean - 10.0).abs() < 1e-9, "{}", pooled.mean);
        assert!(
            (pooled.sd - 1.0).abs() < 0.2,
            "three processes of one mean and one spread pool to that spread, not to {}",
            pooled.sd
        );
    }

    /// Every word of the `--rows`, `--shapes`, `--families` and `--orders` options reads back
    /// as the row, shape, family or order that the word names, and a word that names none is
    /// refused.
    #[test]
    fn the_option_words_name_one_row_shape_family_or_order_each() {
        fn reads_back<T: Copy + PartialEq + Debug + Send + Sync>(
            all: &'static [T],
            word: fn(T) -> &'static str,
        ) {
            for &item in all {
                assert_eq!(one_of(all, word)(word(item)), Ok(item));
            }
            assert!(one_of(all, word)("nothing").is_err());
        }
        reads_back(&ROWS, Row::word);
        reads_back(&SHAPES, Shape::word);
        reads_back(&FAMILIES, Family::word);
        reads_back(&ORDERS, order_word);
    }

    /// A listing row exists at a generated size alone, because no listing of the project
    /// holds another length: a run that asks for a listing at a long length times nothing,
    /// while the row of the drop-in sort reaches that length.
    #[test]
    fn a_listing_row_only_exists_at_a_generated_size() {
        let run = Settings::parse_from(["armvqsort"]);
        assert!(run.wants("u32", Row::Dropin, 1_000));
        assert!(!run.wants("u32", Row::Neon, 1_000));
        assert!(run.wants("u32", Row::Neon, 16));
        assert!(!run.wants("u32", Row::Neon, 15));
        assert!(!run.wants("u32", Row::KvDropin, 15));
    }

    /// The run times the listing rows of a generated function at the types, the sizes and the
    /// orders of the run alone.
    #[test]
    fn a_generated_function_row_is_timed_for_its_own_type_size_and_order_only() {
        let run = Settings::parse_from(["armvqsort", "--types", "u32", "--orders", "ascending"]);
        assert!(listing_of_type(&run, "u32", 16, Order::Ascending));
        assert!(!listing_of_type(&run, "u32", 16, Order::Descending));
        assert!(!listing_of_type(&run, "u64", 16, Order::Ascending));
        assert!(!listing_of_type(&run, "u32", 15, Order::Ascending));
        assert!(listing_of_type(&run, "u32", 128, Order::Ascending));
    }

    /// Every row but the two listing rows gives the family of the row the lengths of the run, so
    /// a run that names one baseline alone times that baseline.
    #[test]
    fn a_run_of_one_baseline_times_the_lengths_of_the_run() {
        for (row, family) in [
            (Row::Rust, Family::Plain),
            (Row::Vqsort, Family::Plain),
            (Row::KvRust, Family::KeyValue),
        ] {
            let line = [
                "armvqsort",
                "--rows",
                row.word(),
                "--sizes",
                "16,64",
                "--long-sizes",
                "1000",
            ];
            let run = Settings::parse_from(line);
            assert_eq!(
                wanted_sizes(&run, "u32", family),
                [16, 64, 1_000],
                "{}",
                row.word()
            );
        }
    }

    /// The header names the columns of a printed row, which `--table` and a spreadsheet read
    /// (rule 9 of `docs/design-rules.md`).
    #[test]
    fn the_header_line_names_the_columns_a_row_prints() {
        assert_eq!(
            HEADER,
            "element,size,shape,order,family,implementation,mode,reps,mean_ns,sd_ns,min_ns,\
             median_ns,spread,ns_per_value,note"
        );
    }

    /// A line that holds no row is read as nothing: the header, a row that nothing timed, and
    /// a line cut short all answer `None`, while the line of a measured row answers the key,
    /// the implementation and the report of the row.
    #[test]
    fn a_line_of_a_run_is_read_by_the_columns_it_holds() {
        assert!(read_row(HEADER).is_none());
        assert!(
            read_row("u32,16,random,ascending,plain,highway-vqsort,throughput,5,,,,,,,,,")
                .is_none()
        );
        assert!(read_row("u32,16,random").is_none());
        let (key, implementation, sample) = read_row(
            "u32,16,random,ascending,plain,sortnet-sort,throughput,5,80.0,0.5,79.0,80.5,1.0,\
             5.0,",
        )
        .expect("the line of a measured row");
        assert_eq!(key, "u32,16,random,ascending,plain");
        assert_eq!(implementation, "sortnet-sort");
        let (report, reps) = sample.expect("the report of a measured row");
        assert_eq!(reps, 5);
        assert_eq!(report.mean, 80.0);
        assert_eq!(report.sd, 0.5);
        // A run of one repetition prints no deviation, and the time of the row still counts.
        let (_, _, sample) = read_row(
            "u32,16,random,ascending,plain,sortnet-sort,throughput,1,80.0,NaN,80.0,80.0,1.0,\
             5.0,",
        )
        .expect("the line of a row of one repetition");
        let (report, reps) = sample.expect("the report of one repetition");
        assert_eq!((report.mean, report.sd, reps), (80.0, 0.0, 1));
        // A busy machine took the times of a line with the note, so the line has no report.
        let (_, _, sample) = read_row(
            "u32,16,random,ascending,plain,sortnet-sort,throughput,5,80.0,0.5,79.0,80.5,1.3,\
             5.0,not measured",
        )
        .expect("the line of a row that a busy machine timed");
        assert!(sample.is_none());
    }
}
