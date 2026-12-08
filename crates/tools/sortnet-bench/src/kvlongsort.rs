//! Times the key-value sort of the drop-in above the largest size of the key-value family
//! against the two sorts a caller of two slices would otherwise reach for: Rust's sort of the
//! `(key, value)` pairs, and Intel's `keyvalue_qsort`. The key-value drop-in sort takes a pair
//! from one value past that size (`crates/sort-functions/sortnet-mlir/src/kvdropin.rs`), so every row of this
//! table is above 256 pairs, and the row of the drop-in sort is the library call a program
//! makes, not a copy of its code.
//!
//! One row is one implementation, one pair of types, one count of pairs, one shape of the keys
//! and one order. A row prints the fastest and the middle of `--repetitions` timed blocks, the
//! spread of those blocks, the nanoseconds one pair costs, and a note. A row whose blocks
//! differ by a fifth or more carries the note `not measured`, because a machine that was busy
//! throughout says nothing about the code. Intel's key-value sort answers the ascending order
//! alone, as the rows of `longsort` time it, so it has no row of the descending order.
//!
//! The value of each place holds the place its own key entered at, which is the argsort input
//! of design decision D18. It lets every row be checked before it is timed: the keys come out as
//! the reference sort leaves them, and the key that stands at a place is the key the value
//! there names. The two arrays of a row are the whole call: neither is copied into an aligned
//! array first, and neither starts at a 64-byte boundary, which is what a caller hands the
//! drop-in sort.
//!
//! Three shapes of keys reach the table. `random` draws every key from the whole range of the
//! type. `few` draws every key from a few of them, so that equal keys are common. `sorted`
//! leaves the keys already in the order the row asks for, which is the best case of a split
//! that takes the middle of the part as its pivot. Every row of one pair of types, one count
//! and one shape sorts the same pairs, because the draw of each starts from the same seed.
//!
//! The check of a row draws its keys as ordinary values rather than as every bit pattern, as
//! `longsort` does: `random` hands a float key every pattern there is, and two sorts that
//! disagree about where a not-a-number belongs are both sorted. The timed fill keeps `random`.
//!
//! Run it pinned, on the logical processor the timings of this repository always name, three
//! times over, and keep the fastest block of each row:
//!
//! ```text
//! powershell -NoProfile -Command \
//!   "[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity=[IntPtr]524288; \
//!    [System.Diagnostics.Process]::GetCurrentProcess().PriorityClass='High'; \
//!    cargo +<toolchain> run --release --bin kvlongsort -- --repetitions 31"
//! ```
//!
//! # Options
//!
//! * `--sizes=257,300,384,512,513,1000,4096,16384,65536,1000000` — the counts of pairs to
//!   time, which must all be counts this program holds an array for.
//! * `--types=u32,i32,f32,u64,i64,f64` — the key types to time, each beside a value of its own
//!   width.
//! * `--keys=random,few,sorted` — the shapes of keys to time.
//! * `--repetitions=31` — the timed blocks of one row.
//! * `--seed=0x5EED`: the seed the run draws its keys from, a decimal number or a
//!   hexadecimal one that starts with `0x`. The default is the seed every run starts from,
//!   so two runs of one command sort the same pairs.
//! * `--rows=kvdropin,rust-sort_pairs,x86-simd-sort-keyvalue` — the rows to time.
//! * `--no-check` — skip the check that a row keeps every pair before it is timed, which is
//!   what design decision D9 asks of a timed row.

use std::cmp::Ordering;
use std::env;

use sortnet_mlir::{Avx512, KvElement, Order, sort_kv};
use sortnet_testkit::carried::{indices, kept_every_pair, position_of};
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
    reason = "the plain and the argsort calls of that library belong to the other benchmark, \
              which includes the same module"
)]
#[path = "xss.rs"]
mod xss;

use xss::{Xss, XssKeyValue};

/// The stack of the run. The two arrays of the largest row hold a million pairs of eight bytes
/// each, and they stand in the stack of the thread that times them.
const STACK: usize = 192 << 20;

/// What one row calls.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Row {
    /// The key-value drop-in sort of the library, which is the split rounds above the largest
    /// size of the key-value family.
    KvDropin,
    /// Rust's sort of the `(key, value)` pairs, which is what a caller holding two slices
    /// builds when it sorts them with Rust.
    Rust,
    /// Intel's `keyvalue_qsort`, which is timed in the ascending order alone.
    Xss,
}

impl Row {
    /// `word` is the name of the row in the table.
    fn word(self) -> &'static str {
        match self {
            Row::KvDropin => "kvdropin",
            Row::Rust => "rust-sort_pairs",
            Row::Xss => "x86-simd-sort-keyvalue",
        }
    }
}

/// The rows of the table, in the order they print.
const ROWS: [Row; 3] = [Row::KvDropin, Row::Rust, Row::Xss];

/// The shape of the keys of a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    /// Every key drawn from the whole range of the type.
    Random,
    /// Every key drawn from a few of them, so that equal keys are common.
    Few,
    /// The keys already in the order the row asks for.
    Sorted,
}

impl Shape {
    /// `word` is the name of the shape in the `keys` column of the table.
    fn word(self) -> &'static str {
        match self {
            Shape::Random => "random",
            Shape::Few => "few",
            Shape::Sorted => "sorted",
        }
    }
}

/// The shapes of the keys of the table, in the order they print.
const SHAPES: [Shape; 3] = [Shape::Random, Shape::Few, Shape::Sorted];

/// The settings of one run.
struct Settings {
    sizes: Vec<usize>,
    types: Vec<String>,
    keys: Vec<Shape>,
    rows: Vec<Row>,
    /// The options the three long tables share: the timed blocks, the seed and the check.
    shared: Shared,
}

impl Settings {
    /// `from_args` reads the options above out of `arguments`.
    fn from_args(arguments: impl Iterator<Item = String>) -> Settings {
        let mut sizes = vec![
            257usize, 300, 384, 512, 513, 1_000, 4_096, 16_384, 65_536, 1_000_000,
        ];
        let mut types = vec![
            "u32".to_owned(),
            "i32".to_owned(),
            "f32".to_owned(),
            "u64".to_owned(),
            "i64".to_owned(),
            "f64".to_owned(),
        ];
        let mut keys = SHAPES.to_vec();
        let mut rows = ROWS.to_vec();
        let mut shared = Shared::new(31);
        for argument in arguments {
            let (name, value) = argument.split_once('=').unwrap_or((argument.as_str(), ""));
            match name {
                "--sizes" => sizes = listed(value).expect("every size is a number"),
                "--types" => types = listed(value).expect("every type is a name"),
                "--keys" => keys = words(value, "--keys", &SHAPES, Shape::word, "shape of keys"),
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
            keys,
            rows,
            shared,
        }
    }
}

/// The order the rows of one key type put their keys in, which is the order the key-value
/// drop-in sort puts them in: the order of the type for an integer key, and `total_cmp` for a
/// float key, the order of design decision D3.
trait PairOrder: Element {
    /// `below` tells whether `a` sorts before `b` in the ascending order of the pair.
    fn below(a: &Self, b: &Self) -> bool;
}

/// `pair_order!` writes the compare of one key type beside the compare the library gives the
/// same keys, so that a row and the library agree on one order.
macro_rules! pair_order {
    ($($ty:ty => $compare:expr),* $(,)?) => {$(
        impl PairOrder for $ty {
            fn below(a: &Self, b: &Self) -> bool {
                let compare: fn(&Self, &Self) -> Ordering = $compare;
                compare(a, b) == Ordering::Less
            }
        }
    )*};
}

pair_order! {
    u32 => |a: &u32, b: &u32| a.cmp(b),
    i32 => |a: &i32, b: &i32| a.cmp(b),
    f32 => |a: &f32, b: &f32| a.total_cmp(b),
    u64 => |a: &u64, b: &u64| a.cmp(b),
    i64 => |a: &i64, b: &i64| a.cmp(b),
    f64 => |a: &f64, b: &f64| a.total_cmp(b),
}

/// The two arrays one call of a row takes: the keys it sorts and, beside each of them, the
/// place that key entered at.
#[derive(Clone, Copy)]
struct Call<Key, Value, const N: usize>
where
    Key: Element,
    Value: Element,
{
    keys: [Key; N],
    values: [Value; N],
}

/// The program of a run: the token of the baseline and the settings.
struct Table {
    xss: Option<Xss>,
    settings: Settings,
}

impl Table {
    /// `call` sorts the two arrays of `call` with `row` in `order`. A caller that holds the two
    /// arrays and reaches for Rust builds the pairs, sorts them and writes the arrays back,
    /// which is what the row of Rust does.
    fn call<Key, Value, const N: usize>(
        &self,
        row: Row,
        order: Order,
        call: &mut Call<Key, Value, N>,
    ) where
        Key: PairOrder + KvElement<Value = Value> + XssKeyValue<Value = Value>,
        Value: Element,
    {
        match row {
            Row::KvDropin => sort_kv(&mut call.keys, &mut call.values, order),
            Row::Rust => {
                let mut pairs: Vec<(Key, Value)> = call
                    .keys
                    .iter()
                    .copied()
                    .zip(call.values.iter().copied())
                    .collect();
                pairs.sort_unstable_by(|a, b| {
                    if Key::below(&a.0, &b.0) {
                        Ordering::Less
                    } else if Key::below(&b.0, &a.0) {
                        Ordering::Greater
                    } else {
                        Ordering::Equal
                    }
                });
                if let Order::Descending = order {
                    pairs.reverse();
                }
                for (at, (key, value)) in pairs.into_iter().enumerate() {
                    call.keys[at] = key;
                    call.values[at] = value;
                }
            }
            Row::Xss => {
                let xss = self.xss.expect("the baseline ran");
                Key::keyvalue(xss, &mut call.keys, &mut call.values);
            }
        }
    }

    /// `input` returns the two arrays a row starts from, drawn from the seed every row of the
    /// same pair of types, count of pairs and shape draws from. `checked` says whether the draw
    /// is the one of a check, which takes the ordinary values of a type: the edge list of a
    /// float holds two not-a-numbers, which one sort puts beside the infinities and another
    /// behind them, so no row can be held to a compare the three rows do not share. The few
    /// keys of a check come from a pool of eight such values, so that a check still runs the
    /// case of many equal keys.
    fn input<Key, Value, const N: usize>(
        &self,
        shape: Shape,
        order: Order,
        checked: bool,
    ) -> Call<Key, Value, N>
    where
        Key: PairOrder,
        Value: Element + TryFrom<usize>,
    {
        let mut rng = Rng::new(self.settings.shared.seed);
        let draw: fn(&mut Rng) -> Key = if checked { Key::ordinary } else { Key::random };
        let keys: [Key; N] = match shape {
            Shape::Few if checked => {
                let pool: Vec<Key> = (0..8).map(|_| Key::ordinary(&mut rng)).collect();
                std::array::from_fn(|at| pool[at % pool.len()])
            }
            Shape::Few => std::array::from_fn(|_| Key::small(&mut rng)),
            Shape::Random => std::array::from_fn(|_| draw(&mut rng)),
            Shape::Sorted => sorted(&mut rng, reference_order(order), draw),
        };
        Call {
            keys,
            values: indices(),
        }
    }

    /// `timed` times one row on `input` and prints it. `check` holds the pairs the row is
    /// checked on and the keys the reference sort gives them in `order`, or is `None` for a
    /// run without checks. The fill of the two arrays is untimed, so the row holds the sort
    /// alone.
    fn timed<Key, Value, const N: usize>(
        &mut self,
        element: &str,
        row: Row,
        order: Order,
        shape: Shape,
        input: &Call<Key, Value, N>,
        check: Option<(&Call<Key, Value, N>, &[Key])>,
    ) where
        Key: PairOrder + KvElement<Value = Value> + XssKeyValue<Value = Value>,
        Value: Element + TryFrom<usize> + TryInto<usize>,
    {
        if row == Row::Xss && self.xss.is_none() {
            println!(
                "{element},{N},{},{keys},{order:?},,,,'not measured': x86-simd-sort has no \
                 key-value sort here",
                row.word(),
                keys = shape.word(),
            );
            return;
        }
        let repetitions = self.settings.shared.repetitions;
        if let Some((checked, wanted)) = check {
            let mut answer = *checked;
            self.call(row, order, &mut answer);
            let seed = self.settings.shared.seed;
            assert!(
                kept_every_pair(
                    &checked.keys,
                    wanted,
                    Some(&answer.keys),
                    answer.values.iter().map(|&value| position_of(value)),
                ),
                "{N} pairs of {element} keys are not kept by {} in {order:?} over {shape:?} \
                 keys (seed {seed:#X})",
                row.word(),
            );
        }
        let empty: Call<Key, Value, N> = Call {
            keys: std::array::from_fn(|_| Key::zero_one(false)),
            values: std::array::from_fn(|_| Value::zero_one(false)),
        };
        let mut fill = |call: &mut Call<Key, Value, N>, _: &mut Rng| *call = *input;
        let mut timed_call = |call: &mut Call<Key, Value, N>| self.call(row, order, call);
        let mut times = timing::throughput(repetitions, empty, &mut fill, &mut timed_call);
        let name = format!("{element} {N} {shape:?} {order:?} {}", row.word());
        let report = timing::report(&mut times, &name, "");
        println!(
            "{element},{N},{},{keys},{order:?},{:.0},{:.0},{:.2},{:.3},{}",
            row.word(),
            report.fastest,
            report.middle,
            report.spread,
            report.fastest / f64::from(N as u32),
            note(&report),
            keys = shape.word(),
        );
    }
}

/// `walk` times every row of one pair of types at every count and shape of the run, in both
/// orders. The arrays of a count are a type, so the counts are named here and nowhere else.
fn walk<Key, Value>(table: &mut Table, element: &str)
where
    Key: PairOrder + KvElement<Value = Value> + XssKeyValue<Value = Value>,
    Value: Element + TryFrom<usize> + TryInto<usize>,
{
    let wanted = table.settings.sizes.clone();
    for &size in &wanted {
        by_length!(size, "pairs", N => each::<Key, Value, N>(table, element);
            257, 300, 384, 512, 513, 1_000, 4_096, 16_384, 65_536, 1_000_000);
    }

    /// `each` times every row of one count. Each draw starts from the seed of the run, so
    /// every row of one count, one shape and one order checks one input and times one input,
    /// drawn once for all of them.
    fn each<Key, Value, const N: usize>(table: &mut Table, element: &str)
    where
        Key: PairOrder + KvElement<Value = Value> + XssKeyValue<Value = Value>,
        Value: Element + TryFrom<usize> + TryInto<usize>,
    {
        let rows = table.settings.rows.clone();
        let shapes = table.settings.keys.clone();
        for order in [Order::Ascending, Order::Descending] {
            for &shape in &shapes {
                let input = table.input::<Key, Value, N>(shape, order, false);
                let checked = table
                    .settings
                    .shared
                    .check
                    .then(|| table.input::<Key, Value, N>(shape, order, true));
                let wanted = checked
                    .as_ref()
                    .map(|checked| expected(&checked.keys, reference_order(order)));
                let check = checked.as_ref().zip(wanted.as_deref());
                for &row in &rows {
                    // Intel's key-value sort answers the ascending order alone.
                    if row == Row::Xss && order == Order::Descending {
                        continue;
                    }
                    table.timed::<Key, Value, N>(element, row, order, shape, &input, check);
                }
            }
        }
    }
}

pair_types_run!(Table, walk);

pub(super) fn start() {
    let settings = Settings::from_args(env::args().skip(1));
    let token = Avx512::detect().expect("the key-value split rounds need the AVX-512 feature set");
    let xss = Xss::detect(Some(token));
    let table = Table { xss, settings };
    println!("element,pairs,implementation,keys,order,min_ns,median_ns,spread,ns_per_pair,note");
    // The two arrays of the largest row stand in the stack of this thread, so it needs a large
    // one.
    run_with_stack(STACK, move || run(table));
}
