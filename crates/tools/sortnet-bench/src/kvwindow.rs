//! Which of the two routes of the key-value drop-in sort sorts a count of pairs faster, and
//! what each of them costs beside the two sorts a caller of two slices would otherwise reach
//! for: Rust's sort of the `(key, value)` pairs, and Intel's `keyvalue_qsort`.
//!
//! The masked listing of the largest size of the key-value family does the same work at 129
//! pairs as at 256, while the split rounds of the long-list sort cost more the more pairs they
//! split, so the two times cross once inside the counts that one listing covers. Which side of
//! the cross a count belongs on is a measured answer, and this program times both routes of one
//! count on one machine to give it. The rows named `listing` and `split` are the two candidate
//! routes; the row named `kvdropin` is the library call a program makes.
//!
//! One row is one implementation, one pair of types, one count of pairs, one order and one mode.
//! A row prints the fastest and the middle of `--repetitions` timed blocks, the spread of those
//! blocks, the nanoseconds one pair costs, and a note. A row whose blocks differ by a quarter or
//! more carries the note `not measured`, because a machine that was busy throughout says nothing
//! about the code. Intel's key-value sort answers the ascending order alone, as the rows of
//! `kvlongsort` time it, so it has no row of the descending order.
//!
//! The two arrays of a row are built as `crates/tools/sortnet-bench/src/kv.rs` builds the arrays of its rows:
//! each of them an aligned array, the keys drawn from the whole range of the type and the value
//! of each place holding the place that key entered at, which is the argsort input of design
//! decision D18. It lets every row be checked before it is timed: the keys come out as the
//! reference sort leaves them, and the key that stands at a place is the key the value there
//! names. Every row of one pair of types, one count, one order and one mode sorts the same pairs,
//! because each draw starts from the same seed.
//!
//! Run it pinned, on the logical processor the timings of this repository always name, three
//! times over, and keep the fastest block of each row:
//!
//! ```text
//! powershell -NoProfile -Command \
//!   "[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity=[IntPtr]4; \
//!    [System.Diagnostics.Process]::GetCurrentProcess().PriorityClass='High'; \
//!    cargo +<toolchain> run --release --bin kvwindow -- --counts 161-200 --types u64"
//! ```
//!
//! # Options
//!
//! * `--counts=129-256` or `--counts=200,256` — the counts of pairs to time, each of which the
//!   run must hold an array for.
//! * `--types=u32,i32,f32,u64,i64,f64` — the pairs of types to time, each value of its key's own
//!   width.
//! * `--modes=throughput,latency` — how the rows call their sort (design decision D9).
//! * `--orders=ascending,descending` — the orders to time.
//! * `--rows=kvdropin,rust-sort_pairs,x86-simd-sort-keyvalue`: the rows to time. A run
//!   times `before`, `listing` and `split`, the route of the largest size alone and the two
//!   candidate routes of a window, only when this option names them.
//! * `--repetitions=3` — the timed blocks of one row.
//! * `--seed=0x5EED`: the seed the check of a row draws its keys from, a decimal number or a
//!   hexadecimal one that starts with `0x`. The default is the seed every run starts from,
//!   so two runs of one command check the same pairs. The pairs a row times always start at
//!   `SEED`, so two builds of one row time the same pairs.
//! * `--no-check` — skip the check that a row keeps every pair before it is timed, which is what
//!   design decision D9 asks of a timed row.

use std::cmp::Ordering;
use std::env;
use std::process::ExitCode;

use sortnet_mlir::{Avx512, KvElement, Order, sort_kv};
use sortnet_testkit::carried::{kept_every_pair, position_of};
use sortnet_testkit::timing::{self, Mode};
use sortnet_testkit::{Element, Rng, expected};

#[macro_use]
#[path = "longlist.rs"]
mod longlist;

use longlist::{Shared, listed, note, reference_order, run_with_stack, words};

/// The range reader of `--counts` and the words of a run whose line does not parse. The
/// rest of that module reads the shared options of the other programs, which this program
/// reads for itself.
#[allow(dead_code, reason = "this program reads its own options")]
#[path = "args.rs"]
mod args;

#[path = "pair.rs"]
mod pair;

use pair::Pair;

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

/// What one row calls.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Row {
    /// The key-value drop-in sort of the library, which is the route its own counts choose.
    KvDropin,
    /// Rust's sort of the `(key, value)` pairs.
    Rust,
    /// Intel's `keyvalue_qsort`, timed in the ascending order alone.
    Xss,
    /// The masked listing of the largest size of the key-value family.
    Listing,
    /// The split rounds of the long-list sort, which answer for a pair of a window by splitting
    /// it and handing each part to the listing of the size that holds it.
    Split,
    /// The pair sorted by the largest size of the family alone: the masked listing of that
    /// size where it holds the pair, and the split rounds above it. [`Row::KvDropin`] may take
    /// a pair of a window instead, and this row says what that choice costs.
    Before,
}

impl Row {
    /// `word` is the name of the row in the table.
    fn word(self) -> &'static str {
        match self {
            Row::KvDropin => "kvdropin",
            Row::Rust => "rust-sort_pairs",
            Row::Xss => "x86-simd-sort-keyvalue",
            Row::Listing => "listing",
            Row::Split => "split",
            Row::Before => "before",
        }
    }
}

/// The rows `--rows` can name.
const ROWS: [Row; 6] = [
    Row::KvDropin,
    Row::Before,
    Row::Rust,
    Row::Xss,
    Row::Listing,
    Row::Split,
];

/// The rows a run times when `--rows` names none, in the order they print: the library call
/// and the two sorts a caller would otherwise reach for.
const DEFAULT_ROWS: [Row; 3] = [Row::KvDropin, Row::Rust, Row::Xss];

/// The modes of the table, in the order they print.
const MODES: [Mode; 2] = [Mode::Throughput, Mode::Latency];

/// The orders of the table, in the order they print.
const ORDERS: [Order; 2] = [Order::Ascending, Order::Descending];

/// The largest count of pairs this program holds an array for, the last count of the list of
/// [`walk`].
const LARGEST_COUNT: usize = 1_000;

/// The words that name the options of this program.
const USAGE: &str = "kvwindow [--counts=A-B,N,...] [--types=T,...] [--modes=M,...] \
                     [--orders=O,...] [--rows=R,...] [--repetitions=N] [--seed=N] [--no-check]";

/// The settings of one run.
struct Settings {
    counts: Vec<usize>,
    types: Vec<String>,
    modes: Vec<Mode>,
    orders: Vec<Order>,
    rows: Vec<Row>,
    /// The options the three long tables share: the timed blocks, the seed and the check.
    shared: Shared,
}

impl Settings {
    /// `from_args` reads the options above out of `arguments`, and returns the words that
    /// say what is wrong with a `--counts` it cannot read.
    fn from_args(arguments: impl Iterator<Item = String>) -> Result<Settings, String> {
        let mut counts = (129..=256).collect();
        let mut types = vec![
            "u32".to_owned(),
            "i32".to_owned(),
            "f32".to_owned(),
            "u64".to_owned(),
            "i64".to_owned(),
            "f64".to_owned(),
        ];
        let mut modes = MODES.to_vec();
        let mut orders = ORDERS.to_vec();
        let mut rows = DEFAULT_ROWS.to_vec();
        let mut shared = Shared::new(3);
        for argument in arguments {
            let (name, value) = argument.split_once('=').unwrap_or((argument.as_str(), ""));
            match name {
                "--counts" => counts = counts_of(value)?,
                "--types" => types = listed(value).expect("every type is a name"),
                "--modes" => {
                    modes = words(value, "--modes", &MODES, Mode::word, "a mode");
                }
                "--orders" => {
                    orders = words(value, "--orders", &ORDERS, order_word, "an order");
                }
                "--rows" => {
                    rows = words(value, "--rows", &ROWS, Row::word, "a row");
                }
                other => {
                    if !shared.option(other, value) {
                        panic!("unknown option {other}");
                    }
                }
            }
        }
        Ok(Settings {
            counts,
            types,
            modes,
            orders,
            rows,
            shared,
        })
    }
}

/// `counts_of` reads the comma separated counts of `--counts`, each a count of pairs or a
/// closed range `A-B` of them, and returns the words that say what is wrong with a count it
/// cannot read.
fn counts_of(value: &str) -> Result<Vec<usize>, String> {
    let mut counts = Vec::new();
    for word in value.split(',').filter(|word| !word.is_empty()) {
        if word.contains('-') {
            let (first, last) = args::span("--counts", word, LARGEST_COUNT)?;
            counts.extend(first..=last);
        } else {
            let count = word
                .parse()
                .map_err(|_| format!("--counts takes counts and ranges A-B, not {word}"))?;
            counts.push(count);
        }
    }
    Ok(counts)
}

/// `order_word` is the name of `order` in the `order` column.
fn order_word(order: Order) -> &'static str {
    match order {
        Order::Ascending => "ascending",
        Order::Descending => "descending",
    }
}

/// The order the rows of one key type put their keys in, which is the order the key-value
/// drop-in sort puts them in: the order of the type for an integer key, and `total_cmp` for a
/// float key, the order of design decision D3.
trait PairOrder: Element {
    /// `FLOAT` says whether the type has a NaN, which the two orders of design decision D3
    /// disagree on.
    const FLOAT: bool;
    /// `compare` returns the order of `a` and `b` in the ascending order of the pair.
    fn compare(a: &Self, b: &Self) -> Ordering;
}

/// `pair_order!` writes the compare of one key type beside the compare the library gives the
/// same keys, so that a row and the library agree on one order.
macro_rules! pair_order {
    ($($ty:ty => $float:literal, $compare:expr),* $(,)?) => {$(
        impl PairOrder for $ty {
            const FLOAT: bool = $float;

            fn compare(a: &Self, b: &Self) -> Ordering {
                let compare: fn(&Self, &Self) -> Ordering = $compare;
                compare(a, b)
            }
        }
    )*};
}

pair_order! {
    u32 => false, |a: &u32, b: &u32| a.cmp(b),
    i32 => false, |a: &i32, b: &i32| a.cmp(b),
    f32 => true, |a: &f32, b: &f32| a.total_cmp(b),
    u64 => false, |a: &u64, b: &u64| a.cmp(b),
    i64 => false, |a: &i64, b: &i64| a.cmp(b),
    f64 => true, |a: &f64, b: &f64| a.total_cmp(b),
}

/// The program of a run: the tokens of the two baselines and the settings.
struct Table {
    cpu: Avx512,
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
        call: &mut Pair<Key, Value, N>,
    ) where
        Key: PairOrder + KvElement<Value = Value> + XssKeyValue<Value = Value>,
        Value: Element,
    {
        let sorted = match row {
            Row::KvDropin => {
                sort_kv(&mut call.keys.0, &mut call.carried.0, order);
                true
            }
            Row::Listing => {
                Key::sort_generated(self.cpu, &mut call.keys.0, &mut call.carried.0, order)
            }
            Row::Split => self.splits::<Key, Value, N>(order, call),
            // The largest size of the family on its own: the listing of that size where it
            // holds the pair, and the split rounds of the long-list sort above it.
            Row::Before => {
                let listed =
                    Key::sort_generated(self.cpu, &mut call.keys.0, &mut call.carried.0, order);
                listed || self.splits::<Key, Value, N>(order, call)
            }
            Row::Rust => {
                let mut pairs: Vec<(Key, Value)> = call
                    .keys
                    .0
                    .iter()
                    .copied()
                    .zip(call.carried.0.iter().copied())
                    .collect();
                pairs.sort_unstable_by(|a, b| Key::compare(&a.0, &b.0));
                if let Order::Descending = order {
                    pairs.reverse();
                }
                for (at, (key, value)) in pairs.into_iter().enumerate() {
                    call.keys.0[at] = key;
                    call.carried.0[at] = value;
                }
                true
            }
            Row::Xss => {
                let xss = self.xss.expect("the baseline ran");
                Key::keyvalue(xss, &mut call.keys.0, &mut call.carried.0);
                true
            }
        };
        assert!(
            sorted,
            "{} declined {N} pairs of {}",
            row.word(),
            std::any::type_name::<Key>(),
        );
    }

    /// `splits` hands a pair to the split rounds of the long-list sort, at whatever count the
    /// rounds of the pair take it below the largest listing.
    fn splits<Key, Value, const N: usize>(
        &self,
        order: Order,
        call: &mut Pair<Key, Value, N>,
    ) -> bool
    where
        Key: PairOrder + KvElement<Value = Value> + XssKeyValue<Value = Value>,
        Value: Element,
    {
        Key::sort_long_pairs(
            self.cpu,
            &mut call.keys.0,
            &mut call.carried.0,
            order,
            LARGEST_LISTING,
        )
    }

    /// `timed` times one row and prints it. Every row of one pair of types, count, order and
    /// mode sorts the same pairs, because each draw starts from the same seed.
    fn timed<Key, Value, const N: usize>(
        &mut self,
        element: &str,
        row: Row,
        order: Order,
        mode: Mode,
    ) where
        Key: PairOrder + KvElement<Value = Value> + XssKeyValue<Value = Value>,
        Value: Element + TryFrom<usize> + TryInto<usize>,
    {
        if row == Row::Xss && self.xss.is_none() {
            println!(
                "{element},{N},{},{},,,,'not measured': x86-simd-sort has no key-value \
                 sort here",
                row.word(),
                order_word(order),
            );
            return;
        }
        // Intel's key-value sort answers with its own order for a float key, which takes a NaN
        // for the greatest value of the type where design decision D3 takes it for the least, so
        // the pairs of that row cannot be checked against ours. Every other row is checked, and
        // that row only ever prints beside the rows that were.
        if self.settings.shared.check && !(row == Row::Xss && Key::FLOAT) {
            let mut entered = Pair::<Key, Value, N>::blank();
            let seed = self.settings.shared.seed;
            entered.draw(&mut Rng::new(seed));
            let keys_in = entered.keys.0;
            let wanted = expected(&keys_in, reference_order(order));
            let mut answer = entered;
            self.call(row, order, &mut answer);
            assert!(
                kept_every_pair(
                    &keys_in,
                    &wanted,
                    Some(&answer.keys.0),
                    answer.carried.0.map(position_of),
                ),
                "{} does not keep every pair of {N} {element} keys in {order:?} \
                 (seed {seed:#X})",
                row.word(),
            );
        }
        let repetitions = self.settings.shared.repetitions;
        let empty = Pair::<Key, Value, N>::blank();
        let mut draw = |call: &mut Pair<Key, Value, N>, rng: &mut Rng| call.draw(rng);
        let mut sort = |call: &mut Pair<Key, Value, N>| self.call(row, order, call);
        let mut times = timing::timed(repetitions, mode, empty, &mut draw, &mut sort);
        let name = format!(
            "{element} {N} {} {} {}",
            order_word(order),
            row.word(),
            mode.word()
        );
        let report = timing::report(&mut times, &name, mode.word());
        println!(
            "{element},{N},{},{},{},{:.3},{:.3},{:.3},{:.3},{}",
            order_word(order),
            row.word(),
            mode.word(),
            report.fastest,
            report.middle,
            report.spread,
            report.fastest / f64::from(N as u32),
            note(&report),
        );
    }
}

/// The largest count of pairs a generated key-value listing holds. The dispatcher of a pair
/// declines every longer pair, and the split rounds take a pair from one past it.
const LARGEST_LISTING: usize = 256;

/// The largest count of pairs a listing narrower than [`LARGEST_LISTING`] holds. A pair of that
/// count or a shorter one goes to the listing of the size that holds it, which does less work
/// than the listing of 256 pairs does, so the two candidates of the sweep do not meet there.
const NARROWEST_LARGEST: usize = 128;

/// `each` times every row of one count of pairs of one pair of types, in every order and mode of
/// the run.
fn each<Key, Value, const N: usize>(table: &mut Table, element: &str)
where
    Key: PairOrder + KvElement<Value = Value> + XssKeyValue<Value = Value>,
    Value: Element + TryFrom<usize> + TryInto<usize>,
{
    let rows = table.settings.rows.clone();
    let modes = table.settings.modes.clone();
    let orders = table.settings.orders.clone();
    for &order in &orders {
        for &mode in &modes {
            for &row in &rows {
                // Intel's key-value sort answers the ascending order alone.
                if row == Row::Xss && order == Order::Descending {
                    continue;
                }
                // The largest listing of the family holds 256 pairs and declines a longer pair,
                // and the rounds answer for no pair a narrower listing still holds, so neither
                // candidate has a row of the other's counts.
                if row == Row::Listing && N > LARGEST_LISTING {
                    continue;
                }
                if row == Row::Split && N <= NARROWEST_LARGEST {
                    continue;
                }
                // A call of two pairs runs one compare-exchange in the library of both sides of
                // the window, so the two routes of that count are one call.
                if row == Row::Before && N < 3 {
                    continue;
                }
                table.timed::<Key, Value, N>(element, row, order, mode);
            }
        }
    }
}

/// `walk` times one pair of types at every count of the run. The arrays of a count are a type,
/// so the counts are named here and nowhere else.
fn walk<Key, Value>(table: &mut Table, element: &str)
where
    Key: PairOrder + KvElement<Value = Value> + XssKeyValue<Value = Value>,
    Value: Element + TryFrom<usize> + TryInto<usize>,
{
    let wanted = table.settings.counts.clone();
    for &count in &wanted {
        by_length!(count, "pairs", N => each::<Key, Value, N>(table, element);
            2, 3, 4, 5, 8, 16, 17, 32, 64, 100, 127,
            128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140,
            141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156,
            157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172,
            173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188,
            189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204,
            205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220,
            221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236,
            237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252,
            253, 254, 255, 256, 257, 300, 512, 513, 1_000);
    }
}

pair_types_run!(Table, walk);

pub(super) fn start() -> ExitCode {
    let settings = match Settings::from_args(env::args().skip(1)) {
        Ok(settings) => settings,
        Err(problem) => return args::usage(&problem, "sortnet-bench kvwindow", USAGE),
    };
    let token = Avx512::detect().expect("the key-value routes need the AVX-512 feature set");
    let xss = Xss::detect(Some(token));
    let table = Table {
        cpu: token,
        xss,
        settings,
    };
    println!("element,count,order,route,mode,fastest_ns,middle_ns,spread,ns_per_pair,note");
    // The rows of the largest count hold two arrays of 256 values of eight bytes each, and the
    // check of a row builds a vector of their pairs beside them.
    run_with_stack(64 << 20, move || run(table));
    ExitCode::SUCCESS
}
