//! The key-value rows of design decision D18: the generated functions that sort
//! keys and move a carried array beside the keys, beside the code that D18 names as
//! the alternatives. `cargo xtask bench --filter kv` times the functions.
//!
//! The run checks every row on one random input before the run times the row, as with
//! the rows of the plain sorts. The check asks the promise of design decision D18: the
//! keys come out as the reference sort leaves the keys, every position answers once,
//! and the key that stands at a position entered beside the position that the carried
//! array names there. The carried array starts as the positions `0 .. n - 1`, so
//! every function answers with the argsort indices, which is the case D18 cares
//! about.
//!
//! The `element` and `size` columns of a row name the type of the keys and the count
//! of the keys, and the `order` column says which way the function of the row sorts.
//! The catalog gives the family both orders, and the two orders of one pair type and
//! size are four rows apiece: the listing in each mode and Rust's comparison sort in
//! the throughput mode. The `implementation` column tells the code apart:
//!
//! - `sortnet-kv-<carried>-avx512`: the generated listing, where `<carried>` is
//!   the type of the carried values, so `sortnet-kv-u8-avx512` sorts `u32` keys
//!   and moves one `u8` beside each of the keys. One naming rule gives the two
//!   Arm rows of a function, `sortnet-kv-<carried>-neon` and
//!   `sortnet-kv-<carried>-sve2`, which an AArch64 Linux run times instead. The
//!   family stands at NEON and SVE2 at the counts where one 128-bit register
//!   holds both arrays, which are 16, 32 and 64 keys, and at AVX-512 alone at
//!   128 and 256 keys, so the two counts have no Arm row (design decisions D18 and
//!   D23). The `Sve2` token calls the NEON listing wherever `llvm-mca` models no
//!   faster SVE2 listing (design decision D23), so an `sve2` row can time the very
//!   code that the `neon` row of the function times. `generated/asm/sve2/` holds a
//!   listing of a function only where the two listings differ.
//! - The float keys of the family, whose listing compares the bits of a key as
//!   design decision D3 maps the bits, are timed on AArch64 Linux alone. The row of Rust's
//!   sort beside a float row compares that integer key too.
//! - `rust-sort_unstable_by_key-<carried>`: Rust's comparison sort of
//!   `(key, value)` pairs, timed in the throughput mode only, because the time of
//!   the comparison sort depends on the input, and the latency mode hands the
//!   comparison sort an array that the first call already sorted.
//! - `x86-simd-sort-keyvalue`: Intel's `keyvalue_qsort`. The library carries a
//!   value of the width of the key and nothing else, so the row is a baseline for
//!   `u32` and `u64` keys only.
//! - `x86-simd-sort-argsort`: Intel's `argsort`, for the two key widths of the
//!   key-value row. `argsort` answers with positions, leaves the keys in place, and
//!   keeps every position in 8 bytes whatever the width of the key.
//! - `sortnet-kv-dropin-<value>-avx512`: the key-value drop-in sort of design decision
//!   D21. The drop-in sort takes the two slices of a pair wherever the caller put the
//!   slices, sorts the slices with the masked listing of the smallest generated size
//!   that holds the slices, and keeps every pair. The rows of the drop-in sort also
//!   stand at the counts of the family below 16 and above 256, which no listing of the
//!   family reaches.
//!   `rust-sort_unstable_by_key-pairs-<value>` times Rust's comparison sort of the
//!   pairs beside the drop-in rows, which is the code that the drop-in sort falls
//!   back to.
//!
//! The two x86-simd-sort rows run in both modes at every size. The key-value sort of the
//! library reaches the sorting networks only up to 128 values and partitions above 128, so
//! the latency rows of 200 and of 256 keys sort an array that the call before already left
//! sorted; `docs/research-kv.md` records the case.
//!
//! The run times one plain sort as a control, under `sortnet-avx512-control`, so that
//! a busy machine shows in the run as the rows that the machine slows
//! (`bench/README.md`). A name of the control keeps the control out of the stored
//! rows of the plain sorts.

use std::cmp::Reverse;

use sortnet_mlir::Aligned;
#[cfg(sortnet_asm_x86)]
use sortnet_mlir::{Avx512, sort_kv_unstable_with_order};
use sortnet_testkit::carried::{kept_every_pair, position, position_of};
use sortnet_testkit::key::KeyDomain;
use sortnet_testkit::timing::Mode;
use sortnet_testkit::{Element, Order, Rng, expected};

use super::{Bench, Functions, named};
#[cfg(sortnet_asm_x86)]
use crate::pair::PairKey;
use crate::pair::{Carried, Pair};
#[cfg(sortnet_asm_x86)]
use crate::xss::{Xss, XssArgsort, XssKeyValue};

/// The data one key-value row times: the arrays of one call, drawn with the keys
/// of the generator and the carried array holding the positions `0 .. N - 1`.
trait Call<K, const N: usize>: Copy {
    /// Whether the call writes the sorted keys back. An argsort answers with the positions
    /// alone and leaves the keys as the caller wrote the keys, so the row of an argsort may
    /// not ask anything of the keys that the row hands back.
    const SORTS_KEYS: bool = true;

    /// `drawn` returns keys drawn from `rng` and the positions beside the keys.
    fn drawn(rng: &mut Rng) -> Self;
    /// `keys` returns the keys the call left behind.
    fn keys(&self) -> [K; N];
    /// `entered` returns, for every position, the position whose key the carried
    /// value standing there names.
    fn entered(&self) -> [usize; N];
}

impl<K: Element, C: Carried, const N: usize> Call<K, N> for Pair<K, C, N> {
    fn drawn(rng: &mut Rng) -> Self {
        Pair::drawn(rng, K::random)
    }

    fn keys(&self) -> [K; N] {
        self.keys.0
    }

    fn entered(&self) -> [usize; N] {
        self.carried.0.map(position_of)
    }
}

/// The input of [`Call`] again as a [`Pair`] in the single array that a comparison sort
/// takes: every key sits in a tuple beside the value that the key carries, so a swap of two tuples
/// moves the key and the value, which is what Rust's `sort_unstable_by_key` of a pair
/// sort does.
#[derive(Clone, Copy)]
struct Tuples<K, C, const N: usize>(Aligned<[(K, C); N]>);

impl<K: Element, C: Carried, const N: usize> Call<K, N> for Tuples<K, C, N> {
    fn drawn(rng: &mut Rng) -> Self {
        Self(Aligned(std::array::from_fn(|at| {
            (K::random(rng), position(at))
        })))
    }

    fn keys(&self) -> [K; N] {
        self.0.0.map(|(key, _)| key)
    }

    fn entered(&self) -> [usize; N] {
        self.0.0.map(|(_, value)| position_of(value))
    }
}

impl<K: KeyDomain, C, const N: usize> Tuples<K, C, N> {
    /// `sort` orders the pairs by key in `order`, moving every carried value exactly as the
    /// key beside the value moves. A key compares as the listing beside the row compares the
    /// key, which for a float is the order of design decision D3.
    fn sort(&mut self, order: Order) {
        match order {
            Order::Ascending => self.0.0.sort_unstable_by_key(|pair| pair.0.key()),
            Order::Descending => self.0.0.sort_unstable_by_key(|pair| Reverse(pair.0.key())),
        }
    }
}

/// The keys and the array of positions of an argsort row: Intel's argsort reads
/// the keys and answers with the positions of the sorted keys, so the keys stay
/// as the keys entered and every position takes 8 bytes.
#[cfg(sortnet_asm_x86)]
#[derive(Clone, Copy)]
struct Positions<K, const N: usize> {
    keys: Aligned<[K; N]>,
    arg: [usize; N],
}

#[cfg(sortnet_asm_x86)]
impl<K: Element, const N: usize> Call<K, N> for Positions<K, N> {
    const SORTS_KEYS: bool = false;

    fn drawn(rng: &mut Rng) -> Self {
        Self {
            keys: Aligned(std::array::from_fn(|_| K::random(rng))),
            arg: std::array::from_fn(|at| at),
        }
    }

    fn keys(&self) -> [K; N] {
        self.keys.0
    }

    fn entered(&self) -> [usize; N] {
        self.arg
    }
}

/// `promise_kept` tells whether one call over `keys_in` kept the promise of design
/// decision D18 in `order`: the keys came out as the reference sort of that order
/// leaves the keys, every position answered once, and the key that stands at a position
/// entered beside the position that the carried value of the position names. Equal keys
/// may part in any order, so the check asks which key a position names, never which
/// copy of the key.
fn promise_kept<K: Element, const N: usize, A: Call<K, N>>(
    keys_in: &[K; N],
    result: &A,
    order: Order,
) -> bool {
    kept_every_pair(
        keys_in,
        &expected(keys_in, order),
        A::SORTS_KEYS.then_some(&result.keys()[..]),
        result.entered(),
    )
}

impl Bench {
    /// `kv_row` checks that one call of `sort` keeps the promise of design decision
    /// D18 in `order`, times `sort` in `mode`, and prints one row. The time of a sort that
    /// loses a carried value means nothing, so such a sort stops the run. `element` names the
    /// type of the keys, and `implementation` the code that the row timed. `kv_row` is never
    /// inlined, so that the timing loop of each row compiles as a small function of
    /// the row.
    #[inline(never)]
    fn kv_row<K: Element, A: Call<K, N>, const N: usize>(
        &mut self,
        element: &str,
        implementation: &str,
        order: Order,
        mode: Mode,
        mut sort: impl FnMut(&mut A),
    ) {
        let row = named(element, N, order, implementation, mode);
        let mut call = A::drawn(&mut self.rng);
        let keys_in = call.keys();
        sort(&mut call);
        assert!(
            promise_kept(&keys_in, &call, order),
            "{row} does not keep every carried value beside its own key (seed {:#X} to repeat \
             the draw):\nkeys in  {keys_in:?}\nkeys out {:?}\ncarried  {:?}",
            self.args.seed,
            call.keys(),
            call.entered(),
        );
        self.time(&row, mode, call, |call, rng| *call = A::drawn(rng), sort);
    }
}

/// `walk` times every row of the family that the run's filter keeps: the generated
/// key-value functions with Rust's comparison sort of pairs beside each function, the
/// float keys of the family on AArch64 Linux, and the rows of [`x86_rows!`] on x86-64.
///
/// On x86-64 the run also times one plain sort before the first function of the family: the
/// AVX-512 listing of 64 `u32` keys, whose stored floor `bench/results` gives.
/// `bench/README.md` says what a row taken while the machine was busy looks like.
pub(crate) fn walk(bench: &mut Bench) {
    #[cfg(sortnet_asm_x86)]
    if let Some(token) = Avx512::detect()
        && FAMILY_FUNCTIONS
            .iter()
            .any(|(name, _)| bench.args.selects(name))
    {
        bench.measure::<u32, 64>(
            "u32",
            64,
            "sortnet-avx512-control",
            Order::Ascending,
            Mode::Throughput,
            |values| token.sort_u32_64_asc(values),
        );
    }
    bench.run(FAMILY_FUNCTIONS);
    #[cfg(sortnet_asm_arm)]
    bench.run(FLOAT_FUNCTIONS);
    #[cfg(sortnet_asm_x86)]
    for functions in X86_FUNCTIONS {
        bench.run(functions);
    }
}

/// `kv_listing!` hands the listing of one CPU feature set to [`kv_listing_rows!`] and writes
/// nothing for AVX2 and SSE4.2, whose listings have no row: the family is the study of the
/// AVX-512 path and of the two Arm paths (design decisions D18 and D23). A word that the
/// table of `sortnet_testkit::offer_at` lacks is a compile error rather than a row that is
/// quietly missing.
macro_rules! kv_listing {
    (avx2, $row:tt) => {};
    (sse42, $row:tt) => {};
    ($feature_set:ident, $row:tt) => {
        sortnet_testkit::offer_at!($feature_set, on_target kv_listing_rows!($row));
    };
}

/// `kv_listing_rows!` times both modes of one listing where the processor runs the feature
/// set of the listing, and sets `$timed`. Where `llvm-mca` models no faster SVE2 listing than
/// the NEON listing, the `Sve2` method calls the NEON listing, and the two rows time identical
/// code (design decision D23). The name of the row is the type of the carried array and the
/// word the generated list carries.
macro_rules! kv_listing_rows {
    ($token:path, $word:ident,
     ($bench:ident, $timed:ident, $key:ty, $carried:ty, $n:literal, $order:ident,
      $method:ident)) => {
        if let Some(token) = <$token>::detect() {
            $timed = true;
            for mode in [Mode::Throughput, Mode::Latency] {
                $bench.kv_row::<$key, Pair<$key, $carried, $n>, $n>(
                    stringify!($key),
                    concat!("sortnet-kv-", stringify!($carried), "-", stringify!($word)),
                    $order,
                    mode,
                    |call| token.$method(&mut call.keys, &mut call.carried),
                );
            }
        }
    };
}

/// `kv_family!` writes one timed function per line of a list of the family of design
/// decision D18, which times every listing of that function that the architecture of the
/// run assembles, in both modes, beside Rust's comparison sort of `(key, value)` pairs in
/// the throughput mode. A function without a timed listing has no Rust row either. A line
/// names the method, the type of the keys, the type of the
/// carried values, the length of the two arrays, the order the function sorts in, and
/// the CPU feature sets that build the function, each with the network that the listing
/// applies (design decisions D18 and D25). `$functions` names the list of the
/// timed functions. Each timed function stands alone, as in `sort_functions!`,
/// because LLVM needs over ten minutes to optimize one function that holds all of the
/// listings.
///
/// The name of the Rust row ends with the carried type because two functions of the family can
/// share a key type and a size, `u32`/`u32` and `u32`/`u8` at 16 keys for example, and the rows
/// of the two functions have to differ in the columns that identify a measurement.
macro_rules! kv_family {
    ($functions:ident,
     $($method:ident, $key:ty, $carried:ty, $n:literal, $order:ident,
       [$($feature_set:ident $spec:literal),* $(,)?];)*) => {
        $(
            fn $method(bench: &mut Bench) {
                let order = Order::$order;
                #[allow(unused_mut, reason = "the architecture may assemble no listing")]
                let mut timed = false;
                $(kv_listing!(
                    $feature_set,
                    (bench, timed, $key, $carried, $n, order, $method)
                );)*
                if timed {
                    bench.kv_row::<$key, Tuples<$key, $carried, $n>, $n>(
                        stringify!($key),
                        concat!("rust-sort_unstable_by_key-", stringify!($carried)),
                        order,
                        Mode::Throughput,
                        |call| call.sort(order),
                    );
                }
            }
        )*

        /// Every timed function of the list, by name.
        const $functions: Functions = &[$((stringify!($method), $method)),*];
    };
}

/// `kv_functions!` takes the list of the key-value functions that sort integer keys.
macro_rules! kv_functions {
    ($($line:tt)*) => {
        kv_family!(FAMILY_FUNCTIONS, $($line)*);
    };
}

/// `kv_float_functions!` takes the list of the key-value functions that sort float
/// keys. The family reaches the float keys through the map of design decision D3, and
/// only AArch64 Linux times the float keys: the x86-64 rows of the family are the
/// integer keys.
#[cfg(sortnet_asm_arm)]
macro_rules! kv_float_functions {
    ($($line:tt)*) => {
        kv_family!(FLOAT_FUNCTIONS, $($line)*);
    };
}

/// `x86_rows!` writes [`X86_FUNCTIONS`]: for every line one list per pair of a key type and a
/// value type, with one function per count of pairs. The name of a function is the front of
/// the line, the two types and the count.
#[cfg(sortnet_asm_x86)]
macro_rules! x86_rows {
    ($($front:literal $rows:ident [$($key:ident $value:ident),*] $counts:tt;)*) => {
        /// The functions of the baselines of Intel's library and of the key-value drop-in
        /// sort, in the order that a run times the rows.
        const X86_FUNCTIONS: &[Functions] =
            &[$($(x86_rows!(@counts $front $rows $key $value $counts)),*),*];
    };
    (@counts $front:literal $rows:ident $key:ident $value:ident [$($n:literal),*]) => {
        &[$((
            concat!($front, stringify!($key), "_", stringify!($value), "_", stringify!($n)),
            |bench: &mut Bench| $rows::<$key, $n>(bench, stringify!($key), stringify!($value)),
        )),*]
    };
}

#[cfg(sortnet_asm_x86)]
x86_rows! {
    // The two baselines at the counts of the family.
    "kv_xss_" xss_rows [u32 u32, u64 u64] [16, 32, 64, 128, 256];
    // The drop-in sort. The counts reach below the smallest generated size and above the
    // largest one, which are the two places where the drop-in sort stops being the generated
    // listing: below the smallest size a pair goes to the listing of the smallest size that
    // holds the pair, and above the largest size a pair goes to the comparison sort that the
    // row prints beside the pair.
    "kv_dropin_" dropin_rows [u32 u32, i32 u32, f32 u32, u64 u64, i64 u64, f64 u64]
        [2, 3, 4, 5, 6, 7, 8, 16, 17, 64, 100, 128, 200, 256];
    // Intel's key-value sort at the counts of the drop-in table that the first line leaves
    // out.
    "kv_xss_keyvalue_" keyvalue_rows [u32 u32, u64 u64] [2, 3, 4, 5, 6, 7, 8, 17, 100, 200];
}

/// `keyvalue_rows` times Intel's key-value sort of a value of the width of the key, in both
/// modes. The library has no key-value sort for a carried type of another width, so a row of
/// such a carried type is timed against Rust's comparison sort alone.
#[cfg(sortnet_asm_x86)]
fn keyvalue_rows<K: PairKey, const N: usize>(bench: &mut Bench, key: &str, _value: &str) {
    let Some(xss) = Xss::detect() else { return };
    for mode in [Mode::Throughput, Mode::Latency] {
        bench.kv_row::<K, Pair<K, <K as XssKeyValue>::Value, N>, N>(
            key,
            "x86-simd-sort-keyvalue",
            Order::Ascending,
            mode,
            |call| K::keyvalue(xss, &mut call.keys.0, &mut call.carried.0),
        );
    }
}

/// `xss_rows` times both baselines of Intel's library in both modes: the key-value sort and
/// the argsort of the keys.
#[cfg(sortnet_asm_x86)]
fn xss_rows<K: PairKey + XssArgsort, const N: usize>(bench: &mut Bench, key: &str, value: &str) {
    keyvalue_rows::<K, N>(bench, key, value);
    let Some(xss) = Xss::detect() else { return };
    for mode in [Mode::Throughput, Mode::Latency] {
        bench.kv_row::<K, Positions<K, N>, N>(
            key,
            "x86-simd-sort-argsort",
            Order::Ascending,
            mode,
            |call| K::argsort(xss, &call.keys.0, &mut call.arg),
        );
    }
}

/// `dropin_rows` times the key-value drop-in sort of design decision D21 beside Rust's
/// comparison sort of `(key, value)` pairs, each in both orders. The time of both sorts
/// depends on the input, so both sorts are timed in the throughput mode only: the latency mode
/// sorts pairs that the first call already sorted. The rows of the family time a listing of an
/// exact size and the drop-in sort picks the size of a listing, so the two rows of one count
/// time different code.
///
/// The family times Rust's sort too, at counts that the table of the family shares. The word `pairs` keeps
/// the two names apart, and both names start with the word that tells a row of the key-value
/// family from a row of the plain sorts (`xtask/src/bench.rs` sorts the two files by that word).
#[cfg(sortnet_asm_x86)]
fn dropin_rows<K: PairKey, const N: usize>(bench: &mut Bench, key: &str, value: &str) {
    // The row carries the name of the AVX-512 feature set, and the drop-in sort
    // runs the code of AVX-512 on a processor with AVX-512 alone.
    if Avx512::detect().is_none() {
        return;
    }
    for order in [Order::Ascending, Order::Descending] {
        bench.kv_row::<K, Pair<K, <K as XssKeyValue>::Value, N>, N>(
            key,
            &format!("sortnet-kv-dropin-{value}-avx512"),
            order,
            Mode::Throughput,
            |call| sort_kv_unstable_with_order(&mut call.keys.0, &mut call.carried.0, order),
        );
        bench.kv_row::<K, Tuples<K, <K as XssKeyValue>::Value, N>, N>(
            key,
            &format!("rust-sort_unstable_by_key-pairs-{value}"),
            order,
            Mode::Throughput,
            |call| call.sort(order),
        );
    }
}

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/kv_functions.rs"
));

// The float keys of the family have a row on AArch64 Linux alone, so the file of the
// float rows reaches the run only on AArch64 Linux.
#[cfg(sortnet_asm_arm)]
include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../generated/rust/kv_float_functions.rs"
));

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;
    use crate::sorts::Line;

    /// Every row of the module passes the check of the row, no two rows share the columns that
    /// identify a measurement, and every listing of the family at AVX-512 has a row. A run
    /// stops at the first row that fails, so one repetition of every row is the whole test.
    #[test]
    fn a_run_of_every_row_ends() {
        let mut bench = Bench::new(Line::parse_from(["sortnet-bench", "--repetitions", "1"]));
        walk(&mut bench);
        #[cfg(sortnet_asm_x86)]
        if Avx512::detect().is_some() {
            let listings = (bench.printed.iter())
                .filter(|row| row.contains(" sortnet-kv-") && !row.contains("-dropin-"));
            // Some counts between two powers of two have no listing at AVX-512.
            let family = include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../../generated/rust/kv_functions.rs"
            ));
            let held = family.lines().filter(|line| line.contains("[avx512 "));
            assert_eq!(listings.count(), 2 * held.count());
        }
        #[cfg(sortnet_asm_arm)]
        assert!(!bench.printed.is_empty());
    }

    /// Rust's sort of pairs keeps the promise that the check of a row asks, in both orders
    /// and for both kinds of key. A float key is compared by the bits of the key, so `0.0`,
    /// `-0.0` and a NaN each hold one position.
    #[test]
    fn the_rust_row_keeps_the_promise_its_own_check_asks() {
        fn keeps<K: KeyDomain, C: Carried>(keys: [K; 5]) {
            for order in [Order::Ascending, Order::Descending] {
                let pairs = std::array::from_fn(|at| (keys[at], position(at)));
                let mut tuples = Tuples::<K, C, 5>(Aligned(pairs));
                tuples.sort(order);
                assert!(promise_kept(&keys, &tuples, order), "{keys:?} {order:?}");
            }
        }
        keeps::<u32, u32>([7, 3, 7, u32::MAX, 0]);
        keeps::<f32, u8>([-0.0, 1.5, f32::NAN, -1.0, 0.0]);
    }

    /// The check of a row accepts a right answer and equal keys in any order, and refuses an
    /// answer of the other order and a carried value left behind.
    #[test]
    fn the_check_tells_a_carried_value_left_behind_from_a_right_answer() {
        for (keys_in, keys, carried, order, kept) in [
            (
                [3_u32, 1, 2],
                [1, 2, 3],
                [1_i16, 2, 0],
                Order::Ascending,
                true,
            ),
            ([3, 1, 2], [1, 2, 3], [1, 2, 0], Order::Descending, false),
            ([3, 1, 2], [3, 2, 1], [0, 2, 1], Order::Descending, true),
            ([3, 1, 2], [1, 2, 3], [0, 1, 2], Order::Ascending, false),
            ([7, 3, 7], [3, 7, 7], [1, 2, 0], Order::Ascending, true),
            ([7, 3, 7], [3, 7, 7], [1, 0, 2], Order::Ascending, true),
        ] {
            let answer = Pair {
                keys: Aligned(keys),
                carried: Aligned(carried),
            };
            let told = promise_kept(&keys_in, &answer, order);
            assert_eq!(told, kept, "{keys_in:?} {keys:?} {carried:?} {order:?}");
        }
    }

    /// A call that only answers with positions passes the check without touching the
    /// keys, and a call whose positions answer twice fails the check.
    #[cfg(sortnet_asm_x86)]
    #[test]
    fn the_check_asks_nothing_of_the_keys_an_argsort_leaves_alone() {
        let keys = [3_u32, 1, 2];
        for (arg, kept) in [([1, 2, 0], true), ([1, 2, 2], false)] {
            let answer = Positions {
                keys: Aligned(keys),
                arg,
            };
            let told = promise_kept(&keys, &answer, Order::Ascending);
            assert_eq!(told, kept, "{arg:?}");
        }
    }
}
