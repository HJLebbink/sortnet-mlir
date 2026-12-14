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
//!   design decision D3 maps the bits, are timed on AArch64 Linux alone, beside
//!   `sort_unstable_by` of `total_cmp`.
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
//! The two x86-simd-sort rows run in both modes, as the plain rows of x86-simd-sort
//! do. The key-value sort of the library reaches the sorting networks only up to 128
//! values and partitions above 128, so the latency row of 256 keys sorts an
//! array that the call before already left sorted; `docs/research-kv.md` records the
//! case.
//!
//! The run times one plain sort as a control, under `sortnet-avx512-control`, so that
//! a busy machine shows in the run as the rows that the machine slows
//! (`bench/README.md`). A name of the control keeps the control out of the stored
//! rows of the plain sorts.

use sortnet_mlir::Aligned;
#[cfg(sortnet_asm_x86)]
use sortnet_mlir::sort_kv;
use sortnet_testkit::carried::{kept_every_pair, position, position_of};
use sortnet_testkit::timing::{self, Mode};
use sortnet_testkit::{Element, Order, Rng, expected};

use crate::pair::Pair;
#[cfg(sortnet_asm_x86)]
use crate::xss;
use crate::{Bench, FeatureSets};

/// The front of the `implementation` column of Rust's comparison sort of
/// `(key, value)` pairs. The name ends with the carried type because two
/// functions of the family can share a key type and a size, `u32`/`u32` and
/// `u32`/`u8` at 16 keys for example, and the rows of the two functions have to differ in the
/// columns that identify a measurement. `concat!` takes literals only, so the
/// name is built by a macro rather than from a constant.
macro_rules! rust_pair {
    ($carried:ty) => {
        concat!("rust-sort_unstable_by_key-", stringify!($carried))
    };
}

/// The `implementation` column of Intel's key-value sort.
#[cfg(sortnet_asm_x86)]
const XSS_KEYVALUE: &str = "x86-simd-sort-keyvalue";

/// The `implementation` column of Intel's argsort.
#[cfg(sortnet_asm_x86)]
const XSS_ARGSORT: &str = "x86-simd-sort-argsort";

/// The `implementation` column of the plain sort that the run times as a control.
#[cfg(sortnet_asm_x86)]
const CONTROL: &str = "sortnet-avx512-control";

/// The `order` column of a row of the family: the catalog gives the functions of the
/// family both orders, and a row names the order that the listing of the row sorts in
/// (design decisions D18 and D25).
const ASCENDING: &str = "ascending";

/// The `order` column of a row of the family that sorts descending.
const DESCENDING: &str = "descending";

/// The plain sort the control row times: the AVX-512 listing of 64 `u32` keys,
/// whose stored floor `bench/results` gives, so a run reports whether the
/// machine was idle.
#[cfg(sortnet_asm_x86)]
const CONTROL_SIZE: usize = 64;

/// The data one key-value row times: the arrays of one call, drawn with the keys
/// of the generator and the carried array holding the positions `0 .. N - 1`.
///
/// `SORTS_KEYS` tells whether the call writes the sorted keys back. An argsort
/// answers with the positions alone and leaves the keys as the caller wrote the keys,
/// so the row of an argsort may not ask anything of the keys that the row hands back.
trait Call<K, const N: usize>: Copy
where
    K: Element,
{
    const SORTS_KEYS: bool;

    /// `blank` returns an array whose values `draw` replaces.
    fn blank() -> Self;
    /// `draw` writes keys drawn from `rng` and the positions beside the keys.
    fn draw(&mut self, rng: &mut Rng);
    /// `keys` returns the keys the call left behind.
    fn keys(&self) -> [K; N];
    /// `entered` returns, for every position, the position whose key the carried
    /// value standing there names.
    fn entered(&self) -> [usize; N];
}

impl<K, C, const N: usize> Call<K, N> for Pair<K, C, N>
where
    K: Element,
    C: Element + TryFrom<usize> + TryInto<usize>,
{
    const SORTS_KEYS: bool = true;

    fn blank() -> Self {
        Pair::blank()
    }

    fn draw(&mut self, rng: &mut Rng) {
        Pair::draw(self, rng);
    }

    fn keys(&self) -> [K; N] {
        self.keys.0
    }

    fn entered(&self) -> [usize; N] {
        self.carried.0.map(|value| position_of(value))
    }
}

/// The input of [`Call`] again as a [`Pair`] in the single array that a comparison sort
/// takes: every key sits in a tuple beside the value that the key carries, so a swap of two tuples
/// moves the key and the value, which is what Rust's `sort_unstable_by_key` of a pair
/// sort does.
#[derive(Clone, Copy)]
struct Tuples<K, C, const N: usize>(Aligned<[(K, C); N]>)
where
    K: Element,
    C: Element;

impl<K, C, const N: usize> Call<K, N> for Tuples<K, C, N>
where
    K: Element,
    C: Element + TryFrom<usize> + TryInto<usize>,
{
    const SORTS_KEYS: bool = true;

    fn blank() -> Self {
        Self(Aligned([(K::zero_one(false), C::zero_one(false)); N]))
    }

    fn draw(&mut self, rng: &mut Rng) {
        self.0.0 = std::array::from_fn(|at| (K::random(rng), position(at)));
    }

    fn keys(&self) -> [K; N] {
        self.0.0.map(|(key, _)| key)
    }

    fn entered(&self) -> [usize; N] {
        self.0.0.map(|(_, value)| position_of(value))
    }
}

/// The keys and the array of positions of an argsort row: Intel's argsort reads
/// the keys and answers with the positions of the sorted keys, so the keys stay
/// as the keys entered and every position takes 8 bytes.
#[cfg(sortnet_asm_x86)]
#[derive(Clone, Copy)]
struct Positions<K, const N: usize>
where
    K: Element,
{
    keys: Aligned<[K; N]>,
    arg: [usize; N],
}

#[cfg(sortnet_asm_x86)]
impl<K, const N: usize> Call<K, N> for Positions<K, N>
where
    K: Element,
{
    const SORTS_KEYS: bool = false;

    fn blank() -> Self {
        Self {
            keys: Aligned([K::zero_one(false); N]),
            arg: [0; N],
        }
    }

    fn draw(&mut self, rng: &mut Rng) {
        self.keys.0 = std::array::from_fn(|_| K::random(rng));
        self.arg = std::array::from_fn(|at| at);
    }

    fn keys(&self) -> [K; N] {
        self.keys.0
    }

    fn entered(&self) -> [usize; N] {
        self.arg
    }
}

/// The order the Rust row of a function sorts the keys of the function in, which is the
/// order that the listing beside the row sorts the keys in. An integer key takes the
/// order of the type of the key. A float key reaches `sortnet.apply` as the integer key
/// of design decision D3, which compares the bits of the value, so the row of a float
/// key sorts by `total_cmp`, the order that the map of design decision D3 gives.
trait KeyOrder: Element {
    /// `sort_pairs` orders `pairs` by the key of each pair in `order`, moving every
    /// carried value exactly as the key beside the value moves.
    fn sort_pairs<C>(pairs: &mut [(Self, C)], order: Order);
}

/// `key_order_integer!` gives the integer keys of the family the order of the type of
/// each key, in the pair sort that the rows of the family time:
/// `sort_unstable_by_key` ascending, and one compare of the pairs backwards
/// descending.
macro_rules! key_order_integer {
    ($($ty:ty),* $(,)?) => {$(
        impl KeyOrder for $ty {
            fn sort_pairs<C>(pairs: &mut [(Self, C)], order: Order) {
                match order {
                    Order::Ascending => pairs.sort_unstable_by_key(|pair| pair.0),
                    Order::Descending => pairs.sort_unstable_by(|a, b| b.0.cmp(&a.0)),
                }
            }
        }
    )*};
}

/// `key_order_float!` gives the float keys of the family the order of design decision
/// D3, the order that the listing of a float key compares.
macro_rules! key_order_float {
    ($($ty:ty),* $(,)?) => {$(
        impl KeyOrder for $ty {
            fn sort_pairs<C>(pairs: &mut [(Self, C)], order: Order) {
                match order {
                    Order::Ascending => pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0)),
                    Order::Descending => pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0)),
                }
            }
        }
    )*};
}

key_order_integer!(u8, i8, u16, i16, u32, i32, u64, i64);
key_order_float!(f32, f64);

/// `order_word` returns the `order` column of `order`, the words that a row prints.
const fn order_word(order: Order) -> &'static str {
    match order {
        Order::Ascending => ASCENDING,
        Order::Descending => DESCENDING,
    }
}

/// `promise_kept` tells whether one call over `keys_in` kept the promise of design
/// decision D18 in `order`: the keys came out as the reference sort of that order
/// leaves the keys, every position answered once, and the key that stands at a position
/// entered beside the position that the carried value of the position names. Equal keys
/// may part in any order, so the check asks which key a position names, never which
/// copy of the key.
fn promise_kept<K, A, const N: usize>(keys_in: &[K; N], result: &A, order: Order) -> bool
where
    K: Element,
    A: Call<K, N>,
{
    let keys_out = result.keys();
    kept_every_pair(
        keys_in,
        &expected(keys_in, order),
        A::SORTS_KEYS.then_some(&keys_out[..]),
        result.entered(),
    )
}

impl Bench {
    /// `kv_row` checks that one call of `sort` keeps the promise of design decision
    /// D18 in `order`, times `sort` `repetitions` times in `mode`, and prints one
    /// row with the columns of [`crate::HEADER`]. `element` names the type of the
    /// keys, and `implementation` the code that the row timed. `kv_row` is never
    /// inlined, so that the timing loop of each row compiles as a small function of
    /// the row.
    #[inline(never)]
    fn kv_row<K, A, const N: usize>(
        &mut self,
        element: &str,
        implementation: &str,
        order: Order,
        mode: Mode,
        mut sort: impl FnMut(&mut A),
    ) where
        K: Element,
        A: Call<K, N>,
    {
        self.check_kv::<K, A, N>(element, implementation, order, &mut sort);
        let repetitions = self.args.repetitions;
        let mut draw = |call: &mut A, rng: &mut Rng| A::draw(call, rng);
        let empty = A::blank();
        let mut times = timing::timed(repetitions, mode, empty, &mut draw, &mut sort);
        let word = order_word(order);
        let report = timing::report(
            &mut times,
            &format!("{element} {N} {word} {implementation}"),
            mode.word(),
        );
        println!(
            "{}",
            sortnet_testkit::columns::printed_row(
                element,
                N,
                word,
                implementation,
                mode.word(),
                &report
            )
        );
    }

    /// `check_kv` draws one random input and stops the run when `sort` does not
    /// keep the promise of design decision D18 in `order`, because the time of a sort
    /// that loses a carried value means nothing. The test at
    /// `crates/sort-functions/sortnet-mlir/tests/kv.rs` asks that question of the
    /// listings of the family.
    fn check_kv<K, A, const N: usize>(
        &mut self,
        element: &str,
        implementation: &str,
        order: Order,
        sort: &mut impl FnMut(&mut A),
    ) where
        K: Element,
        A: Call<K, N>,
    {
        let mut call = A::blank();
        let rng = &mut self.rng;
        A::draw(&mut call, rng);
        let seed = self.args.seed;
        let keys_in = call.keys();
        sort(&mut call);
        if !promise_kept(&keys_in, &call, order) {
            panic!(
                "{implementation} does not keep every carried value beside its own key over \
                 {N} {element} keys (seed {seed:#X} to repeat the draw):\nkeys in  \
                 {keys_in:?}\nkeys out {:?}\ncarried  {:?}",
                call.keys(),
                call.entered(),
            );
        }
    }
}

/// The `element` column of the control row.
#[cfg(sortnet_asm_x86)]
const CONTROL_ELEMENTS: &str = "u32";

/// `control` times the plain sort of design decision D1's 64 `u32` keys at AVX-512,
/// once per run, beside the rows of the family. `bench/README.md` says what a row
/// taken while the machine was busy looks like. The control exposes a busy machine in
/// the run where the effect matters, and the stored floor of the control is in
/// `bench/results`.
#[cfg(sortnet_asm_x86)]
fn control(bench: &mut Bench, feature_sets: &FeatureSets) {
    let Some(token) = feature_sets.avx512 else {
        return;
    };
    bench.measure::<u32, CONTROL_SIZE>(
        CONTROL_ELEMENTS,
        CONTROL_SIZE,
        CONTROL,
        Order::Ascending,
        Mode::Throughput,
        |values| token.sort_u32_64_asc(values),
    );
}

/// `ready_x86` tells whether the run has the listing that the rows of function
/// `method` time, and stops the run when the catalog sends a function of the family
/// that stands at no AVX-512. `list` holds the CPU feature sets the catalog names for
/// the function.
#[cfg(sortnet_asm_x86)]
fn ready_x86(feature_sets: &FeatureSets, list: &[&str], method: &str) -> bool {
    assert!(
        list.contains(&"avx512"),
        "{method} stands at no AVX-512, so the row has no listing to time: [{}]",
        list.join(", "),
    );
    feature_sets.avx512.is_some()
}

/// `ready_arm` tells whether the run has an Arm listing of the function whose CPU
/// feature sets are `list`. The family stands at NEON and SVE2 only at the counts
/// where one 128-bit register holds the keys and the values beside the keys, which are
/// 16, 32 and 64 keys, so a function of 128 or 256 keys has no Arm row to time (design
/// decisions D18 and D23).
#[cfg(sortnet_asm_arm)]
fn ready_arm(feature_sets: &FeatureSets, list: &[&str]) -> bool {
    (list.contains(&"neon") || list.contains(&"sve2"))
        && (feature_sets.neon.is_some() || feature_sets.sve2.is_some())
}

/// `walk` times every row of the family that the run's filter keeps: the generated
/// key-value functions with Rust's comparison sort of pairs beside each function, the
/// float keys of the family on AArch64 Linux, the two baselines of x86-simd-sort
/// beside each of the key widths that the row sorts, the key-value drop-in sort of design decision
/// D21 with that comparison sort and Intel's key-value sort beside the drop-in, and, on x86-64,
/// one plain sort as a control.
pub(crate) fn walk(bench: &mut Bench, feature_sets: &FeatureSets) {
    #[cfg(sortnet_asm_x86)]
    let mut owes_control = true;
    for (name, function) in FAMILY_FUNCTIONS {
        if !bench.args.selects(name) {
            continue;
        }
        #[cfg(sortnet_asm_x86)]
        if owes_control {
            control(bench, feature_sets);
            owes_control = false;
        }
        function(bench, feature_sets);
    }
    #[cfg(sortnet_asm_arm)]
    for (name, function) in FLOAT_FUNCTIONS {
        if bench.args.selects(name) {
            function(bench, feature_sets);
        }
    }
    #[cfg(sortnet_asm_x86)]
    for (name, function) in x86_functions() {
        if bench.args.selects(name) {
            function(bench, feature_sets);
        }
    }
}

/// A list of timed functions, by name, which a macro writes for one key type or one pair of
/// types.
#[cfg(sortnet_asm_x86)]
type Functions = &'static [(&'static str, fn(&mut Bench, &FeatureSets))];

/// `x86_functions` returns the functions of the baselines of Intel's library and of the
/// key-value drop-in sort, in the order that a run times the rows: the two baselines at
/// the counts of the family, the drop-in sort, and Intel's key-value sort at the other
/// counts of the drop-in table.
#[cfg(sortnet_asm_x86)]
fn x86_functions() -> impl Iterator<Item = &'static (&'static str, fn(&mut Bench, &FeatureSets))> {
    [XSS_FUNCTIONS, DROPIN_FUNCTIONS, XSS_KEYVALUE_FUNCTIONS]
        .into_iter()
        .flatten()
        .flat_map(|functions| functions.iter())
}

/// The five columns that identify a row of the family: the element type, the
/// implementation, the size, the order and the mode.
#[cfg(test)]
type Row = (&'static str, &'static str, u32, &'static str, &'static str);

/// `times_feature_set` tells whether the run times the listing of the CPU feature
/// set `feature_set` of the family. x86-64 times the AVX-512 listing alone, and
/// AArch64 Linux times the two Arm listings of design decision D23. Neither
/// architecture times the AVX2 or SSE4.2 listing of a function of the family, because
/// the family is the study of the AVX-512 path and of the two Arm paths (design
/// decisions D18 and D23).
#[cfg(test)]
fn times_feature_set(feature_set: &str) -> bool {
    let x86 = cfg!(sortnet_asm_x86);
    if x86 {
        feature_set == "avx512"
    } else {
        feature_set == "neon" || feature_set == "sve2"
    }
}

/// `kv_listing_rows!` writes the two timed calls of one listing of one function of
/// the family, or, under `rows`, the two rows of the listing that the test of the row
/// format reads. The arguments name the method, the type of the keys, the type of the carried
/// values, the length of the two arrays, the `element` and `order` columns of the row,
/// and the CPU feature set whose listing the row times. The word of that feature set
/// reaches the table of `sortnet_testkit::offer_at` the way that word reaches `bench_row!`
/// of `main.rs`: the table gives the token and the target that assembles the listing, so
/// one list of feature sets serves the timed row and the test row of a listing alike,
/// and no arm of either reads an instruction set differently.
macro_rules! kv_listing_rows {
    (timed $bench:ident, $feature_sets:ident, $key:ty, $carried:ty, $n:literal,
     $element:expr, $order:expr, $method:ident, $feature_set:ident) => {
        kv_timed_feature_set!(
            $feature_set,
            facts kv_listing_at!(
                ($bench, $feature_sets, $key, $carried, $n, $element, $order, $method)
            )
        );
    };
    (rows $rows:ident, $key:ty, $carried:ty, $n:literal, $element:expr, $order:expr,
     $method:ident, $feature_set:ident) => {
        if times_feature_set(stringify!($feature_set)) {
            kv_listing_rows!(push $rows, $element, $key, $carried, $n, $order,
                             $feature_set);
        }
    };
    // The two rows of one listing, which no architecture reads differently.
    (push $rows:ident, $element:expr, $key:ty, $carried:ty, $n:literal, $order:expr,
     $feature_set:ident) => {
        $rows.push((
            $element,
            concat!("sortnet-kv-", stringify!($carried), "-", stringify!($feature_set)),
            $n,
            $order,
            "throughput",
        ));
        $rows.push((
            $element,
            concat!("sortnet-kv-", stringify!($carried), "-", stringify!($feature_set)),
            $n,
            $order,
            "latency",
        ));
    };
}

/// `kv_timed_feature_set!` is the policy of the family over the CPU feature sets that
/// the generated lists name (rule 4 of `docs/design-rules.md`). x86-64 times the
/// AVX-512 listing of a function of the family, and AArch64 Linux the NEON and SVE2
/// listings; AVX2 and SSE4.2 build a listing of a function of the family and have no
/// row, so the two words `avx2` and `sse42` stand here, with the rest left to the
/// table of `sortnet_testkit::offer_at`.
/// A word the table lacks is a compile error rather than a row that is quietly missing.
macro_rules! kv_timed_feature_set {
    // The two words that build a listing and never time one: the family is the study of
    // the AVX-512 path and of the two Arm paths (design decisions D18 and D23).
    (avx2, $($work:tt)*) => {};
    (sse42, $($work:tt)*) => {};
    ($feature_set:ident, $($work:tt)*) => {
        sortnet_testkit::offer_at!($feature_set, $($work)*);
    };
}

/// `kv_listing_at!` is the handler of that table for one listing of the family. Only the
/// target that assembles the listing times the listing, as `bench_at!` of `main.rs` keeps
/// that gate.
macro_rules! kv_listing_at {
    (x86, $token:path, $label:literal, $bits:literal, $word:ident, $row:tt) => {
        #[cfg(sortnet_asm_x86)]
        kv_listing_body!($word, $row);
    };
    (arm, $token:path, $label:literal, $bits:literal, $word:ident, $row:tt) => {
        #[cfg(sortnet_asm_arm)]
        kv_listing_body!($word, $row);
    };
}

/// `kv_listing_body!` times both modes of one listing whose field of `FeatureSets` holds
/// the token that proves the processor runs the feature set of the listing. Where
/// `llvm-mca` models no faster SVE2 listing than the NEON listing, the `Sve2` method calls
/// the NEON listing, and the two rows time identical code (design decision D23). The name
/// of the row is the type of the carried array and the word the generated list carries,
/// which is how the rows of a function name the listing that the rows share.
macro_rules! kv_listing_body {
    ($word:ident,
     ($bench:ident, $feature_sets:ident, $key:ty, $carried:ty, $n:literal, $element:expr,
      $order:expr, $method:ident)) => {
        if let Some(token) = $feature_sets.$word {
            for mode in [Mode::Throughput, Mode::Latency] {
                $bench.kv_row::<$key, Pair<$key, $carried, $n>, $n>(
                    $element,
                    concat!("sortnet-kv-", stringify!($carried), "-", stringify!($word)),
                    $order,
                    mode,
                    |call| token.$method(&mut call.keys, &mut call.carried),
                );
            }
        }
    };
}

/// `kv_rust_rows!` writes the timed call of Rust's comparison sort of `(key, value)`
/// pairs, or the row that the test of the row format reads. The row of a float key sorts
/// by the order of design decision D3, which is the order the listing beside the Rust row
/// compares.
macro_rules! kv_rust_rows {
    (timed $bench:ident, $key:ty, $carried:ty, $n:literal, $element:expr, $order:expr) => {
        $bench.kv_row::<$key, Tuples<$key, $carried, $n>, $n>(
            $element,
            rust_pair!($carried),
            $order,
            Mode::Throughput,
            |call| <$key as KeyOrder>::sort_pairs(&mut call.0.0[..], $order),
        );
    };
    (rows $rows:ident, $key:ty, $carried:ty, $n:literal, $element:expr, $order:expr) => {
        $rows.push(($element, rust_pair!($carried), $n, $order, "throughput"));
    };
}

/// `kv_family!` writes one timed function per line of a list of the family of design
/// decision D18, which times every listing of that function that the architecture of the
/// run assembles, in both modes, beside Rust's comparison sort of `(key, value)` pairs in
/// the throughput mode. A line names the method, the type of the keys, the type of the
/// carried values, the length of the two arrays, the order the function sorts in, and
/// the CPU feature sets that build the function, each with the network that the listing
/// applies (design decisions D18 and D25). `$rows_fn` names the function that hands the
/// rows of the list to the test of the row format, and `$functions` the list of the
/// timed functions of the list. Both lists of the family share the macro; only the type
/// of the keys differs, and the float keys come to the family through the map of design
/// decision D3. Each timed function stands alone, as in `sort_functions!`,
/// because LLVM needs over ten minutes to optimize one function that holds all of the
/// listings.
macro_rules! kv_family {
    ($rows_fn:ident, $functions:ident,
     $($method:ident, $key:ty, $carried:ty, $n:literal, $order:ident,
       [$($feature_set:ident $spec:literal),* $(,)?];)*) => {
        $(
            fn $method(bench: &mut Bench, feature_sets: &FeatureSets) {
                let feature_sets_list = [$(stringify!($feature_set)),*];
                #[cfg(sortnet_asm_x86)]
                if !ready_x86(feature_sets, &feature_sets_list, stringify!($method)) {
                    return;
                }
                #[cfg(sortnet_asm_arm)]
                if !ready_arm(feature_sets, &feature_sets_list) {
                    return;
                }
                let element = stringify!($key);
                let order = Order::$order;
                $(
                    kv_listing_rows!(timed bench, feature_sets, $key, $carried, $n,
                                      element, order, $method, $feature_set);
                )*
                kv_rust_rows!(timed bench, $key, $carried, $n, element, order);
            }
        )*

        /// The identifying columns of the rows of the list, which the test of the row
        /// format reads; no timed row comes from the columns. A function that times no
        /// listing returns before the Rust row of the function, so the rows of a function
        /// stand only when a listing row of the function stands.
        #[cfg(test)]
        fn $rows_fn() -> Vec<Row> {
            let mut rows = Vec::new();
            $({
                let mut of_one: Vec<Row> = Vec::new();
                $(
                    kv_listing_rows!(rows of_one, $key, $carried, $n, stringify!($key),
                                     order_word(Order::$order), $method, $feature_set);
                )*
                if of_one.iter().any(|row| row.1.starts_with("sortnet-kv-")) {
                    kv_rust_rows!(rows of_one, $key, $carried, $n, stringify!($key),
                                  order_word(Order::$order));
                    rows.extend(of_one);
                }
            })*
            rows
        }

        /// Every timed function of the list, by name.
        const $functions: &[(&str, fn(&mut Bench, &FeatureSets))] =
            &[$((stringify!($method), $method)),*];
    };
}

/// `kv_functions!` takes the list of the key-value functions that sort integer keys.
macro_rules! kv_functions {
    ($($line:tt)*) => {
        kv_family!(family_rows, FAMILY_FUNCTIONS, $($line)*);
    };
}

/// `kv_float_functions!` takes the list of the key-value functions that sort float
/// keys. The family reaches the float keys through the map of design decision D3, and
/// only AArch64 Linux times the float keys: the x86-64 rows of the family are the
/// integer keys, and the rows of an x86-64 run stay unchanged.
#[cfg(sortnet_asm_arm)]
macro_rules! kv_float_functions {
    ($($line:tt)*) => {
        kv_family!(float_rows, FLOAT_FUNCTIONS, $($line)*);
    };
}

/// `kv_xss_rows!` writes the rows of Intel's library, one function per key width and
/// count: the key-value sort of a value of the key's own width, and the argsort of the
/// keys where the line names an argsort in brackets beside the key, both in the two
/// modes. The library has no key-value sort for a carried type of another width or for a
/// signed key, so a row of such a key or carried type is timed against Rust's comparison
/// sort alone. A line names the list of the timed functions of the library rows, the
/// function that hands the rows to the test of the row format, the front of the function
/// names, the keys and the counts.
macro_rules! kv_xss_rows {
    ($($functions:ident, $rows:ident, $front:literal, [$($key:ident $argsort:tt),*],
       $counts:tt;)*) => {$(
        #[cfg(sortnet_asm_x86)]
        const $functions: &[Functions] =
            &[$(kv_xss_rows!(@functions $front, $key, $argsort, $counts)),*];

        /// The identifying columns of the rows of the list, which the library sorts
        /// ascending. The test of the row format reads the columns; no timed row comes from
        /// the columns.
        #[cfg(all(test, sortnet_asm_x86))]
        fn $rows() -> Vec<(&'static str, &'static str, u32)> {
            let mut rows = Vec::new();
            $(kv_xss_rows!(@rows rows, $key, $argsort, $counts);)*
            rows
        }
    )*};
    (@functions $front:literal, $key:ident, $argsort:tt, [$($n:literal),*]) => {
        &[$((
            concat!($front, stringify!($key), "_", stringify!($n)),
            |bench: &mut Bench, feature_sets: &FeatureSets| {
                let Some(xss) = feature_sets.xss else {
                    return;
                };
                let element = stringify!($key);
                for mode in [Mode::Throughput, Mode::Latency] {
                    bench.kv_row::<$key, Pair<$key, $key, $n>, $n>(
                        element,
                        XSS_KEYVALUE,
                        Order::Ascending,
                        mode,
                        |call| {
                            <$key as xss::XssKeyValue>::keyvalue(
                                xss,
                                &mut call.keys.0,
                                &mut call.carried.0,
                            )
                        },
                    );
                    kv_xss_rows!(@argsort bench, xss, element, mode, $key, $n, $argsort);
                }
            },
        )),*]
    };
    (@argsort $bench:ident, $xss:ident, $element:ident, $mode:ident, $key:ident, $n:literal,
     []) => {};
    (@argsort $bench:ident, $xss:ident, $element:ident, $mode:ident, $key:ident, $n:literal,
     [$argsort:ident]) => {
        $bench.kv_row::<$key, Positions<$key, $n>, $n>(
            $element,
            XSS_ARGSORT,
            Order::Ascending,
            $mode,
            |call| xss::$argsort($xss, &call.keys.0, &mut call.arg),
        );
    };
    (@rows $rows:ident, $key:ident, $argsort:tt, [$($n:literal),*]) => {$(
        $rows.push((stringify!($key), XSS_KEYVALUE, $n));
        kv_xss_rows!(@argsort_row $rows, $key, $n, $argsort);
    )*};
    (@argsort_row $rows:ident, $key:ident, $n:literal, []) => {};
    (@argsort_row $rows:ident, $key:ident, $n:literal, [$argsort:ident]) => {
        $rows.push((stringify!($key), XSS_ARGSORT, $n));
    };
}

kv_xss_rows! {
    // The two baselines at the counts of the family.
    XSS_FUNCTIONS, xss_rows, "kv_xss_",
        [u32 [argsort_u32], u64 [argsort_u64]], [16, 32, 64, 128, 256];
    // Intel's key-value sort at the counts of the drop-in table that the line above leaves
    // out.
    XSS_KEYVALUE_FUNCTIONS, xss_keyvalue_rows, "kv_xss_keyvalue_",
        [u32 [], u64 []], [2, 3, 4, 5, 6, 7, 8, 17, 100, 200];
}

/// The front of the `implementation` column of the key-value drop-in sort of design
/// decision D21. The rows of the family time a listing of an exact size, which no caller
/// of the drop-in sort names. The drop-in sort picks the size of a listing without a call
/// naming the size, so the two rows of one pair of counts time different code. `concat!`
/// takes literals only, so the name is built by a macro rather than from a constant.
#[cfg(sortnet_asm_x86)]
macro_rules! kv_dropin {
    ($value:ty) => {
        concat!("sortnet-kv-dropin-", stringify!($value), "-avx512")
    };
}

/// The `implementation` column of Rust's comparison sort of `(key, value)` pairs beside
/// the rows of the drop-in sort. The family times that sort under [`rust_pair!`] at
/// the counts of the `rust_pair!` table, so a row of one table beside a row of the other
/// table at one count would store one measurement twice. The two names keep the rows
/// apart, and both names start with the word that tells a row of the key-value family from
/// a row of the plain sorts, so a run that timed the drop-in table alone keeps the file of the
/// family (`xtask/src/bench.rs` sorts the two files by that word).
#[cfg(sortnet_asm_x86)]
macro_rules! rust_kv_pairs {
    ($value:ty) => {
        concat!("rust-sort_unstable_by_key-pairs-", stringify!($value))
    };
}

/// `kv_dropin_rows!` writes one function per pair of a key type, a value type and a count
/// of pairs that the key-value drop-in sort of design decision D21 takes: the drop-in call
/// in both modes and both orders, beside Rust's comparison sort of `(key, value)` pairs in
/// the throughput mode in both orders. The counts reach below the smallest generated size
/// and above the largest one, which are the two places where the drop-in sort stops being
/// the generated listing. Below the smallest size the pair goes to the listing of the
/// smallest size that holds the pair, and above the largest size the pair goes to the
/// comparison sort that the row prints beside the pair.
///
/// The line names the pairs of types and the counts once, and every pair is timed at every
/// count, each in a separate function.
macro_rules! kv_dropin_rows {
    ([$($key:ident $value:ident),*], $counts:tt) => {
        /// Every function of the key-value drop-in sort, by name.
        #[cfg(sortnet_asm_x86)]
        const DROPIN_FUNCTIONS: &[Functions] =
            &[$(kv_dropin_rows!(@functions $key, $value, $counts)),*];

        /// The identifying columns of the rows of the key-value drop-in sort, which the
        /// test of the row format reads; no timed row comes from the columns.
        #[cfg(all(test, sortnet_asm_x86))]
        fn dropin_rows() -> Vec<Row> {
            let mut rows = Vec::new();
            $(kv_dropin_rows!(@rows rows, $key, $value, $counts);)*
            rows
        }
    };
    (@functions $key:ident, $value:ident, [$($n:literal),*]) => {
        &[$((
            concat!("kv_dropin_", stringify!($key), "_", stringify!($value), "_", stringify!($n)),
            |bench: &mut Bench, feature_sets: &FeatureSets| {
                // Without AVX-512 the drop-in call sorts the pair as the comparison sort
                // beside the drop-in does, so the two rows would time one code twice.
                if feature_sets.avx512.is_none() {
                    return;
                }
                let element = stringify!($key);
                for order in [Order::Ascending, Order::Descending] {
                    // The row reads the order in the words of the testkit, which is the
                    // order the check of the row compares the keys with. The drop-in sort
                    // takes the order in the words of `sortnet_mlir::Order`.
                    let direction = match order {
                        Order::Ascending => sortnet_mlir::Order::Ascending,
                        Order::Descending => sortnet_mlir::Order::Descending,
                    };
                    for mode in [Mode::Throughput, Mode::Latency] {
                        bench.kv_row::<$key, Pair<$key, $value, $n>, $n>(
                            element,
                            kv_dropin!($value),
                            order,
                            mode,
                            |call| sort_kv(&mut call.keys.0, &mut call.carried.0, direction),
                        );
                    }
                    bench.kv_row::<$key, Tuples<$key, $value, $n>, $n>(
                        element,
                        rust_kv_pairs!($value),
                        order,
                        Mode::Throughput,
                        |call| <$key as KeyOrder>::sort_pairs(&mut call.0.0[..], order),
                    );
                }
            },
        )),*]
    };
    (@rows $rows:ident, $key:ident, $value:ident, [$($n:literal),*]) => {$(
        for order in [ASCENDING, DESCENDING] {
            $rows.push((stringify!($key), kv_dropin!($value), $n, order, "throughput"));
            $rows.push((stringify!($key), kv_dropin!($value), $n, order, "latency"));
            $rows.push((stringify!($key), rust_kv_pairs!($value), $n, order, "throughput"));
        }
    )*};
}

kv_dropin_rows! {
    [u32 u32, i32 u32, f32 u32, u64 u64, i64 u64, f64 u64],
    [2, 3, 4, 5, 6, 7, 8, 16, 17, 64, 100, 128, 200, 256]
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
    use super::*;

    /// The identifying columns of every row the run prints: the element type, the
    /// implementation, the size, the order and the mode.
    fn rows() -> Vec<Row> {
        let mut rows = Vec::new();
        #[cfg(sortnet_asm_x86)]
        rows.push((
            CONTROL_ELEMENTS,
            CONTROL,
            CONTROL_SIZE as u32,
            ASCENDING,
            "throughput",
        ));
        rows.extend(family_rows());
        #[cfg(sortnet_asm_arm)]
        rows.extend(float_rows());
        #[cfg(sortnet_asm_x86)]
        for (element, implementation, size) in xss_rows().into_iter().chain(xss_keyvalue_rows()) {
            rows.push((element, implementation, size, ASCENDING, "throughput"));
            rows.push((element, implementation, size, ASCENDING, "latency"));
        }
        #[cfg(sortnet_asm_x86)]
        rows.extend(dropin_rows());
        rows
    }

    /// Two rows of one run that share the five columns that identify a measurement
    /// would overwrite each other in the results file, so every row of the family
    /// and of the baselines has to name each row differently.
    #[test]
    fn no_two_rows_share_the_columns_that_identify_a_measurement() {
        let rows = rows();
        for (at, row) in rows.iter().enumerate() {
            assert!(
                !rows[..at].contains(row),
                "{row:?} stands twice in the rows of the family"
            );
        }
    }

    /// Every row of the family can be timed alone by typing the name of the row function
    /// into `--filter`, which the run reads as a regular expression. A name that holds a
    /// regular expression character need not match the literal name.
    #[test]
    fn every_family_function_name_selects_itself() {
        let mut names: Vec<&str> = FAMILY_FUNCTIONS.iter().map(|(name, _)| *name).collect();
        #[cfg(sortnet_asm_x86)]
        names.extend(
            x86_functions()
                .map(|(name, _)| *name)
                .chain(std::iter::once(CONTROL)),
        );
        #[cfg(sortnet_asm_arm)]
        names.extend(FLOAT_FUNCTIONS.iter().map(|(name, _)| *name));
        let alone = crate::args::names_that_do_not_select_themselves(&names);
        assert!(
            alone.is_empty(),
            "these family names do not select themselves: {alone:?}"
        );
    }

    /// A row of a listing names the CPU feature set whose listing the row times, and a run
    /// prints the rows of the running architecture alone. A row that named the listing of
    /// the other architecture would store a time no listing of the running machine earned.
    #[test]
    fn a_listing_row_names_the_feature_set_this_run_times() {
        for (element, implementation, size, order, mode) in family_rows() {
            let Some(rest) = implementation.strip_prefix("sortnet-kv-") else {
                continue;
            };
            let feature_set = rest.rsplit('-').next().unwrap_or(rest);
            assert!(
                times_feature_set(feature_set),
                "{element} {size} {order} {mode} times the listing of {feature_set}, \
                 which this run does not time"
            );
        }
    }

    /// The Rust row of the family passes the check that the row asks of a listing, in
    /// both orders and for both kinds of key: the keys come out as the reference sort
    /// of that order leaves the keys, every position answers once, and the carried value
    /// standing at a position names the key that entered beside the position. A float
    /// key is compared by the bits of the key, so `0.0` and `-0.0` and a NaN each hold
    /// one position.
    #[test]
    fn the_rust_row_keeps_the_promise_its_own_check_asks() {
        let integers = [7_u32, 3, 7, u32::MAX, 0];
        let floats = [-0.0_f32, 1.5, f32::NAN, -1.0, 0.0];
        for order in [Order::Ascending, Order::Descending] {
            rust_row_keeps_the_promise::<u32, u32, 5>(integers, order);
            rust_row_keeps_the_promise::<f32, u8, 5>(floats, order);
        }
    }

    /// `rust_row_keeps_the_promise` hands `keys` to the pair sort of the Rust row,
    /// with the positions `0 .. N - 1` as the carried array, and stops the run when
    /// the answer does not keep the promise of design decision D18 in `order`.
    fn rust_row_keeps_the_promise<K, C, const N: usize>(keys: [K; N], order: Order)
    where
        K: Element + KeyOrder,
        C: Element + TryFrom<usize> + TryInto<usize>,
    {
        let mut tuples = Tuples::<K, C, N>::blank();
        tuples.0.0 = std::array::from_fn(|at| (keys[at], position(at)));
        let keys_in = tuples.keys();
        <K as KeyOrder>::sort_pairs(&mut tuples.0.0[..], order);
        assert!(
            promise_kept(&keys_in, &tuples, order),
            "the Rust row does not keep every carried value beside its own key over \
             {N} {} keys in the {order:?} order",
            std::any::type_name::<K>(),
        );
    }

    /// A call that loses a carried value fails the check of a row. The check reads
    /// the order that the row gives: the ascending answer is not a right answer of a
    /// descending row.
    #[test]
    fn the_check_tells_a_carried_value_left_behind_from_a_right_answer() {
        // The keys 3, 1, 2 come out 1, 2, 3, so the positions answer 1, 2, 0.
        let keys = [3_u32, 1, 2];
        let sorted = Pair::<u32, u32, 3> {
            keys: Aligned([1, 2, 3]),
            carried: Aligned([1, 2, 0]),
        };
        assert!(promise_kept(&keys, &sorted, Order::Ascending));
        assert!(
            !promise_kept(&keys, &sorted, Order::Descending),
            "the ascending answer passed as a descending one"
        );

        // The three keys read the other way round: 3, 2, 1, named by the positions
        // 0, 2, 1 that the keys entered at.
        let backwards = Pair::<u32, u32, 3> {
            keys: Aligned([3, 2, 1]),
            carried: Aligned([0, 2, 1]),
        };
        assert!(promise_kept(&keys, &backwards, Order::Descending));

        // The keys are sorted and every position answered once, but the carried
        // array still holds the entry order of the keys.
        let lost = Pair::<u32, u32, 3> {
            keys: Aligned([1, 2, 3]),
            carried: Aligned([0, 1, 2]),
        };
        assert!(!promise_kept(&keys, &lost, Order::Ascending));
    }

    /// A call that only answers with positions passes the check without touching the
    /// keys, and a call whose positions answer twice fails the check. The argsort that
    /// the rows time is a baseline of x86-64.
    #[cfg(sortnet_asm_x86)]
    #[test]
    fn the_check_asks_nothing_of_the_keys_an_argsort_leaves_alone() {
        let keys = [3_u32, 1, 2];

        // An argsort leaves the keys alone and answers with the positions.
        let argsort = Positions::<u32, 3> {
            keys: Aligned(keys),
            arg: [1, 2, 0],
        };
        assert!(promise_kept(&keys, &argsort, Order::Ascending));

        // Two positions name one key, and the largest key never answers.
        let twice = Positions::<u32, 3> {
            keys: Aligned(keys),
            arg: [1, 2, 2],
        };
        assert!(!promise_kept(&keys, &twice, Order::Ascending));
    }

    /// Equal keys may part in any order, so the check asks which key a position
    /// names and not which copy of the key reached the position.
    #[test]
    fn the_check_lets_equal_keys_part_in_any_order() {
        let keys = [7_u32, 3, 7];
        let sorted = Pair::<u32, i16, 3> {
            keys: Aligned([3, 7, 7]),
            carried: Aligned([1, 2, 0]),
        };
        assert!(promise_kept(&keys, &sorted, Order::Ascending));
    }
}
