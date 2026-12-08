# The key-value sorts of design decision D18

The page is a research note. No code of the page is in the published crate: no
function of the family is released (design decision D25). The benchmark
program `crates/tools/sortnet-bench` times the family, and
`cargo xtask bench --filter kv` runs the program.

## The question

`cargo xtask gen` writes the key-value functions
`sortnet_kv_<key>_<carried>_<n>` with the Rust wrappers
`sort_kv_<key>_<carried>_<n>`. Each function sorts `n` keys and applies every
move of a key to a carried array. Which code is faster: the family, Rust's
comparison sort of `(key, value)` pairs, or the two functions of Intel's
x86-simd-sort for a key-value sort? The carried array holds the positions
`0 .. n - 1`, so every call is an argsort, the main case of design decision
D18.

The measured family is the pairs of key and carried type of the table, at the
sizes 16, 32, 64, 128 and 256, ascending, at the AVX-512 feature set:

| Keys  | Carried      |
| ----- | ------------ |
| `u16` | `u16`        |
| `i16` | `u16`        |
| `u32` | `u32`, `u8`  |
| `i32` | `u32`, `u8`  |
| `u64` | `u32`, `u64` |
| `i64` | `u32`, `u64` |

## The baselines

| `implementation`                        | What the row times                                  |
| --------------------------------------- | --------------------------------------------------- |
| `sortnet-kv-<carried>-avx512`           | one generated listing, through the AVX-512 token    |
| `rust-sort_unstable_by_key-<carried>`   | Rust's sort of `(key, value)` pairs, throughput only |
| `x86-simd-sort-keyvalue`                | Intel's `keyvalue_qsort`, carrying the key's width  |
| `x86-simd-sort-argsort`                 | Intel's `argsort`, positions only, keys left alone  |

The Rust row and the family rows exist for every function. The two Intel rows
exist for `u32` keys with `u32` values and for `u64` keys with `u64` values.

The carried type is part of the name of a family row and of a Rust row. Two
functions of the family can share a key type and a size, such as `u32`/`u32`
and `u32`/`u8` at 16 keys. Without the carried type in the name, the columns
that identify a measurement in a results file would hold two different rows
under one name.

The two Intel rows reach the vendored library through
`crates/tools/sortnet-bench/cpp/xss.cpp`, as the plain rows of the benchmark
do.

Most pairs have no Intel row:

- **16-bit keys.** The library has no key-value network for a 16-bit type, so
  the `u16` and `i16` keys are timed against Rust's comparison sort alone.
- **A carried type of another width.** `keyvalue_qsort` carries a value of the
  width of the key and no other width. The pairs with a `u8` carried array, and
  the pairs with a `u32` carried array beside a 64-bit key, therefore have no
  `keyvalue` row.
- **Signed keys.** The benchmark instantiates `argsort` for the unsigned key
  types only.

In the two pairs with Intel rows, Intel's key-value sort moves 4 or 8 bytes
per key, the width of the key.

## The method

```text
cargo xtask bench --filter kv
```

The numbers come from three runs on an Intel Xeon w5-2455X, with five
repetitions per row, on logical processor 2, at high priority. Each number is
the fastest repetition of the fastest of the three runs, so a row states the
floor of the code. The program times the family, the baselines, and one plain
sort as a control.

**The control.** Each run also times the plain sort of 64 `u32` keys at
AVX-512 under the name `sortnet-avx512-control`. The separate name keeps the
control apart from the rows of the plain sorts. The stored floor of the plain
sort is 33.6 ns, and the three runs give the control 33.1 ns, 32.2 ns and
32.2 ns, so the machine was idle during all three runs. On a busy machine the
control reads 91.1 ns, and the page quotes no number of such a run.

**The limit of the control.** The control does not detect every disturbance.
In a second set of three runs the control holds the floor (33.4 ns, 33.6 ns
and 34.4 ns), and 93 of the 191 rows still take more than 15 % more time than
the stored numbers, in every key width.

- The 256 `u64` keys with a `u64` carried array of the family read 1229.7 ns
  in the second set against 1006.2 ns in the stored set.
- Intel's key-value sort of 16 `u32` keys reads 41.2 ns against 23.4 ns.
- Of the 93 rows, 10 are rows of the family, 46 are the Rust comparison sort
  and 37 are the two Intel functions.

The control is one array of 64 keys, 256 bytes, which stays in the L1 cache of
the core whatever else the machine does. The slower rows touch more memory, and
the memory traffic of other work slows the rows. The spread of the repetitions
does not show the disturbance either, because the three runs of the second set
agree with each other. So a difference of the page is only as good as the run
behind the difference: time the wide rows again before quoting a difference.
The stored numbers stay, because a floor is a minimum, and the second set is
slower wherever the two sets differ.

**The marks.** A number carries a star when the slowest repetition takes at
least 25 % more time than the fastest repetition, inside one run or across the
three runs. A starred number is not a measurement (`bench/README.md`): the
machine or the code varies more than the measured difference. The page always
shows the star, and a difference inherits the star of either number of the
difference.

- 41 of the 191 measurements of the three runs carry a star.
- 33 of the 41 are the Rust comparison sort, whose time depends on the random
  keys.
- Seven are rows of the family. The widest spread is 33 % (`i64`/`u64` at 256
  keys, throughput).
- One is Intel's key-value sort at 16 `u32` keys.
- The control never carries a star, and the three fastest repetitions of the
  control lie within 2.6 %. A star therefore describes the row and not the
  whole machine.
- 35 of the 100 table rows carry a star into at least one difference.

**The check.** The program checks each row on one random input before the
timing. The keys must come out as the reference sort leaves the keys, every
position must appear once, and the key at a place must be the key that entered
beside the position that the carried array names at the place. A row that
fails stops the run.

`bench/results/xeon-w5-2455x-kv.csv` holds the 191 rows in the columns of a
results file, each row at the fastest of the three runs, as `cargo xtask bench`
keeps a row. The rows of the plain sorts and the tables of `README.md` are
separate: the family has a separate file, and the control has a separate name.

## The tables

Every number is nanoseconds for one call of one function.

| Column | Meaning |
| --- | --- |
| `ns` | The family |
| `Rust pairs` | `rust-sort_unstable_by_key-<carried>` |
| `keyvalue` | `x86-simd-sort-keyvalue` |
| `argsort` | `x86-simd-sort-argsort` |
| `Against ...` | The time of the family against the baseline: `93 % less` means that the family takes 93 % less time than the baseline |

A dash means that the baseline has no such row. The Rust comparison sort has no
latency row: the time of Rust's sort depends on the input, and the latency mode
hands Rust's sort an array that the call before already sorted.

### 16-bit keys

| keys | carried | n | mode | ns | Rust pairs | Against Rust | keyvalue | Against keyvalue | argsort | Against argsort |
| ---- | ------- | - | ---- | -- | ---------- | ------------ | -------- | ---------------- | ------- | --------------- |
| u16 | u16 | 16 | throughput | 8.3 | 120.3 | 93 % less | - | - | - | - |
| u16 | u16 | 16 | latency | 14.6 | - | - | - | - | - | - |
| i16 | u16 | 16 | throughput | 8.3\* | 119.7 | 93 % less\* | - | - | - | - |
| i16 | u16 | 16 | latency | 14.8 | - | - | - | - | - | - |
| u16 | u16 | 32 | throughput | 15.0 | 203.5 | 93 % less | - | - | - | - |
| u16 | u16 | 32 | latency | 27.3 | - | - | - | - | - | - |
| i16 | u16 | 32 | throughput | 15.0\* | 207.4\* | 93 % less\* | - | - | - | - |
| i16 | u16 | 32 | latency | 27.3 | - | - | - | - | - | - |
| u16 | u16 | 64 | throughput | 39.0 | 468.0 | 92 % less | - | - | - | - |
| u16 | u16 | 64 | latency | 45.4 | - | - | - | - | - | - |
| i16 | u16 | 64 | throughput | 39.0 | 461.7\* | 92 % less\* | - | - | - | - |
| i16 | u16 | 64 | latency | 44.6 | - | - | - | - | - | - |
| u16 | u16 | 128 | throughput | 80.7 | 1032.8\* | 92 % less\* | - | - | - | - |
| u16 | u16 | 128 | latency | 82.5 | - | - | - | - | - | - |
| i16 | u16 | 128 | throughput | 79.9 | 1115.6\* | 93 % less\* | - | - | - | - |
| i16 | u16 | 128 | latency | 82.6 | - | - | - | - | - | - |
| u16 | u16 | 256 | throughput | 177.0 | 2165.6 | 92 % less | - | - | - | - |
| u16 | u16 | 256 | latency | 179.3 | - | - | - | - | - | - |
| i16 | u16 | 256 | throughput | 176.6 | 2181.2\* | 92 % less\* | - | - | - | - |
| i16 | u16 | 256 | latency | 179.3 | - | - | - | - | - | - |

### 32-bit keys

| keys | carried | n | mode | ns | Rust pairs | Against Rust | keyvalue | Against keyvalue | argsort | Against argsort |
| ---- | ------- | - | ---- | -- | ---------- | ------------ | -------- | ---------------- | ------- | --------------- |
| u32 | u32 | 16 | throughput | 9.6 | 122.5 | 92 % less | 23.4 | 59 % less | 50.2 | 81 % less |
| u32 | u32 | 16 | latency | 15.8 | - | - | 24.0\* | 34 % less\* | 47.1 | 66 % less |
| u32 | u8 | 16 | throughput | 9.2 | 119.5 | 92 % less | - | - | - | - |
| u32 | u8 | 16 | latency | 15.9 | - | - | - | - | - | - |
| i32 | u32 | 16 | throughput | 9.6 | 122.7 | 92 % less | - | - | - | - |
| i32 | u32 | 16 | latency | 15.6 | - | - | - | - | - | - |
| i32 | u8 | 16 | throughput | 9.2 | 122.9\* | 93 % less\* | - | - | - | - |
| i32 | u8 | 16 | latency | 16.0 | - | - | - | - | - | - |
| u32 | u32 | 32 | throughput | 28.9 | 221.9\* | 87 % less\* | 48.7 | 41 % less | 92.9 | 69 % less |
| u32 | u32 | 32 | latency | 31.4 | - | - | 50.1 | 37 % less | 85.3 | 63 % less |
| u32 | u8 | 32 | throughput | 26.0 | 207.0 | 87 % less | - | - | - | - |
| u32 | u8 | 32 | latency | 29.1 | - | - | - | - | - | - |
| i32 | u32 | 32 | throughput | 27.3 | 208.2 | 87 % less | - | - | - | - |
| i32 | u32 | 32 | latency | 28.8 | - | - | - | - | - | - |
| i32 | u8 | 32 | throughput | 26.4 | 204.3\* | 87 % less\* | - | - | - | - |
| i32 | u8 | 32 | latency | 29.4 | - | - | - | - | - | - |
| u32 | u32 | 64 | throughput | 56.2 | 473.4\* | 88 % less\* | 106.8 | 47 % less | 194.9 | 71 % less |
| u32 | u32 | 64 | latency | 58.9 | - | - | 106.4 | 45 % less | 187.1 | 69 % less |
| u32 | u8 | 64 | throughput | 57.9 | 457.8\* | 87 % less\* | - | - | - | - |
| u32 | u8 | 64 | latency | 58.3 | - | - | - | - | - | - |
| i32 | u32 | 64 | throughput | 56.1 | 462.5 | 88 % less | - | - | - | - |
| i32 | u32 | 64 | latency | 58.9 | - | - | - | - | - | - |
| i32 | u8 | 64 | throughput | 57.2 | 453.1\* | 87 % less\* | - | - | - | - |
| i32 | u8 | 64 | latency | 58.3 | - | - | - | - | - | - |
| u32 | u32 | 128 | throughput | 126.2 | 1028.1 | 88 % less | 243.8 | 48 % less | 478.9 | 74 % less |
| u32 | u32 | 128 | latency | 126.8 | - | - | 243.0 | 48 % less | 471.1 | 73 % less |
| u32 | u8 | 128 | throughput | 128.1 | 1009.4\* | 87 % less\* | - | - | - | - |
| u32 | u8 | 128 | latency | 133.2 | - | - | - | - | - | - |
| i32 | u32 | 128 | throughput | 126.2 | 1020.3\* | 88 % less\* | - | - | - | - |
| i32 | u32 | 128 | latency | 126.6 | - | - | - | - | - | - |
| i32 | u8 | 128 | throughput | 128.3 | 993.8\* | 87 % less\* | - | - | - | - |
| i32 | u8 | 128 | latency | 133.2 | - | - | - | - | - | - |
| u32 | u32 | 256 | throughput | 325.0 | 2462.5\* | 87 % less\* | 843.8 | 61 % less | 1140.6 | 72 % less |
| u32 | u32 | 256 | latency | 321.5 | - | - | 734.4 | 56 % less | 1129.7 | 72 % less |
| u32 | u8 | 256 | throughput | 312.9 | 2153.1 | 85 % less | - | - | - | - |
| u32 | u8 | 256 | latency | 312.9 | - | - | - | - | - | - |
| i32 | u32 | 256 | throughput | 329.3 | 2278.1\* | 86 % less\* | - | - | - | - |
| i32 | u32 | 256 | latency | 311.3 | - | - | - | - | - | - |
| i32 | u8 | 256 | throughput | 316.4 | 2137.5\* | 85 % less\* | - | - | - | - |
| i32 | u8 | 256 | latency | 312.5 | - | - | - | - | - | - |

### 64-bit keys

| keys | carried | n | mode | ns | Rust pairs | Against Rust | keyvalue | Against keyvalue | argsort | Against argsort |
| ---- | ------- | - | ---- | -- | ---------- | ------------ | -------- | ---------------- | ------- | --------------- |
| u64 | u32 | 16 | throughput | 22.1 | 112.7\* | 80 % less\* | - | - | - | - |
| u64 | u32 | 16 | latency | 24.9 | - | - | - | - | - | - |
| u64 | u64 | 16 | throughput | 21.3 | 110.7 | 81 % less | 37.4 | 43 % less | 49.7 | 57 % less |
| u64 | u64 | 16 | latency | 26.1 | - | - | 39.8 | 34 % less | 49.1 | 47 % less |
| i64 | u32 | 16 | throughput | 22.0 | 112.3\* | 80 % less\* | - | - | - | - |
| i64 | u32 | 16 | latency | 24.9 | - | - | - | - | - | - |
| i64 | u64 | 16 | throughput | 21.3 | 110.9\* | 81 % less\* | - | - | - | - |
| i64 | u64 | 16 | latency | 26.1 | - | - | - | - | - | - |
| u64 | u32 | 32 | throughput | 52.2 | 373.0\* | 86 % less\* | - | - | - | - |
| u64 | u32 | 32 | latency | 52.5 | - | - | - | - | - | - |
| u64 | u64 | 32 | throughput | 52.1 | 381.2 | 86 % less | 93.1 | 44 % less | 106.4 | 51 % less |
| u64 | u64 | 32 | latency | 51.8 | - | - | 92.7 | 44 % less | 100.8 | 49 % less |
| i64 | u32 | 32 | throughput | 52.3 | 377.7\* | 86 % less\* | - | - | - | - |
| i64 | u32 | 32 | latency | 52.6 | - | - | - | - | - | - |
| i64 | u64 | 32 | throughput | 50.9 | 388.3\* | 87 % less\* | - | - | - | - |
| i64 | u64 | 32 | latency | 53.1 | - | - | - | - | - | - |
| u64 | u32 | 64 | throughput | 123.2 | 739.1\* | 83 % less\* | - | - | - | - |
| u64 | u32 | 64 | latency | 123.0 | - | - | - | - | - | - |
| u64 | u64 | 64 | throughput | 123.0 | 765.6 | 84 % less | 221.1 | 44 % less | 240.6 | 49 % less |
| u64 | u64 | 64 | latency | 123.0 | - | - | 220.3 | 44 % less | 236.7 | 48 % less |
| i64 | u32 | 64 | throughput | 123.2 | 759.4\* | 84 % less\* | - | - | - | - |
| i64 | u32 | 64 | latency | 123.0 | - | - | - | - | - | - |
| i64 | u64 | 64 | throughput | 123.0 | 771.9\* | 84 % less\* | - | - | - | - |
| i64 | u64 | 64 | latency | 123.0 | - | - | - | - | - | - |
| u64 | u32 | 128 | throughput | 303.9 | 1671.9\* | 82 % less\* | - | - | - | - |
| u64 | u32 | 128 | latency | 306.6 | - | - | - | - | - | - |
| u64 | u64 | 128 | throughput | 302.0 | 1656.2\* | 82 % less\* | 571.9 | 47 % less | 607.8 | 50 % less |
| u64 | u64 | 128 | latency | 300.8 | - | - | 566.4 | 47 % less | 601.6 | 50 % less |
| i64 | u32 | 128 | throughput | 306.6 | 1600.0\* | 81 % less\* | - | - | - | - |
| i64 | u32 | 128 | latency | 306.2 | - | - | - | - | - | - |
| i64 | u64 | 128 | throughput | 302.3 | 1728.1\* | 83 % less\* | - | - | - | - |
| i64 | u64 | 128 | latency | 300.8 | - | - | - | - | - | - |
| u64 | u32 | 256 | throughput | 821.9\* | 3306.2\* | 75 % less\* | - | - | - | - |
| u64 | u32 | 256 | latency | 815.6 | - | - | - | - | - | - |
| u64 | u64 | 256 | throughput | 1006.2 | 3343.8 | 70 % less | 1800.0 | 44 % less | 1475.0 | 32 % less |
| u64 | u64 | 256 | latency | 1000.0 | - | - | 1568.8 | 36 % less | 1457.8 | 31 % less |
| i64 | u32 | 256 | throughput | 812.5\* | 3343.8\* | 76 % less\* | - | - | - | - |
| i64 | u32 | 256 | latency | 807.8\* | - | - | - | - | - | - |
| i64 | u64 | 256 | throughput | 998.4\* | 3487.5\* | 71 % less\* | - | - | - | - |
| i64 | u64 | 256 | latency | 990.6\* | - | - | - | - | - | - |

## Where the family is fastest, and where the margin is small

The family takes less time than every baseline at every measured size:

| Baseline | Time of the family against the baseline |
| --- | --- |
| Rust's comparison sort of pairs | 70 to 93 % less |
| Intel's key-value sort | 34 to 61 % less |
| Intel's argsort | 31 to 81 % less |

Against Rust's sort the margin is widest for the 16-bit keys, at 93 % less
time, and smallest at 256 keys of 64 bits with a 64-bit carried array, at 70 %
less time. Intel's argsort does less work than the family: the argsort returns
positions and leaves the keys in place.

The margin is smallest at two places:

- **256 keys of 64 bits.** Every margin against every baseline is smallest at
  256 keys of 64 bits, and four of the seven starred rows of the family are
  rows of 256 keys of 64 bits. For the four starred rows the machine set the
  number, not the listing. Time the four rows again before quoting the rows.
- **16 keys, in the latency mode.** Intel's key-value sort comes closest: the
  family takes 34 % less time for `u32`/`u32` and for `u64`/`u64`. A call of 16
  keys is short, so loading the two arrays and writing the arrays back is most
  of the call, and both libraries pay for the loads and the stores.

No row of the family is slower than a baseline that does equal work.

The family is slower than a plain sort of the keys alone, which is the price of
the carried array. The stored floor of the plain `u32` sort at 64 keys is
33.6 ns (`bench/results/xeon-w5-2455x.csv`), and the key-value sort of 64 keys
with a `u32` carried array takes 56.2 ns, which is 67 % more time. At 128 keys
the plain sort takes 80.8 ns and the family 126.2 ns, which is 56 % more time.
Across the family the carried array costs 50 to 100 % more time than the plain
sort of the keys. For that reason design decision D18 keeps the plain sorts
beside the key-value sorts.

The Intel key-value rows above 128 keys need a caution. `keyvalue_qsort` uses a
sorting network only up to 128 keys. Above 128 keys `keyvalue_qsort`
partitions, and the quicksort of the library returns early when the array is
already sorted. The latency mode times one call after another on one array, so
the call at 256 keys starts from an array that the call before left sorted. The
latency rows of Intel at 256 keys (56 % less for `u32`, 36 % less for `u64`)
are therefore a floor that the library reaches only because of the input of the
mode. The latency rows of the family have no such shortcut: a network does
equal work for every input.

## Above the largest size of the family

The key-value drop-in sort of design decision D21 sorts 257 pairs and more
with the split rounds of the long-list sort
(`crates/sort-functions/sortnet-mlir/src/qsort.rs`). The rounds split the pair
of slices around a pivot and move the value of each key with the key. A part of
at most 256 pairs goes to the generated key-value listing, which keeps every
pair. `crates/tools/sortnet-bench/src/bin/kvlongsort.rs` times the call against
Rust's sort of the `(key, value)` pairs and against Intel's `keyvalue_qsort`,
which `crates/tools/sortnet-bench/src/xss.rs` binds for the pairs of the
drop-in sort. Intel's sort supports the ascending order alone.

The machine is an Intel Core i9-11900K, with x86-simd-sort built by GCC, and
one process pinned to one logical processor. A number is the fastest of three
runs of 31 timed blocks. A row is one pair of types, one count of pairs from
257 to 1,000,000, one shape of keys and one order:

- `random` draws every key from the whole range of the type.
- `few` draws every key from a few distinct keys.
- `sorted` hands over keys that are already in the requested order.

The table counts the rows that take more than 5 % more time than a baseline,
and gives the geometric mean of the time of all rows. The table comes from one
measurement of all rows. The section "The stop of the rounds above 256 pairs"
holds a separate measurement of the pairs with `u64` values, with other counts
of slow rows.

| Keys | Rows against Rust | More than 5 % slower | Mean time | Rows against Intel | More than 5 % slower | Mean time |
| --- | --- | --- | --- | --- | --- | --- |
| `random` | 120 | 0 | 60 % less | 60 | 15 | 1 % less |
| `few` | 120 | 24 | 45 % less | 60 | 45 | 25 % more |
| `sorted` | 120 | 114 | 172 % more | 60 | 25 | 5 % more |

The 15 `random` rows that take more than 5 % more time than Intel's sort:

- `f64` keys at each of the 10 counts (16 to 56 % more time);
- `i64` keys at 257 pairs (21 % more);
- `i32` keys at 1,000 pairs (21 % more);
- `u32` keys at 257, 512 and 513 pairs (7 to 12 % more).

The worst rows of the two other shapes:

- `u64` keys at 513 pairs in descending order of `few` keys, against Rust: 97 %
  more time;
- `u64` keys at 513 pairs of `sorted` keys, against Rust: 542 % more time;
- `f64` keys at 4,096 pairs of `few` keys, against Intel: 157 % more time.

Rust's sort finds an ordered input in one pass, and the split rounds do not. No
measurement shows why the `few` rows take more time than Intel's sort.

Time of `random` keys in ascending order, in nanoseconds, and the time of the
drop-in sort against each baseline:

| Pair | Pairs | Drop-in | Rust | Intel | Against Rust | Against Intel |
| --- | --- | --- | --- | --- | --- | --- |
| `u32` with `u32` | 300 | 483 | 1,625 | 570 | 70 % less | 15 % less |
| `u32` with `u32` | 4,096 | 10,154 | 30,340 | 10,646 | 67 % less | 5 % less |
| `u32` with `u32` | 1,000,000 | 4,299,406 | 13,409,976 | 4,355,719 | 68 % less | 1 % less |
| `u64` with `u64` | 300 | 1,240 | 1,735 | 1,660 | 29 % less | 25 % less |
| `u64` with `u64` | 4,096 | 23,516 | 34,701 | 23,134 | 32 % less | 2 % more |
| `u64` with `u64` | 1,000,000 | 9,899,574 | 21,070,023 | 10,011,319 | 53 % less | 1 % less |
| `f64` with `u64` | 300 | 1,838 | 2,659 | 1,180 | 31 % less | 56 % more |
| `f64` with `u64` | 4,096 | 25,445 | 50,174 | 20,019 | 49 % less | 27 % more |
| `f64` with `u64` | 1,000,000 | 10,860,773 | 25,964,153 | 9,315,131 | 58 % less | 17 % more |

## Between the two largest sizes of the family

The key-value drop-in sort of design decision D21 hands a pair of slices to the
masked key-value listing of the smallest size of the family that holds the
pairs (`crates/sort-functions/sortnet-mlir/src/kvdropin.rs`). A masked listing
does equal work for every count of pairs under the mask: the read fills every
lane behind the count, the whole network of the size runs, and the write-back
is masked again. The split rounds of the long-list sort
(`crates/sort-functions/sortnet-mlir/src/qsort.rs`) cost time in proportion to
the pairs, and hand every part to the listing of the size that holds the part,
which keeps every pair. Above 128 pairs, the largest count of a narrower
listing, the two routes therefore cross once inside the counts of the listing
of 256 pairs, and the crossing is a measured number.

`crates/tools/sortnet-bench/src/bin/kvwindow.rs` times both routes of one count
in one release build.

- **The rows** are drawn as the rows of `crates/tools/sortnet-bench/src/kv.rs`:
  the keys over the whole range of the type, and the value of each place is
  the place where the key entered.
- **The check.** The program checks every row before the timing: the keys come
  out in the order of the compare of design decision D3, and every place holds
  the value of the key of the place.
- **The run** is pinned to one logical processor at high priority, on an Intel
  Xeon w5-2455X. A row is the fastest of three timed blocks. A row whose blocks
  differ by a quarter or more is dropped and timed again. The table keeps the
  fastest usable block of three runs.

The table gives the time of the split rounds against the time of the masked
listing of 256 pairs, in blocks of eight counts, in the throughput mode.

| Counts | `u64` with `u64` | `i64` with `u64` | `f64` with `u64` |
| --- | --- | --- | --- |
| 161-168 | 39.4 % less | 39.3 % less | 35.3 % less |
| 169-176 | 36.7 % less | 35.8 % less | 29.5 % less |
| 177-184 | 33.6 % less | 33.8 % less | 30.5 % less |
| 185-192 | 29.4 % less | 30.3 % less | 24.2 % less |
| 193-200 | 26.0 % less | 24.1 % less | 20.4 % less |
| 201-208 | 21.8 % less | 21.9 % less | 18.5 % less |
| 209-216 | 17.7 % less | 17.0 % less | 12.4 % less |
| 217-224 | 13.7 % less | 11.7 % less | 8.3 % less |
| 225-232 | 6.6 % less | 7.7 % less | 6.9 % less |
| 233-240 | 1.8 % less | 4.5 % less | 1.7 % less |
| 241-248 | 1.6 % less | 1.0 % less | 4.6 % more |
| 249-256 | 4.1 % more | 2.9 % more | 8.0 % more |

The rounds stop taking more than five per cent less time inside the block of
225 to 232 pairs of all three pairs of types, so 232 is the window of all
three: `KV_U64_U64_ROUNDS_LARGEST`, `KV_I64_U64_ROUNDS_LARGEST` and
`KV_F64_U64_ROUNDS_LARGEST` of
`crates/sort-functions/sortnet-mlir/src/kvdropin.rs`. A count inside the window
goes to the rounds, which split down to 128 pairs and finish every part with
the listing of the size that holds the part. A count above the window goes to
the listing of 256 pairs.

In the latency mode, which sorts one pair of slices again and again, the rounds
take less time over the counts of the window and past the window: over 225 to
232 pairs the rounds take 30.1 %, 29.9 % and 28.6 % less time, and the rounds
take less time as far as 239 pairs. Past 240 pairs the latency mode hands the
rounds more work than the listing. The counts past 240 are outside the window
in both modes, so the crossing of the throughput mode decides the window.

The three pairs with a `u32` value keep the listing at every count of the
family. The sweep times the split rounds of the three pairs beside the listing,
and the rounds take more time: over 129 to 256 pairs the rounds take 25.9 %
more time on average for `u32`/`u32`, 24.6 % more for `i32`/`u32` and 29.3 %
more for `f32`/`u32`, in the throughput mode. The window of the three pairs is
therefore zero, and a call of the three pairs never takes the rounds.

### The counts of the family with the window and without the window

The table covers the sweep over every count from 129 to 256 pairs of all six
pairs of types, in both modes, beside two baselines: Rust's sort of the
`(key, value)` pairs and Intel's `keyvalue_qsort`. The sweep times two calls in
one release build on equal drawn rows. "Listing only" is a call that takes the
masked listing of 256 pairs at every count. "With the window" is the call of
the library. A row counts as a loss when the row takes more than five per cent
more time than the baseline.

| Pair | Mode | Rows | Intel usable | Losses against Rust | Losses against Intel, listing only | Losses against Intel, with the window |
| --- | --- | --- | --- | --- | --- | --- |
| `u64` with `u64` | throughput | 128 | 128 | 0 | 10 | 0 |
| `u64` with `u64` | latency | 128 | 128 | 0 | 12 | 0 |
| `i64` with `u64` | throughput | 128 | 128 | 0 | 10 | 0 |
| `i64` with `u64` | latency | 128 | 128 | 0 | 12 | 0 |
| `f64` with `u64` | throughput | 128 | 128 | 0 | 22 | 0 |
| `f64` with `u64` | latency | 128 | 126 | 0 | 37 | 0 |
| `u32` with `u32` | throughput | 128 | 128 | 0 | 0 | 0 |
| `u32` with `u32` | latency | 128 | 128 | 0 | 0 | 0 |
| `i32` with `u32` | throughput | 128 | 128 | 0 | 0 | 0 |
| `i32` with `u32` | latency | 128 | 128 | 0 | 0 | 0 |
| `f32` with `u32` | throughput | 128 | 128 | 0 | 0 | 0 |
| `f32` with `u32` | latency | 128 | 125 | 0 | 0 | 0 |

`Intel usable` leaves out the rows whose three timed blocks differ by a quarter
or more: `f32`/`u32` at 129, 130 and 146 pairs and `f64`/`u64` at 129 and 141
pairs, all in the latency mode. The counts beside the five rows are timed, so
one bad block does not drop a pair of types.

- **Against Intel.** With the listing only, 103 rows lose to Intel's sort, and
  every one of the 103 rows is a count of 129 to 256 pairs of a pair with
  `u64` values. With the window, no row loses, in either mode of any of the six
  pairs. With the window, the row closest to a loss is `f64`/`u64` at 237
  pairs, with 1.6 % more time than Intel's sort. 237 pairs is above the window,
  where the call takes the masked listing of 256 pairs. The window changes no
  row that was not a loss.
- **Against the listing only.** Over 129 to 232 pairs of the three pairs with
  the window, the call of the library takes between 53 % less time and equal
  time, and 27 to 33 % less time on average, per pair and mode. The three pairs
  with `u32` values keep the listing at every count, so the two calls of the
  three pairs run equal instructions.
- **Against Rust.** The column is the throughput mode, where every timed call
  starts from a fresh row. The drop-in sort takes 65 to 93 % less time than
  Rust's sort of the pairs, and the row with the smallest margin is `u64`/`u64`
  at 238 pairs, at 65.2 % less time. The latency mode is no fair baseline for
  Rust's sort: the mode sorts one pair of slices again and again, and Rust's
  sort handles an array that the call before left sorted in one pass. In the
  latency mode the drop-in sort takes up to 426 % more time than Rust's sort
  (`i64`/`u64` at 256 pairs). Design decision D9 keeps the latency mode for
  what the mode shows of a listing, which does not read the history of the
  caller between calls.

### Outside the window

`sort_kv` takes the rounds only above 128 pairs, the largest count of a
narrower listing, because the rounds can take less time only above 128 pairs.
Every other count of 2 to 256 pairs of all six pairs of types therefore runs
equal instructions with the window and without the window. The harness times
both calls on one drawn row, so the two calls agree outside the window by
construction, not by measurement.

The measured gap outside the window is the noise of one row of the harness
beside a row of equal code:

- At 513 pairs of `u64`/`u64` in the latency mode the two rows differ by 5.5
  per cent.
- The two rows of 256 pairs that both run the masked listing differ by up to
  4.9 per cent.
- The largest gap of the sweep is at three pairs of `i32`/`u32` in the
  throughput mode: +1.5 ns on a call of 6.8 ns, where the call runs one length
  test before the rounds decline.

At 16 pairs and above, no measured row of any pair of types takes more than 5
per cent more time with the window than without the window. Below 16 pairs the
difference is one branch, and the nanoseconds of the branch are the whole cost.

### The stop of the rounds above 256 pairs

A call of more than 256 pairs of `u64`, `i64` or `f64` keys beside `u64` values
takes the split rounds, and the rounds hand every part to the listing of the
size that holds the part. The rounds of such a call stop at 128 pairs, the stop
of the window of the pair of types
(`crates/sort-functions/sortnet-mlir/src/qsort.rs`, `sort_pairs`). With a stop
at 256 pairs, a part of 129 to 232 pairs would run the listing of 256 pairs,
which does the work of 256 pairs for every count, where one more round and two
smaller listings take less time (the table of the window). The three pairs with
a `u32` value keep the stop at 256 pairs, because the rounds of the three pairs
take more time than the listing at every count of the family.

The table gives the time of the call with the stop at 128 pairs against the
time with the stop at 256 pairs. The machine is an Intel Core i9-11900K on
Linux, with `kvlongsort --repetitions=15`, one pinned core, three rounds of
each build in turn, the fastest block per row, and ascending order. The ranges
run over the three pairs of types and over random keys and few distinct keys:

| Pairs | Random keys | Few distinct keys |
| ---: | --- | --- |
| 257 | 28 to 40 % less | 28 to 38 % less |
| 300 | 4 to 40 % less | 29 to 56 % less |
| 384 | 2 to 20 % less | 6 to 32 % less |
| 512 | 1 % more to 28 % less | 25 to 54 % less |
| 513 | 1 % more to 27 % less | 26 to 52 % less |
| 1,000 | 12 to 19 % less | 27 to 59 % less |
| 4,096 | 17 to 23 % less | 0 to 1 % more |
| 16,384 | 11 to 17 % less | 0 to 1 % more |
| 65,536 | 5 to 8 % less | 0 to 1 % more |
| 1,000,000 | 4 to 7 % less | 0 to 1 % less |

No row of the 180 rows of the three pairs takes more than 5 % more time with
the stop at 128 pairs. The `x86-simd-sort` rows and the rows of Rust's sort,
which run equal code in every build, differ by 0.4 % on average and by 5.4 % at
most between the builds.

A build that also gives a part of 233 to 256 pairs to the listing of 256 pairs
gains no time and loses time on few distinct keys: `i64` at 1,000 pairs takes
1,296 ns with the stop alone and 2,814 ns with the listing for the parts of 233
to 256 pairs. The rounds finish such a part of few keys in less time than the
listing.

Rows that take more than 5 % more time than a baseline, of 60 rows per shape:

| Shape and baseline | Stop at 128 pairs | Stop at 256 pairs |
| --- | ---: | ---: |
| Random keys, against Intel's key-value sort | 5 | 16 |
| Few distinct keys, against Intel's key-value sort | 26 | 36 |
| Few distinct keys, against Rust's sort | 2 | 11 |

With the stop at 128 pairs, no row with random keys takes more than 5 % more
time than Rust's sort. The two rows with few distinct keys that take more than
5 % more time than Rust's sort are `u64` at 384 pairs (20 % more) and `i64` at
300 pairs (9 % more).
