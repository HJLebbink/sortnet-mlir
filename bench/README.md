# Benchmark results

`cargo xtask bench` times every generated sort function, the drop-in `sort` of
the `sortnet-mlir` crate, and Rust's `sort_unstable`, and stores the results in
`bench/results/` (design decision D9).

- **The README tables.** A run also writes the tables of the focus set into the
  section "Speed" of the main [README](../README.md). One table compares the
  AVX-512 functions with x86-simd-sort from `results/xeon-w5-2455x.csv`. The
  other table compares the SVE2 functions with Highway's VQSort from
  `results/cortex-x925.csv`. A table appears once the results file holds the
  mean of one row of the table.
- **Another processor.** A run on another processor stores the rows of the run
  and leaves the section "Speed" unchanged.
- **No new timing.** `cargo xtask bench --readme` writes the tables again from
  the stored results, without timing anything.

[docs/benchmarking.md](../docs/benchmarking.md) explains how the timed code
comes about: the listings that `cargo xtask gen` writes, and how the benchmark
program reaches the listings.

| File                          | Contents                                                                                                                                                                                                     |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `results/<cpu>.csv`           | One row per measurement on one processor, for example `results/xeon-w5-2455x.csv`. `cargo xtask bench` overwrites the rows that the run measures and keeps the other rows. Commit the file when a result is worth keeping. |
| `results/<cpu>-kv.csv`        | The rows of the key-value family of design decision D18 on one processor, for example `results/xeon-w5-2455x-kv.csv`. `cargo xtask bench --filter kv` writes the rows. A run with `--filter kv` leaves the tables in `README.md` unchanged, because the tables hold the plain sorts. |
| `results/<cpu>-selection.csv` | The timed winners of `cargo xtask gen --dynamic-select` on one processor (design decision D22). `cargo xtask gen` keeps each winner while the candidates of the function stay unchanged. Commit the file to keep the winners. |
| `results/<cpu>-ssort.csv`     | The times of `ssort` and of uutils `sort` on one processor (design decision D30). `cargo run --release -p ssort-bench -- --csv <file>` writes the rows.                                                       |

## Columns of `results/<cpu>.csv`

| Column           | Meaning                                                                                                                                                 |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `element`        | The element type, such as `u32` or `f64`                                                                                                                |
| `size`           | The number of elements in one array                                                                                                                     |
| `order`          | `ascending` or `descending`                                                                                                                             |
| `implementation` | The code that the row timed. The next table lists the values                                                                                            |
| `mode`           | `throughput`: many independent arrays, one after the other. `latency`: one array sorted again and again, so each call waits for the call before         |
| `min_ns`         | The fastest repetition, in nanoseconds per sort                                                                                                         |
| `median_ns`      | The middle repetition, in nanoseconds per sort                                                                                                          |
| `mean_ns`        | The mean of the repetitions, in nanoseconds per sort. Some rows hold no mean and leave the field empty                                                  |
| `sd_ns`          | The sample standard deviation of the repetitions, in nanoseconds per sort. A row without a mean leaves the field empty too                              |
| `commit`         | The git commit of the code, with `+dirty` when tracked files had changes. `cargo xtask bench --commit <id>` writes `<id>` instead, for a machine that times a copy of the tree without git metadata |
| `llvm`           | The version of the LLVM toolchain that wrote the listings, or `unknown` on a machine that holds no toolchain                                            |
| `cpu`            | The core type that ran the timing, such as `Intel(R) Xeon(R) w5-2455X` or `Cortex-X925`. The name of the results file comes from the core type          |
| `date`           | The day of the run, in UTC                                                                                                                              |

The values of `implementation`:

| Value                                              | Code                                                                                                                                      | Platform      |
| -------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | ------------- |
| `sortnet-avx512`, `sortnet-avx2`, `sortnet-sse42`  | The generated listing of one x86 feature set                                                                                              | x86-64        |
| `sortnet-neon`, `sortnet-sve2`                     | The generated listing of one Arm feature set (design decision D23)                                                                        | AArch64 Linux |
| `sortnet-sort`                                     | The drop-in `sort` of the crate, which reads and writes the slice of the caller with masked moves and takes the AVX-512 listings only     | x86-64        |
| `rust-sort_unstable`                               | Rust's sort                                                                                                                               | Both          |
| `x86-simd-sort`                                    | Intel's AVX-512 sort, `third_party/x86-simd-sort`                                                                                         | x86-64        |
| `highway-vqsort`                                   | `VQSort` of Google Highway, in a run against a checkout in `third_party/highway` (see "The Google Highway baseline")                      | AArch64 Linux |

The four times of a row come from one set of repetitions. The tables in the
main README show `mean_ns` with `sd_ns`, as in `6.09 ± 0.03`, and show `-` for
a row that holds no mean. `cargo xtask bench --compare` reads `min_ns`.

## Columns of `results/<cpu>-selection.csv`

Each row is one candidate network of a function at one CPU feature set.

| Column        | Meaning                                                                                                                                                                                    |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `function`    | The symbol of the function, such as `sortnet_sort_u32_17_asc`                                                                                                                              |
| `feature_set` | `avx512`, `avx2` or `sse42`                                                                                                                                                                |
| `candidate`   | The index of the candidate, in the order of the candidates of the generator                                                                                                                |
| `min_ns`      | The fastest of the 2,500 repetitions that the selection program times in the throughput mode, in nanoseconds per sort                                                                      |
| `kept`        | `yes` for the candidate that the generator keeps, empty for the other candidates                                                                                                           |
| `fingerprint` | A hash of the listings of all candidates of the function at the feature set. When a listing changes, the hash no longer matches, and the generator lets the `llvm-mca` model choose again |
| `network`     | The candidate network in words, such as `data/sort-017.txt`, for the reader                                                                                                                |

## Columns of `results/<cpu>-ssort.csv`

`ssort-bench` times whole `sort` programs on files. Each row is one program on
one workload.

| Column     | Meaning                                                                      |
| ---------- | ---------------------------------------------------------------------------- |
| `workload` | The name of the workload, such as `numeric`                                  |
| `options`  | The options that `sort` ran with. `{tmp}` and similar words stand for a file |
| `locale`   | The value of `LC_ALL`                                                        |
| `threads`  | The value of `--parallel`, or `default` for a run without the option         |
| `lines`    | The lines of each input                                                      |
| `seeds`    | The count of inputs that the row sorted                                      |
| `rounds`   | The timed runs on each input                                                 |
| `program`  | `uutils` or `ssort`                                                          |
| `version`  | The first line of `--version`                                                |
| `seconds`  | The fastest round of each input, averaged over the inputs                    |
| `result`   | `reference` for uutils `sort`. For `ssort`: `same`, `differs` or `failed`, against the output of uutils `sort` |

## Rows per platform

A run times the feature sets that the architecture has listings for, and Rust's
sort as the baseline.

- **x86-64** gets the three x86 feature sets, the drop-in `sort`, and
  x86-simd-sort.
- **AArch64 Linux** gets NEON and SVE2 (design decision D23) and no drop-in
  row. The drop-in sort takes the AVX-512 listings only, so a drop-in row on
  Arm would repeat the Rust row.

The x86 tokens and the build of x86-simd-sort compile on x86-64 only, so one
program builds on both architectures.

`cargo xtask bench` pins the program to one core with `taskset`. A machine with
two kinds of core gets the core that boosts to the highest frequency, and the
`cpu` column names the core type. The two kinds of core keep two results
files, because a row of nanoseconds from a small core is not a row from a big
core.

### The Google Highway baseline

The `highway-vqsort` rows build against a checkout of Google Highway
(<https://github.com/google/highway>) in `third_party/highway`, beside the
tracked `third_party/x86-simd-sort`.

- **Git does not track `third_party/highway`,** so a clone holds no copy of the
  library. Put a checkout of release 1.4.0 in the folder to get the rows. The
  Arm rows of `results/cortex-x925.csv` were timed against release 1.4.0.
- **The build.** `crates/tools/sortnet-bench/build.rs` compiles the sources of
  `hwy/contrib/sort` of the checkout beside
  `crates/tools/sortnet-bench/cpp/vqsort.cpp`, which offers plain C functions
  for the types that the library sorts. The build compiles the library only
  when the target is AArch64 Linux and `third_party/highway/hwy` exists.
  Otherwise the `highway-vqsort` rows do not exist, the build prints nothing,
  and the build succeeds.
- **The instruction set.** The library keeps a copy of every sort per
  instruction set and chooses one copy at run time. The build therefore names
  no instruction set, and the program prints on standard error the instruction
  set that a call reached.
- **Types without a row.** The library has no sort for a key of eight bits, so
  a `u8` or `i8` function is timed against Rust's sort alone. The half-float
  sort of the library takes the `float16_t` type of the library, so the `f16`
  and `bf16` functions have no `highway-vqsort` row either.
- **Order and modes.** Like an `x86-simd-sort` row, a `highway-vqsort` row
  sorts ascending and is timed in both modes.

## How a row is timed

One repetition is one timed block of at least 50 µs, so the 100 ns ticks of the
Windows clock stay a rounding error.

- **Latency mode.** The harness works out how many sorts of one array fit in a
  block.
- **Throughput mode.** The harness takes the count of arrays from the size of
  one array alone, and draws the arrays once for the row. Every block of a row,
  and every implementation of one row, therefore sorts equal arrays. A block
  that still lasts under 50 µs copies the drawn arrays over the working arrays
  and sorts again, so a row of a short sort is timed over a whole block too.
- **Repetitions.** The repetitions of a row are the samples of the row.
  `cargo xtask bench` times five repetitions per row, which is the rule of
  design decision D9 for a time that a choice rests on, and `-r` asks for more.

The drawn input starts from the constant `SEED` of
`crates/tools/sortnet-testkit/src/timing.rs`, so two runs of one command sort
equal arrays. A check that fails prints the seed of the failing input, and the
seed repeats the run. A program of `crates/tools/sortnet-bench` that draws
random input also takes `--seed <n>`, a decimal number or a hexadecimal number
that starts with `0x`, for a run that has to check other input. The setting
then stands in the command, as rules 12 and 13 of `docs/design-rules.md` ask.
The option does not move the arrays that a row times, except in `kvlongsort`
and `large`.

The fastest repetition is the floor of the code: the least time that the
machine takes for one sort when nothing else is busy. The minimum over the
repetitions removes what disturbs one block, such as an interrupt or a page
fault. The minimum removes nothing when the disturbance lasts longer than a
block, because the fastest block is then slowed too. Measured on the Intel
Xeon w5-2455X:

- One process that streamed 32 MB raised the time of the AVX2 sort of 128 `u32`
  values from 80 ns to 190 ns. The position of the process among the twelve
  cores made no difference, and the rows of every feature set moved together.
- Under the streaming load the AVX-512 sort of 128 `u32` values once took
  228 ns against the usual 72 ns.
- Rows taken while another build of the project ran took 50 to 150 % more time
  than the rows of an idle machine.

The spread of the repetitions therefore tells a floor from a measurement. The
program prints the mean and the standard deviation of the repetitions.
`cargo xtask bench` prints a second table of the ascending rows, which shows
each mean with the half width of the 95 % interval of the mean, as in
`80.9 ±3.2`. The half width is what the noise of the machine could add to the
mean, so a difference between two rows means something only when the
difference is larger than both half widths.

A row prints a `warn:` line to stderr when the slowest repetition took more
than 25 % more time than the fastest repetition. The machine was then busy
through the whole row, so the row is not a measurement. Repeat the run after a
`warn:` line. A stored row that disagrees by far with a fresh run of one filter
was timed on a busy machine: time the row again before a choice rests on the
row.

## The run of `--lengths`

`cargo xtask bench` times the drop-in sort of design decision D21 at the
generated sizes alone. The release rule of design decision D25 compares two
sorts at every length. The drop-in sort picks a size for a length and moves
the values with a mask, so a length between two sizes pays for the padding of
the larger size. The benchmark program has a separate option for the lengths
between the sizes:

```text
cargo build --release --package sortnet-bench --bin sortnet-bench
target/release/sortnet-bench --lengths 1-640 --filter u32 > lengths-u32.csv
```

With `--lengths A-B` the run times every length of the closed range, for every
element type that the drop-in sort takes. The run times three implementations:

- `sortnet-sort` in both modes;
- `rust-sort_unstable` in the throughput mode alone;
- `x86-simd-sort` in both modes, where the library has the type.

A row of a length carries the columns of every other row, so
`--filter 'u32 40 ascending sortnet-sort'` times one row. The run checks a row
before timing the row, as for the row of a size. A run with `--lengths`
replaces the rows of the sizes, so one run answers one question, and
`cargo xtask bench` never passes the option. The stored rows stay the rows of
the sizes.

A row sorts the first `length` values of an aligned array of the size that
holds the values, and no implementation reads the places behind the values.
The mask of the drop-in listing, the bounds of Rust's sort and the length
argument of Intel's library all stop at the length. The option reaches 640,
past the largest generated size. Above the largest generated size the drop-in
sort splits the slice with AVX-512 compress stores and finishes the parts with
the generated sorts. A slice of `u8` or `i8` goes to the counting sort.

`cargo xtask bench` pins the program to one core. Pin a hand-started run of
`--lengths` to one core from the shell. The `warn:` lines of a busy machine
show when the run was not pinned.
