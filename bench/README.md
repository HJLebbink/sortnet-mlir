# Benchmark results

`cargo xtask bench` times every generated sort function, the drop-in `sort` of
the `sortnet-mlir` crate, and Rust's `sort_unstable`, and stores the results in
`bench/results/` (design decision D9).

- **The README tables.** A run also writes the tables of the section "Speed" of
  the main [README](../README.md). Two tables show the drop-in sort beside
  Rust's `sort_unstable` and the vector library of the processor, from
  `results/xeon-w5-2455x-dropin.csv` and `results/cortex-x925-dropin.csv`. Two
  tables show the focus set: the AVX-512 functions against x86-simd-sort from
  `results/xeon-w5-2455x.csv`, and the SVE2 functions against Highway's VQSort
  from `results/cortex-x925.csv`. A table appears once the results file holds
  the mean of one row of the table.
- **The drop-in rows.** `cargo xtask bench --dropin` times the rows of the two
  tables of the drop-in sort with the program `longsort`.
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
| `results/<cpu>-dropin.csv`    | The drop-in sort, Rust's `sort_unstable` and the vector library of the processor on the rows of the README tables of the drop-in sort, for example `results/xeon-w5-2455x-dropin.csv`. `cargo xtask bench --dropin` writes the rows. |

The timed winners of the candidate search of design decision D22 stand in no
results file. `cargo xtask search` writes them, one file per processor, into
[`../search/`](../search/README.md), which describes its columns and its rules.

## Columns of `results/<cpu>.csv`

| Column           | Meaning                                                                                                                                                 |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `element`        | The element type, such as `u32` or `f64`                                                                                                                |
| `size`           | The number of elements in one array                                                                                                                     |
| `order`          | `ascending` or `descending`                                                                                                                             |
| `implementation` | The code that the row timed. The next table lists the values                                                                                            |
| `mode`           | `throughput`: many independent arrays, one after the other. `latency`: one array sorted again and again, so each call waits for the call before         |
| `min_ns`         | The fastest time of the row, in nanoseconds per sort                                                                                                      |
| `median_ns`      | The middle time of the row, in nanoseconds per sort                                                                                                       |
| `mean_ns`        | The mean of the times, in nanoseconds per sort. Some rows hold no mean and leave the field empty                                                  |
| `sd_ns`          | The sample standard deviation of the times, in nanoseconds per sort. A row without a mean leaves the field empty too                              |
| `commit`         | The git commit of the code, with `+dirty` when tracked files had changes. `cargo xtask bench --commit <id>` writes `<id>` instead, for a machine that times a copy of the tree without git metadata |
| `llvm`           | The version of the LLVM toolchain that wrote the listings, or `unknown` on a machine that holds no toolchain                                            |
| `cpu`            | The core type that ran the timing, such as `Intel(R) Xeon(R) w5-2455X` or `Cortex-X925`. The name of the results file comes from the core type          |
| `date`           | The day of the run, in UTC                                                                                                                              |
| `processes`      | The processes that timed the row. With more than one process, each process gives one time, the fastest repetition. With one process, each repetition gives one time |

The history of the repository starts later than some timed commits, so `git log`
does not show every commit that a results file or a document names.

The values of `implementation`:

| Value                                              | Code                                                                                                                                      | Platform      |
| -------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | ------------- |
| `sortnet-avx512`, `sortnet-avx2`, `sortnet-sse42`  | The generated listing of one x86 feature set                                                                                              | x86-64        |
| `sortnet-neon`, `sortnet-sve2`                     | The generated listing of one Arm feature set (design decision D23)                                                                        | AArch64 Linux |
| `sortnet-sort`                                     | The drop-in `sort` of the crate, which sorts the slice of the caller with the listings of the best feature set of the processor           | Both          |
| `rust-sort_unstable`                               | Rust's sort                                                                                                                               | Both          |
| `x86-simd-sort`                                    | Intel's AVX-512 sort, `third_party/x86-simd-sort`                                                                                         | x86-64        |
| `highway-vqsort`                                   | `VQSort` of Google Highway, in a run against a checkout in `third_party/highway` (see "The Google Highway baseline")                      | AArch64 Linux |

The four times of a row come from one set of times. The tables in the
main README show `mean_ns` with `sd_ns`, as in `6.09 ± 0.03`, and show `-` for
a row that holds no mean. `cargo xtask bench --compare` reads `median_ns` of a row
of several processes, and `min_ns` of a row of one process.

## Columns of `results/<cpu>-dropin.csv`

Each row is one sort of one array shape. A timed block sorts many arrays of
the row, each array drawn from a separate seed, and the three sorts of one row
sort identical arrays.

| Column           | Meaning                                                                                       |
| ---------------- | --------------------------------------------------------------------------------------------- |
| `element`        | The element type, for example `u32`.                                                          |
| `size`           | The values of one array.                                                                      |
| `shape`          | The input: `random`, `sorted`, or `nearly-sorted`, the sorted array with one swap of two values for every 64 values. |
| `implementation` | `dropin` for `sort_unstable` of the `sortnet-mlir` crate, `rust-sort_unstable`, `x86-simd-sort` or `highway-vqsort`. |
| `order`          | `ascending`, the only order of the README tables.                                             |
| `min_ns`         | The fastest time, in nanoseconds per sort.                                              |
| `median_ns`      | The middle time, in nanoseconds per sort.                                               |
| `mean_ns`        | The mean of the times, in nanoseconds per sort.                                         |
| `sd_ns`          | The sample standard deviation of the times, in nanoseconds.                             |
| `spread`         | The slowest time divided by the fastest.                                                |
| `ns_per_value`   | `min_ns` divided by `size`.                                                                   |
| `note`           | `not measured` for a row timed on a busy machine (see "How a row is timed"), or the reason a library has no row. |
| `commit`         | The commit of the timed code, with `+dirty` for uncommitted changes.                          |
| `llvm`           | The release of LLVM that generated the listings.                                              |
| `cpu`            | The processor that ran the timing.                                                            |
| `processes`      | The processes that timed the row, as in `results/<cpu>.csv`.                                   |

The tables in the main README show `mean_ns` with `sd_ns`. The three times of
one row share one unit: nanoseconds, microseconds or milliseconds, whichever
writes the fastest mean with at most four digits before the point.

## Rows per platform

A run times the feature sets that the architecture has listings for, and Rust's
sort as the baseline.

- **x86-64** gets the three x86 feature sets, the drop-in `sort`, and
  x86-simd-sort.
- **AArch64 Linux** gets NEON and SVE2 (design decision D23) and the drop-in
  `sort`.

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
  sorts ascending. A row of either library is timed in the throughput mode, and
  in the latency mode up to the length that the library sorts with sorting
  networks alone. A longer sort looks at the values, and the latency mode hands
  every call an array that the call before left in order. The limit of
  x86-simd-sort is 512 values, and 256 values of a 64-bit type. The limit of
  VQSort at a register of 128 bits is 128 values of 16 bits, 64 values of 32
  bits, and 16 values of 64 bits.

## How a row is timed

`cargo xtask bench` times every row in 16 processes. The command builds the timing
program in 8 layouts, each with the functions at other addresses, and runs the
8 builds in turns, twice each. A process gets a seed and a place of the stack
of the process. The fastest repetition is the time of a process, and the
columns of the row describe the 16 times. The section "How much the time of
unchanged code moves" gives the reason.

One repetition is one timed block of at least 50 µs, so the 100 ns ticks of the
Windows clock stay a rounding error.

- **Latency mode.** The harness works out how many sorts of one array fit in a
  block.
- **Throughput mode.** The harness takes the count of arrays from the size of
  one array alone, and draws the arrays once for the row. Every block of a row,
  and every implementation of one row, therefore sorts equal arrays. A block
  that still lasts under 50 µs copies the drawn arrays over the working arrays
  and sorts again, so a row of a short sort is timed over a whole block too.
- **Repetitions.** A process times five repetitions of a row, and `-r` asks for
  another count.

The seeds of the 16 processes follow from the constant `SEED` of
`crates/tools/sortnet-testkit/src/timing.rs`, so two runs of one command sort
equal arrays. A program that starts without a seed takes `SEED`. A check that
fails prints the seed of the failing input, and the seed repeats the run. A
program of `crates/tools/sortnet-bench` that draws random input also takes
`--seed <n>`, a decimal number or a hexadecimal number that starts with `0x`,
for a run that has to sort other input. The setting then stands in the command,
as rules 12 and 13 of `docs/design-rules.md` ask. In `ktop`, `kvwindow` and
`topk_time` the option moves the checked input alone, and not the arrays that a
row times.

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

`cargo xtask bench` prints the middle of the processes, and a second table of the
ascending rows, which shows each mean with the half width of the 95 % interval
of the mean, as in `80.9 ±3.2`. The half width is what the noise of the machine
could add to the mean, so a difference between two rows means something only
when the difference is larger than both half widths.

A process prints a `warn:` line to stderr when the slowest repetition of a row
took more than 25 % more time than the fastest repetition. One such process does
no harm, because the middle of 16 processes stays in place. The command prints a
`warn:` line for a row when the middle process took more than 25 % more time than
the fastest process, or when the mean lies more than 3 % above the middle. The
machine was then busy through a large part of the row. Repeat the run after such
a line, before a choice rests on the row.

## How much the time of unchanged code moves

The repetitions of a row run in one process, on one set of arrays, at one place
of the stack, in one build. Five close repetitions therefore say nothing about
the next process or the next build. The option `--against` measures that part:

```text
cargo xtask bench --against .
cargo xtask bench --against ../other-checkout
```

The command builds `longsort` in 8 layouts and starts the program `noise`, which
starts `longsort` many times and changes one circumstance at a time. Each
circumstance has eight fixed levels, one for each build, and every level is timed
15 times:

| Column    | The levels                                                       |
| --------- | ---------------------------------------------------------------- |
| `process` | None: every process runs under equal conditions                  |
| `seed`    | Eight seeds of the timed arrays                                  |
| `stack`   | Eight places of the stack, spread over one page                  |
| `link`    | The eight builds                                                 |

Each column shows how far the middle time of the slowest level lies above the
middle time of the fastest level, in percent. The column `process` shows the
distance that chance gives. A circumstance has an effect on a row when the
column of the circumstance stands clearly above `process` in runs with
different values of `--seed`.

The column `Pair` compares two processes with one seed and one place of the
stack, each with a link order drawn apart, as a comparison of two versions of
the code would. The pair times one code, so the middle difference has to stay
close to zero, and the 95 % interval of the middle has to hold zero in about 19
of 20 rows. Half the width of the interval is the smallest difference between
two versions that a run of the same length can show.

With the folder of another checkout, the second process of the pair runs the
drop-in sort of the other checkout. The column `Pair` then
shows how much more time the other version takes, and the other columns still
describe the first version. A row whose interval holds zero is not decided.

The program reads middle values, because a few processes of a run take far more
time than the rest and the slow processes move a mean. A middle value has one
limitation: the time of a sort of three values moves in steps of whole
processor cycles, and the middle stays on one step until half of the processes
move.

On Windows the linker sorts the generated listings by name, behind the other
functions. The order of the listings stays the same between two builds there.
The command moves the listings with unused bytes instead: up to one page in front
of all listings, and up to 48 bytes behind each listing.

The run writes every timing to `target/layouts/against.csv`, and `noise --help`
lists the options of a run by hand on the builds that stand in `target/layouts/`.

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

- `sortnet-sort` in the throughput mode alone;
- `rust-sort_unstable` in the throughput mode alone;
- the vector library of the architecture, `x86-simd-sort` or `highway-vqsort`,
  where the library has the type: in the throughput mode, and in the latency
  mode up to the limit that
  [the Google Highway baseline](#the-google-highway-baseline) names.

A row of a length carries the columns of every other row, so
`--filter 'u32 40 ascending sortnet-sort'` times one row. The run checks a row
before timing the row, as for the row of a size. A run with `--lengths`
replaces the rows of the sizes, so one run answers one question, and
`cargo xtask bench` never passes the option. The stored rows stay the rows of
the sizes.

A row sorts the first `length` values of an aligned array of the size that
holds the values, and no implementation reads the places behind the values.
The drop-in sort, the bounds of Rust's sort and the length
argument of Intel's library all stop at the length. The option reaches 640,
past the largest generated size. Above the largest generated size the drop-in
sort splits the slice around pivots and finishes the parts with the generated
sorts. A slice of `u8` or `i8` goes to the counting sort.

`cargo xtask bench` pins the program to one core. Pin a hand-started run of
`--lengths` to one core from the shell. The `warn:` lines of a busy machine
show when the run was not pinned.
