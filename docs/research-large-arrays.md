# Sorting large arrays on CPU

The page holds four studies of sorts of more than 512 values. Each study says
what the study measures, how, and what the result means.

- **Blocks and merges.** Sort blocks of 128 to 512 values with the generated
  networks, then merge the blocks. The scheme takes more time than
  x86-simd-sort at every size, because each merge pass costs more than the
  networks save. The crate does not use the scheme.
- **The long-list sort.** Above the largest generated size of a type, the
  drop-in sort splits the slice with AVX-512 compress instructions, and a
  generated listing finishes each part. The long-list sort takes about the
  time of x86-simd-sort and much less time than Rust's sort.
- **A split round that stops on a part of one value.** A round spends a pass on
  a part whose values are all one value, because the sample of the round
  cannot answer for the whole part. One read of the part answers, and the
  round skips the pass.
- **The slice that already reads in order.** A split does not ask whether a
  part needs a split, so a slice in order would pay for every round. One read
  of the slice sorts the slice.

## Blocks and merges

How fast can a sorting network sort a large array? The generated sorts are
fast up to 512 values, so the scheme sorts blocks of 128, 256 or 512 values
with the generated sorts and then merges the sorted blocks. The study measures
the scheme for AVX-512 `u32` and `u64`, at 1,000, 2,000, 5,000 and 10,000
values, against Rust's `sort_unstable` and Intel's x86-simd-sort. Speed is the
only measure. The code is `crates/tools/sortnet-bench/src/bin/large.rs`.

The result in short:

- **The blocks are cheap.** Sorting the blocks of a `u32` array of 10,000
  values with generated networks costs 0.93 ns per value, which is 90.7 % less
  time than Rust's sort of the whole array and 49.5 % less time than Intel's
  sort.
- **The merge is expensive.** Each merge pass over the data costs another 1.5
  to 1.7 ns per value. At 10,000 values in blocks of 512, the merge is 89 per
  cent of the time.
- **No scheme of the study is faster than Intel's sort,** at any size or type.
  Intel's whole sort of 10,000 `u32` values, at 1.84 ns per value, costs about
  one merge pass of the scheme.
- **The crate does not use the scheme.** The long-list sort of the next section
  takes less time than the best scheme of the study at every measured size.

### The method

The machine is an Intel Xeon w5-2455X, with AVX-512, VBMI and VBMI2, one
process on one core.

- **Timing** of the tables follows design decision D9: a batch runs until the
  batch has sorted for at least 50 us, a measurement takes 500 batches and
  keeps the fastest batch, and each row keeps the fastest of five measurements.
  Rows show the fastest batch, in ns per sort and in ns per element. A row
  prints a warning to stderr when the slowest of the five measurements takes
  more than 25 % more time than the fastest.
  A new run of the program times every row, the baselines included, in the
  throughput mode of `bench/README.md`, and prints the fastest and the median of
  31 repetitions, so a new number can differ from the tables.
- **Pinning.** The process is pinned to one logical processor, as
  `cargo xtask bench` pins a benchmark, so the numbers are comparable with the
  stored benchmark results. "Repeating the run" gives the command. The run of
  the tables has one warning row.
- **The check.** Before the timing of a row, the program sorts one array of
  random values and compares the array with the reference sort. For the
  `blocks-only` diagnostic the program compares each block, because the
  diagnostic produces no sorted array. The unit tests of the binary cover each
  merge at every window, a run without a partner, the padded tail, and every
  size of the study:
  `cargo test -p sortnet-bench --bin large --release`.

### The schemes

The study times three schemes. The first two schemes sort blocks and then
merge the blocks. The third scheme is a diagnostic.

1. **Blocks + branchless merge.** The generated networks sort blocks of 128,
   256 or 512 values, 512 values at a time, in buffers aligned to 64 bytes,
   padded behind the end of the array with the largest value of the type. A
   branchless merge then merges the sorted blocks bottom-up, pairwise: compare
   the two heads, store one head, advance one cursor. The merge has no
   data-dependent branch, so no misprediction. The merge needs a second buffer,
   and copies the result back when the number of levels is odd.
2. **Blocks + network merge.** The blocks are sorted as in scheme 1, and a
   generated network does each merge pass too. To write a window of W outputs,
   the merge gathers the candidates that could fill the window, W values ahead
   in each run, 2W in all. The generated sort of 2W values sorts the
   candidates, and the merge writes the first W values. The cursors then
   advance by the count of outputs that came from the left run. The branchless
   merge finishes the last window of each merge. Sorting the two source windows
   is a valid merge network for the windows: all W outputs are at or below both
   window maxima, so no value behind a window can be an output. The study times
   windows of 16, 32 and 64 outputs, so the candidate networks have 32, 64 and
   128 values.
3. **Blocks only** (diagnostic, not a sort). The block sort alone, to separate
   the price of the networks from the price of the merge.

Intel's bitonic merge and `MergeNetwork::batcher` of
`crates/tools/sortnet-network` are two other vector merges. The study times
neither: the binding of the baseline does not export Intel's bitonic merge, and
the benchmark does not depend on `crates/tools/sortnet-network`. The generated
candidate network of scheme 2 stands for both.

### The two baselines

`sort_unstable` is Rust's pattern-defeating quicksort. x86-simd-sort is Intel's
AVX-512 quicksort.

| element | size | scheme | ns per sort | ns per element |
| --- | --- | --- | --- | --- |
| u32 | 1,000 | Rust `sort_unstable` | 7,700 | 7.70 |
| u32 | 1,000 | Intel x86-simd-sort | 1,100 | 1.10 |
| u32 | 2,000 | Rust `sort_unstable` | 20,000 | 10.00 |
| u32 | 2,000 | Intel x86-simd-sort | 2,500 | 1.25 |
| u32 | 5,000 | Rust `sort_unstable` | 46,500 | 9.30 |
| u32 | 5,000 | Intel x86-simd-sort | 8,300 | 1.66 |
| u32 | 10,000 | Rust `sort_unstable` | 99,700 | 9.97 |
| u32 | 10,000 | Intel x86-simd-sort | 18,400 | 1.84 |
| u64 | 1,000 | Rust `sort_unstable` | 7,600 | 7.60 |
| u64 | 1,000 | Intel x86-simd-sort | 2,500 | 2.50 |
| u64 | 2,000 | Rust `sort_unstable` | 16,600 | 8.30 |
| u64 | 2,000 | Intel x86-simd-sort | 6,200 | 3.10 |
| u64 | 5,000 | Rust `sort_unstable` | 46,200 | 9.24 |
| u64 | 5,000 | Intel x86-simd-sort | 18,600 | 3.72 |
| u64 | 10,000 | Rust `sort_unstable` | 99,400 | 9.94 |
| u64 | 10,000 | Intel x86-simd-sort | 41,900 | 4.19 |

The Intel row for `u64` at 1,000 values is the only row with a warning: the
slowest of the five measurements took 36 % more time than the fastest. A
comparison against the row can therefore favour Intel by up to a third.

### The best of each scheme

The table gives the fastest configuration of each scheme, in ns per element.
The number in brackets is the fastest block size, and for the network merge
also the fastest window. The appendix holds every timed row.

| element | size | blocks only | blocks + branchless | blocks + network | Rust | Intel |
| --- | --- | --- | --- | --- | --- | --- |
| u32 | 1,000 | 0.62 (128) | 3.77 (512) | 2.60 (512, w16) | 7.70 | 1.10 |
| u32 | 2,000 | 0.62 (128) | 6.45 (512) | 4.21 (512, w64) | 10.00 | 1.25 |
| u32 | 5,000 | 0.61 (128) | 10.95 (512) | 6.97 (512, w64) | 9.30 | 1.66 |
| u32 | 10,000 | 0.60 (128) | 13.92 (512) | 8.68 (512, w16) | 9.97 | 1.84 |
| u64 | 1,000 | 1.69 (128) | 5.23 (512) | 6.00 (512, w16) | 7.60 | 2.50 |
| u64 | 2,000 | 1.68 (128) | 8.01 (512) | 9.24 (512, w16) | 8.30 | 3.10 |
| u64 | 5,000 | 1.68 (128) | 12.61 (512) | 15.20 (512, w16) | 9.24 | 3.72 |
| u64 | 10,000 | 1.66 (128) | 15.47 (512) | 18.93 (512, w16) | 9.94 | 4.19 |

**The best block size is 512,** at every size, for both types and both merges,
although blocks of 128 are the cheapest to sort. A 128-value network has 1,435
comparators (`data/sort-128.txt`) and sorts in 0.60 ns per value, against 0.93
ns for 512 (`u32` at 10,000 values). The merge decides the block size: a pass
costs 2.5 to 2.9 ns per value, and the number of passes is the number of
levels. The 79 runs of 128-value blocks at 10,000 values need 7 levels, and
the 20 runs of 512-value blocks need 5 levels. The two extra passes cost about
5 ns per value: 18.95 ns against 13.92 ns with the branchless merge, while the
cheaper networks save 0.33 ns. At 1,000 values the blocks of 128 cost 8.88 ns
and the blocks of 512 cost 3.77 ns. The gap grows with the size.

**The best merge** depends on the type. For `u32` the network merge takes 31 to
38 % less time than the branchless merge. For `u64` the branchless merge takes
13 to 18 % less time than the network merge. The candidate sort is the reason:
a window of 64 `u64` candidates is 512 bytes, four whole ZMM registers, and the
network for 128 `u64` values costs about twice the network for 128 `u32`
values, while the serial cost of the branchless merge is equal for both types.

**The window hardly matters.** At every size the three windows lie within 6
per cent of each other. Window 16 needs the smallest candidate network and
never takes more than 6 per cent more time than the fastest window.

### The cost of a merge pass

The whole sort minus the block sort is the price of the merge, and the price of
the merge divided by the number of levels is the price of one pass over all the
data. The table uses blocks of 512, and the fastest window for the network
merge. All columns but `passes` are ns per value.

| element | size | passes | blocks only | branchless, per pass | network, per pass |
| --- | --- | --- | --- | --- | --- |
| u32 | 1,000 | 1 | 0.90 | 2.87 | 1.70 |
| u32 | 2,000 | 2 | 0.90 | 2.77 | 1.66 |
| u32 | 5,000 | 4 | 0.90 | 2.51 | 1.52 |
| u32 | 10,000 | 5 | 0.93 | 2.60 | 1.55 |
| u64 | 1,000 | 1 | 2.50 | 2.73 | 3.50 |
| u64 | 2,000 | 2 | 2.58 | 2.71 | 3.33 |
| u64 | 5,000 | 4 | 2.58 | 2.51 | 3.16 |
| u64 | 10,000 | 5 | 2.58 | 2.58 | 3.27 |

- **The cost of a pass does not depend on the array size,** for both merges:
  2.51 to 2.87 ns per value for the branchless merge at all four sizes and
  both types.
- **The branchless merge costs equal time for both types,** because the cost
  is the serial chain: 10,000 iterations for a merge of 10,000 values, each
  iteration waiting for the cursor update before, whatever the width of the
  values.
- **The network merge costs what the candidate network costs,** so the network
  merge is faster than the branchless merge for `u32` and slower for `u64`.
- **Intel's merge is much cheaper per pass.** Intel's whole sort of 10,000
  `u32` values costs 1.84 ns per value. The block sort of Intel cannot be far
  from the 0.90 ns of the study, so the merge of Intel costs about 0.94 ns in
  all, against 7.75 ns for the scheme: 0.19 ns per pass against 1.55 ns. The
  gap is in the merge, not in the networks.

### The scheme against the two baselines

| element | size | best scheme | ns per element | Against Rust | Against Intel |
| --- | --- | --- | --- | --- | --- |
| u32 | 1,000 | network merge, 512 blocks, w16 | 2.60 | 66 % less | 136 % more |
| u32 | 2,000 | network merge, 512 blocks, w64 | 4.21 | 58 % less | 237 % more |
| u32 | 5,000 | network merge, 512 blocks, w64 | 6.97 | 25 % less | 320 % more |
| u32 | 10,000 | network merge, 512 blocks, w16 | 8.68 | 13 % less | 372 % more |
| u64 | 1,000 | branchless merge, 512 blocks | 5.23 | 31 % less | 109 % more |
| u64 | 2,000 | branchless merge, 512 blocks | 8.01 | 3 % less | 158 % more |
| u64 | 5,000 | branchless merge, 512 blocks | 12.61 | 36 % more | 239 % more |
| u64 | 10,000 | branchless merge, 512 blocks | 15.47 | 56 % more | 269 % more |

The best scheme takes less time than Rust's sort for `u32` at every size and
for `u64` up to 2,000 values, and more time than Rust's sort for `u64` above
2,000 values. The best scheme takes 109 to 372 % more time than Intel's sort.

### The conclusion: the crate has no block-and-merge path

- **The merge, not the network, is the obstacle.** The networks are fast: 0.60
  to 0.93 ns per value for `u32` blocks, against 1.84 ns for the whole sort of
  Intel. A merge has to cost well under 1 ns per value per pass for the scheme
  to pay, and the cheapest merge of the study costs 1.52 ns.
- **The number of levels multiplies the cost.** Merging 10,000 values in blocks
  of 512 takes five passes. A k-way merge, or a much cheaper merge, would
  change the result, and a better block sort would not.
- **Blocks of 512 are the best block size,** so later work on a merge can keep
  the block size fixed.
- **The cost model of a vector merge.** Per window of 16 outputs, a network
  merge costs one 32-value network plus the gathers of two runs of 16 values.
- **The break-even point.** With a merge of 0.2 ns per value per pass, 10,000
  `u32` values would cost 0.93 + 5 x 0.2 = 1.93 ns per value, about level with
  Intel's sort, and 1,000 values would cost 0.90 + 0.2 = 1.10 ns, which is the
  time of Intel's sort.

### Repeating the run

The binary is `crates/tools/sortnet-bench/src/bin/large.rs`. From the
repository root:

```sh
cargo build --release -p sortnet-bench --bin large
cargo test -p sortnet-bench --bin large --release
target/release/large.exe --filter network-merge   # one scheme, unpinned
```

The run of the tables pins the process to one logical processor and sets the
priority class to High, as `cargo xtask bench` does. PowerShell sets the
affinity and the priority before the binary starts:

```
powershell -NoProfile -Command "\
  [System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity=[IntPtr]4; \
  [System.Diagnostics.Process]::GetCurrentProcess().PriorityClass='High'; \
  $p = Start-Process -FilePath '<target>/release/large.exe' -NoNewWindow -PassThru \
    -RedirectStandardOutput pinned1.csv -RedirectStandardError pinned1.err; \
  $p.WaitForExit(); exit $p.ExitCode"
```

The binary inherits the affinity and the priority class of the starting
process. Mask 4 is logical processor 2, the processor of `cargo xtask bench`,
because Windows sends most interrupts to processor 0. The command writes two
files into the current folder: `pinned1.csv` holds every row, and `pinned1.err`
holds the warnings. The rows are CSV: element, size,
scheme, block, window, fastest batch in ns, median batch in ns, and ns per
value.

### Choices of the study

- **The block sort pads** behind the end of the array with the largest value
  of the type, so a short last block needs no special case.
- **Buffers are arrays of 64-byte aligned blocks,** because the generated sorts
  take an `Aligned<[T; N]>`. The cast of a block to `Aligned` is the only
  `unsafe` of the binary, inside one function (`docs/design-rules.md` rule 10).
- **The timing is the throughput mode.** A batch of the tables sorts many
  independent arrays, each refilled with fresh random values outside the timer,
  up to 64 arrays or 4 MiB, whichever is smaller. The arrays stay in the cache,
  so a number is the cost of the algorithm and not of memory. The baselines sort
  one array at a time in the run of the tables, as a caller uses a sort.
- **The values are random values** from the `Rng` of the project, with the seed
  of the benchmark. The study has no input with many duplicates, and no sorted
  or reversed input.
- **Capacities are rounded up** to a whole number of blocks of 512, so every
  scheme has the padding available.
- **Both baselines run in the process of the schemes,** on equal arrays, in one
  run.

### Limits of the study

- **One core, one machine, one run** of 5 measurements per row.
- **The working set stays in the cache.** The timed working set is at most 4
  MiB, and the largest array is 80 KiB. An array larger than the last-level
  cache would change the balance, because the merge reads and writes the whole
  array once per level, and Intel's sort works in place.
- **Random input only.** Both baselines are quicksorts whose speed depends on
  the input, so another distribution changes the baselines too.
- **One odd baseline row.** The `u32` `sort_unstable` row at 2,000 values
  (10.00 ns per value) is slower per value than the rows at 1,000 and 10,000
  values (7.70 and 9.97 ns). The row has no warning, and the row makes the
  `u32` comparisons at 2,000 values look better for the schemes.

### Appendix: every timed row

Every configuration of the pinned run. `Against Rust` and `Against Intel` give
the time of the row against the baseline row of the size: `66 % less` means
that the row takes 66 % less time than the baseline. The 512-block rows of both
merges contain one block sort of 512 values, and the network merge uses one
candidate network per window.

### `u32`

| size | scheme | block | window | ns per sort | ns per element | Against Rust | Against Intel |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1000 | Rust `sort_unstable` |  |  | 7700 | 7.70 | baseline | 600 % more |
| 1000 | Intel x86-simd-sort |  |  | 1100 | 1.10 | 86 % less | baseline |
| 1000 | blocks only (diagnostic) | 128 |  | 617 | 0.62 | 92 % less | 44 % less |
| 1000 | blocks + branchless merge | 128 |  | 8877 | 8.88 | 15 % more | 707 % more |
| 1000 | blocks only (diagnostic) | 256 |  | 721 | 0.72 | 91 % less | 34 % less |
| 1000 | blocks + branchless merge | 256 |  | 6208 | 6.21 | 19 % less | 464 % more |
| 1000 | blocks only (diagnostic) | 512 |  | 900 | 0.90 | 88 % less | 18 % less |
| 1000 | blocks + branchless merge | 512 |  | 3768 | 3.77 | 51 % less | 243 % more |
| 1000 | blocks + network merge | 128 | 16 | 5750 | 5.75 | 25 % less | 423 % more |
| 1000 | blocks + network merge | 128 | 32 | 6107 | 6.11 | 21 % less | 455 % more |
| 1000 | blocks + network merge | 128 | 64 | 6314 | 6.31 | 18 % less | 474 % more |
| 1000 | blocks + network merge | 256 | 16 | 4105 | 4.11 | 47 % less | 273 % more |
| 1000 | blocks + network merge | 256 | 32 | 4221 | 4.22 | 45 % less | 284 % more |
| 1000 | blocks + network merge | 256 | 64 | 4233 | 4.23 | 45 % less | 285 % more |
| 1000 | blocks + network merge | 512 | 16 | 2595 | 2.60 | 66 % less | 136 % more |
| 1000 | blocks + network merge | 512 | 32 | 2633 | 2.63 | 66 % less | 139 % more |
| 1000 | blocks + network merge | 512 | 64 | 2607 | 2.61 | 66 % less | 137 % more |
| 2000 | Rust `sort_unstable` |  |  | 20000 | 10.00 | baseline | 700 % more |
| 2000 | Intel x86-simd-sort |  |  | 2500 | 1.25 | 88 % less | baseline |
| 2000 | blocks only (diagnostic) | 128 |  | 1231 | 0.62 | 94 % less | 51 % less |
| 2000 | blocks + branchless merge | 128 |  | 23275 | 11.64 | 16 % more | 831 % more |
| 2000 | blocks only (diagnostic) | 256 |  | 1452 | 0.73 | 93 % less | 42 % less |
| 2000 | blocks + branchless merge | 256 |  | 17925 | 8.96 | 10 % less | 617 % more |
| 2000 | blocks only (diagnostic) | 512 |  | 1800 | 0.90 | 91 % less | 28 % less |
| 2000 | blocks + branchless merge | 512 |  | 12900 | 6.45 | 36 % less | 416 % more |
| 2000 | blocks + network merge | 128 | 16 | 14900 | 7.45 | 26 % less | 496 % more |
| 2000 | blocks + network merge | 128 | 32 | 15500 | 7.75 | 22 % less | 520 % more |
| 2000 | blocks + network merge | 128 | 64 | 15866 | 7.93 | 21 % less | 535 % more |
| 2000 | blocks + network merge | 256 | 16 | 11566 | 5.78 | 42 % less | 363 % more |
| 2000 | blocks + network merge | 256 | 32 | 11842 | 5.92 | 41 % less | 374 % more |
| 2000 | blocks + network merge | 256 | 64 | 11771 | 5.89 | 41 % less | 371 % more |
| 2000 | blocks + network merge | 512 | 16 | 8462 | 4.23 | 58 % less | 238 % more |
| 2000 | blocks + network merge | 512 | 32 | 8550 | 4.28 | 57 % less | 242 % more |
| 2000 | blocks + network merge | 512 | 64 | 8422 | 4.21 | 58 % less | 237 % more |
| 5000 | Rust `sort_unstable` |  |  | 46500 | 9.30 | baseline | 460 % more |
| 5000 | Intel x86-simd-sort |  |  | 8300 | 1.66 | 82 % less | baseline |
| 5000 | blocks only (diagnostic) | 128 |  | 3062 | 0.61 | 93 % less | 63 % less |
| 5000 | blocks + branchless merge | 128 |  | 80700 | 16.14 | 74 % more | 872 % more |
| 5000 | blocks only (diagnostic) | 256 |  | 3600 | 0.72 | 92 % less | 57 % less |
| 5000 | blocks + branchless merge | 256 |  | 67550 | 13.51 | 45 % more | 714 % more |
| 5000 | blocks only (diagnostic) | 512 |  | 4500 | 0.90 | 90 % less | 46 % less |
| 5000 | blocks + branchless merge | 512 |  | 54750 | 10.95 | 18 % more | 560 % more |
| 5000 | blocks + network merge | 128 | 16 | 50950 | 10.19 | 10 % more | 514 % more |
| 5000 | blocks + network merge | 128 | 32 | 53200 | 10.64 | 14 % more | 541 % more |
| 5000 | blocks + network merge | 128 | 64 | 53100 | 10.62 | 14 % more | 540 % more |
| 5000 | blocks + network merge | 256 | 16 | 42500 | 8.50 | 9 % less | 412 % more |
| 5000 | blocks + network merge | 256 | 32 | 43450 | 8.69 | 7 % less | 423 % more |
| 5000 | blocks + network merge | 256 | 64 | 42650 | 8.53 | 8 % less | 414 % more |
| 5000 | blocks + network merge | 512 | 16 | 34933 | 6.99 | 25 % less | 321 % more |
| 5000 | blocks + network merge | 512 | 32 | 35300 | 7.06 | 24 % less | 325 % more |
| 5000 | blocks + network merge | 512 | 64 | 34850 | 6.97 | 25 % less | 320 % more |
| 10000 | Rust `sort_unstable` |  |  | 99700 | 9.97 | baseline | 442 % more |
| 10000 | Intel x86-simd-sort |  |  | 18400 | 1.84 | 82 % less | baseline |
| 10000 | blocks only (diagnostic) | 128 |  | 6044 | 0.60 | 94 % less | 67 % less |
| 10000 | blocks + branchless merge | 128 |  | 189500 | 18.95 | 90 % more | 930 % more |
| 10000 | blocks only (diagnostic) | 256 |  | 7171 | 0.72 | 93 % less | 61 % less |
| 10000 | blocks + branchless merge | 256 |  | 162500 | 16.25 | 63 % more | 783 % more |
| 10000 | blocks only (diagnostic) | 512 |  | 9300 | 0.93 | 91 % less | 49 % less |
| 10000 | blocks + branchless merge | 512 |  | 139200 | 13.92 | 40 % more | 657 % more |
| 10000 | blocks + network merge | 128 | 16 | 119300 | 11.93 | 20 % more | 548 % more |
| 10000 | blocks + network merge | 128 | 32 | 121700 | 12.17 | 22 % more | 561 % more |
| 10000 | blocks + network merge | 128 | 64 | 124700 | 12.47 | 25 % more | 578 % more |
| 10000 | blocks + network merge | 256 | 16 | 101600 | 10.16 | 2 % more | 452 % more |
| 10000 | blocks + network merge | 256 | 32 | 115900 | 11.59 | 16 % more | 530 % more |
| 10000 | blocks + network merge | 256 | 64 | 103400 | 10.34 | 4 % more | 462 % more |
| 10000 | blocks + network merge | 512 | 16 | 86800 | 8.68 | 13 % less | 372 % more |
| 10000 | blocks + network merge | 512 | 32 | 91700 | 9.17 | 8 % less | 398 % more |
| 10000 | blocks + network merge | 512 | 64 | 87200 | 8.72 | 13 % less | 374 % more |

### `u64`

| size | scheme | block | window | ns per sort | ns per element | Against Rust | Against Intel |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1000 | Rust `sort_unstable` |  |  | 7600 | 7.60 | baseline | 204 % more |
| 1000 | Intel x86-simd-sort |  |  | 2500 | 2.50 | 67 % less | baseline |
| 1000 | blocks only (diagnostic) | 128 |  | 1688 | 1.69 | 78 % less | 32 % less |
| 1000 | blocks + branchless merge | 128 |  | 10000 | 10.00 | 32 % more | 300 % more |
| 1000 | blocks only (diagnostic) | 256 |  | 2012 | 2.01 | 74 % less | 20 % less |
| 1000 | blocks + branchless merge | 256 |  | 7511 | 7.51 | 1 % less | 200 % more |
| 1000 | blocks only (diagnostic) | 512 |  | 2500 | 2.50 | 67 % less | 0 % more |
| 1000 | blocks + branchless merge | 512 |  | 5227 | 5.23 | 31 % less | 109 % more |
| 1000 | blocks + network merge | 128 | 16 | 11685 | 11.69 | 54 % more | 367 % more |
| 1000 | blocks + network merge | 128 | 32 | 11985 | 11.99 | 58 % more | 379 % more |
| 1000 | blocks + network merge | 128 | 64 | 12250 | 12.25 | 61 % more | 390 % more |
| 1000 | blocks + network merge | 256 | 16 | 8612 | 8.61 | 13 % more | 244 % more |
| 1000 | blocks + network merge | 256 | 32 | 8862 | 8.86 | 17 % more | 254 % more |
| 1000 | blocks + network merge | 256 | 64 | 9150 | 9.15 | 20 % more | 266 % more |
| 1000 | blocks + network merge | 512 | 16 | 6000 | 6.00 | 21 % less | 140 % more |
| 1000 | blocks + network merge | 512 | 32 | 6110 | 6.11 | 20 % less | 144 % more |
| 1000 | blocks + network merge | 512 | 64 | 6255 | 6.26 | 18 % less | 150 % more |
| 2000 | Rust `sort_unstable` |  |  | 16600 | 8.30 | baseline | 168 % more |
| 2000 | Intel x86-simd-sort |  |  | 6200 | 3.10 | 63 % less | baseline |
| 2000 | blocks only (diagnostic) | 128 |  | 3369 | 1.68 | 80 % less | 46 % less |
| 2000 | blocks + branchless merge | 128 |  | 25333 | 12.67 | 53 % more | 309 % more |
| 2000 | blocks only (diagnostic) | 256 |  | 4025 | 2.01 | 76 % less | 35 % less |
| 2000 | blocks + branchless merge | 256 |  | 20575 | 10.29 | 24 % more | 232 % more |
| 2000 | blocks only (diagnostic) | 512 |  | 5170 | 2.58 | 69 % less | 17 % less |
| 2000 | blocks + branchless merge | 512 |  | 16025 | 8.01 | 3 % less | 158 % more |
| 2000 | blocks + network merge | 128 | 16 | 29900 | 14.95 | 80 % more | 382 % more |
| 2000 | blocks + network merge | 128 | 32 | 30666 | 15.33 | 85 % more | 395 % more |
| 2000 | blocks + network merge | 128 | 64 | 31600 | 15.80 | 90 % more | 410 % more |
| 2000 | blocks + network merge | 256 | 16 | 23900 | 11.95 | 44 % more | 285 % more |
| 2000 | blocks + network merge | 256 | 32 | 24633 | 12.32 | 48 % more | 297 % more |
| 2000 | blocks + network merge | 256 | 64 | 25600 | 12.80 | 54 % more | 313 % more |
| 2000 | blocks + network merge | 512 | 16 | 18475 | 9.24 | 11 % more | 198 % more |
| 2000 | blocks + network merge | 512 | 32 | 19025 | 9.51 | 15 % more | 207 % more |
| 2000 | blocks + network merge | 512 | 64 | 19750 | 9.88 | 19 % more | 219 % more |
| 5000 | Rust `sort_unstable` |  |  | 46200 | 9.24 | baseline | 148 % more |
| 5000 | Intel x86-simd-sort |  |  | 18600 | 3.72 | 60 % less | baseline |
| 5000 | blocks only (diagnostic) | 128 |  | 8416 | 1.68 | 82 % less | 55 % less |
| 5000 | blocks + branchless merge | 128 |  | 85800 | 17.16 | 86 % more | 361 % more |
| 5000 | blocks only (diagnostic) | 256 |  | 10020 | 2.00 | 78 % less | 46 % less |
| 5000 | blocks + branchless merge | 256 |  | 74900 | 14.98 | 62 % more | 303 % more |
| 5000 | blocks only (diagnostic) | 512 |  | 12875 | 2.58 | 72 % less | 31 % less |
| 5000 | blocks + branchless merge | 512 |  | 63050 | 12.61 | 36 % more | 239 % more |
| 5000 | blocks + network merge | 128 | 16 | 106100 | 21.22 | 130 % more | 470 % more |
| 5000 | blocks + network merge | 128 | 32 | 107300 | 21.46 | 132 % more | 477 % more |
| 5000 | blocks + network merge | 128 | 64 | 109800 | 21.96 | 138 % more | 490 % more |
| 5000 | blocks + network merge | 256 | 16 | 91300 | 18.26 | 98 % more | 391 % more |
| 5000 | blocks + network merge | 256 | 32 | 93300 | 18.66 | 102 % more | 402 % more |
| 5000 | blocks + network merge | 256 | 64 | 95500 | 19.10 | 107 % more | 413 % more |
| 5000 | blocks + network merge | 512 | 16 | 76000 | 15.20 | 65 % more | 309 % more |
| 5000 | blocks + network merge | 512 | 32 | 77500 | 15.50 | 68 % more | 317 % more |
| 5000 | blocks + network merge | 512 | 64 | 79900 | 15.98 | 73 % more | 330 % more |
| 10000 | Rust `sort_unstable` |  |  | 99400 | 9.94 | baseline | 137 % more |
| 10000 | Intel x86-simd-sort |  |  | 41900 | 4.19 | 58 % less | baseline |
| 10000 | blocks only (diagnostic) | 128 |  | 16575 | 1.66 | 83 % less | 60 % less |
| 10000 | blocks + branchless merge | 128 |  | 201500 | 20.15 | 103 % more | 381 % more |
| 10000 | blocks only (diagnostic) | 256 |  | 20100 | 2.01 | 80 % less | 52 % less |
| 10000 | blocks + branchless merge | 256 |  | 175600 | 17.56 | 77 % more | 319 % more |
| 10000 | blocks only (diagnostic) | 512 |  | 25800 | 2.58 | 74 % less | 38 % less |
| 10000 | blocks + branchless merge | 512 |  | 154700 | 15.47 | 56 % more | 269 % more |
| 10000 | blocks + network merge | 128 | 16 | 248900 | 24.89 | 150 % more | 494 % more |
| 10000 | blocks + network merge | 128 | 32 | 254100 | 25.41 | 156 % more | 506 % more |
| 10000 | blocks + network merge | 128 | 64 | 261600 | 26.16 | 163 % more | 524 % more |
| 10000 | blocks + network merge | 256 | 16 | 216900 | 21.69 | 118 % more | 418 % more |
| 10000 | blocks + network merge | 256 | 32 | 220000 | 22.00 | 121 % more | 425 % more |
| 10000 | blocks + network merge | 256 | 64 | 227000 | 22.70 | 128 % more | 442 % more |
| 10000 | blocks + network merge | 512 | 16 | 189300 | 18.93 | 90 % more | 352 % more |
| 10000 | blocks + network merge | 512 | 32 | 192100 | 19.21 | 93 % more | 358 % more |
| 10000 | blocks + network merge | 512 | 64 | 199000 | 19.90 | 100 % more | 375 % more |

## The long-list sort that finishes a slice above 512 values

Above the largest generated size of a type, the drop-in sort splits the slice
around a pivot with AVX-512 compress stores, and a generated listing finishes
each part (`crates/sort-functions/sortnet-mlir/src/qsort.rs`). Intel's
x86-simd-sort has an equal structure: a split around a pivot with AVX-512
compress instructions, and networks that finish a part of at most 512 values,
or at most 256 values for a 64-bit type
(`third_party/x86-simd-sort/src/avx512-32bit-qsort.hpp` and
`avx512-64bit-common.h`). The study times the two sorts against each other and
says which steps make the sort fast.

On an Intel Core i9-11900K at commit `67983fa06698`, the drop-in sort takes 8 to
24 % less time than x86-simd-sort for random `u32`, `u64` and `f64` values, at
every size of the study from 700 to 1,000,000 values. "The result" has the rows,
"What each step brings" the reasons, and "What is open" the lengths at which
x86-simd-sort takes less time.

### The code

`sort` of design decision D21 hands a slice to one of five sorts, in order:

1. the check of `crates/sort-functions/sortnet-mlir/src/order.rs`, which settles
   a slice of more than 128 bytes, and with AVX-512 a slice of 65 to 127 bytes, in the
   requested order or in the opposite order;
2. the generated listing of the size that the model rates cheapest among the
   sizes that hold the slice, below the switch length of the type;
3. the split rounds of `crates/sort-functions/sortnet-mlir/src/qsort.rs`, from
   the switch length of the type;
4. the counting sort of `crates/sort-functions/sortnet-mlir/src/counting.rs`,
   for a long slice of `u8` or `i8`;
5. Rust's sort for every other slice.

`crates/tools/sortnet-bench/src/bin/longsort.rs` is the only program that times
the rounds. `longsort` enters at `sort`, the function of a caller, and times
the drop-in sort, Rust's `sort_unstable` and Intel's x86-simd-sort in both
orders at 513, 640, 1,000, 2,000, 2,500, 3,000, 3,500, 4,000, 5,000, 10,000,
100,000 and 1,000,000 values.

**Which types have rounds.** Every type of 16, 32 and 64 bits has rounds. No
compress instruction handles a value of 8 bits, so `u8` and `i8` have no
rounds, and a long slice of `u8` or `i8` goes to the counting sort, which needs
no CPU feature. The compare, the load and the compress store of the 16-bit
types move 32 values at a time and need AVX-512 BW and VBMI2, beyond what the
`Avx512` token proves. The rounds of `u16` and `i16` therefore check for VBMI2.
On a processor without VBMI2, the splits of AVX2 sort the long slices of `u16`
and `i16`.

**One step.** A step loads one register of values, compares the values with
the pivot, and moves the two sides.

- The block loop reads eight registers at a time, as the loop of Intel does:
  `partition_unroll_factor` is 8 for both widths, in
  `third_party/x86-simd-sort/src/avx512-32bit-qsort.hpp` and in
  `avx512-64bit-common.h`. A part of fewer than 24 registers is handled one
  register at a time.
- The values that do not fill a register stand in front. The step holds the
  values in one register under a mask and stores that register last. A step per
  value would cost a wrong guess of the processor for every second value.
- Two compressing stores move the two sides of a register. A register of eight
  keys without values takes one shuffle from a table of 256 rows and two whole
  stores instead, because a compressing store costs two shuffles.
- The block comes from the end whose store cursor has less than a block of
  room behind the read cursor, because only a read at an end lets the stores of
  the end advance. Each end then has at least the room of one block.
- The step asks the memory for the registers 2 KB ahead of the block.
- A step keeps the registers that are read and not yet stored in registers of
  the processor. Both store cursors therefore stay behind both read cursors,
  and the count for a store always comes from a register that no earlier store
  waits for.

**One round.** A round reads eight registers, compares each register with the
pivot, counts the kept values of each register, and stores the block only
after all eight counts are taken. The count of one register decides the place
of the stores of the whole block. One count chain per block, and not one per
register, leaves the sixteen stores room to overlap. Every register, every mask
and every count of the block is a separate variable, which keeps all of the
values in processor registers, and the compiled round reads and writes no stack
memory.

**The end of the rounds.** The rounds finish a part with the generated sort of
the type. A part that the rounds have split 64 times goes to Rust's sort,
because such a part has then cost more than a whole sort of the part. Three
lengths per type steer the rounds
(`crates/sort-functions/sortnet-mlir/src/qsort.rs`):

- The switch length is the shortest slice that the rounds take.
- The stop length is the longest part that a generated listing finishes.
- The listed length is the shortest part above the stop length that the widest
  listing finishes in place of another round. A type whose rounds split every
  part above the stop length has no listed length.

| Types               | Switch length | Stop length | Listed length |
| ------------------- | ------------: | ----------: | ------------: |
| `u16`, `i16`        |           513 |         512 |           n/a |
| `u32`, `i32`, `f32` |           513 |         512 |           n/a |
| `u64`, `i64`        |           257 |         256 |           n/a |
| `f64`               |           257 |         256 |           449 |

The two lengths of the 64-bit types equal the two network thresholds of
x86-simd-sort at 64 bits. Design decision D21 takes the 64-bit lengths from a
sweep of 128 lengths on an Intel Core i9-11900K, with x86-simd-sort built by
GCC. A switch length of 257 spares a slice of 257 to 384 values of a 64-bit
type the masked listing of 512 values, which runs most of the network over
empty lanes. Only the 64-bit types have lengths between the stop length and the
largest listing, because the other types stop at the largest listing. Only
`f64` has a listed length: design decision D21 measures, over every length of
the band in both timing modes, that the listing of 512 values takes less time
for `f64` from 449 values, and that the rounds take less time for `u64` and
`i64` at every length of the band.

**The descending order and the floats.** The rounds split a descending part so
that the values that sort first stand at the front, with the walk of the
ascending order: the four steps of a type are the compare of the order, strict
and not strict. Two other forms take more time, on every type and at every
size:

- An ascending sort followed by a reversal walks the slice once more.
- A map of the float bits to the keys of design decision D3 before the sort,
  and back after the sort, costs two passes over the slice. A step of the
  rounds maps a loaded register during the compare.

**The tests.** `crates/sort-functions/sortnet-mlir/tests/dropin.rs` holds one
test per element type. Each test sorts every length from 0 to 1,100 values in
both orders, with the slice at both edges of a room of pages:

- the slice ends at the last committed byte;
- the slice starts at the first committed byte, behind an uncommitted page.

A read beside the slice faults, and a write beside the slice changes a byte that
the test filled. `crates/sort-functions/sortnet-mlir/src/qsort.rs` holds the
tests of the steps and of the whole sort:

- `a_split_leaves_every_value_on_the_side_it_belongs_on` checks that a step
  puts every value of a part on the promised side and loses no value, in both
  orders and with both strictnesses;
- `the_rounds_sort_the_eight_types_as_rusts_sort_does` compares the rounds with
  Rust's sort at every length from 513 to 2,000 values. For the types of 64
  bits, the test also sorts the lengths around the boundaries of the table: 257,
  258, 448, 449, 450 and 512 values;
- `a_type_without_split_steps_goes_to_another_sort` checks that the rounds
  decline the two types of 8 bits, and `u16` and `i16` on a processor without
  VBMI2.

### The method

- **The machine** is an Intel Core i9-11900K under Linux, with one process pinned
  to one core and no other work on the machine.
- **The baselines** are Rust's `sort_unstable` (`total_cmp` for the floats) and
  Intel's x86-simd-sort, built with GCC 15.2, the compiler that design decision
  D25 names for x86-simd-sort.
- **The timing.** A row is the mean of three runs of the program, each with other
  random values. A run sorts copies of 200,000 values or more per block, takes the
  three sorts in turn, and keeps the median of 9 to 21 blocks. The copy of the
  values is not timed.
- **The check.** The program checks that every sorted array stands in order.

The timing program is not part of the repository. "Repeating the run" names the
program of the repository that times the same sorts.

### The result

ns per value for random values in ascending order, at commit `67983fa06698`:

| type  |    values | drop-in sort | x86-simd-sort | `sort_unstable` |
| :---- | --------: | -----------: | ------------: | --------------: |
| `u32` |       700 |        0.910 |         1.205 |           6.089 |
| `u32` |     1,000 |        0.990 |         1.169 |           6.399 |
| `u32` |     2,000 |        1.156 |         1.313 |           6.913 |
| `u32` |    10,000 |        1.368 |         1.547 |           7.833 |
| `u32` |   100,000 |        1.664 |         1.834 |           9.255 |
| `u32` | 1,000,000 |        1.877 |         2.048 |          10.578 |
| `u64` |       700 |        1.963 |         2.475 |           6.257 |
| `u64` |     1,000 |        2.086 |         2.534 |           6.463 |
| `u64` |     2,000 |        2.283 |         2.750 |           6.949 |
| `u64` |    10,000 |        2.602 |         3.195 |           7.916 |
| `u64` |   100,000 |        3.155 |         3.816 |           9.427 |
| `u64` | 1,000,000 |        3.677 |         4.341 |          10.975 |
| `f64` |       700 |        2.102 |         2.599 |          13.814 |
| `f64` |     1,000 |        2.227 |         2.658 |          14.128 |
| `f64` |     2,000 |        2.393 |         2.859 |          14.714 |
| `f64` |    10,000 |        2.773 |         3.280 |          15.973 |
| `f64` |   100,000 |        3.339 |         3.835 |          17.982 |
| `f64` | 1,000,000 |        3.934 |         4.331 |          19.702 |

The drop-in sort takes 8 to 24 % less time than x86-simd-sort for `u32`, 15 to
21 % less for `u64`, and 9 to 19 % less for `f64`.

### What each step brings

ns per value for random values. The first row is the sort at commit `49b94d0`,
and each later row adds one step to the row above. The last row is the sort at
commit `f94d6d0`. Every cell is one run of the program of "The method".

| step                                                   | `u32`, 1,000 | `u32`, 100,000 | `u64`, 1,000 | `u64`, 100,000 |
| :----------------------------------------------------- | -----------: | -------------: | -----------: | -------------: |
| sizes of 128, 256 and 512, a pivot from 8 values       |        1.270 |          1.970 |        2.596 |          4.038 |
| sizes between two powers of two                        |        1.084 |          1.775 |        2.291 |          3.695 |
| a pivot from 16 values, and a request for memory ahead |        1.038 |          1.751 |        2.283 |          3.473 |
| one shuffle per register of eight keys                 |        1.034 |          1.721 |        2.224 |          3.314 |
| one masked step for the values that fill no register   |        1.003 |          1.630 |        2.184 |          3.209 |

- **The sizes** matter most. A split leaves parts of every length, and a part
  runs the function of the next generated size. The table of "The cost of the
  small sorts" has the price of each size.
- **The pivot** is the middle of 16 values. Eight values give uneven parts and so
  more splits. A pivot from 64 values saves no more time, and costs up to 17 %
  more time at 5,000 to 10,000 values with few distinct values, where a split is
  short.

Tried without gain: an instruction that keeps the compiler from a second compare
for the inverse of a mask, parts of at most 448 values for the 32-bit types, and
an order of the network that finishes 16 registers before the next 16.

### The cost of the small sorts

Modelled cycles of one function, from `llvm-mca -mcpu=sapphirerapids`:

| values | registers, `u32` | cycles, `u32` | registers, `u64` | cycles, `u64` |
| -----: | ---------------: | ------------: | ---------------: | ------------: |
|     96 |                6 |           201 |               12 |           459 |
|    128 |                8 |           295 |               16 |           693 |
|    160 |               10 |           383 |               20 |           859 |
|    192 |               12 |           481 |               24 |         1,109 |
|    224 |               16 |           699 |               28 |         1,347 |
|    256 |               16 |           699 |               32 |         1,610 |
|    320 |               20 |           907 |                  |               |
|    384 |               24 |         1,141 |                  |               |
|    448 |               28 |         1,391 |                  |               |
|    512 |               32 |         1,656 |                  |               |

`data/` holds no network of 14 inputs, so 224 values of `u32` run the network of
16 registers. The function of 32 registers fills every register of the processor
and keeps some values on the stack, so the last step of the table costs the most.

### What is open

x86-simd-sort takes less time than the drop-in sort in these cases, on the Intel
Core i9-11900K at commit `67983fa06698`:

- 449 to 512 values of `u32` and `i32`, which run the function of 512 values: 11 %
  more time for the drop-in sort;
- 14 values of `u32` and `i32`: 6 to 7 % more time;
- 10,000 to 100,000 values of `u32` and `i32` with 16 distinct values: up to 16 %
  more time;
- 20 to 100 values that stand in order but for a few: 5 to 20 % more time for the
  integers of 64 bits, and 3 to 8 % more for the integers of 32 bits.

### Repeating the run

`crates/tools/sortnet-bench/src/bin/longsort.rs` times the long-list sort. The
program has three rows for every type, size and shape: `dropin` for the
drop-in sort of design decision D21, `rust-sort_unstable`, and the vector
library of the architecture, `x86-simd-sort` on x86-64.

- **The sizes** of the default run are 513, 640, 1,000, 2,000, 2,500, 3,000,
  3,500, 4,000, 5,000, 10,000, 100,000 and 1,000,000 values. The program also
  holds arrays of 16 and 128 values for the tables of `README.md`.
- **The types** of the default run are the types that the split takes above
  512 values.
- **The shape** says what the array holds before the sort: `random`, values
  from the whole range; `few-different`, values from eight distinct values;
  `sorted`, the array in the order of the reference sort; `reversed`, the
  sorted array reversed; and `nearly-sorted`, the sorted array with one swap of
  two values for every 64 values. Every shape is timed in both orders, except
  for the rows of the library, which sorts ascending alone.

The program builds as `cargo xtask bench` builds a timed run:

```sh
cargo build --release --package sortnet-bench --bin longsort
longsort.exe --repetitions 9        # every row, csv on stdout
longsort.exe --types=u8,i8 --shapes=few-different   # a subset of the rows
```

Pin the process to one logical processor at `High` priority, as `cargo xtask
bench` does, and run no other work on the core. `longsort` marks a row `not
measured` when the slowest block of the row takes more than a quarter more
time than the fastest, because a busy machine gives no measurement. The rows of
the `u8` and `i8` command measure the counting sort, because `u8` and `i8` have
no split.

## A split round that stops on a part of one value

A round takes a pivot from a sample of the part and then splits the whole part
on the pivot. A part of copies of one value gives a sample of one value. A
round without a stop would split such a part anyway: the round writes every
value to one side and returns one part of the full length, and the next round
repeats the work. A part of copies of one value is already sorted, because
every key of the part is one key.

The round therefore reads the part when the sample is one value. The sample is
a gate, not an answer: `pivot` reads the middle of the sample and the two ends
of the sample, which is too few values to answer for a part of 100,000 values.
`Part::all_equal` gives the answer.

- `all_equal` loads one register of the part at a time, compares every lane
  with the pivot on the keys of design decision D3, and stops at the first
  register that holds another value.
- The last register starts where a whole register still lies inside the part,
  so `all_equal` reads a few values twice and reads no byte beside the part
  (design decision D4).
- The compare is `_mm512_cmp_epi16_mask` for equal values, or the form of the
  type, for the integers. For the floats the mapping of design decision D3 comes
  before the integer compare, so the two zeros and the distinct payloads of a
  NaN do not count as one value.
- A listing finishes a part at or below the stop length in one pass, so the
  rounds never read such a part.

The table holds the `few-different` rows of `longsort` on the Intel Xeon
w5-2455X: five passes of two builds alternating in one loop, values from eight
distinct values, ascending order, in ns. The two builds differ only in the
stop of the round.

| type | values | no stop | the stop | Intel | The stop against Intel |
| ---- | ------ | ------- | -------- | ----- | ---------------------- |
| `u16` | 5,000 | 3,981 | 3,177 | 2,408 | 32 % more |
| `u16` | 10,000 | 5,275 | 3,369 | 3,794 | 11 % less |
| `u16` | 100,000 | 48,588 | 34,481 | 32,494 | 6 % more |
| `i16` | 5,000 | 3,235 | 1,912 | 2,304 | 17 % less |
| `i16` | 10,000 | 5,325 | 3,156 | 3,850 | 18 % less |
| `i16` | 100,000 | 47,538 | 34,088 | 29,581 | 15 % more |
| `u32` | 5,000 | 3,225 | 2,009 | 2,012 | equal |
| `u32` | 10,000 | 5,481 | 3,662 | 3,481 | 5 % more |
| `u32` | 100,000 | 52,881 | 39,138 | 35,938 | 9 % more |
| `u64` | 5,000 | 5,450 | 3,913 | 4,219 | 7 % less |
| `u64` | 10,000 | 10,250 | 7,806 | 8,300 | 6 % less |
| `u64` | 100,000 | 107,531 | 82,162 | 79,944 | 3 % more |
| `f64` | 5,000 | 7,506 | 5,381 | 19,969 | 73 % less |
| `f64` | 10,000 | 14,181 | 10,556 | 39,606 | 73 % less |
| `f64` | 100,000 | 133,188 | 111,069 | 417,550 | 73 % less |

- **Against the build without the stop,** the stop takes 17 to 41 per cent less
  time in all fifteen rows.
- **Against Intel's sort,** nine of the fifteen rows take equal or less time,
  and the three rows of `f64` take 73 per cent less time.
- **Five rows take 3 to 15 per cent more time than Intel's sort:** `u64` at
  100,000 values (3 per cent), `u32` at 10,000 values (5 per cent), `u16` at
  100,000 values (6 per cent), `u32` at 100,000 values (9 per cent) and `i16`
  at 100,000 values (15 per cent).
- **One row is no measurement:** the passes of the `u16` row at 5,000 values
  differ by 32 per cent.

The stop length explains the remaining gap. A listing finishes a part at 512
values, so a part of copies shorter than 512 values still runs a listing, where
a three-way split returns such a part unwritten.

On an Intel Core i9-11900K (Linux, one pinned core, three rounds of the two
builds in turn) the result is alike. The `x86-simd-sort` rows are the control
and differ by 0.9 % at most between the builds.

- **A few distinct values** of 5,000 to 1,000,000 values take 15.4 to 21.7 %
  less time per size with the stop.
- **The key-value sort** on a few distinct keys of 4,096 pairs and more takes
  16.3 to 26.3 % less time, and all 48 rows are faster.
- **Against Intel's sort at 100,000 values,** the plain sort with the stop
  takes 1 % (`u16`), 6 % (`i16`), 15 % (`u32`), 25 % (`i32`), 11 % (`u64`) and
  12 % (`i64`) more time, where the build without the stop takes 40 to 67 %
  more time. `f32` and `f64` take 81 and 62 % less time than Intel's sort.
- **Random input** changes by -0.3 to +0.8 % per size.

A part of one key also returns before the listing of the part, because the
rounds of a few distinct keys make such parts below the stop length, where the
stop of the round does not read. On the Intel Core i9-11900K, the return
before the listing gives:

- the key-value sort 34 to 54 % less time at 1,000 pairs for `u32`, `i32`,
  `u64` and `i64`, and 37 and 49 % less time at 4,096 pairs for `f32` and
  `f64`;
- the plain sort 27 to 55 % less time at 2,000 values for seven of the eight
  types (`f32` 3 %), and `u32` at 2,000 values 30 % less time than Intel's
  sort, against 13 % more time without the return;
- random keys inside the noise.

The rounds of the three key-value pairs with 64-bit values stop at 128 pairs
(`docs/research-kv.md`). With the stop at 128 pairs, a few distinct keys take
more than 5 % more time than Intel's key-value sort in 26 of 60 rows, with the
largest difference for `f64` at 257 to 384 pairs (45 to 54 % more).

The tests:

- `the_read_of_a_part_sees_every_value_of_it` in
  `crates/sort-functions/sortnet-mlir/src/qsort.rs` runs the read on a part of
  copies with one edge value at the front, in the middle and at the back, at
  every length around one register of the type.
- `crates/sort-functions/sortnet-mlir/tests/dropin.rs` and
  `crates/sort-functions/sortnet-mlir/tests/kv_dropin.rs` lay such a slice
  against a reserved page at each end and check the whole sort, in both orders,
  at every seventh length up to 1,100 values.

## The slice that already reads in order

The split rounds and the generated listings spend equal work on an array in
order and on a random array. Rust's `sort_unstable` walks an ordered array once
and returns. The check in `crates/sort-functions/sortnet-mlir/src/order.rs`
therefore stands in front of every other route, for more than 128 bytes of values
and for more than 8 pairs, on every CPU feature set, and with AVX-512 also for 65 to
127 bytes of values.

- **The first values** answer for a random slice. The compares in both directions
  make one answer, and one jump reads the answer. With AVX-512 the compares cover
  17 values, in one or two masked registers per direction
  (`crates/sort-functions/sortnet-mlir/src/neighbors.rs`). Below AVX-512 the
  compares cover five values. One random slice in 60 passes five values, so a
  processor predicts the jump. An empty `asm!` behind the answer keeps the compiler
  from a jump per compare, which costs 7 ns on random `u32` values on an Intel Core
  i9-11900K.
- **A slice that is nearly in order** often passes five values and fails the read.
  The two wrong guesses of the processor cost 6 to 10 ns at 12 to 32 pairs on an
  Intel Core i9-11900K. Such a slice seldom passes 17 values, so with AVX-512 the
  sort of 12 pairs of `u32` takes 18 ns in near order and 17 ns in random order.
  The compares of 17 values with AVX2, SSE4.2, SVE2 or NEON save less time on slices
  in near order and cost a random slice up to 27 % more time.
- **The read** takes the slices that pass. A slice of at most 64 values has one
  jump for 8 neighbors, and a longer slice one jump for 32 neighbors. The last
  step starts 8 or 32 neighbors before the end, so the step reads a few
  neighbors twice and leaves no neighbor unread.
- **The instructions.** The compares of 17 values are intrinsics, because the
  compiler compares unsigned keys one by one, with seven times the instructions. The
  compiler builds the read once per CPU feature set from one loop without intrinsics. The loop has no closure of its own, because
  the compiler builds a closure that stands alone without the registers of the
  CPU feature set, and the read then takes twice the time.
- **The floats** are compared on the keys of design decision D3.
- **Short slices** get no check. Below AVX-512 the two wrong guesses of the processor
  cost about as much as the sort. A generated AVX-512 function sorts one or two full
  registers in 6 to 17 ns on an Intel Core i9-11900K, and the check costs up to 6 ns
  on random values. The sort of a slice between one and two full registers takes 16 to
  32 ns. The check costs up to 2 ns on such a slice of random values, and a slice in
  order takes 4 to 7 ns.

The check does not handle a part of one value. The rounds recognize such a
part from a sample, as the section "A split round that stops on a part of one
value" describes.
