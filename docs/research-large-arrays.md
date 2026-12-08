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

- **Timing** follows `bench/README.md` (design decision D9): a batch runs until
  the batch has sorted for at least 50 us, a measurement takes 500 batches and
  keeps the fastest batch, and each row keeps the fastest of five measurements.
  Rows show the fastest batch, in ns per sort and in ns per element. A row
  prints a warning to stderr when the slowest of the five measurements takes
  more than 25 % more time than the fastest.
- **Pinning.** The process is pinned to one logical processor, as
  `cargo xtask bench` pins a benchmark, so the numbers are comparable with the
  stored benchmark results. "Repeating the run" gives the command. The run of
  the tables has one warning row.
- **The check.** Before the first timed batch of a row, the sorter runs three
  times on random values, and the program compares the output with
  `sort_unstable`. For the `blocks-only` diagnostic the program checks that
  each block is sorted and that the values are a permutation of the input,
  because the diagnostic produces no sorted array. The unit tests of the binary
  cover each merge at every window, a level merge alone, the odd short run, the
  padded tail, and every size of the study:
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
holds the progress lines and the warnings. The rows are CSV: element, size,
scheme, block, window, fastest batch in ns, median batch in ns, and ns per
value.

### Choices of the study

- **The block sort pads** behind the end of the array with the largest value
  of the type, so a short last block needs no special case.
- **Buffers are arrays of 64-byte aligned blocks,** because the generated sorts
  take an `Aligned<[T; N]>`. The cast of a block to `Aligned` is the only
  `unsafe` of the binary, inside one module (`docs/design-rules.md` rule 10).
- **The timing is the throughput mode.** A batch sorts many independent arrays,
  each refilled with fresh random values outside the timer, up to 64 arrays or
  4 MiB, whichever is smaller. The arrays stay in the cache, so a number is the
  cost of the algorithm and not of memory. The baselines sort one array at a
  time, as a caller uses a sort.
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
says where the remaining time goes.

The result, on the Intel Xeon w5-2455X of "The method" below:

- **`u32`,** which hands a part of 512 values or fewer to a listing, takes 6
  per cent less time than x86-simd-sort at 1,000 values and 1 to 5 per cent
  more at the four larger sizes. `u32` takes 77 to 82 per cent less time than
  Rust's `sort_unstable`.
- **`u64`,** which hands a part of 256 values or fewer to a listing, takes 4
  per cent less time than x86-simd-sort at 2,000 and at 10,000 values, and 4
  to 13 per cent more at 1,000, 5,000 and 100,000 values. `u64` takes 57 to 62
  per cent less time than Rust's `sort_unstable`.
- **One split pass** costs about the pass of x86-simd-sort. The `u32` pass of
  `qsort.rs` is within 3 per cent of Intel's pass at 10,000 and at 100,000
  values and takes 8 per cent less time at 1,000 values. The `u64` pass takes
  5 to 11 per cent less time than Intel's pass at all three sizes.

The split does not keep the long-list sort from being faster than Intel's sort
at every size. The padding of the small sorts does. Above 64 values the
generated sizes are 128, 256 and 512 (design decision D25), so a part of 130
values runs the network of 256, and a part of 300 values runs the network of
512 with 212 empty lanes. "The cost of the small sorts" gives the price of the
empty lanes, and "What is open" lists the remaining work.

### The code

`sort` of design decision D21 hands a slice to one of five sorts, in order:

1. the generated listing of the size that the model rates cheapest among the
   sizes that hold the slice, below the switch length of the type;
2. the guard of `crates/sort-functions/sortnet-mlir/src/ordered.rs`, which
   sorts a slice above the largest generated size that already reads in the
   requested order or in the opposite order;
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
`Avx512` token proves. The rounds of `u16` and `i16` therefore check for VBMI2,
and a processor without VBMI2 keeps Rust's sort for long slices of `u16` and
`i16`.

**One step.** A step loads one register of values, compares the values with
the pivot, and moves the two sides with two compressing stores.

- The block loop works on a region of a whole number of registers and reads
  eight registers at a time, as the loop of Intel does:
  `partition_unroll_factor` is 8 for both widths, in
  `third_party/x86-simd-sort/src/avx512-32bit-qsort.hpp` and in
  `avx512-64bit-common.h`. A shorter region is handled one register at a time.
- A scalar peel first moves the values that do not fill a register to the end
  of the part, where the values already stand on the correct side.
- The block comes from the end whose store cursor has less than a block of
  room behind the read cursor, because only a read at an end lets the stores of
  the end advance.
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
memory. "The cost of one split pass" holds the modelled numbers of the round.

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

**The tests.** `crates/sort-functions/sortnet-mlir/tests/dropin.rs` holds the
two edges of a long slice:

- `no_sort_of_a_long_slice_reaches_a_byte_beside_the_slice` ends the slice at
  the last committed byte;
- `no_sort_of_a_long_slice_reads_a_byte_before_its_start` starts the slice at
  the first committed byte, behind an uncommitted page.

Both tests walk every length from 256 to 1,100 values of every element type in
both orders, so a read beside the slice faults and a write beside the slice
changes a byte that the test filled.
`crates/sort-functions/sortnet-mlir/src/qsort.rs` holds the tests of the steps
and of the whole sort:

- `a_split_leaves_every_value_on_the_side_it_belongs_on` checks that a step
  puts every value of a part on the promised side and loses no value, in both
  orders and with both strictnesses;
- `the_rounds_sort_the_eight_types_as_rusts_sort_does` compares the rounds with
  Rust's sort at every length from 513 to 2,000 values;
- `the_boundaries_of_the_three_lengths_sort_as_rusts_sort_does` sorts each of
  the three lengths and one value on either side of each length.

The module also holds the test that a processor without VBMI2 leaves `u16` and
`i16` to Rust's sort.

### The method

The machine is an Intel Xeon w5-2455X, with AVX-512, one process pinned to one
logical processor at `High` priority, as `cargo xtask bench` runs a timed
program (design decision D9).

- **The processor.** The runs pin to logical processor 19, which `longsort`
  names, and not to logical processor 2 of `cargo xtask bench`. Two timed
  programs on one physical core slow each other by 100 to 400 %.
- **One pass.** Every row of a table, the drop-in sort and both baselines, is
  timed in one pass on one processor. Every number is the fastest of three
  pinned runs, and a row whose three runs differ by 25 per cent or more is
  dropped.
- **The timing** is the method of design decision D9, through
  `sortnet_testkit::timing`: a block of independent arrays runs for at least
  50 us, and the row keeps the fastest block. The fill of the arrays is not
  timed. A row gives nanoseconds per value. A row keeps nine blocks, where a
  row of the stored benchmark keeps five. The arrays of a row stand on the
  stack of the timing thread, so `longsort` gives the thread a stack of
  64 MiB: a million values of 8 bytes need 8 MiB.
- **The check.** Every row is checked before the timing. A row that promises a
  sorted array runs on 100 arrays of each of seven shapes: random, all equal,
  few distinct, sorted, reversed, organ pipe, and an edge shape that repeats
  the smallest and the largest value of the type. The program compares the
  result value by value with `sort_unstable`. A split row is checked against
  the promise of a split: after one pass every value before the split point
  sorts below the pivot, no value from the split point on sorts below the
  pivot, and the array holds the values of the input.
- **The baselines** are Rust's `sort_unstable` and Intel's x86-simd-sort. The
  benchmark reaches x86-simd-sort through `crates/tools/sortnet-bench/src/xss.rs`,
  and `crates/tools/sortnet-bench/cpp/xss.cpp` compiles the vendored headers
  with the `cc` crate and MSVC (design decision D9). Design decision D25 names
  GCC as the compiler that makes x86-simd-sort fastest, so an Intel row of the
  study is not the fastest possible Intel row.

Three kinds of rows of the study come from measurement code that no command of
the repository runs:

- **A stop length beside the stop length of the type.** `Part` is private to
  the crate, and the only timed entry is `sort`, which uses the lengths of the
  type.
- **One split pass.** `crates/tools/sortnet-bench/cpp/xss.cpp` holds no wrapper
  over Intel's `partition_unrolled`.
- **The part lengths** of "The cost of the small sorts", counted inside the
  sort.

The rows of the three kinds are the measurements behind the lengths of the
table above. `longsort` prints the rows of the whole sort.

### The result

ns per value, the fastest of three pinned runs, random input in ascending
order. No row of the two tables was dropped by the 25 per cent rule. `N` is the
stop length: a part of at most `N` values goes to a generated sort.

`u32`

| values | N=128 | N=256 | N=512 | `sort_unstable` | x86-simd-sort |
| -----: | -----: | -----: | -----: | -----: | -----: |
| 1,000 | 2.788 | 1.850 | 1.475 | 8.325 | 1.572 |
| 2,000 | 2.844 | 1.875 | 1.728 | 7.987 | 1.703 |
| 5,000 | 2.990 | 2.292 | 1.952 | 9.660 | 1.938 |
| 10,000 | 3.210 | 2.320 | 2.155 | 10.080 | 2.060 |
| 100,000 | 3.256 | 2.517 | 2.337 | 10.228 | 2.294 |

`u64`

| values | N=128 | N=256 | N=512 | `sort_unstable` | x86-simd-sort |
| -----: | -----: | -----: | -----: | -----: | -----: |
| 1,000 | 3.406 | 3.237 | 3.450 | 7.862 | 2.856 |
| 2,000 | 4.150 | 3.325 | 3.638 | 7.675 | 3.456 |
| 5,000 | 4.300 | 3.670 | 3.965 | 9.040 | 3.410 |
| 10,000 | 4.530 | 3.570 | 4.030 | 9.440 | 3.620 |
| 100,000 | 5.255 | 4.910 | 4.552 | 11.978 | 4.704 |

The column of the library is `N=512` for the 32-bit types and `N=256` for the
64-bit types.

- **`u32`, `N=512`:** 6 per cent less time than x86-simd-sort at 1,000 values,
  1 to 5 per cent more at the other four sizes, and 77 to 82 per cent less time
  than `sort_unstable` at every size.
- **`u64`, `N=256`:** 4 per cent less time than x86-simd-sort at 2,000 and at
  10,000 values, 4 to 13 per cent more at the other three sizes, and 57 to 62
  per cent less time than `sort_unstable` at every size.

The stop length matters less than the distance to Intel's sort. The largest
difference between two columns of one row is 4.552 ns against 4.910 ns at
100,000 `u64` values, which is 7 per cent. So the stop length does not explain
the rows where `u64` takes more time than Intel's sort. "The cost of the small
sorts" gives the cause.

### The cost of one split pass

Both sorts are timed on one unit: one pass over one array around one pivot.
Both passes split one array at one value and move equal counts of values. The
pivot is the upper median of eight values, each from the middle of one eighth
of the array, which is the pivot of the step of `qsort.rs`. The pass of the
library is `split_below_u32` and the 64-bit twin. The pass of Intel is
`partition_unrolled`, the shared loop of
`third_party/x86-simd-sort/src/xss-common-qsort.h`, run with the
`partition_unroll_factor` of the vector type. The loop of Intel gets and keeps
the running smallest and largest value, because the update of the two values
is part of the cost of the loop.

ns per value for one pass:

| type | values | The split of `qsort.rs` | The split of x86-simd-sort |
| :----- | -----: | -----: | -----: |
| `u32` | 1,000 | 0.204 | 0.222 |
| `u32` | 10,000 | 0.119 | 0.116 |
| `u32` | 100,000 | 0.117 | 0.120 |
| `u64` | 1,000 | 0.268 | 0.300 |
| `u64` | 10,000 | 0.226 | 0.253 |
| `u64` | 100,000 | 0.227 | 0.239 |

- **`u64`:** the pass of `qsort.rs` takes 11 per cent less time than Intel's
  pass at 1,000 values, 11 per cent less at 10,000 values and 5 per cent less
  at 100,000 values.
- **`u32`:** the pass takes 8 per cent less time at 1,000 values, 3 per cent
  more at 10,000 values and 2 per cent less at 100,000 values.
- **`u32` at 10,000 values is within the noise.** Three more passes of the two
  split rows give between 1 and 7 per cent more time at 10,000 values, and
  between equal time and 1 per cent less at 100,000 values. The table keeps
  the fastest of the three passes of each row, as for every other row.

The cost of one pass matters, because the sort of 100,000 values makes about
eight passes: a difference of 0.003 ns per value between the two loops is
0.02 ns per value over the sort.

**The model.** `llvm-mca -mcpu=sapphirerapids` models one round of either type
at 48.0 cycles, which is 6 cycles per register and 0.375 cycles per value. At
the clock of the pinned run, 0.375 cycles is the 0.116 and 0.119 ns per value
of the two timed `u32` rows, so the modelled round is the timed round. The
scheduler port that both `vpcmp*ud` and `vpcompress*` use limits the round: the
sixteen compares of a round cost one cycle each, and the sixteen compress
stores cost two cycles each, which gives the 48 cycles. The built round reads
and writes no stack memory. Of the 71 instructions of the `u32` round, from
`vmovdqu64 (%r13,%rax,4), %zmm18` to
`vpcompressd %zmm18, -64(%r13,%r9,4) {%k1}`, no instruction names `rsp` or
`rbp`. The round reads each of the eight registers from the array once and
writes each register back once at each end.

**The inverse mask.** A round stores each register twice, once at each end,
with the mask of the compare and with the inverse of the mask. For the 32-bit
types the compiler builds the inverse as a second compare, on the port of the
first compare and of the compress stores, so the inverse costs time.
`llvm-mca` models a round of four registers of `u32` at 24.25 cycles as built,
and at 22.24 cycles when one mask instruction takes the inverse, which is 8
per cent of the round. The intrinsic `_knot_mask16` does not change the built
code. The loop of Intel reads eight registers too, and also updates the
running smallest and largest value in the round, which the round of `qsort.rs`
does not need.

### The cost of the small sorts

Two measurements give the cost: the lengths of the parts that the split
leaves, and the cost of the generated sorts at each length.

**The part lengths** come from a pass that counts the parts and sorts no value.
A row of 100,000 `u32` values with the stop length 512 leaves about 308 parts,
with a mean of 325 values, the shortest part 41 values and the longest part
512 values. With the stop length 256 the mean is 163 values, and with the stop
length 128 the mean is 82 values. The count is measurement code and not part
of the library.

**The cost per length** comes from rows that each sort every part of one fixed
length with one call of the drop-in sort. The length changes from row to row,
and the dispatcher picks the network. ns for one part:

| network run | part length, `u32` | one part, `u32` | part length, `u64` | one part, `u64` |
| -----: | -----: | -----: | -----: | -----: |
| 64 | 64 | 36 ns | 64 | 78 ns |
| 128 | 128 | 77 ns | 128 | 188 ns |
| 256 | 160, 192, 224, 256 | 186 to 198 ns | 160, 192, 224, 256 | 434 to 452 ns |
| 512 | 320, 384, 448, 512 | 475 to 514 ns | 320, 384, 448, 512 | 1252 to 1325 ns |

Each row of the table is flat, because the dispatcher picks one network for
every length of a row: 129 to 256 values run the network of 256, and 257 to
512 values run the network of 512. A part of 130 `u64` values therefore takes
the 436 ns of a part of 256 values, which is 3.4 ns per value, against 1.5 ns
per value for a part of 128 values. The difference is the padding. The part
lengths of the counting pass confirm the padding: the parts make the small
sorts run over 26 per cent more lanes than the parts hold values, at every
size and for both types. Design decision D21 records a matching pair of numbers
for the 64-bit types: on the Intel Xeon w5-2455X a part of 128 values costs
187 ns, and a part of 160 values costs 434 ns.

The parts account for the row of 100,000 `u32` values. The split rounds cost
about 0.9 ns per value (eight passes at 0.117 ns), and the small sorts cost
about 1.3 ns, against the measured 2.34 ns. The remainder is the pivot
bookkeeping and the insertions of the last level.

### What is open

The long-list sort does not take less time than Intel's sort at every size.
The `u32` row takes 1 to 5 per cent more time at 2,000, 5,000, 10,000 and
100,000 values, and the `u64` row takes 4 to 13 per cent more at 1,000, 5,000
and 100,000 values. The split is not the cause: at 100,000 values the pass of
`qsort.rs` costs 0.117 ns per value against the 0.120 ns of Intel's pass, and
the sort makes about eight passes.

The padding is the cause. A quarter of the lanes of the small sorts hold no
value. A network of 192, 320 or 448 values, at the mean part length of a type
and stop length, would remove most of the empty lanes. The 64-bit types show
the effect most: one split pass takes 11 per cent less time than Intel's pass
at 1,000 values, where the whole sort takes 13 per cent more time.

Not measured:

- the cost of the small sorts with a network at the part lengths that the
  split leaves;
- the cause of the 1 to 5 per cent that the `u32` row takes above Intel's sort
  at the four larger sizes.

Design decision D21 holds the timing that put the stop length of the 64-bit
types at 256. A part of 130 values costs the time of a part of 256 values, so
the lengths of a type are worth a new timing once a network exists for the
middle of the band.

### Repeating the run

`crates/tools/sortnet-bench/src/bin/longsort.rs` times the long-list sort. The
program has three rows for every type, size and shape: `dropin` for the
drop-in sort of design decision D21, `rust-sort_unstable`, and
`x86-simd-sort`.

- **The sizes** are 513, 640, 1,000, 2,000, 2,500, 3,000, 3,500, 4,000, 5,000,
  10,000, 100,000 and 1,000,000 values.
- **The types** of the default run are the types that the split takes above
  512 values.
- **The shape** says what the array holds before the sort: `random`, values
  from the whole range; `few-different`, values from eight distinct values;
  `sorted`, the array in the order of the reference sort; and `reversed`, the
  sorted array reversed. Every shape is timed in both orders, except for the
  rows of x86-simd-sort, which sorts ascending alone.

Every row of `u32` and `u64` of the study is the `random` shape in ascending
order. The program builds as `cargo xtask bench` builds a timed run:

```sh
cargo build --release --package sortnet-bench --bin longsort
longsort.exe --repetitions 9        # every row, csv on stdout
longsort.exe --types=u8,i8 --shapes=few-different   # a subset of the rows
```

The header of the program prints the command that pins a process to one
logical processor at `High` priority, as `cargo xtask bench` does. The header
asks for three runs of the program and keeps the fastest block of each row.
Run no other work on the core. `longsort` marks a row `not measured` when the
blocks of the row differ by a fifth or more, because a busy machine gives no
measurement. The rows of the `u8` and `i8` command measure the counting sort,
because `u8` and `i8` have no split.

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
- The compare is `_mm512_cmpeq_epi16_mask`, or the 32-bit or 64-bit form, for
  the integers. For the floats the mapping of design decision D3 comes before
  the integer compare, so the two zeros and the distinct payloads of a NaN do
  not count as one value.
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
- The guard page tests
  `the_rounds_stop_on_a_part_of_one_value_and_nowhere_else` and
  `the_rounds_of_a_pair_stop_on_a_part_of_one_key_and_nowhere_else` lay such a
  slice against a reserved page at each end and check the whole sort, in both
  orders, at every length from 256 to 1,100 values at a stride of seven.

## The slice that already reads in order

The split rounds spend equal work on an array in order and on a random array,
because a split does not ask whether a part needs a split. Rust's
`sort_unstable` asks, walks an ordered array once and returns. In a build
without a guard, the `sorted` and `reversed` rows of `longsort` at 1,000,000
values take 1,540 % more time than Rust's sort for `u8` and 1,690 % more for
`u64`. Intel's quicksort takes 1 % more time than Rust's sort for `u64`,
because the quicksort of Intel stops on an ordered part.

The guard in `crates/sort-functions/sortnet-mlir/src/ordered.rs` reads a slice
once before the rounds.

- The guard loads a register of values and a second register that starts one
  value later. Every pair of neighbors is then one lane of the two registers,
  and both registers hold whole values of the slice.
- Two masks say whether a pair of the register breaks the ascending order and
  whether a pair breaks the descending order. The guard keeps both answers
  during the walk.
- The walk ends with the last whole register of pairs, so the walk reads a few
  values twice and leaves no pair unread.
- The walk stops at the first register whose pairs break both orders. The
  early stop keeps random input cheap: two loads, two compares and a branch.
- A slice with no break of the requested order is already sorted. A slice with
  no break of the opposite order is reversed, which costs less than a sort and
  gives the requested order.
- The key-value guard reads the keys of more than 256 pairs, and reverses the
  keys and the values together.
- The two float types are compared on the keys of design decision D3, which
  `crates/sort-functions/sortnet-mlir/src/qsort.rs` shares with the guard. The
  guard and the sort therefore compare two neighbors alike.

The read costs one pass over the array, less than a split round, and pays
whenever the array is in order.

- Every one of the 160 ordered rows takes less time than the
  `rust-sort_unstable` row: at least 11.6 per cent less, and around 80 per cent
  less for most rows. `f32` at 1,000,000 values takes 213,500 ns with the guard
  and 2,734,400 ns without the guard.
- The 72 key-value rows of sorted keys take 90.7 to 97.1 per cent less time
  with the guard: `u64` at 4,096 pairs takes 884 ns against 30,067 ns.

The drop-in sort reaches the walk through a call. An instruction of a register
width that the caller has not claimed cannot stand in the caller, so the walk
cannot be inlined. A random slice pays the call, two loads, two compares and a
branch. On an Intel Core i9-11900K the read costs a random slice between -0.5
and +0.9 % per size from 513 values.

The call is not free for a slice of a few values, which a generated listing
sorts in about 5 ns. The drop-in sort therefore tries the generated listings
first and the guard second. The listings take every slice of at most 512
values, and the guard reads only longer slices, so the order of the two changes
no result. On the Intel Core i9-11900K, with the listings first:

- 1 to 16 values take 8.2 % less time in the throughput mode than with the
  guard first (117 of 160 rows take more than 5 % less time);
- 17 to 34 values take 2.0 % less time, and 35 to 64 values take 1.2 % less
  time;
- no band above 64 values changes by more than 0.7 %, and the latency mode
  changes by 0.2 % at most up to 512 values;
- every one of the 320 sorted and reversed rows of 513 to 1,000,000 values
  takes more than 4 % less time than Rust's sort.

The guard does not handle a part of one value. The rounds recognize such a
part from a sample, as the section "A split round that stops on a part of one
value" describes.
