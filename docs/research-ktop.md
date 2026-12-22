# The 8 largest of 10,000 values

The page is a research note. No code of the page is in the published crate:
the code is the experiment binary `crates/tools/sortnet-bench/src/bin/ktop.rs`,
and `cargo xtask gen` writes the network listings of the binary into
`generated/ktop/`.

All times of the page come from an Intel Xeon w5-2455X.

## The question

Which code finds the 8 largest of 10,000 values fastest, in any order, for
`u32` and for `u64`, on AVX-512? The page times three schemes against three
baselines, which are the fastest known code for the selection.

## The schemes

**The streaming scheme.** `cargo xtask network select --registers 32 --lanes 16
--top 8` builds a network of 512 inputs, 2,464 compare-exchanges and 27 layers.
The network moves the 8 largest inputs onto channels 504 to 511, the 8 highest
lanes of the last register. `--registers 64 --lanes 8` builds the network for
`u64`: 512 positions again, in 64 registers of 8 lanes.

- The scheme puts the first 512 values in a 64-byte aligned buffer and applies
  the network.
- Every later round keeps the 8 selected values on the 8 channels and fills
  the other 504 channels with the next 504 values.
- The last round fills the channels without a value with `u32::MIN` or
  `u64::MIN`, the smallest value of the type.
- The 8 largest of all values are always among the 8 kept values and the
  unread values, so the last round leaves the answer on the 8 channels.

A call is `1 + ceil((10000 - 512) / 504)` = 20 rounds. The binary runs the
listing that `cargo xtask lower` makes of the network, assembled as
`crates/sort-functions/sortnet-mlir/src/asm/mod.rs` assembles the generated
sorts.

**Survivors per lane.** Eight registers hold the 8 largest values of each lane
of the input in ascending order, so register `j` holds the `j`-th largest value
of every lane. The scheme inserts each new register of values with minimums and
maximums. The cascade runs from the largest register down: each step takes the
maximum into the register of the step and passes the minimum down, and the
ninth largest value drops out at the end. An insert costs 8 maximums and 7
minimums, 15 per register of values, which is 15 per 16 values of `u32` and 15
per 8 values of `u64`. At the end the generated sort of 8 x L values picks the
8 largest of the 8 x L survivors: `sort_u32_128_asc` and `sort_u64_64_asc`.

The rows named `<n>-set` share the input between `n` independent groups of
survivor registers, merged at the end. All eight registers of a group carry a
value from one insert into the next insert, so one group makes each insert wait
for the insert before. More groups give the processor independent work to
overlap. The extra groups change no time, so the count of instructions limits
the scheme, and not the dependency chain.

**Survivors of blocks.** The scheme is the per-lane scheme with the input taken
8 registers at a time. The 19 compare-exchanges of `data/sort-008.txt` order
the block lane by lane, and one merge of two sorted lists joins the block with
the survivors. A block costs 38 instructions for the block sort and 32 for the
merge: 70 per 8 registers, where eight single inserts cost 120. The merge is
the merge of the selection network: compare channel `i` of one list with
channel `7 - i` of the other list, keep the maxima, and order the maxima with
the three bitonic layers. The per-lane scheme costs 15 minimums and maximums
per register, and the blocked scheme costs 8.75.

## The baselines

- `select_nth_unstable` of Rust's standard library, whose partition leaves the
  8 largest values in the tail of the slice.
- `qselect` and `partial_qsort` of Intel's x86-simd-sort, reached through four
  wrappers in `crates/tools/sortnet-bench/cpp/xss.cpp`. `partial_qsort` is
  called with `k` of 8 and the descending comparator, which brings the 8
  largest values to the front of the array. `qselect` places index `size - 8`
  and leaves the 8 largest values in the tail.

## The method

```text
cargo run --release -p sortnet-bench --bin ktop
```

- **One call** takes all 10,000 values of one row.
- **The timing** is the throughput mode of design decision D9 from
  `sortnet_testkit::timing`: a batch times many independent calls one after the
  other, the row keeps the fastest batch, and the fastest of five measurements
  of the row stands, as `bench/README.md` requires.
- **The input** comes from the seeded generator of `sortnet_testkit` (rule 12
  of `docs/design-rules.md`), drawn fresh for every array before each batch,
  outside the timer. The arrays are 64-byte aligned and 40 KiB or 80 KiB apart,
  so a call reads memory no closer than the last-level cache.
- **The check.** Before the timing, every row runs on one random input, and the
  program compares the 8 values of the row as a multiset with the last 8 values
  of a sorted copy of the input. A row that disagrees stops the run.
- **The spread.** The table is one of three runs of the program. The schemes
  agree within 2 % between runs. The two x86-simd-sort rows move more, because
  the work of a quickselect depends on the values: the fastest batches range
  from 1,850 to 2,256 ns for `u32` and from 4,088 to 4,188 ns for `u64`.
- **Cycles** are nanoseconds at 4.0 GHz. The stored results divided by the
  `llvm-mca` cycles of one code give that frequency: the sort of 128 `u32`
  values is 298.29 cycles in `generated/instruction-counts.md` and 73.6 ns in
  `bench/results/xeon-w5-2455x.csv`, and the sort of 64 `u64` values is 329.29
  cycles against 82.1 ns.

## The table

Nanoseconds per call over 10,000 values, the fastest of five measurements.

| Element | Implementation              | Minimums and maximums per call |        ns | cycles |
| ------- | --------------------------- | ------------------------------ | --------: | -----: |
| `u32`   | `network-stream`            | 18,420                         |     4,981 | 19,925 |
| `u32`   | `survivors-per-lane-1-set`  | 9,375                          |     2,394 |  9,575 |
| `u32`   | `survivors-per-lane-2-sets` | 9,375                          |     2,403 |  9,612 |
| `u32`   | `survivors-per-lane-4-sets` | 9,375                          |     2,419 |  9,675 |
| `u32`   | `survivors-blocked-1-set`   | 5,475                          | **1,438** |  5,750 |
| `u32`   | `survivors-blocked-4-sets`  | 5,475                          |     1,489 |  5,956 |
| `u32`   | `rust-select_nth_unstable`  | scalar                         |     9,400 | 37,600 |
| `u32`   | `xss-qselect`               | not counted                    |     2,256 |  9,025 |
| `u32`   | `xss-partial_qsort`         | not counted                    |     2,253 |  9,012 |
| `u64`   | `network-stream`            | 25,320                         |    10,475 | 41,900 |
| `u64`   | `survivors-per-lane-1-set`  | 18,750                         |     4,650 | 18,600 |
| `u64`   | `survivors-per-lane-2-sets` | 18,750                         |     4,656 | 18,625 |
| `u64`   | `survivors-per-lane-4-sets` | 18,750                         |     4,675 | 18,700 |
| `u64`   | `survivors-blocked-1-set`   | 10,950                         | **2,806** | 11,225 |
| `u64`   | `survivors-blocked-4-sets`  | 10,950                         |     2,788 | 11,150 |
| `u64`   | `rust-select_nth_unstable`  | scalar                         |     9,600 | 38,400 |
| `u64`   | `xss-qselect`               | not counted                    |     4,188 | 16,750 |
| `u64`   | `xss-partial_qsort`         | not counted                    |     4,150 | 16,600 |

`survivors-blocked-1-set` takes less time than every baseline:

| Element | Against `xss-qselect` | Against `xss-partial_qsort` | Against `rust-select_nth_unstable` |
| ------- | --------------------: | --------------------------: | ---------------------------------: |
| `u32`   |           36.3 % less |                 36.2 % less |                        84.7 % less |
| `u64`   |           33.0 % less |                 32.4 % less |                        70.8 % less |

One group of survivor registers and four groups take equal time, within the
noise of the measurement.

The program has two more rows, `network-stream-tail` for each element type,
which the table does not hold. The section "The network round by round" gives
the modelled cycles of the two rows.

## What limits the fastest scheme

The count of minimums and maximums limits the two survivor schemes. Every
survivor row of the table measures 1.0 to 1.05 cycles per minimum or maximum of
512-bit vectors, which is the throughput of the two instructions on the
processor: the 9,375 minimums and maximums of the per-lane scheme cost 9,575
cycles, and the 5,475 of the blocked scheme cost 5,750 cycles. The loads
overlap with the minimums and maximums, and the extra groups of survivor
registers change no time. So the register file, the dependency chain and the
memory are not the limit, and a faster scheme needs fewer minimums and maximums
per value.

The two survivor schemes differ only in the count. The per-lane scheme pays 15
per register of input, because inserting one value into a sorted list of eight
is a cascade of eight steps. The blocked scheme pays 70 per eight registers,
because a block sorted by the 19 compares of `data/sort-008.txt` joins the
survivors with one merge of 16 compares, and a compare of two whole registers
is one minimum and one maximum with no shuffle.

## The network round by round

`llvm-mca` models the listing of one round. The first two rows store all 512
positions, and the `network-stream` rows of the table call the two listings.
The last two rows store the 8 kept positions alone, with the one-sided lists of
design decision D26:

| Function                                     | FeatureSet   | Instructions | Min or max | Shuffles | Blends | Other |   cycles |
| -------------------------------------------- | ------- | -----------: | ---------: | -------: | -----: | ----: | -------: |
| `sortnet_lower_select_512_k8_u32_asc`      | AVX-512 |        2,152 |        913 |      504 |     10 |   725 |   914.34 |
| `sortnet_lower_select_512_k8_u64_asc`      | AVX-512 |        3,191 |      1,266 |      696 |      6 | 1,223 | 1,992.35 |
| `sortnet_lower_select_512_k8_tail_u32_asc` | AVX-512 |        1,876 |        819 |      473 |      9 |   575 |   818.37 |
| `sortnet_lower_select_512_k8_tail_u64_asc` | AVX-512 |        2,718 |      1,203 |      633 |      6 |   876 | 1,842.39 |

- **The whole-store listings.** Twenty rounds are 18,287 and 39,847 cycles, or
  4.6 and 10.0 µs at 4.0 GHz, against the measured 4.99 and 10.48 µs. The
  caller adds the 7 to 8 % above the model: 504 values written into the buffer
  between rounds.
- **The `u32` round** runs at 1.08 cycles per minimum or maximum, so the
  network runs at the port limit of the survivor schemes.
- **The `u64` round** needs 1.65 cycles per minimum or maximum. The count of
  "other" instructions, 1,223 against 725 for `u32`, names the reason: the
  network holds 512 positions in 64 registers of 8 lanes, so the listing spills
  to the stack, and a round reloads the spilled registers.
- **The kept-store listings** need 10.5 % fewer cycles for a `u32` round and
  7.5 % fewer for a `u64` round, and access the array half as often: 33
  accesses against 64 for `u32`, and 65 against 128 for `u64`. Twenty rounds
  are 16,367 and 36,848 cycles, or 4.1 and 9.2 µs at 4.0 GHz. The rows of the
  kept-store listings in the program are `network-stream-tail`.

The streaming scheme is slower than the blocked scheme for one reason. The
streaming scheme pays 921 minimums and maximums per round for the 504 values
of the round, 1.83 per value, where the blocked scheme pays 0.55 per value.

## Why the baselines take more time

Rust's `select_nth_unstable` is scalar. Intel's quickselect reads every value
about twice with vector comparisons and compaction, which costs about the 9,000
cycles of the per-lane scheme for `u32`. Intel's quickselect is the better code
for a general selector. A selection of 8 out of 10,000 values is narrow enough
for a network to keep the answer in registers throughout, so the survivor
schemes take less time for the selection of the page.

## Reproducing

```text
cargo xtask gen
cargo run --release -p sortnet-bench --bin ktop
```

`cargo xtask gen` writes the four listings of the binary, two element types in
two store forms, into `generated/ktop/`. `--filter` times a part of the rows,
and `--repetitions` sets the count of repetitions of a row.

The counts and cycles of one round come from `cargo xtask lower`:

```text
cargo xtask network select --registers 32 --lanes 16 --top 8 --out target/select-512-u32.txt
cargo xtask lower target/select-512-u32.txt --element u32
```

For `u64`, use `--registers 64 --lanes 8` and `--element u64`. The two calls
give the kept-store rows. The whole-store rows are the compare-exchanges of the
selection network written as a plain sorting network: the file with a
`# Sorting network for` header, so the network keeps no position and the pass
stores all 512 positions:

```text
cargo xtask lower target/plain-512-u32.txt --element u32
```

## Choices of the method

- **The throughput mode, not the latency mode.** A call reads 10,000 values,
  so no single sort exists whose result the next call waits for, and the
  throughput mode gives every call fresh random input.
- **`partial_qsort` with the descending comparator and `k` of 8.** The call
  returns the 8 largest values. With `k` of 9,992, `partial_qsort` would sort
  all values but the 8 largest, which is another question.
- **A multiset compare,** because the question asks for the 8 largest values in
  any order.
- **One group of survivor registers.** Two and four groups show that the
  dependency chain of the insert does not limit the scheme.

## With indices

The second half of the page is a research note too. The rows of the second
half return positions, and come from the binary
`crates/tools/sortnet-bench/src/bin/ktop.rs`.

### The question

Which code finds the 8 largest of 10,000 values **and the positions of the 8
values** fastest, in any order, for `u32` and for `u64`, on AVX-512? The answer
is 8 positions in the input, and the 8 values follow from the positions.
Libraries call such a selection an **argselect**: a selection that returns
positions, as an argsort is a sort that returns positions.

### The schemes

**Carried positions.** The blocked survivor scheme, with one position register
beside every value register, of the element width of the key. A compare of two
value registers becomes 5 instructions, where the scheme without positions
needs 2: a compare into a mask register, one minimum and one maximum of the
values, and two masked blends of the two position registers. One mask drives
all four moves, so a value and the position of the value always move together,
and equal values can neither lose an index nor double an index. The block sort
of `data/sort-008.txt` and the merge of the survivors keep the 19 and 20
compares, each with one compare and two blends more. At the end the generated
sort orders the 8 x L survivors to find the smallest of the 8 largest values,
and one pass over the survivors collects the positions. The pass reads 128
values and not the input.

**Packed keys.** For `u32` only, because a `u64` key has no free half. Each
value becomes the `u64` that holds the value in the high half and the position
in the low half, and the blocked scheme of `u64` runs on the packed values. The
low half breaks every tie, so no two packed values are equal, and the 8 kept
values name 8 distinct positions. One pass packs the input into a second array
of 10,000 `u64` values, which is 80 KiB written and read, and the scheme then
runs over 1,250 registers where the unpacked scheme runs over 625.

**Two passes.** The blocked scheme finds the 8 largest values, as the fastest
row without positions does. A second pass over the input then collects the
positions. A compare of each register with the smallest of the 8 values gives a
mask, and a compressing store of a register of positions writes the positions
that pass. Positions of values above the smallest value come first, and
positions of values equal to the smallest value fill the rest. The positions
are the running offset plus the lanes of the register, so the pass needs no
memory beyond the input. `two-pass-scalar` is the second pass as a loop over
the values, with a compare and a store per value.

### The baselines

- `xss-argselect` is Intel's argselect, through two wrappers in
  `crates/tools/sortnet-bench/cpp/xss.cpp`. Both types build at AVX-512: the
  dispatch needs `__AVX512DQ__` and `__AVX512VL__`, which the build of the
  benchmark defines. The positions are a `size_t` array that the wrapper fills
  with `0..size` before the call, and the row times the fill.
- `rust-argselect` is Rust's `select_nth_unstable_by_key` over an array of the
  positions `0..10000`, keyed by value. The tail of the array then holds the 8
  positions. The row also times the fill of the array.

### The method

```text
cargo run --release -p sortnet-bench --bin ktop
```

The method is the method of the first half: the throughput mode of design
decision D9, the seeded generator of rule 12, and the fastest batch of the
fastest of five measurements. The program checks every row on two inputs before
the timing:

- One input draws every value from the whole range of the type.
- The other input takes every value modulo 16, so that equal values are common
  and the ties decide which positions the row returns.

A row passes when the 8 positions are distinct and below 10,000, and the 8
values, as a multiset, are the last 8 values of a sorted copy of the input. In
the run of the table, every row passes both checks and no row reports a busy
machine.

### The table

Nanoseconds per call over 10,000 values, the minimum of the fastest of five
measurements. Cycles are at 4.0 GHz. The counts are instructions per call:
minimums and maximums of 512-bit registers, compares into a mask register, and
masked blends of two registers.

| Element | Implementation              |  Min or max | Compares | Blends |        ns | cycles |
| ------- | --------------------------- | ----------: | -------: | -----: | --------: | -----: |
| `u32`   | `network-stream`            |      18,420 |        0 |      0 |     4,962 | 19,850 |
| `u32`   | `survivors-per-lane-1-set`  |       9,375 |        0 |      0 |     2,191 |  8,762 |
| `u32`   | `survivors-per-lane-2-sets` |       9,375 |        0 |      0 |     2,222 |  8,888 |
| `u32`   | `survivors-per-lane-4-sets` |       9,375 |        0 |      0 |     2,222 |  8,888 |
| `u32`   | `survivors-blocked-1-set`   |       5,475 |        0 |      0 | **1,322** |  5,288 |
| `u32`   | `survivors-blocked-4-sets`  |       5,475 |        0 |      0 |     1,456 |  5,825 |
| `u32`   | `carried-indices-1-set`     |       5,475 |    3,066 |  5,475 | **1,962** |  7,850 |
| `u32`   | `carried-indices-4-sets`    |       5,475 |    3,066 |  5,475 |     2,112 |  8,450 |
| `u32`   | `packed-u64-key-1-set`      |      10,950 |        0 |      0 |     5,131 | 20,525 |
| `u32`   | `packed-u64-key-4-sets`     |      10,950 |        0 |      0 |     5,244 | 20,975 |
| `u32`   | `two-pass-1-set`            |       5,475 |    1,250 |      0 |     2,516 | 10,062 |
| `u32`   | `two-pass-4-sets`           |       5,475 |    1,250 |      0 |     2,581 | 10,325 |
| `u32`   | `two-pass-scalar`           |       5,475 |   scalar | scalar |     6,962 | 27,850 |
| `u32`   | `rust-select_nth_unstable`  |      scalar |   scalar | scalar |     9,388 | 37,550 |
| `u32`   | `xss-qselect`               | not counted |          |        |     2,197 |  8,788 |
| `u32`   | `xss-partial_qsort`         | not counted |          |        |     2,219 |  8,875 |
| `u32`   | `rust-argselect`            |      scalar |   scalar | scalar |    14,050 | 56,200 |
| `u32`   | `xss-argselect`             | not counted |          |        |    11,900 | 47,600 |
| `u64`   | `network-stream`            |      25,320 |        0 |      0 |    10,238 | 40,950 |
| `u64`   | `survivors-per-lane-1-set`  |      18,750 |        0 |      0 |     4,338 | 17,350 |
| `u64`   | `survivors-per-lane-2-sets` |      18,750 |        0 |      0 |     4,550 | 18,200 |
| `u64`   | `survivors-per-lane-4-sets` |      18,750 |        0 |      0 |     4,356 | 17,425 |
| `u64`   | `survivors-blocked-1-set`   |      10,950 |        0 |      0 | **2,575** | 10,300 |
| `u64`   | `survivors-blocked-4-sets`  |      10,950 |        0 |      0 |     2,656 | 10,625 |
| `u64`   | `carried-indices-1-set`     |      10,950 |    6,116 | 10,950 |     4,569 | 18,275 |
| `u64`   | `carried-indices-4-sets`    |      10,950 |    6,116 | 10,950 | **4,362** | 17,450 |
| `u64`   | `two-pass-1-set`            |      10,950 |    2,500 |      0 |     4,781 | 19,125 |
| `u64`   | `two-pass-4-sets`           |      10,950 |    2,500 |      0 |     4,794 | 19,175 |
| `u64`   | `two-pass-scalar`           |      10,950 |   scalar | scalar |     8,300 | 33,200 |
| `u64`   | `rust-select_nth_unstable`  |      scalar |   scalar | scalar |     9,412 | 37,650 |
| `u64`   | `xss-qselect`               | not counted |          |        |     4,338 | 17,350 |
| `u64`   | `xss-partial_qsort`         | not counted |          |        |     4,194 | 16,775 |
| `u64`   | `rust-argselect`            |      scalar |   scalar | scalar |    13,100 | 52,400 |
| `u64`   | `xss-argselect`             | not counted |          |        |    12,100 | 48,400 |

The fastest scheme with positions is `carried-indices`: 1,962 ns for `u32` and
4,362 ns for `u64`.

| Element | Against `xss-argselect` | Against `rust-argselect` |
| ------- | ----------------------: | -----------------------: |
| `u32`   |             83.5 % less |              86.0 % less |
| `u64`   |             64.0 % less |              66.7 % less |

For `u32`, `carried-indices` also takes 10.7 % less time than `xss-qselect`,
which returns no positions.

### The cost of the indices

Against the blocked scheme without positions, the positions cost 48.4 % more
time for `u32` (1,962 ns against 1,322 ns) and 69.4 % more time for `u64`
(4,362 ns against 2,575 ns). The ranking does not change. Without positions,
the blocked scheme takes 88.9 % and 90.6 % less time than the two argselects
for `u32`, and 78.7 % and 80.3 % less time for `u64`.

Carrying the positions is the cheapest of the three schemes:

- **The carried scheme** runs 156 % more 512-bit instructions than the scheme
  without positions and takes only 48.4 % more time, because the added
  instructions are not minimums and maximums. See the next section.
- **The packed scheme** takes 288 % more time than the scheme without
  positions for `u32`. Packing a value into the high half of a `u64` doubles
  the registers of the scheme, from 625 to 1,250, so the minimums and maximums
  double too, from 5,475 to 10,950. The pack also writes 80 KiB, and the scheme
  reads the 80 KiB back, so the row moves 160 KiB through the cache, where the
  other rows read the 40 KiB of the input. The packed scheme is slower than the
  two AVX-512 quickselects of the table, and faster than both argselect
  baselines.
- **The two-pass scheme** takes 90.3 % more time than the scheme without
  positions for `u32` and 85.7 % more for `u64`. The first pass is the scheme
  without positions. The second pass reads the whole input again and costs
  1,194 and 2,206 ns, about the cost of the first pass. The second pass as a
  scalar loop costs 5,640 and 5,725 ns, which is 372 % and 160 % more time than
  the vector pass, so the compressing store keeps the second pass affordable.

### What limits the fastest scheme with positions

The count of **all** 512-bit vector instructions limits the carried scheme, not
the count of minimums and maximums. The `u32` row takes 7,850 cycles.

- The row has 5,475 minimums and maximums, as the row without positions has.
  The row spends 1.43 cycles per minimum or maximum, against 0.97 for the row
  without positions, where one per cycle is the port limit.
- Over every 512-bit instruction of the carried row (the 5,475 minimums and
  maximums, the 3,066 compares, the 5,475 blends, the 1,250 adds that build the
  positions, and the 625 loads), the row spends 0.49 cycles per instruction:
  two instructions per cycle.

So the compares into a mask and the blends issue beside the minimums and
maximums and do not wait behind the minimums and maximums. The limit is the
count of wide vector instructions that the core issues in a cycle. Four groups
of survivor registers take 7.6 % more time than one group for `u32` and 4.5 %
less time for `u64`, and the faster count of groups changes between runs. The
count of groups is therefore worth a few percent in either direction, and the
row does not wait on a dependency chain.

A faster scheme needs fewer instructions per value. The block sort is 95 of
the 195 instructions of a block, and exists only so that one merge can join the
block to the survivors. A scheme that joins eight unsorted registers to eight
sorted registers without sorting the block first would remove the block sort,
and with the block sort about half of the cost of the positions.

The program does not measure what limits the two other schemes. The packed row
takes 1.04 cycles per 512-bit instruction against the 0.49 of the carried row,
and writes and reads an extra array of 80 KiB. The second pass of the two-pass
row takes 1,194 ns for `u32`, about 7.6 cycles per register of 16 values. The
first pass has just read the input, so the two compressing stores per register
are a more likely cost than memory. A profile with hardware counters would
settle both questions.

### Choices of the second half

- **The recommendation.** The carried scheme is the fastest scheme with
  positions, and the two-pass scheme is second. The packed scheme is slower
  than the AVX-512 quickselects of x86-simd-sort, which return values only.
- **The carried scheme gathers the answer from the survivors,** not from the
  input. The 8 largest values are always among the 8 x L survivors, so a pass
  over 128 values finds the positions, and the scheme needs no second pass over
  the input. A value and the position of the value stay in paired registers
  throughout, so the two arrays of the answer cannot disagree.
- **The second pass of the two-pass scheme** collects positions of values above
  the threshold first, and fills up with positions of values equal to the
  threshold. Every value above the 8th largest value is one of the 8 largest
  values, so at most 8 such values exist, and the input holds enough values
  equal to the threshold to fill the rest. The count of each buffer guards the
  store into the buffer, so a wrong threshold cannot write past a buffer.
- **The two argselect baselines build the array of positions inside the timed
  call,** because a caller has to build the array first. A row without the fill
  would time a call that no caller can make.
- **The rows of the first half are timed again in the run of the second
  half.** The times of the rows differ by up to 9 % from the first table, which
  is the spread of the machine. The row `two-pass-4-sets` for `u32` measured
  5,006 ns in a run with a busy machine and 2,581 ns in the run of the table,
  so the table is the run that reported no busy machine.
