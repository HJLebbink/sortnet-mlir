# CUDA mappings for sorting many small arrays

All measurements of the study ran on an NVIDIA GeForce GTX 1630. The code is in
`research/cuda/`, and `research/cuda/build.ps1 -Run` rebuilds and times every
row again.

## The question

Which of three mappings should the CUDA lowering generate? A mapping says where
one array lives across the threads of a warp, and how a compare-exchange of the
network moves between the threads. Design decision D11 lists the candidates,
and design decision D12 names the GPU of the measurement.

The three mappings:

- **A** puts one key in every thread, so a warp holds a whole array of 32 keys.
  A layer that reaches across lanes is one shuffle. Above 32 keys, several warps
  hold one array and exchange through shared memory, with one barrier per layer
  that crosses a warp boundary.
- **B** puts several keys in every thread, in registers. The array is a
  rectangle of the registers of a thread by the lanes. A layer inside a thread
  needs no shuffle, and a layer that crosses lanes costs one shuffle for both
  ends of the compare. The compare list is the matrix construction of design
  decision D1.
- **C** puts one array in one block, the keys in shared memory, and one thread
  per compare, with a barrier after every layer. The kernel builds the classic
  bitonic network from the index rules of the network.

The baselines are `DeviceSegmentedSort` of CUB, one segment per array, and a
rank sort in which one thread sorts a whole array alone. The study has no row
for thrust: see "What is not measured".

## The machine and the run

| Item                      | Value                                          |
| ------------------------- | ---------------------------------------------- |
| GPU                       | NVIDIA GeForce GTX 1630                        |
| Compute capability        | 7.5 (Turing)                                   |
| Streaming multiprocessors | 8                                              |
| Memory                    | 4,096 MiB                                      |
| Driver                    | 610.88                                         |
| CUDA toolkit              | 13.4                                           |
| Host compiler             | MSVC 14.51.36231, through `vcvars64.bat`       |
| Target flags              | `-arch=compute_75 -code=sm_75 -O3 -std=c++17`  |

- **A quiet GPU.** `build.ps1` prints
  `nvidia-smi --query-gpu=utilization.gpu,memory.used` before every run. Of the
  38 readings, 31 show 0 % load, three show 1 %, two show 2 %, and two show 0 %
  with 1,096 MiB used. The desktop held the used memory, and no other program
  used the card.
- **The check.** The run checks every kernel before the timing. The check sorts
  1,000 arrays of random, all-equal, sorted and reversed keys, and compares the
  result with `std::sort` on the host, key by key. The run reports a kernel
  that fails and does not time the kernel.
- **The timing.** The timing uses CUDA events around each launch, in 3 batches
  of 20 launches, and keeps the shortest launch. The first 5 launches of a batch
  warm the GPU up and count for nothing. The keys are already on the device, and
  the two buffers fit in 128 MiB each.
- **No refill.** The run does not refill the input between the repetitions. Every
  kernel of the study does equal work for all keys, so a refill would measure
  the copy.
- **The spread.** The largest difference between two batches of any row is
  7.8 %, which is under the 10 % limit for a new run.

## u32 keys

The columns of the tables:

| Column | Meaning |
| --- | --- |
| Arrays per second | The count of arrays of the run, divided by the launch time |
| Ns per key | The launch time divided by the keys of the run |
| Time per key against CUB | The time per key of the row against the CUB row of the table |
| Regs, Shared | The registers and the bytes of shared memory, from `--resource-usage`, kept in `<name>.build.log` and read back at run time with `cudaFuncGetAttributes` |

A block has 256 threads, except in mapping C, where a block has as many threads
as the array has keys, up to 256. The count of arrays of a table is the size of
the run: the largest whole number of blocks whose keys fit in 128 MiB.

### 16 keys, 2,097,152 arrays

| Mapping and config          | Arrays per second | Ns per key | Time per key against CUB | Regs | Shared |
| --------------------------- | ----------------: | ---------: | -----------------------: | ---: | -----: |
| B, 2 keys per thread        |       117,404,000 |     0.5323 |             187.4 % more |   23 |      0 |
| B, 4 keys per thread        |       299,778,000 |     0.2085 |              12.6 % more |   22 |      0 |
| B, 8 keys per thread        |       641,202,000 | **0.0975** |              47.4 % less |   38 |      0 |
| B, 16 keys per thread       |       275,196,000 |     0.2271 |              22.6 % more |   28 |      0 |
| B, one thread per array     |       275,839,000 |     0.2266 |              22.4 % more |   64 |      0 |
| A, one key per thread       |        69,816,000 |     0.8952 |             383.4 % more |   25 |      0 |
| CUB segmented sort          |       337,475,000 |     0.1852 |                 baseline |  n/a |      0 |

### 32 keys, 1,048,576 arrays

| Mapping and config          | Arrays per second | Ns per key | Time per key against CUB | Regs | Shared |
| --------------------------- | ----------------: | ---------: | -----------------------: | ---: | -----: |
| B, 2 keys per thread        |        18,296,000 |     1.7080 |              46.0 % more |   23 |      0 |
| B, 4 keys per thread        |        43,675,000 |     0.7155 |              38.8 % less |   29 |      0 |
| B, 8 keys per thread        |       114,625,000 |     0.2726 |              76.7 % less |   38 |      0 |
| B, 16 keys per thread       |       194,751,000 | **0.1605** |              86.3 % less |   64 |      0 |
| B, one thread per array     |        93,568,000 |     0.3340 |              71.5 % less |   72 |      0 |
| A, one key per thread       |        11,540,000 |     2.7081 |             131.5 % more |   15 |      0 |
| CUB segmented sort          |        26,712,000 |     1.1699 |                 baseline |  n/a |      0 |

### 64 keys, 524,288 arrays

| Mapping and config              | Arrays per second | Ns per key | Time per key against CUB | Regs | Shared |
| ------------------------------- | ----------------: | ---------: | -----------------------: | ---: | -----: |
| B, 2 keys per thread            |         2,964,000 |     5.2710 |             798.3 % more |   18 |      0 |
| B, 4 keys per thread            |         6,609,000 |     2.3641 |             302.9 % more |   29 |      0 |
| B, 8 keys per thread            |        15,864,000 |     0.9849 |              67.8 % more |   38 |      0 |
| B, 16 keys per thread           |        42,556,000 | **0.3672** |              37.4 % less |   64 |      0 |
| A, one key per thread           |         1,226,000 |    12.7445 |             2,071 % more |   20 |   2048 |
| C, bitonic, one block per array |        34,572,000 |     0.4520 |              23.0 % less |   12 |    256 |
| CUB segmented sort              |        26,627,000 |     0.5868 |                 baseline |  n/a |      0 |

### 128 keys, 262,144 arrays

| Mapping and config              | Arrays per second | Ns per key | Time per key against CUB | Regs | Shared |
| ------------------------------- | ----------------: | ---------: | -----------------------: | ---: | -----: |
| B, 4 keys per thread            |         1,096,000 |     7.1263 |             2,070 % more |   26 |      0 |
| B, 8 keys per thread            |         2,486,000 |     3.1432 |             857.1 % more |   38 |      0 |
| B, 16 keys per thread           |         6,079,000 |     1.2852 |             291.4 % more |   64 |      0 |
| A, one key per thread           |           251,000 |    31.1828 |             9,395 % more |   20 |   2048 |
| C, bitonic, one block per array |        15,723,000 | **0.4969** |              51.3 % more |   12 |    512 |
| CUB segmented sort              |        23,787,000 |     0.3284 |                 baseline |  n/a |      0 |

### 256 keys, 131,072 arrays

| Mapping and config              | Arrays per second | Ns per key | Time per key against CUB | Regs | Shared |
| ------------------------------- | ----------------: | ---------: | -----------------------: | ---: | -----: |
| B, 8 keys per thread            |           434,000 |     9.0058 |             3,765 % more |   38 |      0 |
| B, 16 keys per thread           |           996,000 |     3.9223 |             1,583 % more |   64 |      0 |
| A, one key per thread           |            52,000 |    74.4901 |            31,870 % more |   20 |   2048 |
| C, bitonic, one block per array |         6,852,000 | **0.5701** |             144.7 % more |   12 |   1024 |
| CUB segmented sort              |        16,762,000 |     0.2330 |                 baseline |  n/a |      0 |

Mapping C at 512 keys lies outside the measured range of the other mappings and
shows the trend: 3,005,000 arrays per second, 0.6499 ns per key, 12 registers
and 2,048 bytes of shared memory. Mapping C takes 14.0 % more time per key at
512 keys than at 256 keys, and no other mapping reaches 512 keys.

## u64 keys, 64 keys per array, 262,144 arrays

The study measures one size with 64-bit keys: 64 keys, the first size where the
two key widths differ in register pressure.

| Mapping and config              | Arrays per second | Ns per key | Time per key against CUB | Regs | Shared |
| ------------------------------- | ----------------: | ---------: | -----------------------: | ---: | -----: |
| B, 2 keys per thread            |         2,067,000 |     7.5587 |             1,416 % more |   20 |      0 |
| A, one key per thread           |         1,216,000 |    12.8537 |             2,478 % more |   22 |   4096 |
| C, bitonic, one block per array |        21,336,000 |     0.7323 |              46.9 % more |   16 |    512 |
| CUB segmented sort              |        31,342,000 | **0.4985** |                 baseline |  n/a |      0 |

The study builds no 64-bit form of the two fastest kernels of 64 keys with
32-bit keys, so the u64 table has fewer rows. A 64-bit form needs a change to
the trial table in `build.ps1`, not to the kernels. CUB is faster with 64-bit
keys than with 32-bit keys, because 128 MiB holds half as many 64-bit keys, and
the cost of CUB is closer to a cost per item than to a cost per byte.

## The fastest mapping at each size

| Keys | Fastest of the three mappings | Fastest row, CUB included | Time per key of the fastest mapping against CUB |
| ---- | ----------------------------- | ------------------------- | ----------------------------------------------- |
| 16   | B, 8 keys per thread          | B, 8 keys per thread      | 47.4 % less                                     |
| 32   | B, 16 keys per thread         | B, 16 keys per thread     | 86.3 % less                                     |
| 64   | B, 16 keys per thread         | B, 16 keys per thread     | 37.4 % less                                     |
| 128  | C, bitonic                    | CUB                       | 51.3 % more                                     |
| 256  | C, bitonic                    | CUB                       | 144.7 % more                                    |

- **Among the three mappings,** the fastest mapping changes from B to C between
  64 and 128 keys.
- **Against CUB,** the hand-written kernel is faster up to 64 keys and slower
  from 128 keys.
- **Mapping A** is the slowest mapping at every size. Mapping A takes 818 %
  more time per key than the fastest of the three mappings at 16 keys, and
  12,966 % more at 256 keys.
- **Within mapping B** the best count of keys per thread changes with the
  size. At 16 keys, 8 keys per thread takes 57.1 % less time than 16 keys per
  thread. From 32 keys up, 16 keys per thread is the fastest count.
- **One thread per array,** with no shuffle, is slower than the network in
  registers of several threads: the network takes 57.0 % less time at 16 keys
  and 51.9 % less time at 32 keys.

## Why

**Mapping B wins by the count of actions of a warp per array.** The compare
list is equal for every array of a warp. The work of one warp for one array is
therefore the compare-exchange count divided by the arrays in the warp, and a
warp holds 32 arrays divided by the lanes of one array.

- At 16 keys, 8 keys per thread, the matrix construction of the 8-key network
  over 2 lanes costs 70 compare-exchanges, and 16 arrays share the 70
  compare-exchanges: 4.4 warp actions per array.
- At 32 keys, 16 keys per thread, the network costs 202 compare-exchanges for
  16 arrays, 12.6 warp actions per array, and the kernel still runs at 0.16 ns
  per key.
- Mapping A at 32 keys pays all 185 compare-exchanges of the 32-key network
  once per array, because one warp holds one array: 185 warp actions per
  array, and 1,587 % more time per key.

A layer inside a thread needs no shuffle, and a layer that crosses lanes costs
one shuffle for both ends of the compare, so neither the keys nor the
comparison ever leave a register.

**Mapping A loses for two reasons.** Above 32 keys the arrays of mapping A span
several warps. Every layer that crosses a warp boundary writes the keys to
shared memory, waits at a barrier, and reads the keys back. Every thread also
walks the network as a list in memory. A thread holds one key in registers, so
the compare list, not the registers, decides the shape of the loop. At 64 keys
mapping A costs 12.7 ns per key against the 0.37 ns of mapping B.

**Mapping C wins above 64 keys by parallel compares.** The bitonic network has
1,792 compare-exchanges at 128 keys, but 64 threads each do one compare per
step, and the kernel has one barrier per step and not per compare. The block
has as many threads as the array has keys, so the other 64 threads of a step
only reach the barrier. Mapping C needs 12 registers and 512 bytes of shared
memory, so 8 blocks of 128 threads fit on a multiprocessor, which is the full
1,024 threads of Turing. Mapping B at 128 keys runs a serial chain of 1,640
compare-exchanges inside one thread, and more threads cannot hide a serial
chain of compares.

**Occupancy does not limit the fastest rows.** Every fastest row reports 4
blocks of 256 threads per multiprocessor, which is the full 1,024 threads. The
64 registers per thread of the rows with 16 keys per thread allow exactly 4
blocks. Only the rank sort with one thread per array at 32 keys has fewer
blocks, 3. The place of the keys during the network decides the speed. The rows
that keep the keys in registers are the fastest rows. The mapping that walks
the compare list from memory with one key per thread is the slowest row at
every size above 32 keys.

## What carries to Blackwell, and what needs a new measurement

Three results carry, because the results follow from the shape of the work and
not from the chip:

- **The layout rule.** Position `register * lanes + lane` makes a network of
  the matrix construction run in one thread per array, on every architecture.
- **The two rules of a lowering.** One shuffle per compare-exchange that
  crosses lanes, covering both ends, and one barrier per layer that crosses a
  warp boundary.
- **The ranking of the mappings at the measured sizes,** and the reason: fewer
  lanes per array and more keys per thread, until the registers are full. The
  reason counts warp actions, which no newer chip removes.

Six things need a new measurement:

- **Every nanosecond number of the study.** The GTX 1630 has 8
  multiprocessors, and a number from 8 multiprocessors says little about a
  chip with ten times as many.
- **The register budget.** The fastest row fits 4 blocks per multiprocessor at
  64 registers. Blackwell has another register file size per multiprocessor
  and another maximum block shape, so the size where 16 keys per thread stops
  paying can move.
- **The shuffle.** `__shfl_xor_sync` exists on Blackwell. The cost of a shuffle
  against a compare may differ, and the measurement depends on that cost.
- **Shared memory and barriers.** Blackwell has more shared memory per
  multiprocessor, and a barrier may cost less. Mapping C pays for both, so the
  crossover at 128 keys is the first number to measure.
- **The CUB rows.** CUB chooses kernels by architecture, so the segmented sort
  of CUB on Blackwell is another program. The hand-written rows can be timed
  again unchanged, and the column "Time per key against CUB" needs a new
  baseline run.
- **New instructions.** The study uses no `redux.sync`, no asynchronous copy
  and no bulk tensor copy. Each of the three would replace a part of the
  hand-written work of mapping C.

## What is not measured

- **The odd-even merge of mapping C.** The study times the bitonic network. The
  odd-even merge kernel of the study leaves an array unsorted, also with one
  thread, so the loop bounds of the kernel are wrong, and the study does not
  time a wrong kernel. `cargo xtask network batcher --left L --right R`
  generates the merge network, and the block kernel can take the generated
  list. The two networks cost about equal at the measured sizes, so the missing
  row is unlikely to change the fastest mapping.
- **The thrust baseline.** A thrust sort needs the keys and the segment ids
  sorted together, and the harness hands a trial one buffer to sort. The
  segmented sort of CUB is the faster of the two library sorts and is the
  baseline of the tables.
- **The 64-bit rows above 64 keys, and mapping B at 16 and 32 keys per thread
  with 64-bit keys.** Each row is one line in the trial table.
- **Counter-level reasons.** The study ran no profiler, so the section "Why"
  counts warp actions from the compare lists and not from measured instruction
  counts.

## How to reproduce

```
powershell -File research\cuda\build.ps1              # generate and build every trial
powershell -File research\cuda\build.ps1 -Run          # build and time every trial
powershell -File research\cuda\build.ps1 -Run -Only 32 # one group of rows
```

- `build.ps1` finds nvcc under `CUDA_PATH` or in the newest `CUDA\v*` folder,
  and finds the MSVC host compiler through `vswhere` and `vcvars64.bat`, as
  `tools/mlir/env.ps1` does.
- `build.ps1` writes the compare lists to `networks.gen.cuh` and the rows to
  `rows.csv`, both under `target\research-cuda-1` of the repository, and the
  ptxas text of each build to `<name>.build.log`.
- The compare lists come from `data/sort-016.txt` and `data/sort-032.txt`, and
  for every other size from
  `cargo xtask network matrix data/sort-0NN.txt --lanes L`, which is the matrix
  construction of design decision D1.
- A trial program takes `--seed=<n>`. A run without `--seed` uses a fixed seed,
  so the rows of one table stay comparable.
