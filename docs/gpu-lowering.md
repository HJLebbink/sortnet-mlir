# The GPU lowering: how `--sortnet-to-gpu` maps one array to a warp

The document describes the GPU pass `--sortnet-to-gpu`: how one array of keys
sits across threads and registers, what the pass reads, what the pass writes,
and what the pass leaves out. Three other texts hold the background:

- `docs/research-cuda.md` holds the measurement that picked the layout.
- `docs/research-cuda-route.md` holds the toolchain route of the kernel.
- Design decisions D11 and D12 of `docs/design.md` hold the two GPU choices.

All measurements of the document ran on an NVIDIA GeForce GTX 1630.

## The layout

Design decision D11 picked mapping B, several keys per thread, for arrays up to
64 keys. At 32 keys the fastest layout is 16 keys per thread: 194,751,000
arrays per second, which is 86 % less time per array than the segmented sort of
CUB in one run. The layout is the matrix construction of design decision D1,
which `cargo xtask network matrix data/sort-016.txt --lanes 2` builds for 32
keys:

- Several threads of one warp hold one array. The threads are the lanes of the
  matrix.
- Each thread holds the keys of the thread in registers, one `i32` or `i64`
  per key. A thread holds 16 keys from 32 keys up, and half the array below 32
  keys, which is 8 keys at 16 keys. The threads of an array are neighbors in
  the warp, so thread `a * lanes + lane` holds lane `lane` of array `a`.
- Position `r * lanes + lane` of the array is register `r` of thread `lane`.
- One warp of 32 threads holds `32 / lanes` arrays, and a key never leaves the
  register of the key.

The pass takes the geometry from the array size and stores no number per case:

- The size of the vector gives the count of keys.
- `min(keys / 2, 16)` gives the keys of one thread.
- The quotient of the two gives the threads of one array.
- The bits of the lane number give the count of predicates that a layer needs.

An array of 16 keys therefore runs 8 keys on 2 threads, 32 keys runs 16 keys on
2 threads, and 64 keys runs 16 keys on 4 threads.

The threads of an array are neighbors in the warp, so the partner of lane `l`
is always `l ^ (a ^ b)` for a compare of the lanes `a` and `b`. One
`gpu.shuffle xor` serves both ends of a compare that crosses
lanes. A compare whose two positions lie in one lane uses two registers of one
thread and needs no shuffle. Of the 14 layers of the 32-key network, 9 layers
hold only such compares: every thread runs one layer of `data/sort-016.txt` on
the keys of the thread, and the columns cost only the compares.

A lane number of more than one bit needs more than one predicate. An array of
64 keys spans four threads, whose lane numbers have two bits. A layer that ends
on the split by 2 picks the register with two selects: a select by the high bit
of the lane number, below a select by the low bit.

## What the pass reads

The pass runs on a module and takes exactly one `sortnet.apply` from the
module, in the form that the generator writes for a batch sort:

```mlir
func.func @sortnet_sort_u32_32_asc(%first: memref<32xi32>, %count: index) {
  %input = vector.load %values[%offset] : memref<?xi32>, vector<32xi32>
  %sorted = sortnet.apply %input {network = #network32, order = ascending,
                                  signedness = unsigned} : vector<32xi32>
  vector.store %sorted, %values[%offset] : memref<?xi32>, vector<32xi32>
}
```

The op is the whole specification: the network, the order, the signedness and
the vector type say what to sort, and nothing else of the function survives.
The pass replaces the function with the kernel and gives the kernel the name
of the function, because the caller of a GPU sort calls a kernel and not a host
function. For an input that the pass does not support, the pass reports an
error that names the broken rule. The section "What stays out" lists the rules.

## What the pass writes

One `gpu.module` with one kernel:

```mlir
gpu.module @sortnet_gpu {
  gpu.func @sortnet_sort_u32_32_asc(%keys: memref<?xi32>, %arrays: i32) kernel {
    ...
    gpu.return
  }
}
```

The kernel sorts many arrays in one launch, in place. For 32 keys on 2 threads:

1. Thread `blockIdx.x * blockDim.x + threadIdx.x` takes array number
   `thread / 2` and lane number `thread % 2`. A thread whose array number is
   past `%arrays` does nothing, which is safe because the kernel holds no
   barrier.
2. The kernel loads register `r` from `array * 32 + r * 2 + lane`, and stores
   the register back to that address at the end. Two neighboring threads read
   two neighboring words.
3. The pass emits every layer of the network in network order, one block of
   ops per compare. The lane pick of a register follows the last compare that
   writes the register. Every value gets a name location: `layer7_r3_send`,
   `layer7_r3_partner`, `layer7_r3_min`, `layer7_r3_max`, `layer7_r3`. The IR
   then reads as the CPU IR does, with a register number added to each name.

For register `r` of layer `L` the pass asks the plan for the partner of
position `2r` and of position `2r + 1`, and writes what each of the two threads
still has to do:

- **A partner in the thread:** a minimum and a maximum of two registers of the
  thread.
- **A partner in the other thread:** the other thread sends the key with one
  `gpu.shuffle xor` by 1, then each of the two threads takes one end of the
  pair. Where the two threads treat one register differently, an
  `arith.select` on the lane number picks the difference. Where the two
  threads treat the register alike, the pass writes no select.
- **No partner:** the register keeps the value, and the layer emits nothing for
  the register.

All 32 threads of a warp run one instruction stream. A thread therefore also
runs the compares of the other arrays in the warp and discards the results.
The discarded work is the cost of SIMT. The hand-written kernel of
`research/cuda/kernels.cuh` pays the cost too, so the two kernels are
comparable.

## What the pass shares with the CPU path, and what changes

Shared unchanged, as `docs/research-cuda-route.md` found:

- The network attribute: `getLayerCount`, `getLayer`, and the verifier that
  ties the network to the vector width.
- `planner::planWholeLayer`, the layer expansion of design decision D5.
  `planWholeLayer` returns the partner of every position and which end of each
  pair keeps the minimum. The GPU pass reads the two tables that the
  whole-vector CPU path reads.
- `facets::Direction` and `facets::ElementKind`, so the choice between a signed
  and an unsigned minimum still lives in one place.
- The name locations per layer.

Changed:

- The vector type goes away. The key of a lane is one `i32`, so `arith.minui`,
  `arith.maxui` and `arith.select` all take scalars.
- The `vector.shuffle` of the partner becomes one `gpu.shuffle xor` of a
  scalar. The `avx512-permute` and `avx512-hide-mask` workarounds do not apply:
  no lane holds a vector, and a select on a predicate is not a mask register.
- The select mask of the CPU lowering is a constant vector. On the GPU the
  lane number makes the decision, because the two positions of a crossing pair
  always fall one to each thread.

## The launch

The kernel body names no block size: the kernel reads `blockDim.x`, so one
kernel runs at every block size that is a multiple of the threads of one array.
At another block size a block starts inside an array, and `gpu.shuffle xor`
then pairs threads of two arrays. The array count comes in as an `i32`
argument, and the host launches `ceil(arrays * 2 / blockSize)` blocks. The
kernel counts the position of a key as a signed 32-bit number, so one launch
sorts at most 2^31 keys. The trials use 256 threads, which is 128 arrays per
block and 16 arrays per warp, the geometry of `research/cuda/map_b.cu`. The
host loads the cubin with the CUDA driver API, as `research/cuda/route/host.cpp`
does, so no nvcc takes part in building the kernel.

## The measured speed of the 32-key kernel

`research/cuda/gpu1/gpu1.sh` lowers the case, walks the route of
`docs/research-cuda-route.md`, and runs the kernel through the harness of
`research/cuda/common.cuh`, which the mapping trials of `docs/research-cuda.md`
also use. The `--compare` flag of the script builds and times the hand-written
kernel of the network in one run with the generated kernel, so the two rows of
a pair come from one process on one GPU.

Each number is the shortest launch of 3 batches of 20 launches, on 1,048,576
arrays of 32 `u32` keys. The first 5 launches of a batch warm the GPU up and
count for nothing. The table holds the best of four runs of the script for each
kernel:

| Kernel | Arrays per second | Registers | SASS instructions | Shuffles |
| --- | --- | --- | --- | --- |
| The pass, `gpu1.cubin` | 194,910,717 | 48 | 472 | 80 |
| `research/cuda/map_b.cu`, `net_32_k16` | 194,754,328 | 64 | 4,080 | 240 |

- **Speed.** The two kernels run at one speed. The mean of the four paired runs
  is 194,730,418 arrays per second for the generated kernel and 194,536,050 for
  the hand-written kernel, a difference of 0.1 %. Inside a pair the two rows
  never differ by more than 0.4 %, which is less than the spread between the
  batches of one row.
- **Registers.** `ptxas` reports no spill and no barrier for the generated
  kernel. The 48 registers of the generated kernel against the 64 registers of
  the hand-written kernel is the only difference that repeats in every run.
- **Correctness.** The four input patterns of the harness (random, all-equal,
  sorted, reversed) each match `std::sort` over 1,000,000 arrays.

The hand-written kernel has 3,608 more instructions, because of the shape of
the hand-written compare. `ce_key` runs one compare per end of a pair, so a
pair that crosses lanes pays two shuffles and four min-max ops, and the second
shuffle repeats the first. The pass asks `planWholeLayer` which ends of a pair
agree, and writes one minimum and one maximum for both ends. The GPU spends the
time on the loads and the stores and not on the compares, so 3,608 fewer
instructions buy no speed at 32 keys.

## Every case of the pass, measured

`gpu1.sh --all --compare` runs the route and the harness over every case that
the pass supports. Beside each case the script builds the hand-written mapping B
kernel of the shape, where `research/cuda/build.ps1` holds one. `net.cuh`
compares two keys with `<` and always moves the smaller key to the lower
position, and `map_b.cu` instantiates only the unsigned widths. A signed or a
descending case therefore has no hand-written kernel, and the run says so. Each
pair of rows comes from one process, and each of the four input patterns
matches `std::sort` over 1,000,000 arrays.

The two rate columns are arrays per second. The column "Time of the pass" says
how much time per array the pass takes against the hand-written kernel.

| Case | Keys per thread | The pass | Hand-written | Time of the pass | Registers |
| --- | --- | --- | --- | --- | --- |
| `u32` 16, ascending | 8 on 2 threads | 640,882,465 | 641,591,448 | 0.1 % more | 30 |
| `i32` 16, ascending | 8 on 2 threads | 640,844,864 | none | | 30 |
| `u32` 16, descending | 8 on 2 threads | 640,838,597 | none | | 30 |
| `i32` 16, descending | 8 on 2 threads | 640,807,267 | none | | 30 |
| `u32` 32, ascending | 16 on 2 threads | 194,910,717 | 194,754,328 | 0.1 % less | 48 |
| `i32` 32, ascending | 16 on 2 threads | 194,822,645 | none | | 48 |
| `u32` 32, descending | 16 on 2 threads | 193,802,897 | none | | 48 |
| `i32` 32, descending | 16 on 2 threads | 194,735,810 | none | | 48 |
| `u32` 64, ascending | 16 on 4 threads | 104,492,462 | 42,575,971 | 59.3 % less | 50 |
| `i32` 64, ascending | 16 on 4 threads | 104,579,836 | none | | 50 |
| `u32` 64, descending | 16 on 4 threads | 104,478,469 | none | | 50 |
| `i32` 64, descending | 16 on 4 threads | 104,458,485 | none | | 50 |
| `u64` 64, ascending | 16 on 4 threads | 40,596,258 | 24,359,493 | 40.0 % less | 64 |
| `i64` 64, ascending | 16 on 4 threads | 40,597,867 | none | | 64 |
| `u64` 64, descending | 16 on 4 threads | 40,611,553 | none | | 64 |
| `i64` 64, descending | 16 on 4 threads | 40,596,056 | none | | 64 |

- **Registers.** The `Registers` column is the count that `ptxas` reports for
  the generated kernel, and no generated kernel spills a register. Every case
  runs four blocks of 256 threads per SM, the most that the register file of
  the GPU allows for a thread that holds sixteen keys.
- **`u32` at 16 and 32 keys.** The pass and the hand-written kernel differ by
  0.1 %.
- **`u32` at 64 keys.** The pass takes 59.3 % less time. The hand-written
  kernel pays two shuffles and four min-max ops for a compare that crosses
  lanes, and the pass pays one shuffle and one pair of min-max ops.
- **`u64` at 64 keys.** The pass takes 40.0 % less time. The generated kernel
  has fewer instructions than the hand-written kernel (4,632 against 13,960)
  and fewer shuffles (608 against 1,056), because a 64-bit shuffle is two
  32-bit `shfl.sync` instructions and the pass writes one minimum and one
  maximum per crossing pair. The instruction counts do not explain the speed
  of the 64-bit kernel. The registers do, as the next section shows.

## Where the registers of the 64-bit kernel go

A thread of the 64-bit kernel holds sixteen keys, which is 32 registers of 32
bits. Each register stays alive until the layer that compares the register has
read the register. The registers that one thread keeps alive decide how many
blocks of 256 threads an SM runs at once, and the count of blocks decides how
much of the load latency the machine hides.

`lowerLayer` writes the lane pick of one register right after the last compare
that writes the register. The pick turns the several values that a layer wrote
for a register into the single value that the next layer reads, so the keys of
the last compare die at the pick.

The other place for the picks is the end of the layer. Picks at the end of the
layer keep every minimum and maximum of the layer alive until the last op of
the layer. The widest layer then holds the 32 registers of keys and 32 more
registers of the values built from the keys. Measured on the route of
`gpu1.sh`:

| Place of the picks | Registers | Blocks of 256 threads per SM | Arrays per second |
| --- | --- | --- | --- |
| After the last compare of the register | 64 | 4 | 40,596,258 |
| At the end of the layer | 131 | 1 | 16,062,462 |

`cuobjdump -sass` shows that the two kernels do equal work: 2,484 `SEL`,
1,460 `ISETP` for the compares, 608 `SHFL.BFLY`, 32 `LD.E.SYS` and 32
`ST.E.SYS` in each kernel. The picks at the end of the layer cost 95
instructions more (63 `LOP3.LUT`, 16 `ISETP.NE` and 16 `P2R`). The widest point
of the kernel with late picks reaches register `R128`, and the widest point of
the kernel with early picks reaches `R61`. The hand-written `net_64_k16`
reaches `R69` and costs 72 registers, because `ce_key` writes each end of a
pair straight back into the key array of the thread, which gives an equally
short live range.

`ptxas --maxrregcount` shows what the registers are worth and what a cap costs.
The table holds the PTX of the 131-register kernel, assembled at a cap: the
blocks per SM that the driver reports, and the shortest of 20 launches over
262,144 arrays.

| Registers | 131 | 104 | 96 | 88 | 84 | 80 | 72 | 64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Spill bytes | 0 | 56 | 88 | 152 | 192 | 216 | 320 | 400 |
| Blocks per SM | 1 | 2 | 2 | 2 | 2 | 3 | 3 | 4 |
| Milliseconds | 16.30 | 10.87 | 11.29 | 12.56 | 13.62 | 11.81 | 15.80 | 25.63 |

Two blocks already run level with the hand-written kernel, which takes
10.79 ms for the launch. A cap is the wrong way to get the blocks, because the
kernel reads and writes a spilled register inside every layer: the capped build
at 64 registers is slower than the uncapped build at 131 registers. Shorter
live ranges reach four blocks and cost no instruction.

## What the 64-bit kernel spends outside the pass

Two costs of the 64-bit kernel come from the tools beside the pass.

**The 64-bit minimum and maximum.** `arith.minui` and `arith.maxui` of a 64-bit
key reach PTX as `min.u64` and `max.u64`, and `ptxas` expands the pair into
four `ISETP` and two `SEL`. The hand-written kernel spends two `ISETP` and two
`IMNMX.U32` on the pair, because `nvcc` splits the 64-bit minimum into halves
before PTX, where `min.u32` and `max.u32` each have an instruction. The four
extra instructions cost no measurable time at the occupancy of the kernel, so
the kernel keeps the plain minimum and maximum of the key type, which
`facets::ElementKind` names.

**The alignment of a 64-bit key.** The batch arrives as a `memref<?xi64>`, and
the module that `mlir-translate` gets names no data layout. LLVM therefore
takes the alignment of a 64-bit integer as four bytes, and `ptxas` reads and
writes every key as two 32-bit halves: 32 `LD.E.SYS` and 32 `ST.E.SYS` for
sixteen keys each way.

- The `llvm.load` that the conversion writes carries no alignment, so the pass
  cannot set the alignment.
- `llvm.data_layout` on the `gpu.module` of the pass changes nothing, because
  the unwrap step of `gpu1.sh` writes a fresh plain module with no attributes.
- Naming eight-byte alignment in the `.ll` file of one case gives 16
  `LD.E.64.SYS` and 16 `ST.E.64.SYS`, and the launch takes 5,684,896 ns against
  6,490,048 ns, which is 12.4 % less time.

The alignment is therefore a rule for the route of
`docs/research-cuda-route.md`, which makes the module for `mlir-translate`,
and not for the pass.

## What stays out

The pass supports both orders and both signednesses of an integer key:
`planWholeLayer` names which end of a pair keeps the minimum, and
`facets::ElementKind` picks `arith.minui` and `arith.maxui` or `arith.minsi`
and `arith.maxsi`, the two pairs of ops that the CPU paths use.

The pass rejects every other input, with the rule in the message:

- **Any array size but 16, 32 or 64 keys.** The trials of
  `docs/research-cuda.md` timed the fastest mapping for the three sizes. Below
  16 keys no thread would hold the eight keys that shape the layout. Above 64
  keys one warp of 16-key threads would not hold the array. Sizes above 64 keys
  belong to mapping C of design decision D11: shared memory, and a barrier per
  layer that crosses a warp.
- **A float key.** A float sorts in the order of Rust's `total_cmp`, which
  needs the bit mapping of design decision D3, and the kernel path has no such
  mapping.
- **A key of 16 or 8 bits.** A warp shuffle carries no key of fewer than 32
  bits, so a narrow key waits for a rule on how the keys of two lanes share
  one shuffle.
- **A 64-bit key at any size but 64 keys,** the only 64-bit size that the
  trials timed.
- **A carried vector** (design decision D18). A payload would need a second
  `gpu.shuffle xor` per crossing layer.
- **A selection network** (design decisions D24 and D26), and any `upper_only`
  or `lower_only` list. The lists save instructions on a CPU register, where
  one position of a pair can stay unwritten at no cost.
- **More than one `sortnet.apply` per module,** because one pass run writes one
  kernel.
