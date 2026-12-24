# The route from MLIR to a kernel that runs on a GPU

The study shows that the toolchain of the project takes MLIR GPU code to a
kernel that runs. The study measures no speed. The files are in
`research/cuda/route/`, and `route.sh` runs every step and prints the result.

The hardware is an NVIDIA GeForce GTX 1630 (compute capability 7.5) on Windows.
The study maps one key to each lane of one warp (design decision D11) and tests
on the GTX 1630 (design decision D12). `docs/gpu-lowering.md` describes the
pass `--sortnet-to-gpu`, which uses the route.

## What runs

```
research/cuda/route/route.sh all
```

Both kernels build, load, run, and match the CPU on 1,000 random arrays of 32
`u32` values.

| Kernel | Source | Content | Result |
| ------ | ------ | ------- | ------ |
| `ceswap` | `warp-ceswap.mlir` | one compare-exchange layer, `gpu.shuffle xor` by 1 | 0 wrong values |
| `net32` | `warp-net32.mlir` | the 14 layers of `data/sort-032.txt`, `gpu.shuffle idx` by the partner of the layer | 0 wrong values |

`host.cpp` loads the cubin with the CUDA driver API (`cuModuleLoadData`,
`cuModuleGetFunction`, `cuLaunchKernel`), so neither nvcc nor the CUDA runtime
takes part. `host.cpp` draws the input from one seeded generator and prints the
seed. `host.cpp` checks the GPU output in two ways: against `std::sort`, and
against a CPU model of the partner table. The second check catches a wrong
table that a correct-looking GPU run would hide. The output of two passing
runs:

```
kernel ceswap on NVIDIA GeForce GTX 1630 (sm_75): 1000 arrays of 32 u32,
  seed 12345, 0 wrong values, 0 model mismatches
kernel net32 on NVIDIA GeForce GTX 1630 (sm_75): 1000 arrays of 32 u32,
  seed 12345, 0 wrong values, 0 model mismatches
```

Three more runs pass: 4,000 arrays at seed 999331, 200 arrays at seed 7, and
the compare-exchange kernel at 5,000 arrays and seed 424242. The sources build
with LLVM 23.1.6 and with LLVM 23.1.3, and both releases give equal SASS.

## The commands, one by one

```
mlir-opt warp-net32.mlir --convert-gpu-to-nvvm       # net32-nvvm.mlir
                                                     # then the unwrap step
mlir-translate net32-flat.mlir --mlir-to-llvmir -o net32.ll
llc -O3 -mtriple=nvptx64-nvidia-cuda -mcpu=sm_75 net32.ll -o net32.ptx
ptxas -arch=sm_75 -O3 net32.ptx -o net32.cubin
cl /O2 /std:c++17 host.cpp /link cuda.lib
host.exe net32.cubin net32 net32 1000 12345
cuobjdump -sass net32.cubin
```

`llc --version` lists `nvptx64` among the registered targets of the LLVM build,
so the PTX step needs no tool beyond the toolchain of the project.
`--convert-gpu-to-nvvm` is the name of the conversion pass. `mlir-opt --help`
names two more entries with `nvvm` in the name: the pass
`--convert-nvvm-to-llvm` and the bundle `--gpu-lower-to-nvvm-pipeline`.

Each `memref<?xi32>` argument of the kernel arrives as five kernel parameters:
the base pointer, the aligned pointer, the offset, the size and the stride. The
PTX of `net32` has 18 `.param` slots: three memrefs of five fields, and three
other parameters. The host passes the fields one by one.

## Pitfalls, and the answer to each pitfall

1. **`mlir-translate` skips the kernel without a message.** On the output of
   `--convert-gpu-to-nvvm`, where the kernel sits in a `gpu.module`,
   `--mlir-to-llvmir` reports success and writes an LLVM module that holds no
   function. A hand-written `llvm.func` at module scope translates correctly,
   so the `gpu.module` wrapper is the cause. `route.sh` drops the two wrapper
   lines by counting braces and prints the kernel inside a plain `module`. The
   alternative inside MLIR is `--gpu-module-to-binary`, which runs the NVPTX
   back end of MLIR and hides the PTX and the `ptxas` call. The study keeps the
   PTX and the `ptxas` call as an outside check.
2. **`--no-implicit-module` crashes `mlir-opt`.** Parsing a file whose top
   operation is `gpu.module` ends in an access violation (0xC0000005) and not
   in an error message. The LLVM build has no assertions, so no check stops the
   misuse.
3. **`gpu.shuffle` needs a scalar.** A `gpu.shuffle` of a `vector<32xi32>`
   becomes an `nvvm.shfl.sync` of the vector type, and the verifier rejects the
   op: `operand #1 must be 32-bit signless integer or 32-bit float, but got
   'vector<32xi32>'`. A layer on the GPU is one scalar per lane, not a vector
   op.
4. **`mlir-opt` has no warp distribution.** `mlir-opt --help` names no pass
   with `warp` in the name. `gpu.warp_execute_on_lane_0`, which spreads a
   vector over the lanes of a warp and keeps vector types, therefore has no
   lowering.
5. **A constant array inside `gpu.module` does not parse.**
   `llvm.mlir.global private constant @table(dense<[...]> : !llvm.array<4 x i32>)`
   gives `elements literal must be a shaped type`. The kernel therefore reads
   the partner table from a kernel argument, which the host uploads once.
6. **The CUDA toolkit folder and the shell.** `CUDA_PATH` can name a toolkit
   folder that holds no `ptxas`, so `route.sh` takes the newest toolkit folder
   that holds `ptxas`. Bash rewrites a `cl` flag such as `/O2` into a path, so
   `route.sh` runs `cl` from a batch file that `cmd` starts.

## The SASS of the kernels

`cuobjdump -sass` on the cubin of `ceswap`, which holds one layer:

```
S2R   R0, SR_TID.X                     ; lane
IMAD  R4, R3, 0x20, R0                 ; element = blockIdx.x * 32 + lane
LD.E.SYS      R2, [R2]                 ; the lane's value
LOP3.LUT   P0, RZ, R0, 0x1, RZ, 0xc0   ; lane is even
SHFL.BFLY  PT, R7, R2, 0x1, 0x1f       ; gpu.shuffle xor
IMNMX.U32  R9, R2, R7, PT              ; minimum
@P0 IMNMX.U32 R9, R2, R7, !PT          ; maximum, where the select wants it
ST.E.SYS   [R4], R9
```

The select costs no instruction: `ptxas` turns the pair of `arith.minui` and
`arith.maxui` plus `arith.select` into one `IMNMX` and a predicated second
`IMNMX`. A layer of the CPU form (permute, min, max, select) is three
instructions beside the shuffle. The whole kernel is 16 SASS instructions and
one shuffle.

`net32` holds 88 instructions and 14 shuffles. Each layer has one shuffle, one
`ISETP.GE.AND` (the `lane < partner` test), two `IMNMX.U32` and one hoisted
`LD.E.SYS`:

| Opcode | Count | Purpose |
| ------ | ----- | ------- |
| `IMNMX.U32` | 28 | minimum and maximum, two per layer |
| `LD.E.SYS` | 15 | the value of the lane, plus 14 partner loads |
| `SHFL.IDX` | 14 | one warp shuffle per layer |
| `ISETP.GE.AND` | 14 | the select predicate of each layer |
| `S2R`, `IMAD`, `ST.E.SYS`, `EXIT`, `NOP` | 17 | prologue, index math, store |

`cuobjdump --dump-resource-usage` reports `REG:26 STACK:0 SHARED:0 LOCAL:0` for
`net32`: the value of a lane stays in registers through all 14 layers, and no
register spills. The partner loads read a table in device memory. `ptxas`
hoists all 14 loads to the top of the kernel and addresses each load by an
immediate offset from one base register.

## What a GPU pass shares with the CPU path

The layer expansion of design decision D5 serves a GPU pass unchanged.
`wholeVector::lowerWholeVector` (`dialect/lib/WholeVectorLowering.h`) asks
`planner::planWholeLayer` (`dialect/lib/Plan.h`) for one layer at a time and
gets two values back:

- `plan.partner`, the partner of every position, with an idle position mapped
  to the position;
- `plan.selectMask` with `plan.selectsMax`.

A GPU pass reads the two values too. The rest of `lowerWholeVector` is specific
to the CPU.

**Shared, unchanged:**

- Reading the network: `op.getNetwork()`, `network.getLayerCount()`,
  `network.getLayer(index)`, and the verifier that ties the network size to the
  vector width.
- `planWholeLayer`, including the order and the signedness, which arrive through
  `facets::Direction` and `facets::ElementKind`.
- The name locations per layer, such as `layer3_min`, so the GPU IR reads as
  the CPU IR does.
- The choice between signed and unsigned min and max, which is one decision on
  `keys.bits()`.

**Changed:**

- The width becomes the warp: `lanes` is 32, and the array is `32 * registers`
  keys when a lane holds more than one key. One key per lane covers 32 keys.
  Larger sizes need mapping B or mapping C of design decision D11 and are
  outside the route.
- The `vector.shuffle` of the partner becomes a `gpu.shuffle idx` of a scalar,
  with the partner lane index as the mask operand. `gpu.shuffle xor` is the
  special case whose partner is `lane xor mask`, which covers layers 1 to 4 of
  `data/sort-032.txt`.
- The vector type goes away. The value of a lane is an `i32` or the element
  type, so `arith.select` takes a scalar `i1`, and `arith.minui` and
  `arith.maxui` take scalars.
- The kernel wrapper: a `gpu.module` with one `gpu.func ... kernel`. The entry
  of the kernel loads one element per lane (`blockIdx.x * width + lane`), and
  the exit stores the element. `--convert-gpu-to-nvvm` expects `gpu.return`
  inside a `gpu.func` inside a `gpu.module`.
- The launch side. `--gpu-to-llvm` with a `gpu.launch_func` gives host code that
  calls the GPU runtime. The study uses a driver-API host that loads the cubin
  by name.

**The GPU form of the select mask.** The GPU needs no mask table. The lower
position of a pair is the lane with the smaller number, because the pairs of a
layer are `(i, j)` with `i < j`, and the partner of an idle lane is the lane.
The mask of the CPU lowering is therefore one comparison per lane:

```
lane < partner        ascending
lane > partner        descending
```

Idle lanes fall on the maximum side, where `max(v, v)` leaves the value
unchanged. `warp-net32.mlir` uses the comparison: one `ISETP` per layer and no
memory read. The partner table is the only per-layer data that the GPU needs,
and one `u32` per lane and layer covers the table, 14 words per lane for
`net32`. The CPU path builds the table as `plan.partner`.

**The payload.** In a key-value sort the value of a key must move with the key,
so the lane that keeps the minimum must take the payload of the lane that held
the minimum. The move is a second `gpu.shuffle idx` with the partner index. An
argsort on the one-key-per-lane mapping therefore costs two shuffles per layer.

**The pass.** `dialect/lib/SortnetToGpuPass.cpp` matches `sortnet.apply`, walks
the layers through `planWholeLayer`, and emits per-lane ops into a `gpu.func`.
The pass needs no entry of `dialect/lib/Workarounds.h`: neither
`avx512-permute` nor `avx512-hide-mask` applies when each lane holds one value.
`docs/gpu-lowering.md` describes the pass.

## Reproducing

```
research/cuda/route/route.sh all                    # both kernels, 1,000 arrays
research/cuda/route/route.sh --arrays 4000 --seed 999331 net32
```

The route runs the tools that `cargo xtask toolchain` prints, so the route
names no LLVM release (see `docs/development.md`). The `--llvm-root <folder>`
option names one toolchain, and `--cuda-home <folder>` names one CUDA toolkit
in place of the search.

The script writes the artifacts to `target/cuda-route` of the repository: the
NVVM MLIR, the unwrapped MLIR, the `.ll`, the PTX, the cubin, the output of
`ptxas` in `<kernel>-ptxas.log`, the batch file that starts `cl`, and the output
of `cl` in `cl-host.log`.
