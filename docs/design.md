# Design decisions

sortnet-mlir sorts small arrays of numbers with branch-free sorting networks.
The MLIR dialect `sortnet` carries the networks. The passes of the dialect
lower the networks to vector code for seven CPU feature sets and to CUDA
kernels. Speed comes first, and the benchmark compares every result with the
fastest known code.

The document states each design decision as the code follows the decision,
with the reason. Each decision has a number, and code comments cite a decision
as "design decision D20" or "(D20)". The numbers stay fixed.

## Goals

| Goal         | Meaning                                                                                                                                |
| ------------ | -------------------------------------------------------------------------------------------------------------------------------------- |
| Fast         | Measured on an Intel Xeon w5-2455X against the fastest known CPU and GPU code (D9)                                                     |
| Lean code    | On AVX-512, a layer on one register takes 3 compute instructions (permute, minimum, masked maximum) and up to 3 that load constants    |
| Correct      | Every network passes the zero-one check. Every function returns what Rust's `sort_unstable` returns, and for floats what `total_cmp` gives |
| Readable     | The dialect, the IR that the passes write and all code follow `docs/code-style.md`                                                     |
| Maintainable | A new LLVM release follows `docs/development.md`, with code changes only for MLIR API changes                                          |

The threshold for "fast": on AVX-512, the sorts of 64 and 128 values of `u32`
and `u64` take less time than Intel's x86-simd-sort in the throughput mode of
D9.

**The focus set.** The generated code is fast without effort when the array
fits in one register. All speed work therefore targets the wider arrays, and
one small set judges the speed work:

| Dimension       | The focus set          |
| --------------- | ---------------------- |
| Element types   | `u32`, `u64` and `f32` |
| Sizes           | 16, 64 and 128 values  |
| Order           | Ascending              |
| CPU feature set | AVX-512                |

A lowering choice is made on the focus set. Every other function stays
generated and tested.

**Out of scope.**

- Publishing the dialect as a separate project, with a C API or a plugin
  (D29).
- Generated networks for slices of more than 512 values. The drop-in sort of
  D21 sorts longer slices with split rounds and, for 8-bit types, a counting
  sort.
- Speed work on targets other than x86-64, NVIDIA GPUs and the Arm CPUs of D23.
  On x86-64, tuning goes to AVX-512. The AVX2, SSE4.2 and portable code must be
  correct and is measured, but nobody tunes the code of the three by hand.

**The dialect is minimal.** The dialect holds only what generating a sorting
network needs. Memory, alignment, the calling convention, the CPU feature set,
the float mapping and the choice of network live in the Rust tool that writes
the IR around the op (D15). A choice inside the dialect restricts every
lowering. A choice outside the dialect restricts one use.

## D1. Network data, and where a network is chosen

`data/` holds every sorting network, precomputed. The dialect computes no
network and chooses none. The generator, `cargo xtask gen`, picks the network
of each function and writes the network into the IR as an attribute.

- **One register:** a function whose values fit in one register uses the
  network of `data/` for the length of the array. One register has no register
  pairs to gain from.
- **More registers:** the function uses a matrix network of `registers × lanes`,
  where `registers` is the smallest power of two that holds the values. The
  network of `data/` for `registers` inputs sorts the columns, and merges join
  the columns. A compare between lane `i` of one register and lane `i` of
  another register is one minimum and one maximum, with no shuffle. The cheap
  compare is the reason x86-simd-sort keeps values in a matrix, and the gain
  grows with the number of registers.
- **Padding:** a function with fewer values than the network has inputs fills
  the rest with the key that sorts last, so the padding ends behind the values.
  The function still reads and writes only the array of the caller (D4).
- **Two candidates:** where the values need more than one register and `data/`
  also holds a network for the length of the array, both networks are
  candidates, and D22 keeps the faster candidate. `candidates_at` in
  `xtask/src/catalog.rs` holds the rule.
- **A composed network carries a proof.** `SortingNetwork::matrix` builds the
  matrix network through `GroupSorter`
  (`crates/tools/sortnet-network/src/groups.rs`). `GroupSorter` proves each
  merge of two sorted groups of a and b positions on (a + 1) × (b + 1) inputs,
  which `docs/design-rules.md` rule 1 asks for above 32 inputs.

The networks choose the compares, and the lowering of D5 chooses the
instructions.

## D2. The dialect: one attribute and one op

```mlir
#network4 = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>

%sorted = sortnet.apply %in {network = #network4, order = ascending, signedness = signed} : vector<4xi32>
```

- **The attribute** `#sortnet.network` holds the input count and the layers of
  pairs, in the text format of `data/`. A reader can compare the attribute with
  the data file line by line. A network prints once, as an alias such as
  `#network16` at the top of the file. The attribute stores the input count and
  every position as 16-bit integers, which covers networks of up to 65,535
  inputs.
- **The op** `sortnet.apply` applies the compares of the network to one vector,
  layer by layer. The result is a permutation of the input. The op has no side
  effects, touches no memory and names no target.
- **Types:** fixed-width vectors of rank 1 of `i8`, `i16`, `i32` or `i64`.
  Floats enter as integer keys (D3). LLVM widens a vector such as
  `vector<10xi32>` to a register.
- **Order:** `ascending` keeps the minimum of each pair at the lower position,
  and `descending` keeps the minimum at the upper position. The order only
  flips the select mask, so the order costs nothing at run time.
- **Signedness:** D3.
- **The verifier** checks that every pair `(i, j)` has `i < j`, that every
  position is below the input count, that no position appears twice in a layer,
  that no layer is empty, and that the input count equals the vector width.
  Each rule has one message, and `dialect/test/invalid.mlir` tests each rule.
- **A merge** of two vectors joins the two vectors with `vector.shuffle`,
  applies a merge network with the op, and splits the result. The shuffles are
  upstream ops.

The definitions are in `dialect/include/sortnet/Sortnet.td`.

## D3. Comparison

**Floats sort in the order of Rust's `f32::total_cmp`**, IEEE 754 totalOrder:
`-NaN < -inf < ... < -0.0 < +0.0 < ... < +inf < +NaN`. The sort keeps every
value, bit for bit.

- **The float map lies outside the dialect.** The Rust tool of D15 writes
  `arith` ops before and after the op. The `arith` ops map the bits of each
  float to a signed integer key, as `total_cmp` does:
  `key = bits ^ ((bits >>signed (w - 1)) >>unsigned 1)`. A second application
  of the map returns the bits of the float, so one formula serves both
  directions and the op only sees integers.
- **Cost:** a layer of a mapped float costs what an integer layer costs. The map
  adds 3 instructions at the start of the network and 3 at the end.
- **Float minimum and maximum cannot sort.** A compare-exchange of (NaN, 1.0)
  gives (NaN, NaN) with `arith.minimumf` and `maximumf`, and (1.0, 1.0) with
  `minnumf` and `maxnumf`. Each pair of ops loses a value, and neither pair
  keeps `-0.0` apart from `+0.0`.
- **`bf16` on CPUs without AVX10.2** sorts as `i16` through the map, with
  `vpminsw` and `vpmaxsw`. LLVM would otherwise emulate the `bf16` minimum
  through `f32`, at 29 instructions per layer.

**`f16` at AVX-512 FP16 and `bf16` at AVX10.2** compare with the hardware
instructions of the type: `vminph` and `vmaxph` of AVX-512 FP16, and
`vminbf16` and `vmaxbf16` of AVX10.2. The pass builds `arith.minnumf` and
`arith.maxnumf` with the `nnan` flag, and LLVM turns the two ops into the
hardware instructions. Without the flag, LLVM adds a compare and two selects to
every layer. The hardware instructions give the numeric order, not the total
order: one NaN or signed zero can land in the wrong place. A caller who needs
the total order of `f16` or `bf16` takes the key map or Rust's sort.

**Integer signedness is an attribute of the op**, because MLIR integer types
carry no sign. The lowering then uses the native unsigned minimum and maximum,
and saves the two sign flips per call that a signed sort would need. The float
keys use `signed`.

## D4. Sizes that are not a register width

The op takes any width, so no padding appears in the dialect. An exported
function reads exactly `n` elements into a `vector<n x T>` and writes exactly
`n` back, with `vector.load` and `vector.store`. Neither op touches memory past
the end of the array.

Open for the multi functions of D17: the choice between `vector.transfer_read`
and a masked load.

## D5. CPU lowering

**One register:** each layer is one permute, one minimum, one maximum and one
select. On AVX-512 one layer is 3 compute instructions.

**A temporary x86 permute.** With the pass option `avx512-permute`, the pass
calls the AVX-512 permute where LLVM lowers a shuffle of 8-bit or 16-bit values
slowly. `docs/llvm-workarounds.md` names the slow shuffles and the check that
removes the option.

**Wide arrays, up to 512 values of every element type.** 512 values of 32 bits
fill all 32 `zmm` registers, and 512 values of 64 bits need 64, so the
lowering also handles values that do not all fit in registers at once. The
lowering tracks the lane order of each register:

- **A table per register** records the array position that each lane holds. The
  next shuffle pattern reads the table, so a lane order costs nothing between
  layers.
- **The natural order is planned first.** Inside one register the pass may put
  the minimum of a pair in either lane. Between two registers the pass may
  choose which register to shuffle. The pass uses both free choices so that
  every register holds the natural order at the store. Where planning cannot
  reach the natural order, the pass shuffles the register once before the
  store.
- **One rule for every network, and no recognizer.** The pass groups the pairs
  of a layer by the two registers that a pair touches, and applies one exact
  rule per group. A pair in lane `i` of both registers costs a minimum and a
  maximum. Other pairs cost a two-source shuffle first. A missed pattern match
  would lose speed that no verifier catches, so the pass matches no pattern.
- **A register that meets two or more registers in one layer** gathers the
  partner of each lane from the registers that hold the partners, then runs a
  minimum, a maximum and a select.
- **The pass knows the register width** (the option `register-bits`), because
  the pass emits vectors of register size to choose a two-source shuffle.
- **The pass inverts the select mask and leaves the operands in place**, so
  registers in different lane orders share one mask.

The pass keeps the whole-vector lowering where the tracked rules model slower:
for 8-bit elements, and for an array of one or two registers, except a 64-bit
array of at least one and a half registers. At AVX2 the tracked lowering pays
from three registers of a 16-bit element. At AVX2 and the 128-bit feature sets
the tracked lowering pays from eight registers of a 32-bit or 64-bit element.

Two other routes for wide arrays do not pay, measured at every size from 32 to
512 values. A hierarchical sort, whose compares merge sorted blocks, takes more
modelled cycles at every width. Sorting two halves and merging the halves takes
7.7 to 12.0 % more modelled cycles than the plain sort for `u32` at AVX-512.

## D6. Exported functions, calling convention and target

The exported functions lie outside the dialect, and the Rust tool of D15
writes the functions.

- **One function per element type, size, order and CPU feature set**, working
  in place, such as `sortnet_sort_u8_16_asc_avx512(ptr)`. The argument is a
  pointer, because the Windows x64 ABI passes vector arguments by reference
  anyway. The pointer is a `memref` with the bare-pointer calling convention,
  which `llc` turns into one pointer in `rcx`.
- **Every listing function stands in a separate linker section**, so a program
  holds only the functions that the program calls. One call of the drop-in sort
  makes a Windows program of 189,440 bytes instead of 1,358,848 bytes.
- **A merge function** takes two sorted arrays of equal length `n` and writes
  one sorted array of `2n`, such as `sortnet_merge_f32_8x8_asc_sse42(a, b, out)`.
  `n` is 4 to 256 in powers of two. The network is Batcher's odd-even merge,
  proved on every pair of sorted halves. The family has the aligned form only.
- **Every array starts at a 64-byte boundary**, the width of one AVX-512
  register. The lowering puts `alignment = 64` on each load and store, so `llc`
  uses aligned moves, which fault on an unaligned address. The safe Rust API
  therefore takes `&mut Aligned<[T; N]>`, a `#[repr(C, align(64))]` wrapper
  (`docs/design-rules.md` rule 3).
- **`vzeroupper` stays** at the end of each function, because the caller is
  ordinary Rust code that may use SSE next.

**The CPU feature sets.** The Rust API picks the fastest code that the CPU has
for a function, once and not on every call (`docs/design-rules.md` rule 10):

| Feature set   | `llc` flags                                                                                     | Builds                       |
| ------------- | ----------------------------------------------------------------------------------------------- | ---------------------------- |
| AVX-512       | `-mcpu=x86-64-v4 -mattr=+avx512vbmi,-prefer-256-bit -mtune=sapphirerapids`                      | every type but 16-bit floats |
| AVX2          | `-mcpu=x86-64-v3`                                                                               | every type but 16-bit floats |
| SSE4.2        | `-mcpu=x86-64-v2`                                                                               | every type but 16-bit floats |
| AVX-512 FP16  | `-mcpu=x86-64-v4 -mattr=+avx512vbmi,+avx512fp16,-prefer-256-bit -mtune=sapphirerapids`          | `f16`                        |
| AVX10.2       | `-mcpu=x86-64-v4 -mattr=+avx512vbmi,+avx512fp16,+avx10.2,-prefer-256-bit -mtune=graniterapids`  | `bf16`                       |
| NEON, SVE2    | D23                                                                                             | every type but 16-bit floats |
| Portable Rust | none                                                                                            | every other CPU              |

- **A 16-bit float builds only where the hardware minimum of the type exists.**
  AVX-512 FP16 builds `f16` alone and AVX10.2 builds `bf16` alone, because the
  code of either feature set for another type would be the AVX-512 code under a
  second name. `FeatureSet::builds` is the only table of the pairing. The `f16`
  and `bf16` sorts stay out of the first release.
- **`llc` uses only what the token checks.** `cargo xtask gen` writes the CPU
  checks of every x86 token from the `-mattr=` flags of the feature set, and two
  xtask tests fail when a flag gets no check. `Avx102::detect` reads CPUID
  directly, because Rust has no name for the AVX10.2 feature.
- **The best feature set is not always the fastest code.** For the widest
  arrays at SSE4.2, such as 128 `u64` values in 64 registers of 2 lanes, Rust's
  sort is faster, and the picker takes Rust's sort for the widest arrays.
- **A zeroed register in front of `vpternlogd`.** `llc` sometimes reads a
  register that no instruction of the function wrote. xtask zeroes the register
  in the listing text, because no pass of the dialect can name the register.

## D7. Generated code, and what is checked in

`cargo xtask gen` makes every generated file, in `generated/`, and nobody edits
a generated file by hand. For the CPU, `gen` runs `sortnet-opt`,
`mlir-translate` and `llc`.

- **One stage file per distinct input.** Two feature sets of a function share a
  stage file when the two share the network and the register width.
- **One listing is checked in**:
  `generated/asm/avx512/sortnet_sort_u32_32_asc_avx512.s`. The full set is
  thousands of files, so `gen` makes the rest locally. The checked-in listing
  shows in review how a change to the dialect, the generator, a network or the
  toolchain alters the code. `cargo xtask gen` rewrites the listing, so a
  commit that forgets the listing shows in `git status`.
- **A fresh clone runs `cargo xtask gen` once** before `cargo build`. The build
  script says so when the generated files are missing.
- **The instruction counts and the listing tests** of
  `crates/sort-functions/sortnet-mlir/tests/` cover every function locally.

Open: the execution tests of the x86 listings on Linux.

## D8. MLIR tests

`.mlir` files with `// RUN:` and `// CHECK:` lines, which FileCheck checks.
`lit` is Python, which the project does not use, so `cargo xtask test-mlir`
runs the RUN lines (`xtask/src/test_mlir.rs`). A RUN line can write
`%mlir-to-llvm`, `%llc-avx512`, `%llc-avx2` or `%llc-sse42`, so the pass list
and the `llc` flags live once, in `xtask/src/generation.rs`.

## D9. Benchmarks

`cargo xtask bench` builds a separate Rust benchmark program in release mode,
pins the program to one CPU core, runs the program and stores the results.
`bench/README.md` and `docs/benchmarking.md` describe the benchmark.

- **A timing loop written for the project**, not a benchmark crate. A sort of
  16 values takes a few nanoseconds, and at that scale the overhead of a crate
  distorts the result. The loop copies fresh input outside the timer and times
  one block of calls over every array in the buffer.
- **Two modes.** Throughput sorts many independent arrays, so one call can
  overlap the next. Latency sorts one array again and again, so each call waits
  for the store of the call before.
- **Rust's sort is timed ascending in the throughput mode only.** The time of
  Rust's sort depends on the input, and the latency mode would hand Rust's sort
  sorted input.
- **The clock stays unchanged.** Turbo stays on, and the results are
  nanoseconds.
- **Five repetitions per row.** A busy second process slows every repetition
  that runs beside the process, so a row keeps the fastest repetition as the
  floor. A row also keeps the mean and the standard deviation of the
  repetitions, which show how much the repetitions differ. The program warns
  when the slowest repetition takes more than 25 % more time than the fastest.
- **A measure that does not vary.** `generated/instruction-counts.md` holds the
  cycles per call that `llvm-mca` models, beside the instruction counts.
- **CSV output, one file per CPU**, in `bench/results/`. `cargo xtask bench
  --compare` prints every row whose floor moved by 3 % or more against the last
  commit. Every run writes the tables of the focus set into the section "Speed"
  of `README.md`, from the results files of the two processors that the project
  is timed on: AVX-512 against x86-simd-sort on the Intel Xeon w5-2455X, and
  SVE2 against Highway's VQSort on the Arm Cortex-X925. Each time is a mean with a
  standard deviation.

The comparison code: Rust's `slice::sort_unstable`, Intel's x86-simd-sort
(vendored in `third_party/x86-simd-sort`, built for AVX-512 with MSVC, because
no clang-cl build is as fast on every row), and Google Highway's VQSort from a
checkout in `third_party/highway`. x86-simd-sort has no sort of 8-bit values.

## D10. Repository

The project is one git repository.

## D11. How values map to GPU threads

A GPU runs threads in warps of 32, so the design must say where one array
lives. The GPU lowering uses mapping B, several keys per thread, for arrays up
to 64 keys. Mapping C, one array per block with the keys in shared memory, is
the layout for 128 keys and more. A trial on the NVIDIA GeForce GTX 1630 timed
all three mappings for 16 to 256 `u32` keys (`docs/research-cuda.md`).
`docs/gpu-lowering.md` describes the kernels.

Open: the sizes above 64 keys, until a Blackwell GPU measures the sizes.

## D12. GPU for testing and measuring

An NVIDIA GeForce GTX 1630 (Turing) on Windows serves development and timing.
The Blackwell GPU of an NVIDIA GB10 serves only the Blackwell measurement of
D11.

## D13. Sharing MLIR code with other repositories

The repository holds no MLIR library file and no helper of another repository.
A file that needs such a helper gets a copy, with a comment that names the
source file and the commit of the source file. A shared repository or a
submodule waits for a second user that needs the helper to stay in step.

## D14. Pass pipeline

One lowering pass per target, and no pass that chooses a network (D1).

| Target | Passes                                                                                                                                                                       |
| ------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| CPU    | `--sortnet-to-vector` lowers `sortnet.apply` to `vector` and `arith`, then the upstream passes of `%mlir-to-llvm`, `mlir-translate --mlir-to-llvmir`, and `llc` per feature set |
| GPU    | `--sortnet-to-gpu` lowers `sortnet.apply` to `gpu` and `arith`, then MLIR's GPU-to-NVVM lowering to PTX                                                                        |

The driver is `sortnet-opt`: `mlir-opt` plus the dialect and the two passes.
The pass names follow the target dialects, as MLIR's `--convert-vector-to-llvm`
does.

## D15. Who writes the stage-1 inputs and the exported functions

A Rust tool, part of `cargo xtask gen` and built on the network library
(`xtask/src/catalog.rs`). For every function the tool writes one stage-1 file:
the exported function reads the array, maps floats to keys (D3), applies
`sortnet.apply` with the network of D1, maps the keys back and writes the
array. `sortnet-opt` stays a compiler only.

## D16. Crates and folders

One Cargo workspace at the repository root, with the C++ dialect beside the
workspace as a separate CMake project. The workspace takes every folder of the
form `crates/<role>/<package>`:

| Folder                   | Holds                                                                          |
| ------------------------ | ------------------------------------------------------------------------------ |
| `crates/sort-functions/` | The published sort crates: `sortnet-mlir`, `sortnet-mlir-core`, one crate per feature set |
| `crates/tools/`          | The network library, the selection, the drawing, the test kit, the benchmark, the colors of the command line tools |
| `crates/ssort/`          | `ssort`, the benchmark of `ssort` and the libraries of `ssort`                 |
| `dialect/`               | The C++ dialect: `include/sortnet/`, `lib/`, `sortnet-opt/`, `test/`            |
| `data/`                  | The network data                                                               |
| `generated/`             | Every generated file, and nothing else (D7)                                    |
| `third_party/`           | Code of others, unchanged                                                      |
| `xtask/`                 | `gen`, `test-mlir`, `bench`, `lower`, `network`, `package`                      |

- **Only xtask runs LLVM tools.** `cargo build` and `cargo test` run none.
- **The sort crates depend only on each other**, so a user gets the sort
  functions without the network library.
- **The workspace `[lints]` table** turns on the lints that the design rules
  rely on: `unsafe_code`, `unreachable_pub`, and clippy's
  `wildcard_enum_match_arm` and `undocumented_unsafe_blocks`. Clippy's
  `disallowed_methods` is on by default, but no `clippy.toml` names a method
  for the lint yet (design rule 12).

## D17. Multi functions

Every exported function also exists as a multi function, which sorts or merges
many arrays in one call.

| Dimension        | Multi function                                         | Single-array function (D6) |
| ---------------- | ------------------------------------------------------ | -------------------------- |
| Number of arrays | A count at run time, zero included                     | One                        |
| Layout           | A stride at run time, from one array to the next       | One array                  |
| Alignment        | None required                                          | A 64-byte boundary         |

- **Calling convention:** a pointer, a count and a stride, each in a register.
  The Windows convention passes only four arguments in registers, and a full
  `memref` descriptor would need more.
- **Names:** the suffix `_multi`, such as
  `sortnet_sort_u32_16_asc_multi_avx512_v0_1`, and the Rust method
  `sort_u32_16_asc_multi`. Each token offers `_multi`, `_multi_aligned` and
  `_multi_strided` over one listing.
- **The method is not part of the API.** The function sorts the arrays one
  after another today. The loop over the arrays is an `scf.for` (D28).
- **Generated on demand, not shipped.** `cargo xtask gen` writes the multi
  listings, and the tests run the multi listings at every feature set. No
  package holds a multi listing (D20). The crate README says how to generate
  the multi listings and how to point the build at the listings.

## D18. Key-value sorts, with the argsort as the main case

A key-value sort sorts a vector of keys and applies every move of a key to a
second vector, the carried vector. An argsort is the case whose carried vector
starts as the positions 0, 1, 2 and so on, so the answer names the source
position of every sorted key.

**`sortnet.apply` carries the vector.** The dialect keeps one op, and the CPU
and GPU lowerings keep one layer expansion. The operand keeps the name
`payload` in the text form `%keys, %payload`.

- The carried vector is a fixed-width vector of rank 1 of any integer type,
  with as many elements as the keys. The element width of the carried vector
  may differ from the key width. The op never compares carried values.
- At most one carried vector. A caller with more columns carries the positions
  and reorders the other columns afterwards.
- The verifier adds two rules: the carried vector has as many elements as the
  keys, and the second result has the type of the carried vector.
- Float keys enter as the integer keys of D3, so the move stays one integer
  compare. A carried vector beside keys of a float type is an error.

**The rule for one compare.** A compare of `(i, j)` exchanges the two carried
values exactly when the compare exchanges the two keys. When the keys are
equal, nothing moves. Both positions of a pair take one decision: the test asks
whether the key at a position differs from the key that the position held
before the layer. A test of `key > partner` at one end and `key <= partner` at the other
end would disagree on equal keys and lose a value.

**The sort is not stable.** A network compares positions far apart, so equal
keys may leave with the carried values in any order, and two feature sets may
order the carried values of equal keys differently. Where stability matters,
the family also has a stable form. The stable form packs the key in the high
half and the position in the low half of one wider integer, sorts the wider
integer, and moves the carried values once. The stable form exists for every
key that fills at most half a machine word. `docs/stable-move-cost.md` holds
the modelled cost of the move at every feature set.

**The family.** Keys of 8 to 64 bits, floats among the keys, with carried
values of 8 to 64 bits, at 16 to 256 keys, in both orders. AVX-512 holds every
size, and AVX2, SSE4.2, NEON and SVE2 hold 16 to 64 keys. AVX-512 also has the
pointer form of D21 and the multi form of D17. A symbol reads
`sortnet_kv_<key>_<carried>_<n>_asc_avx512`.

**The pointer form pads with the key that sorts last.** A pair of the caller
whose key equals the padding key ties with a padded lane, so the carried value
of the pair may come out as the padded value. Every other pair keeps the
carried value. The drop-in key-value sort of D21 handles the tie and keeps
every pair.

## D19. A tested MLIR manual

`docs/mlir-manual.md` holds the tested syntax, the C++ and TableGen forms in
use, the pitfalls and two procedures. The manual serves a contributor who knows
MLIR from an older release, whose syntax no longer builds. Every MLIR block of
the manual copies lines from a file of `dialect/test/` that
`cargo xtask test-mlir` runs. An xtask test compares each block with the test
file, so a toolchain move finds a stale entry.

## D20. Publishing on crates.io

The sort crates go to crates.io as `sortnet-mlir`, `sortnet-mlir-core` and one
crate per CPU feature set. The other crates serve the repository only.

- **One crate per feature set**, because crates.io limits each crate to
  10 MiB. The token of a feature set lives in the crate of the feature set, and
  `sortnet-mlir` re-exports every token and `Aligned`, so a program names one
  crate.
- **The packages copy the listings in.** A package holds only files of the
  crate folder, so `cargo xtask package` copies the generated files in while
  cargo runs, and checks first that git reports no uncommitted change.
- **Symbol names hold the version**, so a program can link two incompatible
  versions of the crate. A build script fails when the bindings name another
  version.
- **Targets:** the x86 listings build on x86-64 outside Apple targets, and the
  Arm listings on AArch64 Linux. Mach-O expects other symbol names, so Apple
  targets get no listing. On every other target the tokens exist and offer no
  sort function. `xtask/src/build_script/asm_cfg.rs` holds the rule.
- **What a package holds** is the release rule of D25. The listings in a package
  carry no assembler comments.

## D21. A drop-in sort for a slice of any length

`sortnet_mlir::sort_unstable(&mut values)` replaces Rust's
`slice::sort_unstable` one for one, and for floats the function returns what
`sort_unstable_by(total_cmp)` returns. `sortnet_mlir::sort(&mut values,
Order::Descending)` takes the order as an enum (`docs/design-rules.md` rule 4).
The caller needs to know neither the network sizes nor the alignment.

| Length     | What runs                                                                      |
| ---------- | ------------------------------------------------------------------------------ |
| 0 or 1     | Nothing                                                                        |
| 2 to 512   | The masked AVX-512 listing of the size that `llvm-mca` models cheapest         |
| Above 512  | One read for order, then the split rounds, or a counting sort for 8-bit types  |
| No AVX-512 | Rust's sort                                                                    |

- **The masked form.** Every AVX-512 sort has a second form, such as
  `sortnet_sort_u32_16_asc_ptr`, that takes the start of a slice and the length
  of the slice. The masked form reads the first `length` lanes with a masked
  move and writes the lanes back with a masked move, at any alignment. The
  lanes behind the mask hold the value that sorts last. AVX2 and SSE4.2 have no
  masked move.
- **The cheapest size.** For each type, order and length, `cargo xtask gen`
  compares the modelled cycles of every masked listing that holds the length,
  and the dispatcher calls the cheapest listing, the smaller listing on a tie.
- **Padding to whole registers.** For a masked listing longer than one register
  that does not fill whole registers, the generator takes the padded network
  where the padded network holds at least a sixteenth fewer instructions, or
  fewer modelled cycles and no more instructions. A two-source permute of
  16-bit values costs more than `llvm-mca` says: at 40 values the straddling
  listing took 36.91 ns and the padded listing 25.00 ns on the Intel Xeon
  w5-2455X.
- **The split rounds** (`crates/sort-functions/sortnet-mlir/src/qsort.rs`) split
  a long slice around a pivot with AVX-512 compress stores, in Rust with
  intrinsics. The 32-bit types switch at 513 values and finish parts of up to
  512 with the listings. The 64-bit types switch at 257 and stop at 256, which
  the timings on the Intel Core i9-11900K favor. `u16` and `i16` need AVX-512
  VBMI2. A part split 64 times goes to Rust's sort.
- **One read for order.** Above 512 values, `ordered.rs` compares each value
  with the next. A slice in order stays, a reversed slice is reversed, and any
  other slice goes to the rounds. The listings come first, so a short slice
  pays no read.
- **The counting sort** of `u8` and `i8` builds a histogram in one pass and
  needs no CPU feature. From 2,000 values the counting sort spreads the
  increments over eight banks of counters.

**The key-value drop-in sort.** `sortnet_mlir::sort_kv` and `sort_kv_unstable`
sort a slice of keys and the slice of the values, for the pairs of D25, in both
orders. 2 pairs take one compare-exchange, 3 pairs the listing of 4, 4 to 256
pairs the masked listings, and more pairs the split rounds, which move each
value under the mask of the key. The 64-bit keys with `u64` values take the
rounds from 129 pairs, which split down to 128. To keep every pair despite the
padding rule of D18, the dispatcher saves and restores the pairs whose key
equals the padding key.

Open: the speed of the key-value sort against x86-simd-sort for a few distinct
keys, and for `f64` keys from 257 to 384 pairs.

## D22. Choosing among candidate codes

A candidate is one network plus one set of compiler options, for one function
at one feature set. `cargo xtask gen` compiles every candidate and keeps the
fastest:

| Mode                           | How the mode picks                                                    | Equal result every run |
| ------------------------------ | --------------------------------------------------------------------- | ---------------------- |
| `--static-select`, the default | The fewest cycles per call in the `llvm-mca` model of the feature set | Yes                    |
| `--dynamic-select`             | The fastest time on the machine, measured as the benchmark measures   | No                     |

- **Models:** `llvm-mca` models AVX-512 on Sapphire Rapids, AVX2 on Alder Lake,
  and NEON and SVE2 on Cortex-X925. SSE4.2 has no model and keeps the first
  candidate.
- **Ties:** at equal cycles the generator keeps the fewer instructions, then the
  plain select masks, then the earlier candidate.
- **The candidates:** a sort of more than one register has the padded matrix
  network first and the network of `data/` second. A sort of one register has
  the network of `data/` first and the bitonic sorter second. At feature sets
  with 512-bit registers, every candidate also stands with the pass option
  `share-select-masks`, and a sharing candidate that gives the plain listing
  leaves the list.
- **A second network of a size** joins by a separate rule, as an arm of
  `Second` in `candidates_at`. A second file with no rule does not compile.
- **A timed winner** replaces the choice of the model only when the choice of
  the model takes at least 5 % more time. The winners go to a checked-in file,
  `bench/results/<processor>-selection.csv`, which the generator reads, because
  a time is not a pure function of the source (`docs/design-rules.md` rule 8).
  A fingerprint of the candidate listings tells when a winner no longer matches.

## D23. Arm CPUs with SVE2

The project lowers every sort function to two Arm feature sets: NEON, which
every 64-bit Arm CPU has, and SVE2. Both feature sets build for
`aarch64-unknown-linux-gnu` from the 128-bit networks of the SSE4.2 feature
set, tuned for Neoverse V2 and modelled on a Cortex-X925.

- **NEON** builds for `-mcpu=generic`, so every 64-bit Arm CPU runs the NEON
  listings.
- **SVE2** turns on SVE2 alone and sets `-aarch64-sve-vector-bits-min=128` with
  no maximum, so one listing runs at every SVE vector length.
- **A function keeps the SVE2 listing only where `llvm-mca` models the SVE2
  listing faster** than the NEON listing. The `Sve2` methods of the other
  functions call the NEON listing. Only functions of 64-bit keys keep an SVE2
  listing.
- **Linux only**, because the test machine, an NVIDIA GB10 with Arm Cortex-X925
  cores, runs Linux.
- No tuning by hand. The benchmark compares with Rust's sort and Google
  Highway's VQSort.

The crate does not call the Arm listings from the drop-in sort yet.

## D24. The largest values without a sort of the whole array

A top-k function returns the `k` largest or the `k` smallest values of an
array, in any order. A top-k function uses a selection network: a network that
moves the `k` largest values onto `k` fixed positions. The dialect needs no new
op, because `sortnet.apply` carries any network.

- `SortingNetwork::selection` (`crates/tools/sortnet-network/src/select.rs`)
  builds a `SelectionNetwork` for the matrix layout of D1. Each register sorts
  the lanes of the register, then registers compete in pairs and the larger
  half of each pair moves on. The builder proves each round, so the promise
  holds at 512 inputs and more without a check of every input.
- **The family:** `k` of 4, 8 and 16, arrays from 16 to 2,048 values, both ends,
  every type that an AVX-512 compare reaches. A shape exists where the builder
  proves the shape and the array holds at least twice `k`. Symbols read
  `sortnet_topk_<type>_<n>_k<k>_avx512`, with `_desc` for the smallest values.
- **Only the kept positions reach memory**, so LLVM drops every instruction
  whose result reaches no store, and the one-sided layers of D26 apply.
- AVX-512 holds every shape with the pointer form and the multi form. AVX2,
  SSE4.2 and NEON hold the shapes whose registers pay at the feature set, and
  SVE2 calls NEON. The top-k listings are faster than the generated sort plus a
  copy, and take 86 to 96 % less time than Rust's `select_nth_unstable` in the
  throughput mode.
- A second family carries a `u32` value, or a value of the width of the key,
  beside every key, at AVX-512.

`docs/research-ktop.md` measures the 8 largest of 10,000 values.

## D25. What is generated, what is tested, and what is released

**The repository generates and tests every combination**, and a release holds a
selection:

| Dimension       | Values                                                          |
| --------------- | --------------------------------------------------------------- |
| Family          | value sort, key-value sort (D18), top-k (D24), merge            |
| Element type    | the integers of 8 to 64 bits, signed and unsigned, and `f16`, `bf16`, `f32`, `f64` |
| Size            | the generated sizes, from 2 to 512 values                       |
| Direction       | ascending, descending                                           |
| Form            | aligned, drop-in (D21, AVX-512 only), multi (D17)               |
| CPU feature set | AVX-512, AVX-512 FP16, AVX10.2, AVX2, SSE4.2, NEON, SVE2        |
| Family option   | the carried type of a key-value sort, `k` of a top-k            |

**The first release replaces Rust's sort and x86-simd-sort**, and the first
release has to be faster than both. Version 0.1.0 holds drop-in sorts only, at
AVX-512: the plain sorts of every element type but `f16` and `bf16`, and the
key-value sorts of `u32`, `i32` and `f32` keys with `u32` values and of `u64`,
`i64` and `f64` keys with `u64` values.

**The release rule.** A listing is in a package when all of the conditions
hold:

- the feature set of the listing has a masked move, which is AVX-512 alone;
- the family is the plain sort, or the key-value sort of one of the pairs of
  version 0.1.0;
- the form is the pointer form, so no package holds a fixed-size function;
- the element type is a type that the feature set builds;
- a dispatcher of the drop-in sort calls the size of the listing.

Both orders are in: a descending listing is faster than an ascending sort and
a reversal. One listing with the direction as an argument would cost about one
instruction per layer, so no such listing exists. `xtask/src/release.rs` holds
the rule. `cargo xtask package` applies the rule both to the listings that the
command copies and to the bindings that the command writes, so a package
declares exactly what the package carries.

**When the release is faster.** The baselines are x86-simd-sort built with the
compiler that makes x86-simd-sort fastest (GCC on x86-64 Linux), and Rust's
sort. The rows are every type, lengths between the generated sizes and above
512. Both modes count against x86-simd-sort, and the throughput mode against
Rust's sort. The release passes when the geometric mean of the time ratio is
below 1 and no row takes more than 5 % more time than a baseline.

**Everything else is generated on demand.** A user builds the toolchain, runs
`cargo xtask gen` in the repository at the version of the crate, and depends by
path on the crates of the checkout. The build scripts of the crates read
`generated/` at the root of the checkout. No environment variable names the
folder (`docs/design-rules.md` rule 13).

Open: what the release does above 512 values and above 256 pairs where no code
of the project beats x86-simd-sort.

## D26. Compares that only need the larger value

A compare-exchange writes both results in four instructions: a permute, a
minimum, a maximum and a select. When no later compare and no store reads the
lower position again, the permute and one maximum leave the larger value where
the network needs the value. Four instructions become two, and the floor of
such a layer drops from two cycles to one, because the minimum and the maximum
both run on port 0.

- Only a selection network (D24) has such compares. In a sorting network every
  position is an output.
- **The census lives in the network library**, next to the promise:
  `SelectionNetwork::needs` returns what each layer reads of the pairs of the
  layer. A position is live after a layer when a later layer compares the
  position or when the position is an output. The pass computes no second
  census (`docs/design-rules.md` rule 9).
- **The kept positions travel on the network.** `#sortnet.network` takes three
  lists: `keeps` (the positions that the caller reads), `upper_only` and
  `lower_only` (the layers that need one position only). An empty `keeps` means
  a full sort. The text reads
  `#sortnet.network<8, [(0,7),(1,6)], keeps=[7], upper_only=[0]>`. The verifier
  checks every claim of the lists.
- **The lists ride only on a store of the kept positions.** A whole-array store
  never carries the lists, because `keeps` makes the pass skip the shuffles
  that carry discarded halves.
- **The pass may decline the lists.** The tracked lowering of D5 reads the
  lists. The whole-vector lowering, which the pass takes where tracking models
  slower, reads only the pairs. `paysToTrack` in
  `dialect/lib/SortnetToVectorPass.cpp` holds the rule.

The permute stays: a rotate, a Galois-field affine transform and a three-input
boolean each compute an output bit from input bits at one bit position, so none
of the three can bring the value of a neighbor into a lane.

## D27. The AVX-512 feature set may run the AVX2 listing

The 512-bit minimum and maximum all start on port 0, while the 256-bit minimum
and maximum can use ports 0 and 1. A 512-bit register of 16-bit values also
pads 48 values to 64. For some shapes the AVX2 code therefore finishes first.

**The rule.** After D22 chooses the candidate of each feature set, xtask
compares the kept AVX-512 listing with the kept AVX2 listing. When the two
listings differ and the model makes the AVX2 listing at least 5 % cheaper, the
AVX-512 feature set ships the AVX2 listing under the AVX-512 name. The AVX-512
token proves a superset of the instructions that the 256-bit code uses. The
5 % margin covers the error of the model on such shapes.

- The multi form follows the plain form, because the loop body of the multi
  form is the code of the plain form.
- The drop-in form never borrows, because the masked moves of the drop-in form
  are AVX-512.
- `generated/instruction-counts.md` marks such a row `AVX2 used`, and
  `generated/selection.md` gets an `AVX-512 and AVX2` row.

`BorrowedListing` in `xtask/src/generation.rs` holds the rule.

## D28. The affine dialect

The affine dialect does not represent a network. `sortnet.apply` stays one op
on a vector, lowered as D5 says.

- **The strides of a network are geometric, so the strides are not affine.** No
  affine expression of the stage `t` gives `2^t`, and the `step` of
  `affine.for` is a constant. Making the strides constants unrolls the schedule
  into the layers that the generator already writes, which leaves the
  polyhedral passes nothing to schedule.
- **The schedule has no freedom left.** Each stage reads what the stage before
  wrote, so nothing fuses and tiling across stages is illegal. A sort of up to
  512 values lives in registers, so tiling has no working set to serve.
- **The gains that remain are instruction selection**, such as the tracked lane
  order of D5 and the borrowed listings of D27. No loop transform produces
  either gain.

What affine can express once the stage is a constant: the partner of lane `i`
in a block of `2m` is `q * 2m + ((r + m) mod 2m)`, with `q = i floordiv 2m` and
`r = i mod 2m`, and the two halves of Batcher's merge are `2i` and `2i + 1`.

The loop over the arrays of a multi function (D17) is affine, and the loop
stays an `scf.for`. An `affine.for` with `--affine-loop-tile` becomes worth a
trial when the interleaved multi method or the merge passes over about 10,000
values need blocking.

## D29. What the project shares

The project is shared as the repository stands. The product is the generated
code, and the Rust crates of D20 ship the generated code, so a user needs no
LLVM, no MLIR and no dialect. The dialect is not published separately: the
dialect depends on the LLVM build of the project, the pass options, the network
data and the generator, and no outside user has asked for the dialect.
`dialect/` stays an out-of-tree MLIR project in the repository, and nothing
links the dialect from Rust.

A separate dialect project becomes worth the work when an outside pipeline
wants to call `sortnet.apply`, or when the dialect serves two backends. The
dialect would then get a separate repository with a pinned LLVM release, CTest
tests and a README of the text format, before any plugin or C API.

## D30. A replacement for the `sort` of uutils

`ssort` is a drop-in replacement for the `sort` of uutils 0.10.0. uutils is a
Rust rewrite of the core command line tools, and some Linux systems install the
`sort` of uutils as `sort`. uutils `sort` is the only reference of `ssort`. A
script keeps working when `ssort` takes the place of uutils `sort`.

1. **Every option.** `ssort` takes every option of uutils `sort`.
2. **Equal results.** For one input, one set of options and one locale, `ssort`
   writes the output bytes of uutils `sort`, ends with the exit status of
   uutils `sort` and prints the messages of uutils `sort`. Where uutils `sort`
   gives no single result for one input, as for `-R` without
   `--random-source`, `ssort` need not match the bytes.
   `crates/ssort/ssort/README.md` lists every case where the two programs still
   differ, with the reason for each case.
3. **`clap` reads the command line**, and colors the help and the errors on a
   terminal. The texts of `--help`, `--version` and a command line error may
   differ from uutils `sort`, and the exit status after the texts does not.
4. **Faster everywhere, or at par.** On every workload of `ssort-bench` and on
   every Linux machine, `ssort` takes at most the time of uutils `sort`, with
   5 % as the margin of "at par".
5. **Reusable code lives in libraries.** `ssort` holds the command line, the
   files, the messages and the exit statuses.
6. **Linux only.** `ssort` also builds on other systems, so the checks of the
   project cover the code of `ssort`.

| Crate                            | Holds                                                                                           |
| -------------------------------- | ----------------------------------------------------------------------------------------------- |
| `crates/ssort/sortnet-strsort`   | The sort of byte strings: an 8-byte key per string, the ties, the stable order, several threads |
| `crates/ssort/sortnet-textorder` | What a line compares by: fields and keys, character filters, every order of `sort`, locales     |
| `crates/ssort/sortnet-extsort`   | Sorting more data than memory holds: sorted runs, temporary files, merging, checking            |
| `crates/tools/sortnet-cli`       | The colors of the command line programs                                                         |
| `crates/ssort/ssort`             | The program                                                                                     |
| `crates/ssort/ssort-bench`       | The benchmark                                                                                   |

**One byte string per line.** `sortnet-textorder` turns each line into a key, a
byte string whose byte order is the order that the options ask for, and
`sortnet-strsort` sorts the keys. So every order uses one sort, and a compare
never reads a number from the text again.

- No key is the start of another key. A zero byte of a text is written as
  `00 FF`, and a text ends with `00 00`, so a shorter text comes first and a
  line with several keys joins one part per key.
- A number is written as the sign, the exponent and the digits of the number,
  so no precision is lost.
- Without `-s` and `-u`, `ssort` writes the whole line behind the key, and `-r`
  turns the whole order around. With `-s` or `-u`, `-r` inverts every bit of the
  key, so lines with equal keys keep the order of the input.
- `-V` has no key, because the order of `-V` is not transitive, so `ssort`
  sorts with a compare function for `-V`.

**What the design meets.**

- The drop-in sorts of D21 help on AVX-512 only, so `sortnet-strsort` has to win
  by the algorithm on other CPUs: each key read once, several threads, and fast
  reading and writing.
- An input already in order is the output: a sort runs the check of `-c` first.
  An input in order except near the end sorts only the end and inserts each
  line by a binary search.
- uutils `sort` orders a locale with the collator of the `icu_collator` crate.
  `ssort` uses the `icu_collator` crate with the settings of uutils `sort`, and
  sorts the sort keys of the collator.
- `ssort` reads the environment variables that uutils `sort` reads: `LC_ALL`,
  `LC_COLLATE`, `LC_CTYPE`, `LC_NUMERIC`, `LC_TIME`, `LANG`, `TMPDIR` and
  `_POSIX2_VERSION` (`docs/design-rules.md` rule 13).
- `ssort` rewrites the old key form `+POS1 -POS2` before `clap` reads the line,
  as uutils `sort` does.
- `ssort` obeys `-S` and writes temporary files, so a script that sorts more
  data than memory holds keeps working.

**License.** uutils and sortnet-mlir are both under the MIT license. Code or
message texts taken from the `uu_sort` crate name the source file and the
commit of the source file, as D13 asks.
