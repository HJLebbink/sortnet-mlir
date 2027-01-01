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
| Correct      | Every network has a proof (`docs/design-rules.md` rule 1), and so has every CPU listing (D30). Every function returns what Rust's `sort_unstable` returns, and for floats what `total_cmp` gives |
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
  where `registers` is the smallest count that holds the values and that `data/`
  has a network for. The network of `data/` for `registers` inputs sorts the
  columns, and merges join the columns. A count between two powers of two, such as
  24 registers for 384 values of 32 bits, takes the merges of the next power of two
  without the compares that touch a register behind the last one: a merge of 24
  registers compares 52 pairs of registers, and a merge of 32 registers 80 pairs.
  A compare between lane `i` of one register and lane `i` of another register is
  one minimum and one maximum, with no shuffle. The cheap compare is the reason
  x86-simd-sort keeps values in a matrix, and the gain grows with the number of
  registers.
- **Padding:** a function with fewer values than the network has inputs fills
  the rest with the key that sorts last, so the padding ends behind the values.
  The function still reads and writes only the array of the caller (D4).
- **Two candidates:** where the values need more than one register and `data/`
  also holds a network for the length of the array, both networks are
  candidates, and D22 keeps the faster candidate. `candidates_at` in
  `xtask/src/catalog/networks.rs` holds the rule.
- **A composed network carries a proof.** `SortingNetwork::matrix` builds the
  matrix network through `GroupSorter`
  (`crates/tools/sortnet-network/src/groups.rs`). `GroupSorter` proves each
  merge of two sorted groups of a and b positions on (a + 1) × (b + 1) inputs
  (`docs/design-rules.md` rule 1).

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
- **The hint** `expect = sorted` is optional. The hint says that the keys often
  stand in `order` already, and lets a lowering read the order of the keys
  first and return the input unchanged when every key stands in order. The
  hint changes no result. The CPU lowering acts on the hint at 512 bits for
  keys that fill at most two registers. The verifier rejects the hint on float
  keys, which have no total order under the hardware minimum and maximum. No
  generated listing carries the hint: in the drop-in listings of D21 the read
  of the order costs a slice in random order up to 14 % more time on an Intel
  Core i9-11900K (the listings of `ab14750` with the hint added), more than the
  drop-in sort gives away for the slices that stand in order. The hint serves a
  caller that knows that the keys often stand in order.
- **The verifier** checks that every pair `(i, j)` has `i < j`, that every
  position is below the input count, that no position appears twice in a layer,
  that no layer is empty, that the input count equals the vector width, and that
  a key has 8, 16, 32 or 64 bits.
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

**`f64` compares with the hardware instructions where the values are numbers.** Below
AVX-512, no instruction gives the minimum of two 64-bit integers, so one compare of two
registers of keys takes a compare and two selects. The type `N64` of `sortnet-mlir-core`
holds an `f64` that is no NaN and not `-0.0`. For such values the numeric order is the total
order, and two equal values have equal bits, so `vminpd` and `vmaxpd` sort `N64` and keep
every value. Where LLVM would leave useless instructions, the pass builds a compare and a
select for each of the two instructions (`docs/llvm-workarounds.md`). The generator writes
the sorts of `N64` at every feature set that sorts the ten plain types. The drop-in sort of
D21 reads a slice of `f64` for a NaN or `-0.0` once, and sorts the slice as `N64` where the
read finds neither. SVE2 has the minimum and the maximum of 64-bit integers, so the drop-in
sort keeps the integer keys there. Every feature set has the two instructions for 32-bit
integers, so `f32` has no such type. A processor mode that reads subnormal numbers as zero
makes two subnormal numbers equal, and a sort of `N64` could then lose one of the two. Rust
forbids a program to set such a mode. On an Intel Xeon w5-2455X, 128 random `f64` values take
346 ns with AVX2, and take 542 ns through the integer keys.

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

The pass option `lowering` of `--sortnet-to-vector` sets the route. The answer
`auto` follows the limits above and is the default. The answer `tracked` forces
the tracked rules, and the answer `whole` forces the whole-vector lowering. Three
of the limits decide the route of an array alone at some sizes:

- the limit for 8-bit elements;
- the window of eight registers at AVX2 for a 32-bit or 64-bit element;
- the exception for a 64-bit array of at least one and a half registers.

Where one of the three limits decides the route alone, at a feature set with a
model, `cargo xtask gen` lowers the network a second time with the other route.
The generator keeps the listing of the pair with fewer memory trips, then the
listing with fewer modelled cycles. A pair that ties on both keeps the listing
of the limits. An array that two limits keep whole gets no second listing,
because relaxing one limit leaves the answer of the pass unchanged. The other
limits stay limits of the pass, because the models disagree with the processor
there.

Two other routes for wide arrays do not pay, measured at every size from 32 to
512 values. A hierarchical sort, whose compares merge sorted blocks, takes more
modelled cycles at every width. Sorting two halves and merging the halves takes
7.7 to 12.0 % more modelled cycles than the plain sort for `u32` at AVX-512.

**Memory trips are counted and kept low.** A memory trip is a value that the code
stores to memory because the registers are full, or the load that brings such a
value back. A trip computes nothing. The project does not leave the trips to LLVM:

- **The order pass** `--sortnet-order-for-registers` runs after
  `--sortnet-to-vector` and `--sortnet-split-register-moves`. The second pass gives
  every register of an array a load and a store that carry that register alone, each
  with the mask of the register, where the lowering reads the array one register at
  a time. The order pass then puts the ops of each block in the
  order with the fewest trips that its search finds, for the count of vector
  registers and mask registers of the feature set. The search counts the trips of an
  order by Belady's rule: the value that leaves the registers is the value whose next
  read lies farthest ahead. The class `GreedySearch` of `dialect/lib/RegisterOrder.h`
  is the search. The pass keeps the order of a block where the search
  finds no order with fewer trips. The search counts the trips alone, not the overlap
  of independent instructions, so the order with the fewest trips is sometimes the
  slower order.
- **Four orderings per listing.** The machine scheduler of `llc` puts the ops in the
  order of the scheduler, which takes no account of the trips. The generator lowers every
  listing in four orderings:
  - `plain`: the code without the order pass, under the scheduler;
  - `ordered`: the code of the order pass, under the scheduler;
  - `pinned`: the code of the order pass with the scheduler off
    (`-enable-misched=false`);
  - `overlap`: the code of the order pass with the pass option `overlap`, under the
    scheduler. The option lets two independent chains of compares take turns while
    the registers hold a value, so the wait for a result breaks a tie of the trips.

  Two orderings that give the same text stand as one, under the name of the earlier
  ordering. The ranking of D22 chooses among the orderings: the fewest trips win,
  the fewest modelled cycles break a tie of the trips, the fewest instructions break
  a tie of the cycles, and the plain select masks break a tie of the instructions.
  The modelled cycles do not rank orderings that differ in trips,
  because the model of `llvm-mca` underrates the cost of a trip. The kept ordering
  therefore makes no more trips than the `plain` ordering, and
  `generated/memory-trips.md` shows both counts.
- **The count.** `llc` marks each store and load of a trip with a comment that ends
  in "Spill" or "Reload". The generator counts those lines in every listing. The
  saves of the registers that the calling convention keeps for the caller carry the
  same marks and count as trips.

At AVX-512, the sort of 512 `u32` values in the drop-in form makes 102 trips with
the order pass and the System V convention of D6, against 629 with the order of
LLVM and the C convention of the Windows triple.

## D6. Exported functions, calling convention and target

The exported functions lie outside the dialect, and the Rust tool of D15
writes the functions.

- **One function per element type, size, order and CPU feature set**, working
  in place, such as `sortnet_sort_u8_16_asc_avx512(ptr)`. The argument is a
  pointer, because the sort works in place: the function needs the address of
  the values, not a copy of the values. The pointer is a `memref` with the
  bare-pointer calling convention, which `llc` turns into one pointer in `rdi`
  on x86-64.
- **Every x86 listing follows the System V convention of x86-64, on Linux and
  on Windows.** The C convention of the Windows triple makes a function that
  uses one of the registers `xmm6` to `xmm15` save all ten registers on entry
  and load the ten registers back on exit: twenty memory trips per call. The
  System V convention leaves every vector register to the caller, so a listing
  saves none, and the Rust caller saves only the registers that the caller
  keeps alive across the call. The pass `--sortnet-set-calling-convention` names
  the convention on the function of an x86 listing, and `llc` reads the
  convention from there. The Rust declarations read `unsafe extern "sysv64"` on
  both systems.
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
- **A listing aligns the stack for wide spills.** Every x86 feature set adds
  `-frame-pointer=reserved` to the `llc` flags of the table. With `rbp` reserved,
  `llc` aligns the stack of a listing that spills a 32-byte or a 64-byte register,
  and a listing without wide spills gets no extra instruction. Without the flag,
  `llc` keeps the 16-byte alignment of the caller, and a spill can cross a cache
  line or a page. On the Intel Core i9-11900K, the AVX2 sort of 64 `i32` keys with
  `u32` values then takes 83 ns at most positions of the stack and 161 ns at the
  worst position. The AVX-512 sort of 256 `u64` keys with `u64` values takes 669 ns
  with the flag and 910 ns without the flag.
- **Short code at AVX2 and SSE4.2.** Many processors decode 16 bytes of code per
  cycle, so a listing that is longer than the cache of decoded instructions runs
  no faster than the bytes arrive. xtask shortens the listing text of `llc` for
  every function of at least 1,200 instructions, and keeps what the instructions
  compute (`xtask/src/listing/short.rs`):
  - One byte of an address holds a distance from -128 to 127, and any other
    distance takes four bytes. xtask points the free general registers into the
    stack and into the arrays, one register for each 256 bytes with at least 16
    accesses. A function with a jump, a mask or a 512-bit register gets no such
    pointer. AVX-512 counts a distance in whole registers, so one byte reaches far.
  - `movaps` replaces `movapd` and `movdqa` at SSE4.2, and saves one byte per move.

  The limit of 1,200 instructions comes from timings on the Intel Core i5-1135G7.
  Both changes cost a sort of 192 `u16` values at AVX2 1.4 % more time and a sort
  of 16 `u8` values at SSE4.2 2 % more time. A long sort takes at most 0.5 % more
  time. The sort of 512 `u16` values at AVX2 takes 16 to 21 % less time, and the
  sort of 512 `u32` values at SSE4.2 takes 20 % less time.
- **The generated code is not always the fastest code.** With SSE4.2, Rust's
  sort takes less time than the splits for pairs of 64-bit keys in near order, so
  the drop-in sort hands more than 32 such pairs to Rust's sort.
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
- **A fresh clone needs no LLVM.** `cargo xtask fetch` downloads the generated
  files, and `cargo build` and `cargo test --workspace` then run. A checkout
  whose toolchain is installed can run `cargo xtask gen` instead. The build
  script names both commands when the generated files are missing.
- **One checked-in line names the published files.** `tools/generated-files.txt`
  holds a digest of the path and the bytes of every published file.
  `cargo xtask archive` writes the line and packs the files. The maintainer
  uploads the archive to the release `generated-files` of the repository.
  `cargo xtask fetch` replaces `generated/` only with files that have the
  checked-in digest. The files stay out of the history, because one change of
  the generator can rewrite every listing.
- **Two entries of `generated/` are not published**, because no build and no
  test reads either entry. The folder `generated/mlir/` holds the stage files,
  which make an archive almost five times as large. The table
  `generated/gpu-counts.md` exists only on a machine with a CUDA toolkit, so a
  digest that covered the table would depend on the machine of the run (design
  rule 8).
- **The instruction counts and the listing tests** of
  `crates/sort-functions/sortnet-mlir/tests/` cover every function locally.
- **GitHub runs the tests at every push** to `master`, on x86-64 Windows and Linux, on
  64-bit Arm Linux, and on macOS, where the crate runs Rust's sort
  (`.github/workflows/test.yml`). A run covers the feature sets of the processor that
  GitHub gives the run.

## D8. MLIR tests

`.mlir` files with `// RUN:` and `// CHECK:` lines, which FileCheck checks.
`lit` is Python, which the project does not use, so `cargo xtask test-mlir`
runs the RUN lines (`xtask/src/test_mlir.rs`). A RUN line can write
`%llc-<feature set>` or `%lower-cpu-<feature set>`, so the `llc` flags live
once, in `xtask/src/generation/feature_sets.rs`, and the pipeline run lives once, in
`xtask/src/generation/tools.rs`.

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
- **One row is 16 processes of 8 builds.** The linker decides at which address a
  function stands, and the address changes the time of a short sort. One build
  therefore times the code together with one accident of the linker. `cargo
  xtask bench` builds the timing program in 8 layouts (`xtask/src/bench/layouts.rs`)
  and starts each build twice, each time with another seed and another place of
  the stack. The time of a process is the fastest of five repetitions, because a
  busy second process slows every repetition that runs beside the process.
- **The middle process is the time of a row.** A few slow processes move a mean
  and not the middle. Two groups of 16 processes that time one code give middles
  within 3 % of each other in 143 of 144 comparisons (Intel Core i5-1135G7, code
  of commit `d6a7a9a`). A row also keeps the fastest process, the mean and the
  standard deviation. The command warns when the middle takes more than 25 %
  more time than the fastest process, or when the mean lies more than 3 % above
  the middle.
- **Two versions of the code run in turns.** `cargo xtask bench --against
  <folder>` builds the drop-in sort of two checkouts in 8 layouts each, runs the
  two versions in pairs, and prints the middle of the paired differences with
  the 95 % interval. A row whose interval holds zero is not decided.
- **A measure that does not vary.** `generated/instruction-counts.md` holds the
  cycles per call that `llvm-mca` models, beside the instruction counts.
- **CSV output, one file per CPU**, in `bench/results/`. `cargo xtask bench
  --compare` prints every row whose time moved by 3 % or more against the last
  commit. Every run writes the tables of the focus set into the section "Speed"
  of `README.md`, from the results files of the two processors that the project
  is timed on: AVX-512 against x86-simd-sort on the Intel Xeon w5-2455X, and
  SVE2 against Highway's VQSort on the Arm Cortex-X925. Each time is a mean with a
  standard deviation, in the throughput mode. The latency mode stays in the
  results files, and the text beside the tables names the cells where the
  latency mode changes which sort takes less time.
- **Three sorts per row for the drop-in sort.** The section "Speed" opens with
  one table per processor in which each row holds three times of one input: the
  drop-in sort `sort_unstable` of D21, the vector library of the processor, and
  Rust's `slice::sort_unstable`. The rows are few and fixed: random input from
  16 to 1,000,000 values, one float type, and sorted and nearly sorted input of
  short slices, including a row that Rust's sort wins. `cargo xtask bench
  --dropin` times the rows with `longsort` and stores the rows in
  `bench/results/<cpu>-dropin.csv`. The drop-in sort runs the CPU feature set
  that the processor offers, as in a program that calls the sort.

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

One lowering pass per target, two passes on the CPU for the fewest memory trips (D5),
and no pass that chooses a network (D1). The first of the two passes gives every
register of an array a read and a write of that register alone, and the second
orders the ops.

| Target | Passes                                                                                                                                                                       |
| ------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| CPU    | `--sortnet-to-vector` lowers `sortnet.apply` to `vector` and `arith`, `--sortnet-split-register-moves` gives every register of an array a read and a write of that register alone, `--sortnet-order-for-registers` orders the ops for the fewest memory trips, then the upstream passes to the LLVM dialect, `--sortnet-set-calling-convention` at an x86 feature set (D6), `mlir-translate --mlir-to-llvmir`, and `llc` per feature set |
| GPU    | `--sortnet-to-gpu` lowers `sortnet.apply` to `gpu` and `arith`, then MLIR's GPU-to-NVVM lowering to PTX                                                                        |

The driver is `sortnet-opt`: `mlir-opt` plus the dialect and the passes of the
dialect.
The pass names follow the target dialects, as MLIR's `--convert-vector-to-llvm`
does.

- **One run lowers one function.** `sortnet-opt` with the pipeline, then
  `mlir-translate`, gives the code of a listing from one stage-1 file.
- **The generator runs many functions per start of a tool.** `sortnet-opt` and
  `mlir-translate` read many functions in one run under `--split-input-file`, each
  function as a separate module. The output for a function in such a run equals the
  output of a run of that function alone, and `cargo xtask test-mlir` checks the two
  against each other.

## D15. Who writes the stage-1 inputs and the exported functions

A Rust tool, part of `cargo xtask gen` and built on the network library
(`xtask/src/catalog/stage1.rs`). For every function the tool writes one stage-1 file:
the exported function reads the array, maps floats to keys (D3), applies
`sortnet.apply` with the network of D1, maps the keys back and writes the
array. `sortnet-opt` stays a compiler only.

## D16. Crates and folders

One Cargo workspace at the repository root, with the C++ dialect beside the
workspace as a separate CMake project. The workspace takes every folder of the
form `crates/<role>/<package>`:

| Folder                   | Holds                                                                          |
| ------------------------ | ------------------------------------------------------------------------------ |
| `crates/sort-functions/` | Every library that sorts: the published crate `sortnet-mlir`, and the crates that the package of `sortnet-mlir` joins (`sortnet-mlir-core` and one crate per feature set) |
| `crates/tools/`          | The network library, the selection, the drawing, the test kit, the benchmark, the colors of the command line tools |
| `dialect/`               | The C++ dialect: `include/sortnet/`, `lib/`, `sortnet-opt/`, `test/`            |
| `data/`                  | The network data                                                               |
| `generated/`             | Every generated file, and nothing else (D7)                                    |
| `third_party/`           | Code of others, unchanged                                                      |
| `xtask/`                 | `gen`, `test-mlir`, `bench`, `lower`, `network`, `package`                      |

- **Only xtask runs LLVM tools.** `cargo build` and `cargo test` run none.
- **No crate of `crates/sort-functions/` depends on a crate of
  `crates/tools/`**, apart from the tests, so a user gets the sort functions
  without the network library.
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

**The family.** Keys of 8 to 64 bits, floats among the keys, with carried values of 8 to 64
bits, at 16 to 256 keys, in both orders. AVX-512 holds every size, and AVX2, SSE4.2, NEON
and SVE2 hold 16 to 64 keys. AVX2 also holds 128 keys for `u32` and `i32` keys with `u32`
values. The pairs of the key-value drop-in sort also have counts between two powers of two,
such as 24 and 48. The network of a key-value function has exactly as many inputs as the
function has keys: the key of a padding lane can equal a key of the caller, and the lane
would then trade the carried value of the lane for a carried value of the caller. AVX-512
also has the pointer form of D21 and the multi form of D17. A symbol reads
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

One crate goes to crates.io: `sortnet-mlir`. The crate holds the code of five
CPU feature sets, so a program names one crate for every target and sets no
feature. The other crates serve the repository only.

- **The repository keeps one crate per feature set**, because cargo then
  assembles only the listings of a changed feature set: a build after an edit
  of the drop-in sort takes about 1 s, and the listings of one merged crate
  take more than 40 s.
- **`cargo xtask package` joins the crates.** A package holds only files of the
  crate folder, so the command copies the sources of the crates and the
  generated files into the folder of `sortnet-mlir` while cargo runs. The crate
  root compiles each copied crate as a module. The command checks first that
  git reports no uncommitted change.
- **The size limit.** crates.io refuses a package above 10 MiB, and `cargo
  xtask package` refuses a package above 9 MiB. The package of version 0.1.0
  takes 5.5 MiB.
- **The four drop-in functions and their types are the whole interface** of
  version 0.1.0. The tokens and `Aligned` are private in the package, because
  a published name has to stay until the next incompatible version.
- **Symbol names hold the version**, so a program can link two incompatible
  versions of the crate. A build script fails when the bindings name another
  version.
- **Targets:** the x86 listings build on x86-64 outside Apple targets, and the
  Arm listings on AArch64 Linux. Mach-O expects other symbol names, so Apple
  targets get no listing. A big-endian target gets no listing, because `llc`
  lowers for the opposite order of the lanes. A target with pointers of 32 bits
  gets no listing, because a listing reads a count as 64 bits. A target without
  vector registers, such as UEFI, gets no listing either. On every other target
  the tokens exist and offer no sort function.
  `xtask/src/build_script/asm_cfg.rs` holds the rule.
- **What a package holds** is the release rule of D25. The listings in a package
  carry no assembler comments.

## D21. A drop-in sort for a slice of any length

`sortnet_mlir::sort_unstable(&mut values)` replaces Rust's
`slice::sort_unstable` one for one, and for floats the function returns what
`sort_unstable_by(total_cmp)` returns.
`sortnet_mlir::sort_unstable_with_order(&mut values, Order::Descending)` takes the order
as an enum (`docs/design-rules.md` rule 4).
The caller needs to know neither the network sizes nor the alignment.

| Length    | With AVX-512                                                                  | With AVX2, SSE4.2, SVE2 or NEON                                          |
| --------- | ----------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| 0 or 1    | Nothing                                                                       | Nothing                                                                  |
| 2 to 8    | A network of compares in registers, and for 8 values the masked listing       | A network of compares in registers                                       |
| 9 to 512  | The masked AVX-512 listing of the size that `llvm-mca` models cheapest        | The padded sort up to the longest length of the type, then the splits    |
| Above 512 | The split rounds, or a counting sort for 8-bit types                          | The splits, or a counting sort for 8-bit types                           |

A processor without any of the feature sets runs Rust's sort, and the counting
sort for a long slice of an 8-bit type.

- **The masked form.** Every AVX-512 sort has a second form, such as
  `sortnet_sort_u32_16_asc_ptr`, that takes the start of a slice and the length
  of the slice. The masked form reads the first `length` lanes with a masked
  move, at any alignment. The lanes behind the mask hold the value that sorts
  last. No listing of another CPU feature set has a masked form.
- **The last store of the masked form** writes a whole register that ends at the
  last value. One permute by the length brings the values of the last two
  registers into place. A masked store covers the bytes of a whole register, also
  behind the slice, and the first load of the next slice in memory then waits
  until the store has reached the cache. On an Intel Xeon w5-2455X, 14 random
  `u32` values take 9 ns with the whole store and 18 ns with a masked store,
  where the slices stand behind each other. A slice has to reach the last
  register for the whole store, so the binding refuses a shorter slice, and the
  dispatcher sends a shorter slice to a smaller size. A size whose last register a
  shorter slice of the dispatcher does not reach, such as 96 values of 32 bits,
  keeps the masked store.
- **The sort of 2 to 8 values** (`crates/sort-functions/sortnet-mlir/src/short.rs`)
  loads the values into registers, runs a sorting network of compares and
  selects, and stores the values once. The networks also move a value with each
  key, for the key-value drop-in sort. The two copies of the padded sort cost
  more than the sort of so few values. The way to the network costs as much as
  the network, so the length decides before any question about the processor. One
  table holds a function per count, and one jump leads to the function. On an
  Intel Xeon w5-2455X, 2 random `u64` values take 1.5 ns, and Rust's sort takes
  4.6 ns. From 5 values on, the function first compares the neighbors, with
  one jump for all compares, because Rust's sort reads a slice in order once.
- **The parts form.** AVX2, SSE4.2, SVE2 and NEON have no masked form. Every size of two or
  more blocks of 32 bytes has a form with two arguments per array instead, such as
  `sortnet_sort_u32_64_asc_parts_avx2(front, last)`. The front is the first 56 values in the
  slice of the caller, and the last 8 values stand in a separate array. Both stand at any
  alignment. The drop-in sort calls the smallest size that holds a slice, so every slice
  fills the front.
- **The padded sort** (`crates/sort-functions/sortnet-mlir/src/padded.rs`) copies the last
  values of a slice into an aligned array, fills the places behind the values with the value
  that sorts last, calls the parts form, and copies the last values back. A slice that fills
  the size needs no copy. A slice of at most 32 bytes goes through the aligned listing as a
  whole. The copies move whole registers, and the AVX2 copy fills the array in registers of
  32 bytes: a load that needs the bytes of two earlier stores waits until both stores reach
  the cache, which costs more than the sort of a short array. The compiler builds both
  copies into one function per size, where the sizes of the copies are constants: a call for
  12 pairs of `u32` takes 359 instructions with AVX2, of which the listing has 139.
- **The lengths of the padded sort** stand in one table in `padded.rs`, one row
  per element type, for each feature set. The rows come from timings of every
  length against Rust's sort. One listing sorts up to 512 values of 8 or 16
  bits, 256 values of 32 bits, and 64 values of 64 bits.
- **The splits** (`crates/sort-functions/sortnet-mlir/src/split.rs`) divide a longer slice
  around pivots until the padded sort holds each part. The table of the lengths names the
  longest part of each type. With AVX2 and SSE4.2, the longest part is the longest listing.
  With SVE2 and NEON, the longest part is 256 values of 16 bits, 128 values of 32 bits, or
  64 values of 64 bits, because on a Cortex-X925 two listings of 128 values of 32 bits and a
  split take less time than the listing of 256 values. A pivot is the middle of 16 values of
  the part, or the next larger of the 16 values where the middle is the smallest: a split at
  the smallest value of a part moves nothing to the front. `f64` values without a NaN and
  without `-0.0` split as `N64` (D3), with the float compares of the processor. Other floats
  turn into the integer keys of D3 before the splits and back after the splits, in the
  registers of the CPU feature set. A part in order needs no more splits. A part split 64
  times goes to Rust's sort.
- **Few different values.** A generated function does all work on every input, and
  one split sorts a part of two different values. Two rules use the difference:
  - Where the 16 values of the pivot hold two different values, the split also
    looks for a third value. Without a third value, both sides hold one value
    alone, and no step reads the sides again.
  - A part whose first eight values hold at most two different values is split
    again, also where a generated function holds the part. Random values fail at
    the third value. The rule starts at 33 pairs, at 641 bytes of values alone,
    and with AVX-512 at 65 values. SVE2 and NEON sort 64 pairs of 32-bit fields in
    the time of one split, so the rule starts at 65 such pairs there.
- **A split in registers** (`crates/sort-functions/sortnet-mlir/src/blocks.rs`)
  reads 8 registers a step from the side with less free room. A compare and one
  table of shuffles bring the lanes below the pivot to the front of each
  register, and two stores write the register to both ends of the free room. The
  count of the stores decides the speed: a split of single values needs two
  stores for each value, and a Cortex-X925 completes one store per cycle when the
  stores go to two places in turn. Three rules keep the split fast:
  - The choice of the side is a jump, held by an empty `asm!`. LLVM turns the
    jump into a select otherwise, and then every step waits for the counts of the
    step before. On a Cortex-X925, a split of 100,000 `u32` values takes 1.19
    cycles per value with the select and 0.73 cycles with the jump.
  - A step loads all 8 registers before the first store, so no store overwrites
    an unread value.
  - A step asks the memory for the registers 2 KB ahead, which saves time on a
    slice larger than the second-level cache.

  The types of 16, 32 and 64 bits split in registers. The 64-bit types with
  SSE4.2 move one value a step, because a register of two lanes saves no time. A
  split of one value a step has no jump that depends on a value.
- **The cheapest size.** For each type, order and length, `cargo xtask gen`
  compares the modelled cycles of every masked listing that holds the length,
  and the dispatcher calls the cheapest listing, the smaller listing on a tie.
- **Padding to whole registers.** For a masked listing longer than one register
  that does not fill whole registers, the generator takes the padded network
  where the padded network holds at least a sixteenth fewer instructions. With no
  more instructions, the padded network also wins by fewer memory trips or by
  fewer modelled cycles. A two-source permute of
  16-bit values costs more than `llvm-mca` says: at 40 values the straddling
  listing took 36.91 ns and the padded listing 25.00 ns on the Intel Xeon
  w5-2455X.
- **The sizes between two powers of two.** Above 64 values the generated sizes are
  96, 128, 160, 192, 224, 256, 320, 384, 448 and 512. The splits leave parts of
  every length, so a part of 300 values must not pay for a sort of 512 values: on
  an Intel Core i9-11900K, the function of 320 values sorts 300 `u32` values in
  197 ns, and the function of 512 values in 380 ns. The two 16-bit floats have none
  of the sizes between, because the networks of both types need a power of two of
  registers.
- **The split rounds** (`crates/sort-functions/sortnet-mlir/src/qsort.rs`) split
  a long slice around a pivot with AVX-512 compress stores, in Rust with
  intrinsics. The pivot is the middle of 16 values of the part. The values that do
  not fill a register move in one masked step, because a step per value costs a
  wrong guess of the processor for every second value. A step asks the memory for
  the registers 2 KB ahead. The 64-bit types without values beside the keys move
  each register with one shuffle and two whole stores, as the split in registers
  above does. The 32-bit types switch at 513 values and finish parts of up to
  512 with the listings. The 64-bit types switch at 257 and stop at 256, which
  the timings on the Intel Core i9-11900K favor. `u16` and `i16` need AVX-512
  VBMI2. A part split 64 times goes to Rust's sort.
- **The check for order** (`crates/sort-functions/sortnet-mlir/src/order.rs`) stands in
  front of every route from 9 values or pairs on. A slice in order stays, a slice in reverse
  order is reversed, and any other slice goes on. Rust's sort reads a slice in order once,
  so a sort without the check loses to Rust's sort on every slice in order. The compares of
  the first 17 values answer for a random slice, with one jump for all compares. A slice
  that is nearly in order seldom passes 17 values, so the processor predicts the jump. Fewer
  compares would let such a slice pass more often, and one wrong guess of the processor
  takes more time than the other compares. The compares are intrinsics for every feature set
  (`neighbors.rs` for AVX-512, `raw/look.rs` for the others), because the compiler compares
  the values one by one. The first floats are compared as floats: a float below the next
  float, or with the bits of the next float, stands in the order of D3, and the integer keys
  take twice the instructions. A slice that opens with a NaN, or with `-0.0` beside `0.0`,
  goes to the sort. Behind the first values, the keys of D3 answer where the float compare
  finds a wrong neighbor, so a long slice in order with a NaN at the end needs one read.
  Below AVX-512, a slice of at most 20 values alone is not asked for the reverse order:
  Rust's sort inserts value by value there, which takes longer than a generated function.
- **The counting sort** of `u8` and `i8` builds a histogram in one pass and
  needs no CPU feature. From 2,000 values the counting sort spreads the
  increments over eight banks of counters.

**The key-value drop-in sort.** `sortnet_mlir::sort_kv_unstable` and
`sort_kv_unstable_with_order` sort a slice of keys and the slice of the values, for the pairs of D25, in both
orders. 2 pairs take one compare-exchange on every processor.

- **The pairs of types** are the implementations of the trait `KvElement<Value>`: a key
  type implements the trait once for each value type. The keys are `u32`, `i32`, `f32`,
  `u64`, `i64`, `f64`, `usize` and `isize`, and every key type takes `u32`, `i32`, `u64`,
  `i64`, `usize` and `isize` values.
- **Values of the width of the key** run a generated sort. The sort moves a value and never
  compares a value, so the signed values run the code of the unsigned values.
- **Narrow values,** such as `u32` beside `u64`, take the width of the key in a second array
  while the sort runs. **Wide values,** such as `usize` beside `f32`, stay in place: the sort
  moves the places of the pairs, and each value then moves to the place of the key. Arrays of
  up to 256 values stand on the stack.
- **`usize` and `isize`** sort with the code of the integer type of equal width, through a
  view of the slice, so no listing exists for the two types.
- **A new value type is an addition,** and breaks no program. Two rules keep the promise:
  - Every key type has more than one integer value type. Rust gives a number without a
    type, such as `30`, the value type of a single implementation, so a second
    implementation in a later version would stop such a program from compiling. With more
    than one, the number is an `i32`, which a later version cannot change.
  - All float value types join in one version, because the type of a number such as `1.5`
    would otherwise change from `f32` to `f64`.
- **The name of a function says that the sort is unstable.** Rust reads a name without
  `_unstable` as a promise about equal keys, so the names `sort` and `sort_kv` stay free for
  stable sorts.

- **3 to 8 pairs** take the networks of `short.rs`. With AVX-512, 8 pairs take the
  masked listing of 8 pairs.
- **With AVX-512,** 9 to 256 pairs take the masked listings, and more pairs the split
  rounds, which move each value under the mask of the key. The function of 48 pairs of
  64-bit keys sorts 33 to 48 pairs in about 30 % less time than the function of 64 pairs.
  The 64-bit keys with `u64` values take the rounds from 129 pairs, which split down to 128.
  To keep every pair despite the padding rule of D18, the dispatcher saves and restores the
  pairs whose key equals the padding key.
- **With AVX2, SSE4.2, SVE2 and NEON,** `crates/sort-functions/sortnet-mlir/src/pairs.rs`
  runs the parts form of 12 to 64 pairs on the two slices, as the padded sort does. The keys
  of a float turn into the integer keys of D3 inside the function that copies the last
  pairs. With AVX2, 65 to 128 pairs of 32-bit keys run a listing of 128 pairs. When the last
  key of the result equals the padding key, the sort takes the values of the padding out of
  the values of the equal keys. One compare after the listing costs less than a read of
  every key in front of the listing. The splits divide a longer call in place: a register of
  values moves with the shuffle of the register of the keys, so the sort allocates nothing.
  A part split 64 times goes to a heapsort of the two slices.
- **Pairs as integers of 64 bits.** A key and a value of 32 bits fit into one
  `u64` with the key in the high half. With SVE2 and NEON, the padded sort of
  `u64` sorts 9 to 64 such pairs: 16 pairs take 14 ns on an Arm Cortex-X925, and
  the key-value listing takes 29 ns. With SSE4.2, the counts 17 to 24 and 33 to
  48 sort in the same way. With AVX2, the key-value listings take less time. A
  longer slice splits by the key alone, because a compare of whole integers
  would split equal keys by the values.
- **The counts of pairs** stand in one table in `pairs.rs`, per key type and
  feature set, from timings of every count against Rust's sort of the pairs.
  With SSE4.2, Rust's sort takes the 64-bit keys above 32 pairs, because the
  splits lose time on keys in near order.

- **The listing of 128 pairs** stands at AVX2 for 32-bit keys alone. On an Intel
  Core i9-11900K, 128 random `u32` pairs take 244 ns in one listing and 406 ns
  in two listings of 64 pairs with a split. A listing of 128 pairs of 64-bit keys
  takes more time than the splits at most lengths, and so does a listing of 128
  pairs with SSE4.2.

Open: the speed of the key-value sort against x86-simd-sort for a few distinct
keys above 1,000 pairs, for 112 to 128 pairs of `f64` keys with AVX2, and for
`f64` keys from 257 to 384 pairs with AVX-512.

## D22. Choosing among candidate codes

A candidate is one network plus one set of compiler options, for one function
at one feature set. One ranking picks the candidate: a timing on a real
processor first, then the counts of the listings. Two commands carry the two
sources of the numbers, because the two commands answer to two machines: the
counts need only the toolchain, and the timing needs a processor whose time is
worth reading.

| Command              | How the command picks                                                                        | Equal result every run |
| -------------------- | -------------------------------------------------------------------------------------------- | ---------------------- |
| `cargo xtask gen`    | The ranking below: the fewest memory trips, then the fewest cycles in the `llvm-mca` model   | Yes                    |
| `cargo xtask search` | The time on the machine, the middle of 16 processes of 8 builds, as in the benchmark (D9) | No                     |

- **Models:** `llvm-mca` models AVX-512 on Sapphire Rapids, AVX2 on Alder Lake,
  and NEON and SVE2 on Cortex-X925. SSE4.2 has no model, so the counts without
  the cycles decide there: the fewest memory trips, then the fewest
  instructions, then the plain select masks.
- **The ranking:** every choice of the generator reads one ranking
  (`xtask/src/cost.rs`). A timing of both candidates decides first, and only
  where the slower candidate takes at least 5 % and at least one processor cycle
  more time than the faster one. The time of a sort of a few cycles moves in
  steps of whole cycles.
  The memory trips decide next, because `llvm-mca` underrates the cost of a
  trip (D5). The modelled cycles break a tie of the trips, the instructions
  break a tie of the cycles, and the plain select masks break a tie of the
  instructions. A tie of every key keeps the earlier candidate, which is the
  candidate that leaves the route of D5 to the limits of the pass, and then the
  earlier ordering.
- **The candidates:** a sort of more than one register has the padded matrix
  network first and the network of `data/` second. A sort of one register has
  the network of `data/` first and the bitonic sorter second. At feature sets
  with 512-bit registers, every candidate also stands with the pass option
  `share-select-masks`, and a sharing candidate that gives the plain listing
  leaves the list. A network whose route one limit of the pass decides alone
  also stands with the other answer of the pass option `lowering` (D5). The two
  listings of one network are one pair, and the pair keeps one listing by the
  memory trips first and the modelled cycles next, before the model compares
  networks.
- **A second network of a size** joins by a separate rule, as an arm of
  `Second` in `candidates_at`. A second file with no rule does not compile.
- **The timing file:** `cargo xtask search` writes the timed rows into a
  checked-in file, `search/<processor>.csv`, and `cargo xtask gen` reads every
  file of `search/` and times nothing, because a time is not a pure function
  of the source (`docs/design-rules.md` rule 8). The search lowers the
  candidates with the tools, the flags and the cache of the generator, so a row
  of the file is a timing of a listing that the generator writes.
- **What the search times:** a row is one candidate network in one ordering of
  D5, and the `method` column names the ordering. The search times every form
  that the library calls: the aligned form, the pointer form, the multi form
  and the parts form. Each form keeps a separate winner, because the four
  forms run different code over one network.
- **How a timing chooses:** a timing is the first key of the ranking above. The
  faster listing wins where the slower listing takes at least 5 % and at least
  one processor cycle more time,
  and the counts decide two listings that the times leave alike. A listing that
  no search file timed carries no timing, so the counts decide the listing
  against a timed listing.
- **A stale timing:** the search times a function again only where a row is
  missing or where the fingerprint no longer matches the candidate listings. A
  timing whose fingerprint still matches names the winning listing, ordering
  included. A timing whose listings changed keeps the timed network while the
  candidates hold the same networks, matched by the files of `data/`. A change
  of the listings that keeps the networks, such as another order of the steps,
  changes the time of every candidate alike, so the timed network stays the
  better choice until the next timing. The ranking above then chooses among all
  listings of the timed network, without the timing key, because the times no
  longer describe the listings: both answers of the option `lowering` and all
  four orderings. The counts compare all candidates only where the networks
  changed.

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
- **One exception comes from timings:** the key-value sort of 64 pairs of 64-bit
  fields calls the NEON listing. On the Cortex-X925, 64 random `u64` pairs take
  195 ns in the NEON listing and 220 ns in the SVE2 listing, and the model gives
  842 and 815 cycles.
- **Linux only**, because the test machine, an NVIDIA GB10 with Arm Cortex-X925
  cores, runs Linux.
- No tuning by hand. The benchmark compares with Rust's sort and Google
  Highway's VQSort.

The drop-in sort of D21 calls the `Sve2` methods on a processor with SVE2, and
the NEON listings on every other Arm processor.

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
| Form            | aligned, masked (D21, AVX-512), parts (D21, the others), multi (D17) |
| CPU feature set | AVX-512, AVX-512 FP16, AVX10.2, AVX2, SSE4.2, NEON, SVE2        |
| Family option   | the carried type of a key-value sort, `k` of a top-k            |

**The first release replaces Rust's sort** on x86-64 and on AArch64 Linux,
x86-simd-sort on x86-64, and Highway's VQSort on AArch64 Linux. The rule below says
how fast the first release has to be. Version 0.1.0 holds drop-in sorts only, at
AVX-512, AVX2, SSE4.2, NEON and SVE2: the plain sorts of every element type but `f16`
and `bf16`, and the key-value sorts of 32-bit and 64-bit keys with 32-bit and
64-bit integer values (D21).

**The release rule.** The package holds the listings that the drop-in sorts of
D21 call:

| Feature sets              | Form    | Plain sorts                                                                  | Key-value sorts                                              |
| ------------------------- | ------- | ---------------------------------------------------------------------------- | ------------------------------------------------------------ |
| AVX-512                   | masked  | Both orders, the sizes that a dispatcher calls                               | Both orders, the six pairs of types, every size              |
| AVX2, SSE4.2, NEON, SVE2  | parts   | Both orders, up to 512 values of 8 or 16 bits, 256 of 32 bits, 64 of 64 bits | Ascending, the four pairs with integer keys, every size      |

A size of at most 32 bytes is in with the aligned form, because the parts form starts at two
blocks of 32 bytes. Plain sorts are in for both orders, because a descending listing is
faster than an ascending sort and a reversal. One listing with the direction as an argument
would cost about one instruction per layer, so no such listing exists.
`xtask/src/release.rs` holds the rule. `cargo xtask package` applies the rule both to the
listings that the command copies and to the bindings that the command writes, so the package
declares exactly what the package carries.

**When the release is faster.** The baselines are x86-simd-sort built with the
compiler that makes x86-simd-sort fastest (GCC on x86-64 Linux), and Rust's
sort. On AArch64 Linux, the baselines are VQSort and Rust's sort. The rows are every
type, lengths between the generated sizes and above 512. The throughput mode counts
against every baseline. The latency mode counts against x86-simd-sort and VQSort, up
to the length that the library sorts with sorting networks alone, because a longer
sort of the latency mode sorts an array in order. The release passes when the
geometric mean of the time ratio is below 1 against every baseline, for each feature set
and for each kind of sort. The README of the crate counts the rows in which a drop-in
sort takes over 5 % more time than a baseline, and names the main groups of such rows.

**Everything else comes from a checkout.** A user checks out the repository at
the version of the crate, runs `cargo xtask fetch` or `cargo xtask gen` (D7),
and depends by path on the crates of the checkout. The build scripts of the crates read
`generated/` at the root of the checkout. No environment variable names the
folder (`docs/design-rules.md` rule 13).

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

`BorrowedListing` in `xtask/src/generation/candidates/standing_in.rs` holds the rule.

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

## D30. The proof of the listings

**Every CPU listing has a proof that covers every input.** The tests that run a
listing see every input of 0s and 1s up to 16 values, and samples above. The
proof reads the text of the listing, so the proof covers the passes of the
dialect, `llc` and the changes that `xtask` makes to the text. The crate
`crates/tools/sortnet-prove` holds the method, and the module
`xtask/src/catalog/proofs.rs` proves every file of `generated/asm/` in the test
run of `xtask`. The proof needs no LLVM and no processor of the feature set, so
every machine proves the listings of all seven feature sets.

1. **A model of the processor runs the listing once,** with a name in place of
   each value of the caller. A register byte is then a known number, a byte of a
   named value, or a byte of the smaller or the larger one of two values. No jump
   of a listing depends on the values, so one run covers every input. The stable
   key-value sorts read the carried values at a place that the compares choose, and
   the model follows every place. The model stops at an instruction that the model
   does not know.
2. **The minima and maxima behind the answer are the compares of a network.** The
   proof rebuilds the network from the answer alone, and does not read the network
   that the generator started from.
3. **`sortnet-network` proves the rebuilt network** (`docs/design-rules.md`
   rule 1), and the answer at each place has to be the value of the rank of the
   place. Many listings hold one network, for other types, orders and feature
   sets, and each network is proved once.

- **What the proof shows beside the order:** the listing writes no byte outside
  the arrays and the stack of the function, and reads no other array of the caller.
  An aligned move finds an aligned address. An array that the function only reads keeps the values. The function
  gives back the registers that the calling convention keeps.
- **Key-value functions (D18):** a carried value leaves beside the key that the
  carried value entered with. Both carried values of a compare follow one test, so
  two equal keys lose no value. A pair whose key equals the padding key of the
  pointer form is the exception that D18 states.
- **The pointer form** has a proof for every length that the binding accepts. The
  lanes behind the values count as values of the network, and the answer of a
  shorter slice has to be the answer of the whole array, so one proof of the network
  serves all lengths.
- **The multi form** runs on two arrays. The loop repeats one body, and the proof
  does not cover the count of the arrays by itself.
- **What the proof takes for granted:** the model of each instruction, and
  `sortnet-network`. Two tests plant faults that the proof has to find: a wrong bit,
  lane, sign, address or register, and a listing without one of the instructions,
  for each instruction in turn.
- **Floats** rank as D3 says. Where a listing compares with the float instructions
  of the type, the proof holds for values that are no NaN and not `-0.0`.

## D31. A checker with a theorem

**A second checker proves the x86 listings of integer keys, and a theorem covers the
checker.** The proof of D30 rests on the Rust code of `sortnet-prove`. A fault in the Rust
code could let a wrong listing pass, and no test rules such a fault out. The folder `proofs/`
therefore holds a checker in Lean, a language whose compiler checks proofs about programs.

- **The theorem says:** a listing that passes the check gives the right answer on the
  machine of `proofs/SortnetProofs/Machine.lean`. The theorem covers every input, every
  other byte of the caller, and the registers that the calling convention keeps. For the
  multi form, the theorem covers every count of arrays and every stride, by induction over
  the turns of the loop.
- **An instruction is a list of effects.** The table in `proofs/SortnetProofs/X86.lean` gives
  the effects, and the theorem holds for every list of effects. A new instruction needs a
  line in the table and no new proof.
- **A search stands outside the theorem.** The search proposes the network behind a listing,
  and a wrong network makes the check fail.
- **What the theorem takes for granted** is short enough to read: the machine, the table of
  the instructions, the reader of the assembly text, and the statement of the promise.
  `proofs/README.md` names each file.
- **The coverage** is every AVX2, SSE4.2 and AVX-512 listing of integer keys without carried
  values. D30 stays the proof of floats, key-value functions and Arm listings.
- **Lean is no requirement of the project.** `cargo test` and `cargo xtask` run without Lean.
  A maintainer runs the checker by hand, as `proofs/README.md` says.
