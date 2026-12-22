# Benchmarking

The document says how a stored nanosecond comes about. The document follows one
sort function from the network of the function to the row in
`bench/results/<cpu>.csv`. [bench/README.md](../bench/README.md) explains the
results files, the columns, and what makes a row trustworthy.

## Two commands

| Command             | LLVM tools                                         | Result                                                                     |
| ------------------- | -------------------------------------------------- | -------------------------------------------------------------------------- |
| `cargo xtask gen`   | `sortnet-opt`, `mlir-translate`, `llc`, `llvm-mca` | the listings, the Rust bindings and the modelled counts under `generated/` |
| `cargo xtask bench` | none                                               | rows in `bench/results/<cpu>.csv`, and the "Speed" tables in `README.md`   |

A listing is the assembly text of one sort function. No LLVM tool runs while
the numbers are taken. `cargo xtask bench` builds a program that calls the
machine code of the listings that `cargo xtask gen` wrote to disk. The built-in
assembler of the Rust compiler turns the listings into an object file. A row
therefore describes the listing that is on disk. A change to a pass or to `llc`
shows up only after `cargo xtask gen` runs again. The runner stamps each row
with the version of the toolchain on the machine, so a stored row stays
traceable to the listings that the row timed.

## Step 1: `cargo xtask gen` writes the listings

For each function, at each CPU feature set, in each form:

1. **Pick a candidate network.** `xtask/src/catalog/networks.rs` holds the rule of design
   decision D1. When the values fit in one register, the network of `data/` for
   the length of the array is the first candidate, and the bitonic sorter of
   the register is the second candidate. Otherwise the matrix network of
   `registers × lanes` is the first candidate, and a `data/` network of the
   length, when one exists, is the second candidate.
2. **Write the stage-1 MLIR as text.** One `sortnet.apply` op carries the
   network, the order and the signedness, and the form decides how the function
   reads and writes the array (`stage1` and the three sibling functions in
   `xtask/src/catalog/stage1.rs`).
3. **Lower the op.** `sortnet-opt` runs the pass of the feature set, for example
   `--sortnet-to-vector=avx512-permute=intrinsic avx512-hide-mask=hidden register-bits=512`,
   in the pipeline `PIPELINE` of `xtask/src/generation/tools.rs`.
4. **Translate and compile.** `mlir-translate --mlir-to-llvmir` turns the MLIR
   into LLVM IR, and `llc` turns the LLVM IR into a listing with the target
   flags of the feature set from `FEATURE_SETS`.
5. **Clean the listing.** `listing::clean_for` renames the symbol, prefixes
   every local label with the symbol, and drops the directives that the Rust
   assembler rejects. `clean_for` also zeroes a register in front of an
   instruction that builds all ones by reading the register
   (`xtask/src/listing.rs`).
6. **Model the listing.** `llvm-mca` models the raw listing and returns cycles
   per call, where the feature set has a scheduling model. Where a function has
   two candidates, the generator keeps the candidate that the model calls
   fastest (design decision D22).

The files that `cargo xtask gen` writes:

| File                                   | Written by                                     | Holds                                                                    |
| -------------------------------------- | ---------------------------------------------- | ------------------------------------------------------------------------ |
| `generated/mlir/<name>.sortnet.mlir`   | the generator, as text                         | the function around one `sortnet.apply` op                               |
| `generated/mlir/<name>.llvm.mlir`      | `sortnet-opt`                                  | the function in the LLVM dialect                                         |
| `generated/mlir/<name>.ll`             | `mlir-translate`                               | LLVM IR                                                                  |
| `generated/asm/<feature_set>/<name>.s` | `llc`, then `listing::clean_for`               | the listing that ships                                                   |
| `generated/rust/<feature_set>.rs`      | the generator                                  | the declarations of the listings and the methods of the token            |
| `generated/rust/sort_functions.rs`     | the generator                                  | one line per function, the list that the tests and the benchmark read    |
| `generated/instruction-counts.md`      | the generator, from the listing and `llvm-mca` | instruction counts and modelled cycles per call                          |
| `generated/selection.md`               | the generator                                  | the candidates of each function and the kept candidate                   |

The symbol of a listing holds the crate version, and
`crates/sort-functions/sortnet-mlir-avx512/build.rs` refuses bindings written
for another version. Two versions of the crate then link side by side, where
equal symbol names would fail at link time with a less clear message.

## Step 2: `cargo build` assembles the listings

The steps name the AVX-512 crate. The crate of every other feature set builds
alike.

1. `crates/sort-functions/sortnet-mlir-avx512/build.rs` reads the listings of
   the feature set from `generated/asm/avx512/` in name order and joins the
   listings into one file in `OUT_DIR`. For a target other than Windows the
   script drops the `.seh_` lines. The `.seh_` lines describe the frame of a
   function to the Windows exception handling, and the ELF assembler rejects the
   lines.
2. `crates/sort-functions/sortnet-mlir-avx512/src/asm.rs` hands the joined file
   to `global_asm!` with `options(raw)`. The built-in assembler of the Rust
   compiler assembles the text, so the build needs no LLVM tool.
3. The build script also copies the bindings of the feature set,
   `generated/rust/avx512.rs`. The bindings declare each listing
   `extern "sysv64"` and add one method per sort function to the capability
   token of the feature set (`xtask/src/bindings/methods.rs`). Every item of the
   bindings carries `#[cfg(sortnet_asm_x86)]`. The build script sets
   `sortnet_asm_x86` for the crate, so the rule for the targets of an
   instruction set stands once, in `xtask/src/build_script/asm_cfg.rs`.
4. A caller needs the token to reach a method, and `Avx512::detect` returns a
   token only when the CPU has the instructions that the `llc` flags of the
   feature set name. The benchmark therefore times only listings that the
   machine runs, and a feature set that the machine lacks adds no rows. The
   module of the token holds the only `unsafe` call to a listing
   (`docs/design-rules.md` rule 10).

## Step 3: `cargo xtask bench` times the listings

`xtask/src/bench.rs` builds `sortnet-bench` with `cargo rustc --release` in 8
layouts, each with the functions at other addresses
(`xtask/src/bench/layouts.rs`). The runner starts each build twice, one process
after the other, on one logical processor at high priority. The middle of the 16
processes is the time of a row (design decision D9).

- On Windows the runner pins a PowerShell process to logical processor 2,
  because the system sends most interrupts to processor 0, and the program
  inherits the affinity.
- On Linux the runner uses `taskset`.
- On a machine with two kinds of core, the runner takes the online core whose
  `cpuinfo_max_freq` is highest. The run names the core type from the part
  number in `midr_el1`, so a run on a small core cannot read like a run on a
  big core.
- The linker is the `lld` of the Rust toolchain on both systems, so a layout needs
  no other tool. The timed code stands in the library of `sortnet-bench`, so a
  layout costs one link and no compilation.
- The runner stops a program that runs past 30 minutes.

The program, `crates/tools/sortnet-bench/src/sorts.rs`:

1. `include!` reads `generated/rust/sort_functions.rs`, so the list of timed
   functions is generated with the functions. A new sort function needs no edit
   in the benchmark.
2. One macro call expands to one timing function per sort function. A timing
   function times the sort function at the CPU feature sets of the sort
   function and at no other. Each timing function stands alone because the
   compiler needs over ten minutes to optimize one function that holds all
   sort functions. `measure` stays `#[inline(never)]`, so each timing loop
   compiles as a small separate function.
3. Before timing anything, `timing::check` sorts random values once and compares
   the result with the reference sort. A sort that disagrees panics, because the
   time of a wrong sort means nothing.
4. The program times two modes. **Throughput** sorts many independent arrays
   one after the other, so the machine can overlap one call with the next.
   **Latency** sorts one array in place, so each call waits for the result of
   the call before.
5. `crates/tools/sortnet-testkit/src/timing.rs` calibrates every timed block:
   the harness doubles the number of calls until one block lasts at least
   50 µs, capped at 65536 calls. A process times five such blocks of each row by
   default, and the fastest block is the time of the process.

The rows:

| `implementation`                            | What the row times                                                                              |
| ------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| `sortnet-avx512` and the other feature sets | one generated listing, called through the token of the feature set                              |
| `sortnet-sort`                              | the drop-in `sort` of design decision D21, which sorts the slice of the caller with the listings of the best feature set of the processor, in the throughput mode only |
| `rust-sort_unstable`                        | Rust's sort, ascending and in the throughput mode only                                          |
| `x86-simd-sort`                             | Intel's AVX-512 sort, which `crates/tools/sortnet-bench/build.rs` compiles with the `cc` crate  |

The program prints the rows to stdout and the progress to stderr.
`xtask/src/bench.rs` adds the columns that describe the run: the commit, the
LLVM version, the processor and the date. `bench.rs` merges the new rows into
the results file of the processor, keeps the rows that the run did not
measure, and rewrites the text between the two markers in `README.md`.

## What stays out of a timing run

- **No lowering.** The timed program runs no LLVM tool. `cargo xtask bench` asks
  `llvm-config --version` once, for the `llvm` column, and stores `unknown` on a
  machine that holds no toolchain. The rows describe the listings on disk, so a
  stale `generated/` gives stale rows, not a fresh lowering.
- **No run-time choice of code**, except that the drop-in `sort` picks the
  smallest generated size that holds the slice (design decision D21).
- **No comparison of candidates at run time.** Only
  `crates/tools/sortnet-select` compares candidates, and
  `cargo xtask search` builds the program (design decision D22).
  `sortnet-select` assembles every candidate of a function under a separate
  name and times the candidates in the throughput mode. The program alternates
  the candidates from one pass to the next, so a slow phase of the machine
  slows all candidates alike. `sortnet-select` uses the loop of the benchmark,
  `crates/tools/sortnet-testkit/src/timing.rs`, so the two programs measure
  alike.
