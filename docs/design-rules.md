# Design rules

The rules are normative for all code in the repository. Rules 1 to 12 have code
in `crates/`, `dialect/` and `xtask/`. Rule 13 is a prohibition and has no
code. The type and function names of the examples illustrate a rule: where the
code spells a name differently, the code decides. Cite the rules by number in
review.

Three other documents hold rules that the design rules do not repeat:

- [`development.md`](development.md): the toolchain, and RTTI being off.
- [`code-style.md`](code-style.md): speed first, readable MLIR, comments,
  reuse, and generated code.
- [`design.md`](design.md): the design decisions, such as the float order (D3),
  the minimal dialect (D1, D2) and checking in one generated listing (D7).

| Rule                                               | Apply when                                                               |
| -------------------------------------------------- | ------------------------------------------------------------------------ |
| 1. The promise of a network is the type            | a value is a network                                                     |
| 2. Validate once, at the edge                      | a value comes from a file, from parsed IR, or from a caller of the project |
| 3. Pick the invariant that deletes an error        | a later error case cannot happen if a constructor checks more            |
| 4. A policy parameter is an enum                   | a parameter or an attribute selects a policy                             |
| 5. Match a closed set exhaustively                 | code matches or switches on an enum of the project                       |
| 6. `Option`, not an in-band sentinel               | one value in the range would mean "absent"                               |
| 7. Start every new item private                    | a change adds any item                                                   |
| 8. Generated output is a pure function of source   | code writes a file that `cargo xtask gen` produces                       |
| 9. Pin every format with a test                    | another program or person reads the format                               |
| 10. Unsafe code stays in one module                | Rust calls generated code                                                |
| 11. Errors are typed variants                      | a change adds an error                                                   |
| 12. Random input comes from one seeded generator   | a test or benchmark draws a random value                                 |
| 13. No environment variable configures the project | a change adds a setting, or a default for a folder or a tool             |

## 1. The promise of a network is the type

**Pattern: newtype.** Five kinds of network share one shape, a list of layers
of pairs, but each kind promises something else:

| Type               | Promise                                                           | Built by                                                             |
| ------------------ | ----------------------------------------------------------------- | -------------------------------------------------------------------- |
| `Network`          | The network applies the compares. Nothing about the result.       | Anything, including pruning                                          |
| `SortingNetwork`   | The network sorts every input.                                    | Reading `data/sort-*.txt`, or a check that proves the promise        |
| `MergeNetwork`     | The network sorts every input whose two parts are sorted.         | `MergeNetwork::batcher`, or reading a merging file                   |
| `SelectionNetwork` | The network moves the `top` largest values onto the top channels. | `selection` appends proved rounds, `prove` tests the zero-one inputs |
| `GroupSorter`      | The network sorts each group of positions.                        | `columns` copies a sorter onto the groups, `merge` adds a proved round |

A pruned network sorts only the inputs that meet some known facts. A pruned
network is a plain `Network`, so the compiler keeps a pruned network away from
code that needs a sorter. The dialect cannot tell the kinds apart, because the
one op of the dialect applies any network (design decision D2). So the tool
that writes a sort function asks for a `SortingNetwork`, and the Rust type is
the only guard.

```rust
pub struct Network {
    layers: Vec<Layer>,
}
pub struct SortingNetwork(Network);

impl SortingNetwork {
    pub fn network(&self) -> &Network {
        &self.0
    }
}
```

A sorter gives up the promise for free through `network()`. The way back is
a check. Do not add `From<Network> for SortingNetwork` or `DerefMut`: either
addition makes the promise without the check. A function that only reads the
layers takes `&Network`.

**Known limitation.** The zero-one principle says that a network sorts every
input if the network sorts every input of zeros and ones. Testing all inputs of
zeros and ones is feasible up to about 32 inputs. Above 32 inputs, random
inputs can find a fault but cannot prove the absence of a fault. A
`SortingNetwork` above 32 inputs therefore comes only from `data/`, whose
source proved the network, or from a construction with a proof, such as
Batcher's merge. A construction proves more than 32 inputs with the per-group
proof of `GroupSorter`. `GroupSorter` checks each merge round on the two
groups that the round joins. The check takes `(a + 1) * (b + 1)` inputs for
groups of `a` and `b` positions, where a check of every input of zeros and
ones takes 2 to the power of `a + b`. `SortingNetwork::matrix` builds the
matrix sorter with the per-group proof, so a matrix network of 64 or 128
positions carries a promise that no random check could give.

## 2. Validate once, at the edge

**Pattern: parse, don't validate.** A function that takes a checked type
cannot receive an unchecked value. The project has three edges:

| Edge                                           | Checks                                                   | What code after the edge may assume            |
| ---------------------------------------------- | -------------------------------------------------------- | ---------------------------------------------- |
| The `data/` reader of the network library      | The format, the header counts, the pair rules            | Every `Pair` and `Layer` is valid              |
| The MLIR attribute parser and the op verifiers | The pair rules; the network size equals the vector width | The lowering patterns meet only valid IR       |
| The safe Rust wrappers of generated functions  | The array length, by type; the CPU features, once        | The generated code runs without further checks |

The verifiers also check that a payload and the carried vector of the payload
come as a pair of one width, so a key-value lowering never sees one without
the other.

The LLVM build has assertions off, so an `assert` in a pass compiles to
nothing. The verifier is the only check that runs. Put everything that a
lowering pattern relies on into a verifier.

A type guarantees exactly what the constructor of the type checks. A `Layer`
has disjoint pairs within range. The guarantee says nothing about whether the
network of the layer sorts.

## 3. Pick the invariant that deletes an error

Ask which later error branch a stricter constructor would delete, and choose
the stricter constructor.

- `Pair::new` requires `i < j`, and `Layer::new` requires disjoint pairs.
  With both requirements, the layer permutation swaps each pair, and a second
  application of the permutation restores the order. `Layer::permutation` and
  `Layer::select_mask` then return values, not `Result`.
- The aligned form of a generated function takes `&mut Aligned<[i32; 16]>`, not
  `&mut [i32]`. The length is part of the type, so no length error exists.
  - The three multi forms take a slice of arrays, a slice of `Aligned` arrays,
    or one flat slice and a stride. Each multi form takes the count of arrays
    from the length of the slice.
  - The type also keeps design decision D4: the code never reads past the end
    of the aligned object. A listing loads an array in whole 64-byte blocks,
    so a load of a short array also reads the bytes behind the last value. The
    bytes behind the last value are the padding of the `Aligned` object that
    the caller handed over.
  - `Aligned` is `#[repr(C, align(64))]`, so the 64-byte alignment that design
    decision D6 requires is part of the type too, and no unaligned array can
    reach an aligned move.
  - The multi form sorts the last array of the slice of the caller through the
    single-array method, on a copy in a separate `Aligned` object. So no multi
    method reads past the end of what the caller owns.
- The verifier rejects a network whose size differs from the vector width.
  The lowering then has no mismatch case to handle.

The invariant lives in the constructor. Never add an unchecked constructor
guarded by a `debug_assert`: a release build would then build bad pairs
without any message.

## 4. A policy parameter is an enum

`sort(values, Order::Descending)` reads at the call site.
`sort(values, true)` does not. A named enum also leaves room for a third
case. The policy enums of the project are `Order` and `Signedness` in the op,
and `Element` in the generator. The op `sortnet.apply` carries the order and
the signedness as enum attributes (design decisions D2 and D3).

In MLIR, a policy is an enum attribute defined in TableGen, never a
`BoolAttr` or a `UnitAttr`:

```tablegen
def Sortnet_Order : I32EnumAttr<"Order", "the order of a sort", [
    I32EnumAttrCase<"Ascending", 0, "ascending">,
    I32EnumAttrCase<"Descending", 1, "descending">]> {
  let cppNamespace = "::mlir::sortnet";
}
```

The op then prints `{order = descending}`, not `{descending}` or
`{ascending = false}`.

A bool that answers a question stays a bool: `is_sorted`.

## 5. Match a closed set exhaustively

`Element` has one case per element type. A new case must fail the build at
every place that decides something per type: the float key mapping, the choice
of min and max ops, the exported function name, and the benchmark rows. A
wildcard arm hides such a place.

- **Rust:** no `_ =>` arm on an enum of the project. Clippy's
  `wildcard_enum_match_arm` lint enforces the rule.
- **C++:** a `switch` over an `enum class` of the project has no `default`.
  LLVM's CMake flags raise MSVC warning C4062 ("enumerator not handled in
  switch") to warning level 1, so a missing case warns. Follow the switch with
  `llvm_unreachable`.

**Skip** the rule for an upstream MLIR enum, such as `arith::CmpIPredicate`.
A new LLVM release may add cases that the project does not use.

## 6. `Option`, not an in-band sentinel

A sentinel lies in the range of real data, so a missing check reads as a real
value. Two places invite a sentinel:

- **A network lookup for a width without a network** returns `Option` in Rust
  and `std::optional` or `FailureOr` in C++. The lookup never returns an empty
  network: an empty network is valid, because one input needs no compare.
- **The partner of a position in a layer** is `Option<u16>`. Inside the
  library, "the partner is the position" must not mean "no partner". The
  permutation vector for the hardware does map an unpaired position to the
  position. The self-map is the output encoding, built in the last step.

## 7. Start every new item private

The `dead_code` lint never fires on a public item, so unused public functions
pile up unseen. Declare a new item private and widen the item only for a
caller that needs the item.

- **Rust:** private or `pub(crate)`. The `unreachable_pub` lint reports a
  `pub` item that no other crate can reach.
- **C++:** rewrite patterns and helper functions go in an anonymous
  namespace. A library exports only the op and attribute classes and the
  `populate...Patterns` and `register...` functions of the library.
- **MLIR library:** a shared building block is `func.func private`
  (`code-style.md` section 3), so `--symbol-dce` removes the unused blocks.

An item joins the public API of the network library by decision, never by
default.

## 8. Generated output is a pure function of source

**Pattern: reproducible build.** `cargo xtask gen` (design decision D7) rewrites
the checked-in listing in place, so a reviewer sees the listing in the
diff. Output that depends on anything but the source shows in the diff, at
random.

- **No unordered iteration when writing output.** Do not iterate a
  `HashMap`, a `std::unordered_map` or a `DenseMap` to write a file. Sort
  first, or use `BTreeMap` or `std::map`.
- **No machine facts in a generated file:** no time, user name, machine name
  or absolute path.
- **Every tool flag lives once, in xtask.** A second copy of the `llc` flags
  drifts.

A toolchain update changes the output on purpose. `code-style.md` section 4
gives a toolchain update a separate commit.

## 9. Pin every format with a test

A format that another program or person reads gets a test in the commit that
defines the format.

| Format                                 | Reader                                                                    | The test                                                           |
| -------------------------------------- | ------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| The `data/` files                      | The network library, the tools, a person comparing with Dobbelaere's list | Reading and writing each file keeps the header line and the layers |
| The network attribute text             | MLIR tests, a person reading the IR                                       | `sortnet-opt` prints back exactly the parsed text                  |
| Exported function names and signatures | The Rust bindings, other projects                                         | A test checks that each feature set holds a listing of each function |
| The benchmark CSV columns              | `cargo xtask bench --compare`, spreadsheets                               | A test checks the header line                                      |

The exported names come from the catalog in xtask, and
the test `each_folder_holds_exactly_the_listings_that_a_run_writes` of xtask checks
the names.

Renaming an exported function or a CSV column breaks every reader of the name.
Make such a change in a separate commit.

## 10. Unsafe code stays in one module

Rust calls the generated assembly, which the Rust compiler cannot check. All
the `extern` declarations sit in one module, written by `cargo xtask gen`.
Every other line of the library that needs `unsafe` stands in one hand-written
module, `crates/sort-functions/sortnet-mlir/src/raw.rs`. Every other module
denies `unsafe_code`.

- Every function of `raw.rs` that another module calls is safe to call. The
  precondition of the function is a capability token, which a caller cannot
  make, a slice, or an array whose length the type carries.
- A private helper of `raw.rs` may be an `unsafe fn` with a `# Safety`
  section, where a step walks registers through a slice by pointer and a
  check per register would cost the time that the step exists to save.
- A test and a benchmark program keep one module for each kind of
  step outside safe Rust: a system call, a call of a rival library, a kernel
  listing. The `allow(unsafe_code)` of each module names the reason in
  `reason`.

**Pattern: capability token.** The generated code exists at seven CPU
feature sets (design decision D6). A CPU that lacks a feature set stops with an
illegal-instruction fault when the CPU runs the code of the feature set. A
check on every call costs time in a sort that takes a few nanoseconds. So the
check runs once and returns a token, a value of size zero that proves the CPU
has the feature set. Only the token offers the sort functions of the feature
set. Each feature set has one token type: `Avx512`, `Avx512Fp16`, `Avx102`,
`Avx2`, `Sse42`, `Neon` and `Sve2`. The portable Rust code needs no token and
no `unsafe`.

```rust
#[derive(Clone, Copy)]
pub struct Avx512(());

impl Avx512 {
    pub fn detect() -> Option<Avx512> { ... }

    pub fn sort_i32_16_asc(self, values: &mut Aligned<[i32; 16]>) {
        // SAFETY: the array holds 16 values at a 64-byte boundary, and the
        // token proves that the CPU has the AVX-512 extensions the code uses.
        unsafe { sortnet_sort_i32_16_asc_avx512(values.0.as_mut_ptr()) }
    }
}
```

The x86 listings follow the System V calling convention on every target, so the
declarations of the x86 listings are `unsafe extern "sysv64"`. A listing is one
text for both systems (design decision D6), so the declaration names the
convention outright rather than saying the C convention, which on Windows is the
Win64 convention and would save every vector register. The Arm listings build
for AArch64 Linux, whose convention is the C convention, so the declarations of
the Arm listings are `unsafe extern "C"`.

A plain function, such as `sortnet::sort_i32_16_asc`, picks the best token
once and keeps the token, for callers that do not want to hold a token. Every
`unsafe` block has a `// SAFETY:` comment that names the facts that the block
relies on. Clippy's `undocumented_unsafe_blocks` lint enforces the comment. The
benchmark times the method of the token, so the benchmark measures the real
call.

The benchmark also calls C++ code: Intel's x86-simd-sort, for comparison
(design decision D9). Rule 10 holds for the C++ code too. The declarations of
x86-simd-sort sit in one module, `crates/tools/sortnet-bench/src/xss.rs`, and a
separate token, `Xss`, proves that the CPU runs the build of x86-simd-sort.

## 11. Errors are typed variants

A caller can match a variant and act on the variant. A string allows neither.

- **The network library** has one `thiserror` enum. A parse error carries the
  file name and the line number. A failed check carries the input that the
  network did not sort, so the failure can be repeated.
- **The dialect** reports each verifier condition with a separate
  `emitOpError` message. Each message has a test that uses
  `expected-error` and `--verify-diagnostics`, run by the Rust test runner
  of design decision D8.
- **A command-line tool**, such as xtask, may add context to an error at the
  top level of the tool. A library never returns a string as an error.

The error enums of the project are closed sets, so rule 5 applies: a caller
matches every variant.

## 12. Random input comes from one seeded generator

**Pattern: seam**, a place where a test can change what the code does
without editing the code. Tests and benchmarks draw random input: integer
arrays for networks above 32 inputs, arrays for the execution checks, and
the benchmark input. A failure helps only if the failure can be repeated.

- **All random input comes from one generator type**, created from an
  explicit seed.
- **A failing test prints the seed.** The seed is the constant `SEED`, so the
  run of the test repeats unchanged. A benchmark program that draws random
  input takes `--seed <n>` on the command line, and starts from `SEED` without
  the option.
- **The float generator includes the special values** that the execution checks
  need: NaN with both signs and several payloads, both infinities,
  `-0.0`, `+0.0` and subnormal numbers.
- **Clippy's `disallowed_methods` lint** bans the unseeded entry points of
  the random number crate outside the generator. Open: the repository holds no
  `clippy.toml`, so the ban is a convention and not a lint.

**Skip** the seam for the benchmark timer. The timer measures real work, so the
timer reads the real clock.

## 13. No environment variable configures the project

**Pattern: explicit configuration.** A setting in the shell environment does
not show in the command, in the commit or in the log. Two runs of one command
can differ, and nothing on the page says why. A setting must show in the
command that uses the setting.

- **A setting is a command line option or an argument.** A `cargo xtask`
  command, a benchmark program, a script and a research program each read a
  setting from the command line. Every Rust program of the project reads the
  command line with `clap`, which prints the usage for `--help` and refuses an
  unknown option or a value it cannot read. A script prints the usage for
  `--help` and refuses an unknown option.
- **Or a setting is a fixed place.** A folder that would be a setting stands at
  one path that follows from the repository: the dialect build folder is
  `dialect-<worktree folder>`, and an optional checkout of another project
  stands in `third_party/<name>`.
- **Or a setting is a constant in the code.** A test takes the seed from the
  constant `SEED`.
- **No code reads an environment variable that the project names.** Rust code
  has no `std::env::var` or `var_os` of such a name, C and C++ code has no
  `getenv`, and a script has no `$env:NAME` and no `${NAME:-default}`. A review
  rejects a new `SORTNET_*` variable.
- **Variables of other programs stay.** Such a variable is input from the
  system or output for another program, and holds no setting of the project.

| Variable                                                            | Reason to stay                                                         |
| ------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| `CARGO_MANIFEST_DIR`, `OUT_DIR`, `CARGO_CFG_*`, `CARGO_PKG_VERSION` | Cargo gives the variables to a build script and to `env!`              |
| `CARGO`                                                             | Cargo names the cargo program for the programs that cargo starts       |
| `CUDA_PATH`, `TMPDIR`, `VSCMD_ARG_TGT_ARCH`                         | The system or an installer sets the variables, and a search reads the variables |
| `PATH`, `CC`, `CXX`, `CMAKE_PREFIX_PATH`, `CMAKE_TOOLCHAIN_FILE`    | `tools/mlir/env.ps1` sets the variables for the tools of one PowerShell session |
| `CARGO_TARGET_DIR`                                                  | Cargo builds into the folder that the variable names, and xtask looks for the programs there |

To check, run
`git grep -n -E 'env::var|var_os|getenv|\$env:|\$\{[A-Za-z_]+:[-=?+]'` and
compare each hit with the table.

## Rules that the project does not need

| Rule                                    | Reason                                                                                                                         |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| Typestate for a required order of steps | MLIR's pass pipeline fixes the order of the lowering steps. The capability token of rule 10 is the only proof value that pays. |
| One helper per lock                     | The project holds no locks.                                                                                                    |
| Read time through a seam                | Only the benchmark reads the clock, and the benchmark must read the real clock.                                                |

## Reading list

- Donald Knuth, _The Art of Computer Programming_, volume 3, section 5.3.4,
  "Networks for sorting". The zero-one principle. Rule 1.
- Martin Fowler and Kent Beck, _Refactoring_, 1999. Rule 1.
- Yaron Minsky, _Make illegal states unrepresentable_, around 2011. Rules 1,
  3, 4 and 6.
- Alexis King, _Parse, don't validate_, 2019. Rules 2 and 3.
- The Reproducible Builds project, `reproducible-builds.org`. Rule 8.
- The MLIR documentation, "Operation Definition Specification" and
  "Diagnostic Infrastructure". Rules 4 and 11.
- Michael Feathers, _Working Effectively with Legacy Code_, 2004. Rule 12.
