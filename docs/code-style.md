# Code style

The rules apply to every file in the project: the dialect definition, the C++
passes, hand-written MLIR, the Rust code and the scripts. Read the rules before
writing code.

The three requirements, in order of priority:

1. **Speed first**, then the most abstract form.
2. **Human-readable** MLIR and code.
3. **Reuse** through the libraries of the project. Never keep two copies of one
   step.

## 1. Speed first, then the most abstract form

Speed is the first requirement (`docs/design.md`). Between two forms that
measure equally fast, take the more abstract form, so that the CPU and the GPU
lowerings share as much as possible.

- **The dialect says what, not how, and nothing more.** `sortnet.apply`
  states which compares to apply to a vector. How a layer becomes
  instructions is the business of the lowering. Memory, alignment, the calling
  convention and the choice of network stay outside the dialect (design
  decisions D1 and D2).
- **Lower through the most abstract upstream dialects:** `vector` and `arith`
  on the CPU, `gpu` and `arith` on the GPU. Use `llvm.*` operations, x86
  intrinsics or NVVM operations only where no upstream operation expresses the
  step equally fast.
- **Target-specific code stays in the last, thin step.** The CPU and the GPU
  lowerings share the expansion of a network into layers. Only the code for
  one compare-exchange layer differs per target.
- **One lowering for all element types and widths.** The element type, the
  signedness and the order are parameters. No per-type copies of a pattern.
- **Declarative before hand-written C++.** Define ops, attributes, assembly
  formats and verifiers in TableGen (ODS). Write a rewrite as a declarative
  pattern where a pattern suffices, and in C++ only where no pattern suffices.
- **When the abstract form is slower, use the lower form**, and say why in a
  comment beside the code, with the measured numbers.

## 2. Human-readable MLIR and code

A reader who knows sorting networks but little MLIR must be able to follow the
IR, both what goes into a lowering and what comes out.

### The dialect

- **Every op and attribute has a custom assembly format.** The generic form
  never appears in tests or examples, except in a verifier test of an op that
  the custom format cannot write, such as a payload operand without its type.
- **The network attribute prints in the text format of `data/`**, after the
  input count, for example
  `#sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>`, so a reader
  can compare the attribute with the data file line by line. A plain, sorting
  or merging network prints the input count and one pair list per layer. A
  selection network prints the input count and the pair lists too, then the
  positions that the result must get right (`keeps=`) and the layers that need
  one end of each pair (`upper_only=` and `lower_only=`).
- **A network prints once, as an alias** at the top of the file
  (`#network16 = #sortnet.network<16, ...>`), and every use names the alias
  (`network = #network16`). The dialect provides the alias names through MLIR's
  `OpAsmDialectInterface`. A large network, such as the 128-input network with
  1,435 pairs, must never repeat inline.
- **The op names the result**, through MLIR's `OpAsmOpInterface`:
  `%sorted`, not `%0`.

### What a lowering produces

- **Every value that a lowering creates gets a name location** that says what
  the value holds, per layer: `loc("layer3_partner")`, `loc("layer3_min")`,
  `loc("layer3_max")`, `loc("layer3")`. Printed with
  `mlir-opt --mlir-use-nameloc-as-prefix`, the IR then reads
  `%layer3_min = arith.minsi ...` instead of `%17 = arith.minsi ...`. Tests and
  checked-in IR use the flag.
- **The operations of one layer stay together**, in network order, so the IR
  reads as the network does.

### Hand-written MLIR (tests, examples, libraries)

- **The name of a value says what the value holds**, not the type or the
  position: `%partner`, `%lower_half`, not `%v3`, `%tmp` or `%x_i32`. Short
  names are fine for constants: `%c4`, `%zero`.
- **A constant is named once, at the top of the function.**
- **A file opens with one paragraph**: what the file computes, and for a test,
  the invariant that the test guards.
- **A comment states what is not obvious from the code**: an invariant, a
  measured reason, or a constraint that the code depends on. A comment does
  not restate the operation.
- **A function that does not fit on one screen, about 60 lines, is split
  into named helpers.** Helpers cost nothing at run time, because the build
  inlines every helper (section 3).

### C++ and Rust

- **Names say what a thing is**, in full words: `networkLayers`, not `nl`;
  `layer_count`, not `lc`.
- **No `using namespace`, in a header or in a source file.** A reader then sees
  where each name comes from, and no name can change meaning when a header is
  added. Code of the dialect sits inside `namespace mlir::sortnet`, where the
  names of `mlir` and `mlir::sortnet` need no prefix. A file outside
  `namespace mlir::sortnet` writes the full name, such as `mlir::Value`. Names
  of another module of the dialect carry the namespace of the module, such as
  `planner::planLayers`.
- **C++ braces every body of `if`, `else`, `for` and `while`**, even a body of
  one statement. A line added later then cannot fall outside the body by
  mistake. The opening brace stays on the line of the keyword, and the body
  goes on separate lines. Rust requires the braces.
- **`rustfmt` sets the Rust layout**, with the settings of `.rustfmt.toml`.
  Run `cargo fmt` on every changed Rust file. `rust-toolchain.toml` pins the
  Rust release, so every machine runs the same `rustfmt` and the same clippy.
  Open: no `cargo xtask` command runs `cargo fmt --check` yet.
- **Rust compiles without a clippy warning**, with the lints of the workspace
  `[lints]` table in `Cargo.toml`. Open: no `cargo xtask` command runs clippy
  yet.
- **`clang-format` sets the C++ layout.** The file `dialect/.clang-format`
  holds the LLVM style, which MLIR uses, with `InsertBraces`. Run
  `clang-format -i` on every changed C++ file. `cargo xtask test-mlir` fails
  when a file differs from the output of `clang-format`.
- **C++ compiles without a warning.** The dialect builds with `/W4 /WX` on
  MSVC and `-Wall -Wextra -Werror` elsewhere. The LLVM and MLIR include folders
  count as system headers, so the warnings of the LLVM and MLIR headers stay
  out. Fix the cause of a warning, and never silence a warning. A new compiler
  release can add warnings, and the fix then belongs in the change that
  updates the compiler.
- **`[[nodiscard]]` marks a function whose result must be read**, such as a
  function that returns a `Value`, a plan or a table of lanes. `LogicalResult`,
  `FailureOr` and `ParseResult` already carry the attribute, so a dropped
  failure does not compile.
- **`static_assert` states a fact that the code relies on** when the compiler
  can check the fact, such as a lane count that divides a register width.
  Prefer `static_assert` to a comment that states the fact.
- **Loop over a range, not over an index**, when the body does not need the
  index: `for (int64_t layer : llvm::seq<int64_t>(0, count))`,
  `llvm::enumerate` when the body needs the index, and `llvm::all_of` or
  `llvm::any_of` for a test over a range. A loop with a counter stays where the
  body steps by more than one or walks two positions at once.
- **A number that carries meaning has a name.** `512`, `256` and `128` are
  register widths, so each width becomes a `constexpr` value with a doc
  comment. A literal stays where the meaning is plain from the line, such as
  `0`, `1` or `2 * size` for a pair.
- **Mark `const` whatever does not change**: a local that is never assigned
  again, a parameter taken by reference that the function only reads, and a
  member function that changes no member.
- **Use the LLVM containers in the passes**: `SmallVector` and `DenseMap`
  instead of `std::vector` and `std::map`, `StringRef` instead of
  `const std::string &`, and `llvm::function_ref` for a callback that is not
  stored. The LLVM containers avoid a heap allocation for small sizes.
- **`explicit` on a constructor that takes one argument**, so that a value never
  converts by accident.
- **Doc comments follow the writing rules** of ISO 24495-1 plain language:
  full sentences, active voice, no history of past bugs.

## 3. Reuse through the libraries of the project

Code that a second place needs moves into a library, in the change that adds
the second place. Two places never carry separate copies of one step. Before
writing a step, search the libraries for the step.

### MLIR library

- **Shared MLIR building blocks are private functions** in
  `mlir/lib/<topic>.mlir`: `func.func private @name(...)`, called with
  `func.call`. The build merges the library into each file that uses the
  library, then runs `--inline --symbol-dce`, so no call survives. Open: the
  repository holds no `.mlir` library file, so no file uses the pattern today.
  The pattern applies when a second file needs one step.
- **One body, a constant parameter.** Variants that differ in one choice, such
  as ascending or descending, or signed or unsigned, share one private body
  that takes the choice as an argument. Each variant is a thin entry that
  passes a constant. `--canonicalize --sccp` after inlining folds the choice
  away. Check: the generated code of each variant equals code written for the
  one variant.
- **Reuse existing MLIR libraries where a library fits** rather than writing a
  second copy. A helper from another repository is copied with a comment that
  names the source file and the commit of the helper (design decision D13).

### C++ library

- **Network logic lives once**, in the dialect library: reading the network
  attribute, expanding the attribute into layers, computing the shuffle and
  select masks. The CPU and the GPU lowerings call the dialect library.

### Rust library

- **The network library is the only code that reads or writes the `data/`
  format.** Every tool, test and benchmark uses the network library.

## 4. Generated code

`cargo xtask gen` makes every generated file in `generated/`, and only one
listing is checked in (design decision D7).

- **Never edit a generated file by hand.** Change the source and regenerate.
- **Commit the checked-in listing together with the source change** that
  altered the listing, so one commit shows the cause and the effect. The digest
  that `cargo xtask archive` writes belongs in the same commit
  (`development.md`, "Publishing the generated files").
- **A refactor changes no instruction.** When only the shape of the code
  changes, `generated/instruction-counts.md` keeps every count, and the
  checked-in listing keeps every instruction. Only comments and names may
  change.
- **A toolchain update gets a separate commit**, which contains only the
  regenerated listing, so the effect of the toolchain on the code stands apart
  from every other change.
- **Generated code and data keep LF line endings** on every checkout, as
  `.gitattributes` sets, so a byte-for-byte comparison compares like with
  like.
