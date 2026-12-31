# The MLIR manual

The manual holds the tested syntax of the MLIR ops that the project uses, the
C++ and TableGen forms in use, the pitfalls of the toolchain, and two
procedures. The manual serves a reader who knows MLIR from an older release.
Such a reader writes code that does not build at the LLVM release that
`tools/mlir/llvm-releases.txt` names first. Design decision D19 gives the
reason for the manual.

Three documents hold what the manual does not repeat. Read the three documents
first.

- `README.md` and `docs/development.md`: the commands, the toolchain, the
  facts about the LLVM build, and how a network maps to MLIR.
- `docs/code-style.md`: the three requirements, the naming, the comments, and
  the rules for generated files.
- `docs/design-rules.md`: the design rules, cited by number in review.

## How to read the blocks

Every MLIR block of the manual copies lines from a file of `dialect/test/`, and
`cargo xtask test-mlir` runs the file. An HTML comment names the file, and the
test `the_manual_quotes_the_test_files_and_names_what_exists`, in
`xtask/src/manual.rs`, compares every block with the named file, line for line:

```text
<!-- test: dialect/test/network.mlir -->
```

A move to a new toolchain therefore finds a stale entry of the manual: the new
`mlir-opt` prints the op differently, the block stops matching, and the test
fails. Run the test with `cargo test -p xtask`.

A C++ or TableGen block is an excerpt, not a quote. The comment of the block
names the file and the function that hold the excerpt. The test checks three
things beside the blocks of MLIR: every named file exists, every named function
appears in the named file, and every path and every test file that the manual
names exists. A comment of an excerpt reads:

```text
<!-- code: dialect/lib/Sortnet.cpp NetworkAttr::verify -->
```

Outside a fenced block, every path that the manual names in backticks is a file
or a folder of the repository: the manual may name no path that does not exist.
The two folders that a command writes are the exception. A path under `target/`
or under `generated/` belongs to `cargo xtask lower` and `cargo xtask gen`, so
the check of the named paths skips both folders.

Throughout, "the pass" means `--sortnet-to-vector`, and "the driver" means
`sortnet-opt`, which is `mlir-opt` with the dialect and the passes of
`dialect/include/sortnet/Passes.td` added.

# 1. Tested syntax

## The network attribute

The attribute holds an input count and one bracketed list of pairs per layer,
in the text format of `data/`. A pair `(i, j)` has `i` below `j`, and an
ascending network leaves the smaller value at `i`.

The dialect prints a network once, as an alias named after the input count, and
every use names the alias. The alias is a property of the dialect, so the alias
appears only in a driver that registers the dialect.

<!-- test: dialect/test/manual-syntax.mlir -->

```mlir
#network4 = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>
```

A `keeps=` list says which positions the caller reads, which makes the network a
selection, and `upper_only=` and `lower_only=` name the layers whose compares
need one position of each pair only. Both lists hold layer indices that ascend.

<!-- test: dialect/test/network.mlir -->

```mlir
func.func @the_two_largest_of_eight(%values: vector<8xi32>) -> vector<8xi32> {
  %selected = sortnet.apply %values {network = #sortnet.network<8, [(0,1),(2,3),(4,5),(6,7)], [(1,2),(0,3),(5,6),(4,7)], [(2,3),(6,7)], [(3,6),(2,7)], keeps=[6,7], upper_only=[1,3]>, order = ascending, signedness = unsigned} : vector<8xi32>
  return %selected : vector<8xi32>
}
```

The pitfall: the two lists count layers from zero, and the verifier messages
about a pair count layers from one. Check which count a message uses before you
change the text.

## The rules the network attribute verifies

`NetworkAttr::verify` in `dialect/lib/Sortnet.cpp` holds every rule that a
network passes before a lowering sees the network. Each rule has a separate
message, as rule 11 of `docs/design-rules.md` asks, and
`dialect/test/invalid.mlir` holds one broken case and one `expected-error` line
per rule. Read the list before you add a rule, so that a new message names
what the attribute does not check yet.
<!-- code: dialect/lib/Sortnet.cpp NetworkAttr::verify -->

The verifier tries the rules in the order of the list, with two exceptions. The
verifier checks `keeps` in full before `upper_only`, and `upper_only` in full
before `lower_only`. The last two rules hold for one layer at a time: the
verifier walks from the last layer to the first layer, and checks both rules at
each layer.

- The positions and the layers agree in count: "the network holds 3 positions,
  but its layers count 2 pairs". The parser counts a layer for each bracketed
  list of pairs, so the text format cannot break the rule, and only a caller
  that builds the attribute in C++ reaches the message.
- Every layer holds a pair: "layer 2 holds no pair".
- The first position of a pair lies below the second: "pair (2,1) in layer 1
  does not have its first position below its second".
- Every position lies below the input count: "position 4 in layer 1 is not
  below the input count 4".
- A position is in a layer once: "position 1 appears twice in layer 1".
- A list of layers comes with kept positions: "names layers that need only one
  side of a pair without naming any kept position".
- A kept position lies below the input count, and a layer index below the
  count of layers: "keeps names 4, which is not below the count 4". The
  messages of `upper_only` and of `lower_only` read alike.
- Each of the three lists ascends: "upper_only names 1 out of order".
- One side of a pair is named, never both: "layer 1 is named by upper_only and
  by lower_only".
- The claim of a one-sided layer holds: "upper_only names layer 0, but
  something after that layer reads position 0 of its pair (0,2)". The message
  of `lower_only` names the upper position of the pair instead.

The messages about a pair count layers from one. The messages about a `keeps=`,
`upper_only=` or `lower_only=` list print the index of the text, which counts
from zero. No rule of the list says that the network sorts: rule 1 of
`docs/design-rules.md` keeps the promise of a sort in a Rust type.

## Try an attribute without an op

An attribute needs no op, because the driver verifies an attribute while the
driver parses the attribute. A file of alias lines is therefore a whole test of
the rules of the attribute. `-split-input-file` makes the driver read each
`// -----` chunk as a separate file, so one run reports every chunk and not
only the first chunk.

```text
#layer_holds_no_pair = #sortnet.network<4, [(0,1)], []>

// -----

#pair_out_of_order = #sortnet.network<4, [(2,1)]>
```

The driver writes the IR to standard output and the diagnostics to standard
error. The redirections of the command below keep the messages on the screen
and drop the empty module that the driver prints. A file with one chunk per
rule gives one message per chunk:

```sh
sortnet-opt rules.mlir -split-input-file 2>&1 >/dev/null
```

```text
rules.mlir:1:40: error: layer 2 holds no pair
#layer_holds_no_pair = #sortnet.network<4, [(0,1)], []>
                                       ^
rules.mlir:5:38: error: pair (2,1) in layer 1 does not have its first position below its second
#pair_out_of_order = #sortnet.network<4, [(2,1)]>
                                     ^
```

With `-verify-diagnostics` the run fails unless an `expected-error` line sits
beside every message. `dialect/test/invalid.mlir` holds the chunks in that
shape.

## The apply op, one vector

The op applies a network to one vector and names the result. The input count of
the network equals the width of the vector, and the verifier rejects every
other count, so a pattern never sees a mismatch (`docs/design-rules.md` rule
2).

<!-- test: dialect/test/network.mlir -->

```mlir
func.func @ascending_signed(%values: vector<4xi32>) -> vector<4xi32> {
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>, order = ascending, signedness = signed} : vector<4xi32>
  return %sorted : vector<4xi32>
}
```

The type after the colon is the type of the input and of the result. The op
holds `order` and `signedness` as enum attributes, never as bools
(`docs/design-rules.md` rule 4).

## The apply op, with a carried vector

A key-value sort names the keys and a second vector that travels beside the
keys. The type list after the colon names both operands, and each result takes
the type of the reordered operand.

<!-- test: dialect/test/network.mlir -->

```mlir
func.func @carried_positions(%keys: vector<4xi32>, %index: vector<4xi8>)
    -> (vector<4xi32>, vector<4xi8>) {
  %sorted, %carried = sortnet.apply %keys, %index {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>, order = ascending, signedness = unsigned} : vector<4xi32>, vector<4xi8>
  return %sorted, %carried : vector<4xi32>, vector<4xi8>
}
```

The pitfall: the carried type may be narrower or wider than the key type, so a
pattern must read the two types separately. The count of values never varies,
and the verifier checks the count.

## `vector.shuffle`, the partner of a layer

One shuffle per layer gives every position a partner. An unpaired position is
the partner of the position, so an unpaired position keeps the value.

<!-- test: dialect/test/manual-syntax.mlir -->

```mlir
  %partner = vector.shuffle %values, %values [2, 3, 0, 1] : vector<4xi32>, vector<4xi32>
```

The two source operands are one value, and the index is the identity with each
pair swapped. The pitfall is in C++: `vector::ShuffleOp::create` takes the index
as an `ArrayRef<int64_t>`, and an `ArrayAttr` of integers does not build.

## The minimum and the maximum of a layer

The signedness of the op alone picks the pair of ops.

<!-- test: dialect/test/manual-syntax.mlir -->

```mlir
  %lower = arith.minsi %values, %partner : vector<4xi32>
  %upper = arith.maxsi %values, %partner : vector<4xi32>
```

<!-- test: dialect/test/manual-syntax.mlir -->

```mlir
  %lower = arith.minui %values, %partner : vector<4xi8>
  %upper = arith.maxui %values, %partner : vector<4xi8>
```

A float layer takes `arith.minnumf` and `arith.maxnumf` with the `nnan` flag.
LLVM lowers the pair to one hardware minimum and one hardware maximum of the
type. Some layers of `f64` take a compare and a select instead
(`docs/llvm-workarounds.md`). The pitfall: `ArithOps.td` declares both ops
commutative, so neither op can give one result for the left operand of a pair
and another result for the right operand. Design decision D3 holds the rule that
keeps a NaN, or two zeros of opposite sign, away from a layer.

## `arith.select`, and the mask of the select

The select keeps one of the two extremes per lane. The mask is a
`vector<Nxi1>`, and the type list names the mask type and then the value type.

<!-- test: dialect/test/manual-syntax.mlir -->

```mlir
  %keep_min = arith.constant dense<[true, true, false, false]> : vector<4xi1>
  %sorted = arith.select %keep_min, %lower, %upper : vector<4xi1>, vector<4xi32>
```

The pitfall: the second operand is the value that the select keeps where the
mask is true. For an ascending layer the mask is true at the lower position of
each pair, so the arms are the minimum and then the maximum. The verifier
accepts swapped arms: only a check of the sorted output finds the swap.

## `arith.cmpi`, the decision of a carried vector

A key-value layer asks which lanes took a new key, and moves the carried vector
under the answer. The compare reads the key type alone.

<!-- test: dialect/test/manual-syntax.mlir -->

```mlir
  %moved = arith.cmpi ne, %sorted, %values : vector<4xi32>
  %moved_carried = arith.select %moved, %carried_partner, %carried : vector<4xi1>, vector<4xi16>
```

The pitfall: one decision covers both positions of a pair, so a pair of equal
keys does not move. A pattern that asked each position separately would compare
the keys with `sgt` at one position and `sle` at the other position, and no
check of `dialect/test/payload.mlir` accepts such a pattern.

## The casts and the bitcasts

`arith.bitcast` reinterprets a vector as the integer vector of equal width. A
float sort reaches integer keys through `arith.bitcast`, and a second
`arith.bitcast` returns the floats.

<!-- test: dialect/test/manual-syntax.mlir -->

```mlir
  %bits = arith.bitcast %values : vector<4xf32> to vector<4xi32>
  %sorted = arith.bitcast %keys : vector<4xi32> to vector<4xf32>
```

`vector.bitcast` reinterprets a vector between two integer element types. A
layer of 16-bit values reaches the AVX-512 byte permute through
`vector.bitcast`.

<!-- test: dialect/test/manual-syntax.mlir -->

```mlir
  %as_bytes = vector.bitcast %words : vector<8xi16> to vector<16xi8>
  %as_words = vector.bitcast %bytes : vector<16xi8> to vector<8xi16>
```

`arith.index_cast` converts an `index` and an integer in either direction, and
the two types after the colon give the direction. The integer may have any
width: `arith.index_cast %lane : index to i64` parses and prints back too.

<!-- test: dialect/test/manual-syntax.mlir -->

```mlir
  %position = arith.index_cast %lane : index to i32
  %offset = arith.index_cast %count : i32 to index
```

The pitfall: `arith.index_cast` has no attribute for the direction, and an
`arith.trunci` or an `arith.extui` is another op. A cast of an `index` through
`arith.trunci` or `arith.extui` is a verifier error, not a silent error.

## The strided slices, one register of a wide vector

The tracked lowering of design decision D5 reads a register out of a wide vector
and writes a register back. Both ops name the lists in one attribute dict after
the operands.

<!-- test: dialect/test/manual-syntax.mlir -->

```mlir
  %register0 = vector.extract_strided_slice %wide {offsets = [0], sizes = [8], strides = [1]} : vector<32xi32> to vector<8xi32>
  %joined = vector.insert_strided_slice %lower, %wide {offsets = [0], strides = [1]} : vector<8xi32> into vector<32xi32>
```

The pitfall: the three lists are dictionary properties. Text of the form
`%wide[0] [8] [1]`, with the lists after the operands, does not parse, and the
error names a missing colon and not the changed form. An insert keeps no size:
the properties of an insert are `offsets` and `strides`, because the size of
the source is the size of the slice. A `sizes` key on an insert, copied from
the output of an extract, is an ordinary discardable attribute: the key means
nothing, the driver prints the key back, and wrong numbers in the key cause no
error.

## The aligned load and store

A generated array starts at a 64-byte boundary (design decision D6), so the
generator names the alignment on every move of a whole array.

<!-- test: dialect/test/manual-syntax.mlir -->

```mlir
  %c0 = arith.constant 0 : index
  %input = vector.load %values[%c0] {alignment = 64} : memref<16xi32>, vector<16xi32>
  vector.store %input, %values[%c0] {alignment = 64} : memref<16xi32>, vector<16xi32>
```

The pitfall: the number is a promise about the array. The verifier checks the
number: a load or a store whose `alignment` is not a positive power of two
fails to verify. No check keeps the promise of the number, and a move that
runs on a lesser-aligned array is wrong, not merely slow.
`docs/design-rules.md` rule 3 says how the project keeps the promise, in the
type of the array. The driver prints the attribute back as
`{alignment = 64 : i64}`, so a `FileCheck` line of the attribute needs the
`: i64`.

## `llvm.inline_asm`, as `avx512-hide-mask` uses the op

The workaround reads a half-register mask through an empty statement, which
hides the value of the mask from LLVM. The constraint `=k,0` sends the result
to a mask register and ties the operand to result number zero.

<!-- test: dialect/test/manual-syntax.mlir -->

```mlir
  %hidden = llvm.inline_asm "", "=k,0" %half : (vector<8xi1>) -> vector<8xi1>
```

The pitfall: no pass folds the statement away. `mlir-opt --canonicalize --cse`
keeps the statement, whether the operand is a block argument or the constant
that the workaround builds, and the op keeps `has_side_effects` false. The
statement exists so that `lowerV4X128Shuffle` in LLVM's `X86ISelLowering.cpp`
cannot see the value of the mask, and cannot take the mask before
`lowerShuffleAsBlend` does. For that reason the workaround reads a constant
and not a computed mask. See the note above `hiddenHalfMask` in
`dialect/lib/Workarounds.h`, and in `dialect/test/sortnet-to-vector.mlir` the
checks of the `HIDE` prefix.

## `llvm.call_intrinsic`, as `avx512-permute` uses the op

The byte permute takes the register and the index as integer vectors of one
type, so a layer of 16-bit values arrives as bytes.

<!-- test: dialect/test/manual-syntax.mlir -->

```mlir
  %permuted = llvm.call_intrinsic "llvm.x86.avx512.permvar.qi.512"(%register, %index) : (vector<64xi8>, vector<64xi8>) -> vector<64xi8>
```

The pitfall: the op verifies nothing about the operand types. The name is an
opaque string to the verifier, which takes the operand and result types as
given, so a wrong type passes `mlir-opt`. `mlir-translate` then rejects the
call, in a later step that names no pass. The guard is a check that names the
intrinsic and the operand types, as the `PERMUTE` checks of
`dialect/test/sortnet-to-vector.mlir` do. The suffix names the element and the
width: `qi` for bytes, `hi` for 16-bit values, `256` for one half register and
`512` for a whole register. The permute of `dialect/lib/Workarounds.h` uses
three forms: bytes of a whole register, bytes of one half register, and 16-bit
values of one half register.

# 2. The C++ and TableGen forms in use

Each entry of the section names a file and the function that shows the form.
The build of `dialect/` is the test of the entries.

## Building an op

Every op is built through the static `create` of the class of the op, with the
builder as the first argument. The older form
`builder.create<arith::MinSIOp>(...)` still exists: `Builders.h` marks the
older form deprecated, and the build of `dialect/` turns the deprecation into
an error (`docs/code-style.md` section 2), so no code of the dialect uses the
older form. `create` returns the op, so a single-result op gives the value
through `.getResult()`.

<!-- code: dialect/lib/Facets.h minimum -->

```cpp
  [[nodiscard]] Value minimum(OpBuilder &builder, Location loc, Value a,
                              Value b) const {
    if (isFloat()) {
      return arith::MinNumFOp::create(builder, loc, a, b,
                                      arith::FastMathFlags::nnan);
    }
    return isSigned() ? arith::MinSIOp::create(builder, loc, a, b).getResult()
                      : arith::MinUIOp::create(builder, loc, a, b).getResult();
  }
```

The location is a `Location`, not a string. `Lowering.h` names the shape that
the passes use for a location: a `llvm::function_ref<Location(StringRef)>` that
adds a name to the location of the op. `WholeVectorLowering.h` shows the shape
in use:

<!-- code: dialect/lib/WholeVectorLowering.h lowerWholeVector -->

```cpp
    const auto named = [&](StringRef suffix) -> Location {
      return NameLoc::get(
          builder.getStringAttr("layer" + Twine(index + 1) + suffix),
          op.getLoc());
    };
    ...
    const Value min = keys.minimum(builder, named("_min"), current, partners);
```

Section 2 of `docs/code-style.md` holds the rule that every value of a lowering
gets a name location. With `--mlir-use-nameloc-as-prefix`, each value prints
under the name of the location. The flag is part of the RUN lines of the tests
that check a name. A name check that runs without the flag passes whether or
not the lowering named a value, so a new name check needs the flag too.

## Matching and rewriting

Both passes walk the IR for the op and register no rewrite pattern. The pattern
form would need a conversion target and a driver, and neither pass has a rule
that competes with another rule. `SortnetToVectorPass.cpp` shows the whole
shape: collect, build before the op, replace, erase.

<!-- code: dialect/lib/SortnetToVectorPass.cpp runOnOperation -->

```cpp
  void runOnOperation() override {
    SmallVector<ApplyOp> applies;
    getOperation()->walk([&](ApplyOp op) { applies.push_back(op); });
    for (ApplyOp op : applies) {
      const facets::ElementKind keys(op);
      ...
      OpBuilder builder(op);
      const maskpolicy::MaskPolicy masks{
          /*hidesHalfMasks=*/avx512HideMask == HalfMask::Hidden,
          /*sharesMasks=*/..., keys};
      const auto lowerNetwork = [&](OpBuilder &at) { ... };
      const lowering::Lowered lowered = ...;
      op.getResult().replaceAllUsesWith(lowered.keys);
      if (Value carried = op.getCarried()) {
        carried.replaceAllUsesWith(lowered.carried);
      }
      op.erase();
    }
  }
```

The builder is constructed at `op`, so the new ops land before `op`, and the
pass can erase `op` at the end without a rewriter. `paysToTrack` decides which
lowering an array takes.

<!-- code: dialect/lib/SortnetToVectorPass.cpp paysToTrack -->

Rule 2 of `docs/design-rules.md` says where a rule belongs that a lowering
relies on. Both verifiers sit in `Sortnet.cpp`, and each condition has a
separate message:

<!-- code: dialect/lib/Sortnet.cpp ApplyOp::verify -->

<!-- code: dialect/lib/Sortnet.cpp NetworkAttr::verify -->

```cpp
LogicalResult ApplyOp::verify() {
  ...
    return emitOpError() << "has a network of " << getNetwork().getInputs()
    ...
```

`dialect/test/invalid.mlir` and `dialect/test/sortnet-to-gpu-invalid.mlir` hold
one broken case and one `expected-error` line per rule.
`dialect/test/invalid.mlir` also holds chunks that carry no `expected-error`
line. Such a chunk holds an apply that must verify cleanly, shaped like a
neighboring case that a rule rejects, so that a rule cannot pass by rejecting
every apply.

The shared building blocks sit in the modules of the path that owns each
block.
<!-- code: dialect/lib/Plan.h planWholeLayer -->
`Plan.h` answers a question about a layer (`planWholeLayer`),
<!-- code: dialect/lib/Facets.h maximum -->
`Facets.h` about an element or a direction (`ElementKind::maximum`),
<!-- code: dialect/lib/Payload.h moved -->
`Payload.h` about a carried vector (`payload::moved`),
<!-- code: dialect/lib/TrackedLowering.h lowerTracked -->
`TrackedLowering.h` for the tracked path (`lowerTracked`),
<!-- code: dialect/lib/WholeVectorLowering.h lowerWholeVector -->
`WholeVectorLowering.h` for the whole-vector path, and
<!-- code: dialect/lib/Workarounds.h buildAvx512Permute -->
<!-- code: dialect/lib/Workarounds.h hiddenHalfMask -->
`Workarounds.h` for the two LLVM workarounds (`buildAvx512Permute`,
`hiddenHalfMask`). Every named function is inline in a header and an ordinary
member of the namespace of the module, which keeps the function private to the
module (`docs/design-rules.md` rule 7). No named function sits inside an
anonymous namespace. Where a header has an anonymous namespace, the namespace
holds the helpers that no other file needs, such as `keepsDoublewords` of
`Workarounds.h` and `buildGroups` of `Plan.h`.

## Declaring an op

`dialect/include/sortnet/Sortnet.td` holds the whole dialect: the dialect
definition, the three enum attributes, the network attribute, and the op. The op
declares the operands, the results and the text format, and asks for a
hand-written verifier.

<!-- code: dialect/include/sortnet/Sortnet.td Sortnet_ApplyOp -->

```tablegen
def Sortnet_ApplyOp : Sortnet_Op<"apply", [
    Pure,
    AllTypesMatch<["input", "result"]>,
    DeclareOpInterfaceMethods<OpAsmOpInterface, ["getAsmResultNames"]>]> {
  ...
  let arguments = (ins
    FixedVectorOfRankAndType<[1], [Sortnet_Element]>:$input,
    Optional<Sortnet_Payload>:$payload,
    Sortnet_NetworkAttr:$network,
    Sortnet_OrderAttr:$order,
    Sortnet_SignednessAttr:$signedness,
    OptionalAttr<Sortnet_ExpectAttr>:$expect);
  let results = (outs
    FixedVectorOfRankAndType<[1], [Sortnet_Element]>:$result,
    Optional<Sortnet_Payload>:$carried);
  let assemblyFormat = [{
    $input `` custom<Payload>($payload) ` ` `{`
    `network` `=` qualified($network) `,` `order` `=` $order `,`
    `signedness` `=` $signedness (`,` `expect` `=` $expect^)? `}`
    `` custom<ExtraAttributes>(attr-dict) `:`
    custom<OperandTypes>(type($input), type($payload), type($carried))
  }];
  let hasVerifier = 1;
}
```

TableGen writes the parser and the printer of the op from `assemblyFormat`.
Three parts of the format are written by hand in `Sortnet.cpp`, as a pair of
functions each. `custom<Payload>` refuses a comma without a payload, because the
parser that TableGen writes for an optional operand accepts the comma.
`custom<OperandTypes>` gives the second result the type of the payload, which
TableGen cannot derive for an optional result. `custom<ExtraAttributes>` refuses
a second value for an attribute of the op. An empty literal keeps the printer
from a blank in front of a directive. `qualified` prints the network under the
alias of the network or in full, never without the name `#sortnet.network`.

<!-- code: dialect/lib/Sortnet.cpp parsePayload -->
<!-- code: dialect/lib/Sortnet.cpp parseOperandTypes -->
<!-- code: dialect/lib/Sortnet.cpp parseExtraAttributes -->

The attribute has a hand-written parser and printer, so the layers print in the
format of `data/`.

An attribute declares the parameters in order, and the generated `verify`
declaration hands the parameters to `NetworkAttr::verify`:

<!-- code: dialect/include/sortnet/Sortnet.td Sortnet_NetworkAttr -->

```tablegen
def Sortnet_NetworkAttr : AttrDef<Sortnet_Dialect, "Network"> {
  let mnemonic = "network";
  ...
  let parameters = (ins
    "uint16_t":$inputs,
    ArrayRefParameter<"uint16_t",
        "the positions of every pair, lower position first">:$positions,
    ...
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
```

The pitfall: the parameter order in TableGen is the parameter order of the
generated `verify`, and the two orders drift apart silently. Read `Sortnet.cpp`
against the declaration when you add a parameter.

## Registering a pass

A pass is declared in `dialect/include/sortnet/Passes.td`, with the options and
the dependent dialects of the pass, and nothing else:

<!-- code: dialect/include/sortnet/Passes.td SortnetToVector -->

```tablegen
def SortnetToVector : Pass<"sortnet-to-vector"> {
  let summary = "Lowers sortnet.apply to vector and arith ops";
  ...
  let options = [
    Option<"avx512Permute", "avx512-permute", "::mlir::sortnet::PermuteChoice", ...
    Option<"avx512HideMask", "avx512-hide-mask", "::mlir::sortnet::HalfMask", ...
    Option<"registerBits", "register-bits", "::mlir::sortnet::RegisterWidth", ...
  ];
  let dependentDialects = [
    "::mlir::LLVM::LLVMDialect",
    "::mlir::arith::ArithDialect",
    "::mlir::scf::SCFDialect",
    "::mlir::vector::VectorDialect"
  ];
}
```

`dialect/include/sortnet/Passes.h` pulls in the generated declarations and the
registration function. The .cpp file of a pass pulls in the generated
definition of the pass before the file defines the class:

<!-- code: dialect/include/sortnet/Passes.h GEN_PASS_REGISTRATION -->

```cpp
#define GEN_PASS_DECL
#include "sortnet/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "sortnet/Passes.h.inc"
```

<!-- code: dialect/lib/SortnetToVectorPass.cpp runOnOperation -->

```cpp
namespace mlir::sortnet {
#define GEN_PASS_DEF_SORTNETTOVECTOR
#include "sortnet/Passes.h.inc"
...
} // namespace mlir::sortnet
```

The driver asks for the registration once, in `main`:

<!-- code: dialect/sortnet-opt/sortnet-opt.cpp main -->

```cpp
  mlir::registerAllPasses();
  mlir::sortnet::registerSortnetPasses();
```

The pitfall: the dialect of a new op beyond `vector` and `arith` must join
`dependentDialects`. No pass checks the dialects of the input, so a missing
dialect is never loaded. Building an op of a missing dialect ends the run
inside the builder with a fatal error of `Builders.h`. The error names the op
and points at dialect registration, not at `dependentDialects`. A pass that
reads a float needs no change of `dependentDialects`. A pass that builds an
`llvm` op needs `::mlir::LLVM::LLVMDialect`, so `SortnetToVectorPass.cpp`
includes the header of the LLVM dialect for the generated code.

## The pass pipeline of a CPU listing

The passes that carry a generated function down to the LLVM dialect live in the
dialect, in the pass of design decision D14, and `sortnet-opt` lowers a function
without the generator. The pass is anchored at the module, holds the answers a
run gives, and runs a pipeline of its own:

<!-- code: dialect/include/sortnet/Passes.td SortnetLowerCpu -->

```tablegen
def SortnetLowerCpu : Pass<"sortnet-lower-cpu", "mlir::ModuleOp"> {
  let summary = "Lowers one CPU listing to the LLVM dialect of its feature set";
  ...
  let options = [
    Option<"featureSet", "feature-set", "::mlir::sortnet::CpuFeatureSet", ...
    Option<"ordering", "ordering", "::mlir::sortnet::OrderingChoice", ...
    Option<"shareSelectMasks", "share-select-masks", ...
    Option<"lowering", "lowering", ...
  ];
}
```

`dialect/lib/SortnetLowerCpuPass.cpp` holds the pipeline, and
`dialect/lib/Targets.h` holds the one table that the passes of the pipeline
read. A row of the table names the register width, the
count of vector registers, the count of mask registers, the two LLVM workarounds
and the calling convention of one CPU feature set, so the `sortnet-opt` run that
writes a listing and the `llvm-mca` run that models it cannot name two different
widths for one listing (design decision D22). The run of the pipeline is the
lowering of `sortnet.apply`, the order pass of design decision D5 when the
ordering answer asks for it, the upstream conversions to the LLVM dialect, and
the step that names the convention of the listing:

<!-- code: dialect/lib/SortnetLowerCpuPass.cpp addLLVMConversion -->

```cpp
void addLLVMConversion(OpPassManager &pipeline, bool branches) {
  pipeline.addPass(createConvertVectorToLLVMPass());
  pipeline.addPass(createFinalizeMemRefToLLVMConversionPass());
  if (branches) {
    pipeline.addPass(createSCFToControlFlowPass());
    pipeline.addPass(createConvertControlFlowToLLVMPass());
  }
  pipeline.addPass(createArithToLLVMConversionPass());
  ...
}
```

The upstream pass of a conversion lives in the static library of its own
dialect: `dialect/lib/CMakeLists.txt` lists `MLIRVectorToLLVMPass`,
`MLIRMemRefToLLVM`, `MLIRSCFToControlFlow`, `MLIRControlFlowToLLVM`,
`MLIRArithToLLVM`, `MLIRFuncToLLVM` and `MLIRReconcileUnrealizedCasts` beside
the dialect library of the project.

The generator keeps no pass order: the generator names the feature set, the
ordering and the two answers of the candidate, and holds the `llc` flags, which
belong to the run of `llc` and not to the lowering (design decision D8).

<!-- code: xtask/src/generation/tools.rs pipeline_run -->

```rust
pub(crate) fn pipeline_run(
    feature_set: &FeatureSet,
    method: Method,
    shares: bool,
    forcing: Option<ForcedLowering>,
) -> String {
    ...
}
```

A test reaches the run of a feature set through the substitution
`%lower-cpu-<feature set>`, which `xtask/src/test_mlir.rs` builds from that one
function for each of the seven CPU feature sets; `%llc-<feature set>` stands for
`llc` with the flags of the same feature set. A test that pins another answer of
an option writes the run out itself, as
`dialect/test/lower-cpu-ordering.mlir` does.

The verifier of a `cargo xtask gen` run lives in `sortnet-opt`. The stage that
turns a stage-1 file into the LLVM dialect names `sortnet-opt`, and the run
pipes the text of the stage-1 file into `sortnet-opt`, so the driver verifies
the network attribute while the driver parses the text.
<!-- code: xtask/src/cache.rs Holder::SortnetOpt -->
`mlir-translate` and `llc` know no dialect of the project, so a network that
breaks a rule stops the run at the `sortnet-opt` stage. The driver also
verifies the IR after every pass. A stage-1 file whose last layer names a
position that the vector does not hold gives:

```sh
sortnet-opt stage1-bad.mlir
```

```text
stage1-bad.mlir:1:30: error: position 16 in layer 3 is not below the input count 16
#network16 = #sortnet.network<16, [(0,5),(1,4),(2,12),(3,13),(6,7),(8,9),(10,15),(11,14)], [(0,2),(1,10),(3,6),(4,7),(5,14),(8,11),(9,12),(13,15)], [(0,8),(1,3),(2,11),(4,13),(5,9),(6,10),(7,15),(12,16)]>
                             ^
```

The run ends with exit code 1 and writes no listing. The network library checks
the text of a `data/` file before the run reaches `sortnet-opt`. The messages
of the network library read almost alike and name no layer: "position 1
appears twice in one layer". The attribute is the last check that a network
passes before a lowering writes code for the network.

# 3. Pitfalls

The section holds the pitfalls of the toolchain that matter to a person who
writes a pass or a test. `docs/development.md` holds the toolchain facts.

## What a pass run proves

`docs/development.md` says what the LLVM build asserts and what the drivers
verify after a pass, and `docs/design-rules.md` rule 2 says what both mean for
a pattern. One habit follows. Never trust a pass run only because the run
produced IR: read the IR with the checks of the test of the pattern, because
the run of a pass proves only that the pass returned.

## The casts of the LLVM API

`docs/development.md` holds the toolchain fact that the LLVM build has no RTTI.
The casts of the LLVM API are `isa`, `cast`, `dyn_cast` and
`dyn_cast_if_present`, and two of the four behave differently from an older
release. The one-argument `dyn_cast` returns an optional value, so a null check
follows the call. A `cast` that fails traps and does not return null.

## A format difference fails a test run

A warning stops the build of `dialect/`. Section 2 of `docs/code-style.md`
holds the rule, and says how to treat a warning of a new compiler. The test run
adds a format check: `cargo xtask test-mlir` runs
`clang-format --dry-run --Werror` over every `.cpp` and `.h` of
`dialect/lib`, `dialect/include/sortnet` and `dialect/sortnet-opt`, so an
unformatted file fails a test run. Format the changed files with
`clang-format -i` before you run `cargo xtask test-mlir`.

## The IR of a pass is built at the op, not at the block

`OpBuilder builder(op)` places new ops before `op`. A builder placed at the end
of the block writes after `op`, and the pass then erases an op whose uses the
pass never replaced. See the walk of the section "Matching and rewriting".

## The driver of a test is `sortnet-opt`, and there is no `lit`

`cargo xtask test-mlir` reads the `// RUN:` lines, because `lit` is Python and
the project has no Python (`docs/design.md`, design decision D8). The
consequences for a test:

- A RUN line is a pipeline of commands joined by ` | `. The words of a RUN line
  split at blanks, and a word in double quotes keeps the blanks inside it, which
  is how a pass takes the options of the pass in one word.
- `%s` is the test file, and `%S` is the folder of the test file.
  `%lower-cpu-<feature_set>` and `%llc-<feature_set>` are the substitutions of
  `xtask/src/test_mlir.rs`, `run_test`.
- A `.mlir` file under `dialect/test/` with no RUN line counts as a failure, so
  a new test file needs a RUN line from the start.
- An error case lives in a file run with `-split-input-file
  -verify-diagnostics`, one `// -----` chunk per rule, with an
  `expected-error` line beside the broken line.

`TEST_DIR` of `xtask/src/test_mlir.rs` is the one folder that the runner walks.

## A FileCheck prefix counts anywhere on a line

`FileCheck` looks for a prefix word in the whole line, not only at the start of
the line, so a comment that holds `MIN:` is a directive of the `MIN` prefix.
The text after the colon is the pattern of the directive. The four RUN lines of
`dialect/test/sort16-avx512.mlir` check the file under the prefixes `CHECK`,
`MIN`, `MAX` and `MASK`. A comment that writes one of the four words with a
colon therefore breaks the run of that prefix alone. To see the effect, add
the line below to the header comment of a copy of the file:

```text
// The MIN: of a pair is the lower of the two values.
```

In the command below, `sort16-min-trap.mlir` is the copy, and `sort16.s` holds
the listing that the pipeline of the `MIN` RUN line prints:

```sh
FileCheck sort16-min-trap.mlir --check-prefix=MIN --input-file=sort16.s
```

```text
sort16-min-trap.mlir:5:13: error: MIN: expected string not found in input
// The MIN: of a pair is the lower of the two values.
            ^
```

The `CHECK` run of the copy passes, because a run reads only the prefixes that
the command of the run names. The character before the prefix decides: after a
space or punctuation the word is a prefix, and after a letter, a digit, an
underscore or a hyphen the word is not a prefix, so `MINT:` and `xMIN:` stay
ordinary text. A comment that ends in a prefix and a colon is a directive with
no pattern, which FileCheck refuses with "found empty check string with prefix
'MIN:'".

## The text of an op changes between releases

Section 1 exists because the text of an op changes between releases. For the
same reason, the test of `xtask/src/manual.rs` compares each block with the
test file of the block. Three forms differ from older LLVM releases:

- An op builds with `arith::MinSIOp::create(builder, loc, ...)`. The older
  `builder.create<arith::MinSIOp>(...)` still compiles and is deprecated.
- The offsets of a strided slice are an attribute dict, not three bracketed
  lists.
- `alignment` prints with the type, `{alignment = 64 : i64}`.

When the toolchain moves, run `cargo xtask test-mlir` and
`cargo test -p xtask`, and correct the manual where the manual names changed
text. `docs/development.md` holds the steps of a move.

## The check that a listing moved

After a change to the dialect, to xtask, or to `data/`, run
`git status --short generated/`. The command must show the checked-in listing
of `generated/` and no other file that you did not mean to change. Section 4 of
`docs/code-style.md` names the checked-in listing, and says when the listing
may change without a source change.

## `llc` does not leave one permute per layer

The MLIR of a layer holds one permute, one minimum, one maximum and one select.
`llc` keeps the two extremes and lowers the select differently: where the mask
is constant, `llc` takes the lanes of the result from the two arms with
shuffles, and `llc` can fold the permute of the next layer into one of the
shuffles. The listing then holds more permutes than the network has layers, and
a check that counts one permute per layer fails on the listing.

The last three layers of the matrix network of `data/sort-004.txt` at four lanes
show the effect. Save the three layers as `target/three-layers.txt`:

```text
# Sorting network for 16 inputs, 24 CEs, 3 layers.
[(0,7),(1,6),(2,5),(3,4),(11,12),(10,13),(9,14),(8,15)]
[(0,3),(1,2),(4,7),(5,6),(8,11),(9,10),(12,15),(13,14)]
[(0,1),(2,3),(4,5),(6,7),(8,9),(10,11),(12,13),(14,15)]
```

```sh
cargo xtask lower target/three-layers.txt --element u32
```

```text
Function                            FeatureSet  Instr  Min/Max  Shuf  Blend  Other  Stack  cyc/call  Listing
----------------------------------  ----------  -----  -------  ----  -----  -----  -----  --------  ---------
sortnet_lower_three_layers_u32_asc  AVX-512        18        6     4      2      6      0      6.29
```

Three layers leave three minima, three maxima and four shuffles. The `Shuf`
column counts the four shuffles. The run writes the listing into
`target/lower/`, and the four shuffles of the listing are:

```text
	vpermd	zmm1, zmm1, zmm0
	vpshufd	zmm0, zmm2, 27                  # zmm0 = zmm2[3,2,1,0,7,6,5,4,11,10,9,8,15,14,13,12]
	vshufps	zmm2, zmm1, zmm0, 228           # zmm2 = zmm1[0,1],zmm0[2,3],zmm1[4,5],zmm0[6,7],zmm1[8,9],zmm0[10,11],zmm1[12,13],zmm0[14,15]
	vshufps	zmm0, zmm1, zmm0, 177           # zmm0 = zmm1[1,0],zmm0[3,2],zmm1[5,4],zmm0[7,6],zmm1[9,8],zmm0[11,10],zmm1[13,12],zmm0[15,14]
```

- The `vpermd` is the permute of the first layer.
- The `vpshufd` is the permute of the second layer.
- The first `vshufps` is the select of the second layer.
- The second `vshufps` is the select of the second layer with the swap of the
  third layer folded in. The third layer therefore writes no separate permute.

Pin a layer by the two extremes, as the `MIN` and the `MAX` checks of
`dialect/test/sort16-avx512.mlir` do, and let the permutes move. The nine-layer
network of `dialect/test/sort16-avx512.mlir` does leave one permute per layer,
and the `CHECK-COUNT-9` line of the file checks the count. The whole matrix
network of `data/sort-004.txt` at four lanes also folds a permute: ten layers,
eleven shuffles.

# 4. Two procedures

## Add a lowering pattern with tests

1. Read `docs/code-style.md` section 1 and `docs/design-rules.md` rules 1, 2,
   5, 7 and 8. Decide which of the two lowering paths owns the rule: the
   whole-vector path of `dialect/lib/WholeVectorLowering.h` or the tracked path
   of `dialect/lib/TrackedLowering.h`. A step that both paths need goes into
   the module that already holds steps of the kind: `Plan.h`, `Facets.h` or
   `Payload.h`.
2. Give the new function the privacy and the attributes that rule 7 of
   `docs/design-rules.md` and section 2 of `docs/code-style.md` ask for.
3. Build every op with `Op::create(builder, loc, ...)`, and give every value a
   name location, as section 2 shows. A name location lets a person read the
   listing later.
4. State every condition of the pattern where rule 2 of
   `docs/design-rules.md` puts a condition: the verifier of the op or of the
   attribute, in `dialect/lib/Sortnet.cpp`.
5. If the pattern builds an op of a dialect that the pass did not use before,
   add the dialect to `dependentDialects` in
   `dialect/include/sortnet/Passes.td`, and include the header of the dialect
   in `dialect/include/sortnet/Passes.h`.
6. Add the checks to the test file of the pass, beside the neighboring checks,
   in the style of `dialect/test/sortnet-to-vector.mlir`: the RUN line, the
   `CHECK-LABEL` of the function, and one `CHECK` per op of a layer. Name each
   captured value by the content of the value. Add a new function to the file
   rather than a new file, so the RUN lines stay few.
7. If the pattern refuses an input, add an error case to
   `dialect/test/invalid.mlir` as a `// -----` chunk with an `expected-error`
   line.
8. Format the changed files: `clang-format -i dialect/lib/<file>`. The style is
   `dialect/.clang-format`.
9. Run `cargo xtask test-mlir`. The command builds the dialect, runs the RUN
   lines, and fails on a FileCheck mismatch, a missing RUN line or an
   unformatted file.
10. Run `cargo xtask gen` and then `git status --short generated/`. Only the
    checked-in listing may show as changed. A listing that changed without a
    reason means that the pattern changed code outside the intended case. Read
    the diff of the listing line by line.
11. Where the pattern is a candidate speed-up and not a fixed rule, follow the
    second procedure and keep the numbers with the change.

## Measure a candidate network by hand

1. Build the network. `cargo xtask network` needs no LLVM toolchain, and prints
   the network when the command names no output file:

   ```sh
   cargo xtask network matrix data/sort-016.txt --lanes 8
   cargo xtask network parallel data/sort-004.txt --copies 16 --layout interleaved
   cargo xtask network batcher --left 5 --right 19
   cargo xtask network select --registers 32 --lanes 16 --top 8
   ```

2. Lower the network, and read the counts. `cargo xtask lower` without a file
   name reads the network from standard input, so one command pipes into the
   next:

   ```sh
   cargo xtask network matrix data/sort-004.txt --lanes 4 | cargo xtask lower --element u32
   ```

   A run writes the stages and the listings to `target/lower/`, one file per
   stage and feature set: `.sortnet.mlir`, `.llvm.mlir`, `.ll` and `.s`.
3. Read the table that the command prints. The table has one row per CPU
   feature set. The columns are the instruction count without the final `ret`,
   the compares, the shuffles, the blends and masks, the other instructions,
   the moves that left a value on the stack, and the cycles per call that
   `llvm-mca` models.

   ```text
   Function                     FeatureSet  Instr  Min/Max  Shuf  Blend  Other  Stack  cyc/call  Listing
   ---------------------------  ----------  -----  -------  ----  -----  -----  -----  --------  -------
   sortnet_lower_stdin_u32_asc  AVX-512        49       20    11      6     12      0     22.38
                                AVX2           71       33    17     13      8      0     24.39
                                SSE4.2        129       50    28     12     39     12         -
                                NEON          111       50    40     12      9      0     27.52
                                SVE2          111       50    40     12      9      0     27.52  NEON used
   ```

4. Read the cycles column first and the instruction count second. A `-` in the
   cycles column means that the feature set has no model, and `cargo xtask gen`
   then decides by the memory trips and the instructions alone. `NEON used` marks an SVE2 row
   that runs the NEON listing (design decision D23). A non-zero `Stack` column
   means that the register allocator spilled, and such a row costs more per
   call than the instruction count says.
5. Decide with `generated/selection.md`, the table that `cargo xtask gen`
   writes when `gen` lowers the candidates. Each row is one candidate network
   of one function at one feature set, and the `Kept` column marks the
   candidate that `cargo xtask gen` keeps. `gen` keeps the candidate with the
   fewest memory trips, and among those the candidate with the fewest modelled
   cycles per call, which is the ranking of design decision D22: your candidate
   wins with fewer trips, or with as many trips and fewer modelled cycles. On a
   tie of every count the earlier candidate stays, and the earlier candidate is
   the network of the rule of design decision D1.
6. A function whose row in `search/<cpu>.csv` holds a timing keeps the timed
   winner, but only where the modelled choice takes at least the margin
   `MARGIN` of `xtask/src/cost.rs` more time than the timed winner. Compare
   against the timed row when the row exists, and remember that the timed
   result comes from one machine and not from a model. No measurement by hand
   changes a file under `generated/`: `cargo xtask lower` writes only
   `target/lower/`, and the writers of `generated/` are `cargo xtask gen` and
   the timing step of `cargo xtask search`.

# Tasks to try the manual on

Each task is complete: the statement, and the test that decides the task. The
manual gives no answer.

## Write a FileCheck test for a layer

Add a test that lowers one function that you wrote with `--sortnet-to-vector`
and checks the ops of one compare-exchange layer: the shuffle of the partners,
the two extremes that the signedness picks, and the select that keeps one
extreme per lane. Give every captured value a name that says what the value
holds. State in a comment above the function what the layer does to the array.

Acceptance: the file holds a RUN line, `cargo xtask test-mlir` passes, and the
checks fail when a pattern swaps the two arms of the select. Name the file and
the checks in your report.

## Add a verifier rule for the attribute

Add one rule to the network attribute that the generator could break and the
verifier does not check today, for example a rule about the layers that a
selection lists. Give the rule a separate message that names the broken rule.
Add one case to `dialect/test/invalid.mlir` that breaks the rule and one case
that keeps the rule.

Acceptance: `cargo xtask test-mlir` passes, the new case fails without your
rule and passes with your rule, and the rule uses no `assert`. Say in your
report why an `assert` would not have served.

## Lower a hand-written layer to AVX-512 code

Write a function that applies the 4-input network of `data/sort-004.txt` to one
vector of 16 values of 32 bits, and lower the function to an AVX-512 listing
with the substitutions of a RUN line. Check that the listing holds one permute,
one minimum and one maximum per layer of the network, and one aligned load and
one aligned store.

Acceptance: `cargo xtask test-mlir` passes with your file in `dialect/test/`,
and you can name the FileCheck pattern that checks each count. Report the
instruction count of your listing, the modelled cycles, and the command that
produced both numbers.
