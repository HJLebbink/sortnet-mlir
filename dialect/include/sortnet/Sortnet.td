//===- Sortnet.td - The sortnet dialect ---------------------*- tablegen -*-===//
//
// The sortnet dialect is minimal (design decisions D1 and D2 in
// docs/design.md): one attribute holds a sorting network, and one op applies
// the network to a vector. The dialect chooses no network and touches no
// memory; the tool that writes the IR does both.
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_TD
#define SORTNET_TD

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/OpAsmInterface.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Sortnet_Dialect : Dialect {
  let name = "sortnet";
  let cppNamespace = "::mlir::sortnet";
  let summary = "Sorting networks on vectors";
  let description = [{
    A sorting network is a fixed list of compare-exchange steps, grouped in
    layers. The dialect holds a network as the attribute `#sortnet.network`
    and applies it to a vector with the op `sortnet.apply`. A lowering pass
    turns the op into upstream ops for one target, such as
    `--sortnet-to-vector` for the CPU.
  }];
  let useDefaultAttributePrinterParser = 1;
}

//===----------------------------------------------------------------------===//
// The comparison of the op (design decisions D2 and D3).
//===----------------------------------------------------------------------===//

def Sortnet_Order : I32EnumAttr<"Order", "the order of the result", [
    I32EnumAttrCase<"Ascending", 0, "ascending">,
    I32EnumAttrCase<"Descending", 1, "descending">]> {
  let cppNamespace = "::mlir::sortnet";
  let genSpecializedAttr = 0;
}
def Sortnet_OrderAttr : EnumAttr<Sortnet_Dialect, Sortnet_Order, "order">;

def Sortnet_Signedness : I32EnumAttr<"Signedness",
    "whether the integers compare as signed or unsigned values", [
    I32EnumAttrCase<"Signed", 0, "signed">,
    I32EnumAttrCase<"Unsigned", 1, "unsigned">]> {
  let cppNamespace = "::mlir::sortnet";
  let genSpecializedAttr = 0;
}
def Sortnet_SignednessAttr
    : EnumAttr<Sortnet_Dialect, Sortnet_Signedness, "signedness">;

// A data hint of the op: what the tool that writes the IR knows about the keys.
// A hint changes the code a lowering may build, never the result of the op.
def Sortnet_Expect : I32EnumAttr<"Expect",
    "what the keys of the op often hold", [
    I32EnumAttrCase<"Sorted", 0, "sorted">]> {
  let cppNamespace = "::mlir::sortnet";
  let genSpecializedAttr = 0;
}
def Sortnet_ExpectAttr : EnumAttr<Sortnet_Dialect, Sortnet_Expect, "expect">;

// The element types `sortnet.apply` accepts. An integer compares as the
// `signedness` attribute says. A float compares with the hardware minimum and
// maximum of the float type, which cannot keep a NaN or the sign of a zero, so
// the two cases carry different promises and the op description states both. A
// lowering divides the bits of a register by the bits of a key, so the list holds
// the widths that divide every register.
def Sortnet_Element
    : AnyTypeOf<[I8, I16, I32, I64, F16, BF16, F32, F64]>;

// The carried vector of `sortnet.apply`: the values that travel beside the keys
// and come out reordered (design decision D18). The operand is named `payload`,
// and the name is part of the op's text format, so the name stays (D18). The op
// description states the rules of a carried vector, and the verifier checks the
// two rules that matter to a pass: the count of the payload values and the type
// of the second result.
def Sortnet_Payload : FixedVectorOfRankAndType<[1], [AnySignlessInteger]>;

//===----------------------------------------------------------------------===//
// The network attribute.
//===----------------------------------------------------------------------===//

def Sortnet_NetworkAttr : AttrDef<Sortnet_Dialect, "Network"> {
  let mnemonic = "network";
  let summary = "A sorting network: an input count and layers of pairs";
  let description = [{
    The attribute prints its input count, then its layers in the text format
    of `data/`, one bracketed list of pairs per layer:

    ```mlir
    #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>
    ```

    For an ascending sort, a pair `(i, j)` leaves the smaller value at
    position `i` and the larger one at position `j`. Within a layer no
    position appears twice, so the compares of a layer are independent.

    The layers alone do not say what the network promises, because a network
    can be a selection: it may leave some positions unsorted as long as the
    ones the caller reads hold the right values. `keeps` names those
    positions, and its absence says that every position must hold what a
    sorted array holds there. A reader can therefore tell what a network
    promises from the attribute itself, with no second source (design decision
    D26).

    ```mlir
    #sortnet.network<8, [(0,7),(1,6)], ..., keeps=[7]>
    ```

    A selection also says which of its layers a lowering may take short. The
    compare-exchange of a pair writes both of its positions, which costs a
    permute, a minimum, a maximum and a select. Where a layer writes nothing
    that a later compare or a kept position reads at its lower positions, one
    of the two extremes is enough, and `lower_only` or `upper_only` names that
    layer. The name says which position of a pair the rest of the network
    reads; the `order` of the op says which value reaches it, so a layer in
    `upper_only` of an ascending apply needs only its maximum. Both lists
    hold layer indices and stay empty for a sorting network, whose every
    position is read (design decision D26).

    ```mlir
    #sortnet.network<8, [(0,7),(1,6)], ..., keeps=[7], upper_only=[0]>
    ```

    Storage: the input count, the positions of all pairs as one flat list
    (`lo, hi, lo, hi, ...`, layer after layer), the number of pairs in each
    layer, the kept positions, and the two lists of layers. Positions are
    16-bit, which covers every network up to 65,535 inputs.
  }];
  let parameters = (ins
    "uint16_t":$inputs,
    ArrayRefParameter<"uint16_t",
        "the positions of every pair, lower position first">:$positions,
    ArrayRefParameter<"uint32_t", "the number of pairs in each layer">
        :$layerSizes,
    ArrayRefParameter<"uint16_t",
        "the positions the result must get right, in increasing order">
        :$keeps,
    ArrayRefParameter<"uint32_t",
        "the layers that need only the upper position of a pair">
        :$upperOnly,
    ArrayRefParameter<"uint32_t",
        "the layers that need only the lower position of a pair">
        :$lowerOnly);
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
  let extraClassDeclaration = [{
    /// `getLayerCount` returns the number of layers.
    size_t getLayerCount() const { return getLayerSizes().size(); }

    /// `getLayer` returns the positions of the pairs of layer `index`, as a
    /// flat list `lo, hi, lo, hi, ...`.
    ::llvm::ArrayRef<uint16_t> getLayer(size_t index) const;

    /// `selects` tells whether the attribute promises a selection rather than
    /// a full sort, which is the case when the attribute names kept positions.
    /// A network that selects may leave a position outside `keeps` in any
    /// state the caller can tell apart from a wrong one, because no caller
    /// reads such a position.
    bool selects() const { return !getKeeps().empty(); }

    /// `isKept` tells whether the caller reads position `position` of the
    /// result. The caller reads every position of a sorting network.
    bool isKept(uint16_t position) const {
      return getKeeps().empty() || llvm::is_contained(getKeeps(), position);
    }

    /// `onlySide` returns which position of a pair layer `index` still has to
    /// get right: true for the upper position, false for the lower position,
    /// or nothing when the layer has to get both positions right.
    ::std::optional<bool> onlySide(uint32_t index) const {
      if (llvm::is_contained(getUpperOnly(), index))
        return true;
      if (llvm::is_contained(getLowerOnly(), index))
        return false;
      return ::std::nullopt;
    }
  }];
}

//===----------------------------------------------------------------------===//
// The op.
//===----------------------------------------------------------------------===//

class Sortnet_Op<string mnemonic, list<Trait> traits = []>
    : Op<Sortnet_Dialect, mnemonic, traits>;

def Sortnet_ApplyOp : Sortnet_Op<"apply", [
    Pure,
    AllTypesMatch<["input", "result"]>,
    DeclareOpInterfaceMethods<OpAsmOpInterface, ["getAsmResultNames"]>]> {
  let summary = "Applies a sorting network to a vector and to a carried vector";
  let description = [{
    Runs every compare of `network` on `input`, layer by layer, and returns
    the result. When the network is a sorting network, the result is sorted in
    `order`, and the values compare as `signedness` says.

    ```mlir
    %sorted = sortnet.apply %input {network = #network4, order = ascending, signedness = signed} : vector<4xi32>
    ```

    The input count of the network must equal the width of the vector.

    A key-value sort names the keys and a second vector, the carried vector.
    The carried vector travels with the keys: a compare of two positions
    exchanges the two carried values exactly when it exchanges the two keys,
    and moves nothing when the two keys are equal. The op therefore promises
    that one reordering produced both results, so the value at a position of
    `carried` is the one that entered beside the key now at that position of
    `result`.

    ```mlir
    %sorted, %carried = sortnet.apply %keys, %payload {network = #network16, order = ascending, signedness = signed} : vector<16xi32>, vector<16xi8>
    ```

    The argsort is the case that matters most: its carried vector starts as the
    positions 0, 1, 2 and so on, so `carried` holds the argsort indices, the
    source position of every sorted key. The sort is not stable. A network
    compares positions far apart, so equal keys may leave with their carried
    values in any order, and two CPU feature sets may order them differently
    (design decision D18).

    The op holds at most one carried vector, never a list of them. A caller
    that moves more than one column carries the positions and reorders the
    other columns with them afterwards.

    The carried vector is a fixed-width vector of rank 1 of any integer type
    with as many elements as the keys, which the verifier checks. Its element
    width may differ from the key width. The op never compares a carried value,
    so `signedness` says nothing about it. A float column enters as its bits in
    an integer of the same width, which the tool that writes the IR extracts.
    The second result has the type of the carried vector, which the verifier
    also checks, because a pass writes code on the strength of it.

    An input of integers keeps every value it was given, bit for bit, because
    a layer then takes the integer minimum and maximum, which answer with one
    of their two inputs.

    An input of floats compares with the hardware minimum and maximum of the
    type, such as `vminbf16`, which is what makes a float layer cost the same
    two instructions an integer layer costs. Those two instructions answer with
    the second source for both results when the pair holds a NaN or two zeros
    of opposite sign, so such a layer can drop a value. The result of a float
    sort is therefore a permutation of its input only when the array holds no
    NaN and no pair of `−0.0` and `+0.0`. `signedness` says nothing about a
    float element and the lowering ignores it there (design decision D3).

    The optional hint `expect = sorted` says that the keys often stand in
    `order` already. A lowering may then read the order of the keys first and
    return the input unchanged when every key stands in order, before any layer
    runs. The hint changes no result: keys in order are the sorted keys, and the
    carried vector stays beside the keys. The hint holds for integer keys only,
    which the verifier checks.

    ```mlir
    %sorted = sortnet.apply %input {network = #network16, order = ascending, signedness = unsigned, expect = sorted} : vector<16xi32>
    ```
  }];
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
  // An empty literal keeps the printer from a blank in front of a directive.
  let assemblyFormat = [{
    $input `` custom<Payload>($payload) ` ` `{`
    `network` `=` qualified($network) `,` `order` `=` $order `,`
    `signedness` `=` $signedness (`,` `expect` `=` $expect^)? `}`
    `` custom<ExtraAttributes>(attr-dict) `:`
    custom<OperandTypes>(type($input), type($payload), type($carried))
  }];
  let hasVerifier = 1;
}

#endif // SORTNET_TD
