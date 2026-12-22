//===- Sortnet.cpp - The sortnet dialect --------------------------*- C++
//-*-===//
//
// Defines the dialect, the network attribute and the op `sortnet.apply`, with
// the assembly format of each and the verifier of each. The verifiers check
// everything that the lowering passes rely on, because the toolchain builds
// without assertions (docs/development.md).
//
//===----------------------------------------------------------------------===//

#include "sortnet/Sortnet.h"

#include "Facets.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"

#include "sortnet/SortnetDialect.cpp.inc"
#include "sortnet/SortnetEnums.cpp.inc"

#define GET_ATTRDEF_CLASSES
#include "sortnet/SortnetAttrs.cpp.inc"

#define GET_OP_CLASSES
#include "sortnet/SortnetOps.cpp.inc"

namespace mlir::sortnet {

namespace {

/// Prints every network once, as an alias such as `#network16` at the top of
/// the file, because the 128-input network has 1,435 pairs, too many to
/// repeat at each use (docs/code-style.md section 2). MLIR adds a suffix when
/// two networks of equal input count meet in one file.
struct SortnetOpAsmInterface : public OpAsmDialectInterface {
  using OpAsmDialectInterface::OpAsmDialectInterface;

  AliasResult getAlias(Attribute attr, raw_ostream &os) const override {
    if (auto network = dyn_cast<NetworkAttr>(attr)) {
      os << "network" << network.getInputs();
      return AliasResult::FinalAlias;
    }
    return AliasResult::NoAlias;
  }
};

/// `verifyLayers` checks one list of layer indices of the network attribute,
/// which `name` says how the attribute spells. An index must name a layer the
/// network holds, the list must ascend, and no index may also sit in `other`,
/// the list of the other side of a pair.
LogicalResult verifyLayers(ArrayRef<uint32_t> list, ArrayRef<uint32_t> other,
                           StringRef name, size_t layerCount,
                           function_ref<InFlightDiagnostic()> emitError) {
  uint32_t previous = 0;
  for (size_t at : llvm::seq<size_t>(0, list.size())) {
    if (list[at] >= layerCount) {
      return emitError() << name << " names layer " << list[at]
                         << ", but the network has " << layerCount << " layers";
    }
    if (at != 0 && list[at] <= previous) {
      return emitError() << name << " names layer " << list[at]
                         << " out of order";
    }
    if (llvm::is_contained(other, list[at])) {
      return emitError() << "layer " << list[at] << " is named by " << name
                         << " and by the list of the other side";
    }
    previous = list[at];
  }
  return success();
}

/// `layerOffset` returns where the pairs of layer `layer` start in the flat
/// list of positions, counting two entries for every pair of every earlier
/// layer.
[[nodiscard]] size_t layerOffset(ArrayRef<uint32_t> layerSizes, size_t layer) {
  size_t at = 0;
  for (uint32_t size : layerSizes.take_front(layer)) {
    at += 2 * size;
  }
  return at;
}

/// `readAfter` fills `read` with the positions the layers after `layer` read,
/// together with the kept positions, the only readers of a value once a layer
/// is over: a later layer reads both positions of each pair of the later layer,
/// and the caller reads the kept positions and nothing else.
void readAfter(uint16_t inputs, ArrayRef<uint16_t> positions,
               ArrayRef<uint32_t> layerSizes, ArrayRef<uint16_t> keeps,
               size_t layer, llvm::BitVector &read) {
  read.resize(inputs);
  read.reset();
  for (uint16_t position : keeps) {
    read.set(position);
  }
  size_t at = layerOffset(layerSizes, layer + 1);
  for (size_t index : llvm::seq<size_t>(layer + 1, layerSizes.size())) {
    for (uint32_t pair = 0; pair < layerSizes[index]; ++pair, at += 2) {
      read.set(positions[at]);
      read.set(positions[at + 1]);
    }
  }
}

/// `verifyOneSided` checks the claim that `list` makes about the network. A
/// layer of `upper_only` leaves the value at the lower position of a pair
/// unread by the rest of the network. For `lower_only` the unread value sits at
/// the upper position of the pair. The layers alone do not show the claim, and
/// a lowering pass writes code on the strength of the claim, so the attribute
/// checks the claim. A caller may leave a layer out of both lists, which asks
/// for the ordinary lowering of that layer and is always right.
LogicalResult verifyOneSided(uint16_t inputs, ArrayRef<uint16_t> positions,
                             ArrayRef<uint32_t> layerSizes,
                             ArrayRef<uint16_t> keeps, ArrayRef<uint32_t> list,
                             bool upper, StringRef name,
                             function_ref<InFlightDiagnostic()> emitError) {
  for (uint32_t layer : list) {
    size_t at = layerOffset(layerSizes, layer);
    llvm::BitVector read;
    readAfter(inputs, positions, layerSizes, keeps, layer, read);
    for (uint32_t pair = 0; pair < layerSizes[layer]; ++pair, at += 2) {
      uint16_t left = upper ? positions[at] : positions[at + 1];
      if (read.test(left)) {
        return emitError() << name << " names layer " << layer
                           << ", but something after that layer reads position "
                           << left << " of its pair (" << positions[at] << ","
                           << positions[at + 1] << ")";
      }
    }
  }
  return success();
}

/// `integerList` parses `[a,b,c]` of `T` into `list`. An empty list parses as
/// nothing, which is how the attribute omits a list that holds no entries.
template <typename T>
ParseResult integerList(AsmParser &parser, SmallVectorImpl<T> &list) {
  return parser.parseCommaSeparatedList(AsmParser::Delimiter::Square, [&]() {
    T value = 0;
    if (parser.parseInteger(value)) {
      return failure();
    }
    list.push_back(value);
    return success();
  });
}

/// `parseEnumWord` reads the word that names one value of an enum attribute,
/// and fails with `expected` when the word names none. `symbolize` is the
/// generated `symbolize...` of that enum.
template <typename EnumT>
ParseResult parseEnumWord(AsmParser &parser, StringRef expected,
                          std::optional<EnumT> (*symbolize)(StringRef),
                          EnumT &value) {
  const SMLoc at = parser.getCurrentLocation();
  StringRef word;
  if (parser.parseKeyword(&word)) {
    return failure();
  }
  const std::optional<EnumT> parsed = symbolize(word);
  if (!parsed) {
    return parser.emitError(at, expected);
  }
  value = *parsed;
  return success();
}

/// `printList` prints `, name=[a,b,c]`, or nothing when the list is empty, so
/// that a network attribute does not carry empty lists. A comma and no space
/// separate the entries, matching the pairs.
template <typename T>
void printList(AsmPrinter &printer, StringRef name, ArrayRef<T> list) {
  if (list.empty()) {
    return;
  }
  printer << ", " << name << "=[";
  for (size_t at : llvm::seq<size_t>(0, list.size())) {
    if (at != 0) {
      printer << ',';
    }
    printer << list[at];
  }
  printer << ']';
}

} // namespace

void SortnetDialect::initialize() {
  addAttributes<
#define GET_ATTRDEF_LIST
#include "sortnet/SortnetAttrs.cpp.inc"
      >();
  addOperations<
#define GET_OP_LIST
#include "sortnet/SortnetOps.cpp.inc"
      >();
  addInterfaces<SortnetOpAsmInterface>();
}

//===----------------------------------------------------------------------===//
// NetworkAttr
//===----------------------------------------------------------------------===//

ArrayRef<uint16_t> NetworkAttr::getLayer(size_t index) const {
  const size_t start = layerOffset(getLayerSizes(), index);
  return getPositions().slice(start, 2 * getLayerSizes()[index]);
}

LogicalResult NetworkAttr::verify(function_ref<InFlightDiagnostic()> emitError,
                                  uint16_t inputs, ArrayRef<uint16_t> positions,
                                  ArrayRef<uint32_t> layerSizes,
                                  ArrayRef<uint16_t> keeps,
                                  ArrayRef<uint32_t> upperOnly,
                                  ArrayRef<uint32_t> lowerOnly) {
  uint64_t pairs = 0;
  for (uint32_t size : layerSizes) {
    pairs += size;
  }
  if (positions.size() != 2 * pairs) {
    return emitError() << "the network holds " << positions.size()
                       << " positions, but its layers count " << pairs
                       << " pairs";
  }

  llvm::BitVector used(inputs);
  size_t at = 0;
  for (auto [index, size] : llvm::enumerate(layerSizes)) {
    const size_t layer = index + 1;
    if (size == 0) {
      return emitError() << "layer " << layer << " holds no pair";
    }
    used.reset();
    for (uint32_t pair = 0; pair < size; ++pair, at += 2) {
      uint16_t lo = positions[at];
      uint16_t hi = positions[at + 1];
      if (lo >= hi) {
        return emitError() << "pair (" << lo << "," << hi << ") in layer "
                           << layer
                           << " does not have its first position below its "
                              "second";
      }
      if (hi >= inputs) {
        return emitError() << "position " << hi << " in layer " << layer
                           << " is not below the input count " << inputs;
      }
      for (uint16_t position : {lo, hi}) {
        if (used.test(position)) {
          return emitError() << "position " << position
                             << " appears twice in layer " << layer;
        }
        used.set(position);
      }
    }
  }

  // The kept positions define a selection, so a network that names one-sided
  // layers must keep at least one position.
  if (keeps.empty() && (!upperOnly.empty() || !lowerOnly.empty())) {
    return emitError()
           << "names layers that need only one side of a pair without naming "
              "any kept position";
  }
  uint16_t last = 0;
  for (size_t at : llvm::seq<size_t>(0, keeps.size())) {
    if (keeps[at] >= inputs) {
      return emitError() << "kept position " << keeps[at]
                         << " is not below the input count " << inputs;
    }
    if (at != 0 && keeps[at] <= last) {
      return emitError() << "kept position " << keeps[at]
                         << " is not above the "
                         << "one before it";
    }
    last = keeps[at];
  }

  if (failed(verifyLayers(upperOnly, lowerOnly, "upper_only", layerSizes.size(),
                          emitError))) {
    return failure();
  }
  if (failed(verifyLayers(lowerOnly, upperOnly, "lower_only", layerSizes.size(),
                          emitError))) {
    return failure();
  }
  if (failed(verifyOneSided(inputs, positions, layerSizes, keeps, upperOnly,
                            /*upper=*/true, "upper_only", emitError))) {
    return failure();
  }
  if (failed(verifyOneSided(inputs, positions, layerSizes, keeps, lowerOnly,
                            /*upper=*/false, "lower_only", emitError))) {
    return failure();
  }
  return success();
}

/// Parses `<inputs, [(lo,hi),...], [(lo,hi),...], ..., keeps=[...],
/// upper_only=[...], lower_only=[...]>` after the mnemonic. An entry without a
/// keyword names a layer, and an absent keyword list stands for no entries.
Attribute NetworkAttr::parse(AsmParser &parser, Type) {
  SMLoc loc = parser.getCurrentLocation();
  uint16_t inputs = 0;
  SmallVector<uint16_t> positions;
  SmallVector<uint32_t> layerSizes;
  SmallVector<uint16_t> keeps;
  SmallVector<uint32_t> upperOnly;
  SmallVector<uint32_t> lowerOnly;
  if (parser.parseLess() || parser.parseInteger(inputs)) {
    return {};
  }
  while (succeeded(parser.parseOptionalComma())) {
    if (succeeded(parser.parseOptionalKeyword("keeps"))) {
      if (parser.parseEqual() || integerList(parser, keeps)) {
        return {};
      }
      continue;
    }
    if (succeeded(parser.parseOptionalKeyword("upper_only"))) {
      if (parser.parseEqual() || integerList(parser, upperOnly)) {
        return {};
      }
      continue;
    }
    if (succeeded(parser.parseOptionalKeyword("lower_only"))) {
      if (parser.parseEqual() || integerList(parser, lowerOnly)) {
        return {};
      }
      continue;
    }
    uint32_t size = 0;
    const auto parsePair = [&]() -> ParseResult {
      uint16_t lo = 0;
      uint16_t hi = 0;
      if (parser.parseLParen() || parser.parseInteger(lo) ||
          parser.parseComma() || parser.parseInteger(hi) ||
          parser.parseRParen()) {
        return failure();
      }
      positions.push_back(lo);
      positions.push_back(hi);
      ++size;
      return success();
    };
    if (parser.parseCommaSeparatedList(AsmParser::Delimiter::Square,
                                       parsePair)) {
      return {};
    }
    layerSizes.push_back(size);
  }
  if (parser.parseGreater()) {
    return {};
  }
  return NetworkAttr::getChecked([&] { return parser.emitError(loc); },
                                 parser.getContext(), inputs, positions,
                                 layerSizes, keeps, upperOnly, lowerOnly);
}

/// Prints each layer in the text format of `data/`, so a reader can compare the
/// printed network with the data file.
void NetworkAttr::print(AsmPrinter &printer) const {
  printer << '<' << getInputs();
  for (size_t index : llvm::seq<size_t>(0, getLayerCount())) {
    ArrayRef<uint16_t> layer = getLayer(index);
    printer << ", [";
    for (size_t at = 0; at < layer.size(); at += 2) {
      if (at != 0) {
        printer << ',';
      }
      printer << '(' << layer[at] << ',' << layer[at + 1] << ')';
    }
    printer << ']';
  }
  printList(printer, "keeps", getKeeps());
  printList(printer, "upper_only", getUpperOnly());
  printList(printer, "lower_only", getLowerOnly());
  printer << '>';
}

//===----------------------------------------------------------------------===//
// ApplyOp
//===----------------------------------------------------------------------===//

void ApplyOp::getAsmResultNames(OpAsmSetValueNameFn setNameFn) {
  setNameFn(getResult(), "sorted");
  if (getCarried()) {
    setNameFn(getCarried(), "carried");
  }
}

LogicalResult ApplyOp::verify() {
  const int64_t width = facets::Array(*this).width();
  if (width != getNetwork().getInputs()) {
    return emitOpError() << "has a network of " << getNetwork().getInputs()
                         << " inputs, but its vector holds " << width
                         << " values";
  }

  // The order of float keys under the hardware minimum and maximum is no total
  // order once a NaN or a signed zero arrives, so no read of the keys can say
  // that float keys stand in order.
  if (getExpect() && facets::ElementKind(*this).isFloat()) {
    return emitOpError() << "expects sorted keys, but the keys are floats";
  }

  // The payload and the reordered payload come together: the op either sorts
  // the keys alone or carries one payload beside the keys.
  if (!getPayload() && getCarried()) {
    return emitOpError() << "returns a carried vector without a payload";
  }
  if (getPayload() && !getCarried()) {
    return emitOpError() << "carries a payload without returning a carried "
                            "vector";
  }
  if (!getPayload()) {
    return success();
  }

  VectorType payloadType = getPayload().getType();
  if (payloadType.getDimSize(0) != width) {
    return emitOpError() << "carries a payload of " << payloadType.getDimSize(0)
                         << " values, but its keys hold " << width << " values";
  }
  if (getCarried().getType() != payloadType) {
    return emitOpError() << "returns a carried vector of "
                         << getCarried().getType() << ", but its payload is "
                         << payloadType;
  }
  return success();
}

/// Prints
/// ` %input {network = #network16, order = ascending, signedness = signed}
/// : vector<16xi32>`, and with a payload
/// ` %keys, %payload {network = #network16, order = ascending, signedness =
/// signed} : vector<16xi32>, vector<16xi8>`. The hint `expect = sorted` follows
/// the signedness inside the braces when the op carries the hint. The type list
/// names the operands, and each result takes the type of the operand that the
/// result reorders.
void ApplyOp::print(OpAsmPrinter &printer) {
  printer << ' ' << getInput();
  if (getPayload()) {
    printer << ", " << getPayload();
  }
  printer << " {network = ";
  printer.printAttribute(getNetwork());
  printer << ", order = " << stringifyOrder(getOrder())
          << ", signedness = " << stringifySignedness(getSignedness());
  if (std::optional<Expect> expect = getExpect()) {
    printer << ", expect = " << stringifyExpect(*expect);
  }
  printer << '}';
  // The lines above print the attributes of the op already; print only the
  // attributes the lines above do not cover.
  printer.printOptionalAttrDict((*this)->getAttrs(), getAttributeNames());
  printer << " : " << getInput().getType();
  if (getPayload()) {
    printer << ", " << getPayload().getType();
  }
}

ParseResult ApplyOp::parse(OpAsmParser &parser, OperationState &result) {
  OpAsmParser::UnresolvedOperand input, payload;
  SmallVector<OpAsmParser::UnresolvedOperand, 2> operands;
  if (parser.parseOperand(input)) {
    return failure();
  }
  operands.push_back(input);
  const bool carries = succeeded(parser.parseOptionalComma());
  if (carries && parser.parseOperand(payload)) {
    return failure();
  }
  if (carries) {
    operands.push_back(payload);
  }

  NetworkAttr network;
  if (parser.parseLBrace() || parser.parseKeyword("network") ||
      parser.parseEqual() || parser.parseAttribute(network) ||
      parser.parseComma() || parser.parseKeyword("order") ||
      parser.parseEqual()) {
    return failure();
  }

  Order order;
  if (parseEnumWord(parser, "expected ascending or descending", symbolizeOrder,
                    order)) {
    return failure();
  }

  if (parser.parseComma() || parser.parseKeyword("signedness") ||
      parser.parseEqual()) {
    return failure();
  }
  Signedness signedness;
  if (parseEnumWord(parser, "expected signed or unsigned", symbolizeSignedness,
                    signedness)) {
    return failure();
  }

  std::optional<Expect> expect;
  if (succeeded(parser.parseOptionalComma())) {
    Expect hint;
    if (parser.parseKeyword("expect") || parser.parseEqual() ||
        parseEnumWord(parser, "expected sorted", symbolizeExpect, hint)) {
      return failure();
    }
    expect = hint;
  }

  if (parser.parseRBrace()) {
    return failure();
  }
  // An entry of the second dictionary with the name of an attribute of the op
  // would replace the value between the braces.
  const SMLoc second = parser.getCurrentLocation();
  if (parser.parseOptionalAttrDict(result.attributes)) {
    return failure();
  }
  for (StringRef name : getAttributeNames()) {
    if (result.attributes.get(name)) {
      return parser.emitError(second) << "names '" << name << "' a second time";
    }
  }

  // The type list names the operands: the keys, plus the payload when the op
  // carries a payload. Each result takes the type of the value that the result
  // reorders, so the carried vector and the payload can never be spelled apart.
  SmallVector<Type, 2> types;
  VectorType keysType;
  if (parser.parseColonType(keysType)) {
    return failure();
  }
  types.push_back(keysType);
  Type payloadType;
  if (succeeded(parser.parseOptionalComma())) {
    if (!carries) {
      return parser.emitError(parser.getCurrentLocation(),
                              "names a payload type, but no payload operand");
    }
    if (parser.parseType(payloadType)) {
      return failure();
    }
    types.push_back(payloadType);
  } else if (carries) {
    return parser.emitError(parser.getCurrentLocation(),
                            "names a payload operand, but no payload type");
  }

  if (parser.resolveOperands(operands, types, parser.getCurrentLocation(),
                             result.operands)) {
    return failure();
  }

  MLIRContext *context = parser.getContext();
  Properties &properties = result.getOrAddProperties<Properties>();
  properties.network = network;
  properties.order = OrderAttr::get(context, order);
  properties.signedness = SignednessAttr::get(context, signedness);
  if (expect) {
    properties.expect = ExpectAttr::get(context, *expect);
  }
  result.addTypes(types);
  return success();
}

} // namespace mlir::sortnet
