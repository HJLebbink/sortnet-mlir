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

/// `printList` prints `, name=[a,b,c]`, or nothing when the list is empty, so
/// that a network attribute does not carry empty lists. A comma and no space
/// separate the entries, matching the pairs.
template <typename T>
void printList(AsmPrinter &printer, StringRef name, ArrayRef<T> list) {
  if (list.empty()) {
    return;
  }
  printer << ", " << name << "=[";
  llvm::interleave(list, printer.getStream(), ",");
  printer << ']';
}

/// `parsePayload` parses the payload behind the keys. A comma without an
/// operand is an error, because an apply that lost the payload would sort the
/// keys alone.
ParseResult
parsePayload(OpAsmParser &parser,
             std::optional<OpAsmParser::UnresolvedOperand> &payload) {
  if (failed(parser.parseOptionalComma())) {
    return success();
  }
  return parser.parseOperand(payload.emplace());
}

void printPayload(OpAsmPrinter &printer, ApplyOp, Value payload) {
  if (payload) {
    printer << ", " << payload;
  }
}

/// `parseExtraAttributes` parses the second dictionary of an apply, which holds
/// attributes of other dialects. An entry with the name of an attribute of the
/// op would replace the value between the braces of the op.
ParseResult parseExtraAttributes(OpAsmParser &parser, NamedAttrList &extra) {
  const SMLoc at = parser.getCurrentLocation();
  if (parser.parseOptionalAttrDict(extra)) {
    return failure();
  }
  for (StringRef name : ApplyOp::getAttributeNames()) {
    if (extra.get(name)) {
      return parser.emitError(at) << "names '" << name << "' a second time";
    }
  }
  return success();
}

void printExtraAttributes(OpAsmPrinter &printer, ApplyOp op,
                          DictionaryAttr attributes) {
  printer.printOptionalAttrDict(attributes.getValue(),
                                ApplyOp::getAttributeNames());
}

/// `parseOperandTypes` parses the types of the keys and of the payload. Each
/// result takes the type of the operand that the result reorders, so the text
/// cannot spell the payload and the carried vector apart.
ParseResult parseOperandTypes(OpAsmParser &parser, Type &keys, Type &payload,
                              Type &carried) {
  if (parser.parseType(keys) ||
      (succeeded(parser.parseOptionalComma()) && parser.parseType(payload))) {
    return failure();
  }
  carried = payload;
  return success();
}

void printOperandTypes(OpAsmPrinter &printer, ApplyOp, Type keys, Type payload,
                       Type) {
  printer << keys;
  if (payload) {
    printer << ", " << payload;
  }
}

} // namespace

} // namespace mlir::sortnet

// The generated parser and printer of the op call the four functions above.
#define GET_OP_CLASSES
#include "sortnet/SortnetOps.cpp.inc"

namespace mlir::sortnet {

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
  size_t start = 0;
  for (uint32_t size : getLayerSizes().take_front(index)) {
    start += 2 * size;
  }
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
  const auto ascends = [&](StringRef name, auto list,
                           size_t count) -> LogicalResult {
    for (size_t at : llvm::seq<size_t>(0, list.size())) {
      if (list[at] >= count) {
        return emitError() << name << " names " << list[at]
                           << ", which is not below the count " << count;
      }
      if (at != 0 && list[at] <= list[at - 1]) {
        return emitError() << name << " names " << list[at] << " out of order";
      }
    }
    return success();
  };
  if (failed(ascends("keeps", keeps, inputs)) ||
      failed(ascends("upper_only", upperOnly, layerSizes.size())) ||
      failed(ascends("lower_only", lowerOnly, layerSizes.size()))) {
    return failure();
  }

  // A layer of `upper_only` leaves the value at the lower position of a pair
  // unread by the rest of the network, and a layer of `lower_only` the value at
  // the upper position. A lowering pass writes code on the strength of the
  // claim, so the walk from the last layer checks the claim: `read` holds the
  // positions that the caller and the layers after `layer` read.
  llvm::BitVector read(inputs);
  for (uint16_t position : keeps) {
    read.set(position);
  }
  for (size_t layer : llvm::reverse(llvm::seq(layerSizes.size()))) {
    const ArrayRef<uint16_t> pairs = positions.take_back(2 * layerSizes[layer]);
    positions = positions.drop_back(pairs.size());
    const bool upper = llvm::is_contained(upperOnly, layer);
    const bool lower = llvm::is_contained(lowerOnly, layer);
    if (upper && lower) {
      return emitError() << "layer " << layer
                         << " is named by upper_only and by lower_only";
    }
    for (size_t at = 0; at < pairs.size() && (upper || lower); at += 2) {
      const uint16_t left = upper ? pairs[at] : pairs[at + 1];
      if (read.test(left)) {
        return emitError() << (upper ? "upper_only" : "lower_only")
                           << " names layer " << layer
                           << ", but something after that layer reads position "
                           << left << " of its pair (" << pairs[at] << ","
                           << pairs[at + 1] << ")";
      }
    }
    for (uint16_t position : pairs) {
      read.set(position);
    }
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
    StringRef name;
    if (succeeded(parser.parseOptionalKeyword(
            &name, {"keeps", "upper_only", "lower_only"}))) {
      if (parser.parseEqual() ||
          (name == "keeps"
               ? integerList(parser, keeps)
               : integerList(parser,
                             name == "upper_only" ? upperOnly : lowerOnly))) {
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
  const int64_t width = facets::width(*this);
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
  if (!getPayload() != !getCarried()) {
    return emitOpError()
           << (getPayload() ? "carries a payload without returning a carried "
                              "vector"
                            : "returns a carried vector without a payload");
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

} // namespace mlir::sortnet
