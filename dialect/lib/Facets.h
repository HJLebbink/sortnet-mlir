//===- Facets.h - The policy choices of an apply -----------------*- C++
//-*-===//
//
// The policy choices of the lowering, one small unit each: the kind of the
// keys, how many keys the array holds, the order of the sort, the single side
// of a pair that a layer still needs, and the data hint of the op. Every other
// module asks a facet a question instead of reading a choice of the op or of
// the network (docs/design-rules.md rule 4). The module says what a choice
// means. The module plans no layer, builds no op and reads no register table.
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_LIB_FACETS_H
#define SORTNET_LIB_FACETS_H

#include "sortnet/Sortnet.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"

#include <optional>

#include "llvm/ADT/Sequence.h"

namespace mlir::sortnet::facets {

/// `ElementKind` is the type of the keys of an apply: the element of a key, the
/// width of a key, and the signedness of the keys. `ElementKind` answers what a
/// comparison of two keys is.
class ElementKind {
public:
  ElementKind() = default;

  explicit ElementKind(ApplyOp op)
      : ElementKind(cast<VectorType>(op.getInput().getType()),
                    op.getSignedness()) {}

  ElementKind(VectorType keys, Signedness keysSignedness)
      : keyType(keys.getElementType()),
        keyBits(keyType.getIntOrFloatBitWidth()), signedness(keysSignedness) {}

  /// `bits` is the width of one key.
  [[nodiscard]] unsigned bits() const { return keyBits; }

  /// `lanes` returns how many keys of the element fit in a register of
  /// `registerBits`.
  [[nodiscard]] int64_t lanes(unsigned registerBits) const {
    return registerBits == 0 ? 0 : int64_t(registerBits) / keyBits;
  }

  /// `isSigned` tells whether the keys are of a signed integer type.
  [[nodiscard]] bool isSigned() const {
    return signedness == Signedness::Signed;
  }

  /// `isFloat` tells whether the keys are of a float type. A layer of float
  /// keys takes the hardware minimum and maximum of the float type, which give
  /// the numeric order (design decision D3). A float that sorts in the order
  /// of Rust's `f32::total_cmp` reaches the op as an integer key, so `isFloat`
  /// answers false for such a float.
  [[nodiscard]] bool isFloat() const { return isa<FloatType>(keyType); }

  /// `minimum` returns the smaller of `a` and `b` in each lane, and `maximum`
  /// the larger. The two vectors hold the two sides of every pair of one
  /// layer.
  ///
  /// An integer vector takes `arith.minsi`, `arith.minui` and the two maximum
  /// forms. Each form answers with one of the two inputs of the form, so a sort
  /// of integers keeps every input value, bit for bit.
  ///
  /// A float vector takes `arith.minnumf` and `arith.maxnumf` with `nnan`,
  /// which LLVM lowers to one instruction of the type, such as `vminbf16`.
  /// Without the flag LLVM surrounds each op with a comparison and two masked
  /// moves, and a float layer costs half again what an integer layer costs.
  [[nodiscard]] Value minimum(OpBuilder &builder, Location loc, Value a,
                              Value b) const;
  [[nodiscard]] Value maximum(OpBuilder &builder, Location loc, Value a,
                              Value b) const;

private:
  /// The type of one key and the width of the key.
  Type keyType;
  unsigned keyBits = 0;
  Signedness signedness = Signedness::Signed;
};

/// `Array` is the vector an apply sorts. `ElementKind` is the kind of the keys
/// of the array; `Array` answers how many keys the array holds, so that one
/// cast of the input type decides what the array of an op means.
class Array {
public:
  explicit Array(ApplyOp op)
      : keyCount(cast<VectorType>(op.getInput().getType()).getDimSize(0)) {}

  /// `width` returns how many keys the array holds. The width of one key is
  /// `ElementKind::bits`.
  [[nodiscard]] int64_t width() const { return keyCount; }

private:
  /// How many keys the array holds.
  int64_t keyCount = 0;
};

/// `Direction` is the `order` of an apply: which position of a pair ends up
/// with the smaller of the two values of the pair.
class Direction {
public:
  explicit Direction(Order order) : increasing(order == Order::Ascending) {}

  explicit Direction(ApplyOp op) : Direction(op.getOrder()) {}

  /// `ascending` tells whether the smaller value goes to the lower position.
  [[nodiscard]] bool ascending() const { return increasing; }

  /// `minPosition` returns which of the two positions of a pair holds the
  /// minimum: `lo` for an ascending sort, `hi` for a descending one.
  [[nodiscard]] uint16_t minPosition(uint16_t lo, uint16_t hi) const {
    return increasing ? lo : hi;
  }

  /// `lowerSide` returns the value the lower position of a pair keeps, and
  /// `upperSide` the value the upper position keeps, out of the minimum and
  /// the maximum of the pair.
  [[nodiscard]] Value lowerSide(Value min, Value max) const {
    return increasing ? min : max;
  }
  [[nodiscard]] Value upperSide(Value min, Value max) const {
    return increasing ? max : min;
  }

  /// `minLane` returns the lane of a pair that the select leaves the minimum
  /// in: the lane that reaches the lower position of an ascending pair, and
  /// the lane that reaches the upper position of a descending one.
  /// `lowerLane` and `upperLane` name the two lanes by the position each
  /// reaches.
  [[nodiscard]] int64_t minLane(int64_t lowerLane, int64_t upperLane) const {
    return increasing ? lowerLane : upperLane;
  }

  /// `lowerPredicate` returns the integer compare that says whether `a` holds
  /// the value the lower position of a pair keeps, for keys that are signed
  /// when `isSigned`.
  [[nodiscard]] arith::CmpIPredicate lowerPredicate(bool isSigned) const;

  /// `inOrderPredicate` returns the integer compare that says whether a key
  /// may stand at a lower position than a second key in the sorted result:
  /// at most the second key for an ascending sort, at least the second key for
  /// a descending one. Equal keys stand in order both ways.
  [[nodiscard]] arith::CmpIPredicate inOrderPredicate(bool isSigned) const;

private:
  bool increasing;
};

/// `OneSided` is the single position of a pair that the rest of the network
/// reads, as the network attribute reports the side for one layer (design
/// decision D26): the upper position, the lower position, or both. Where
/// `OneSided` names one position, the other position may hold anything, and the
/// layer costs a permute and one compare instead of four instructions.
class OneSided {
public:
  /// `forLayer` reads the side layer `index` of `network` still needs.
  [[nodiscard]] static OneSided forLayer(const NetworkAttr &network,
                                         uint32_t index) {
    return OneSided(network.onlySide(index));
  }

  /// `readsBoth` tells whether the rest of the network reads both positions of
  /// every pair, which is the case a select answers.
  [[nodiscard]] bool readsBoth() const { return !side.has_value(); }

  /// `onlyUpper` tells whether the layer keeps the upper position of a pair
  /// alone.
  [[nodiscard]] bool onlyUpper() const { return side == true; }

  /// `writesLower` and `writesUpper` tell whether the layer has to write the
  /// register of the lower or of the upper side of a pair. A layer that keeps
  /// one position leaves the other register the values already in the register.
  [[nodiscard]] bool writesLower() const { return side != true; }
  [[nodiscard]] bool writesUpper() const { return side != false; }

  /// `keepsMaximum` tells whether the value the layer keeps is the maximum of
  /// the pair: the maximum reaches the upper position of an ascending
  /// compare-exchange and the lower position of a descending one. The caller
  /// has checked that the layer does need one side only.
  [[nodiscard]] bool keepsMaximum(Direction order) const {
    return *side == order.ascending();
  }

private:
  explicit OneSided(std::optional<bool> side) : side(side) {}

  std::optional<bool> side;
};

/// `Hint` is the data hint of an apply, the attribute `expect`: what the tool
/// that wrote the IR knows about the keys. A hint lets a lowering build a
/// shorter path for the keys the hint names; the result of the apply stays the
/// same.
class Hint {
public:
  explicit Hint(ApplyOp op) : sorted(op.getExpect() == Expect::Sorted) {}

  /// `expectsSorted` tells whether the keys often stand in order already.
  [[nodiscard]] bool expectsSorted() const { return sorted; }

private:
  bool sorted;
};

namespace {

/// `nnan` is the fast-math flag that says no value of the array is a NaN. The
/// flag is what lets a float layer lower to one hardware minimum and one
/// hardware maximum. See the op description of `sortnet.apply` and design
/// decision D3.
[[nodiscard]] arith::FastMathFlagsAttr nnan(OpBuilder &builder) {
  return arith::FastMathFlagsAttr::get(builder.getContext(),
                                       arith::FastMathFlags::nnan);
}

} // namespace

[[nodiscard]] inline Value
ElementKind::minimum(OpBuilder &builder, Location loc, Value a, Value b) const {
  if (isFloat()) {
    return arith::MinNumFOp::create(builder, loc, a, b, nnan(builder))
        .getResult();
  }
  return isSigned() ? arith::MinSIOp::create(builder, loc, a, b).getResult()
                    : arith::MinUIOp::create(builder, loc, a, b).getResult();
}

[[nodiscard]] inline Value
ElementKind::maximum(OpBuilder &builder, Location loc, Value a, Value b) const {
  if (isFloat()) {
    return arith::MaxNumFOp::create(builder, loc, a, b, nnan(builder))
        .getResult();
  }
  return isSigned() ? arith::MaxSIOp::create(builder, loc, a, b).getResult()
                    : arith::MaxUIOp::create(builder, loc, a, b).getResult();
}

[[nodiscard]] inline arith::CmpIPredicate
Direction::lowerPredicate(bool signedKeys) const {
  if (ascending()) {
    return signedKeys ? arith::CmpIPredicate::slt : arith::CmpIPredicate::ult;
  }
  return signedKeys ? arith::CmpIPredicate::sgt : arith::CmpIPredicate::ugt;
}

[[nodiscard]] inline arith::CmpIPredicate
Direction::inOrderPredicate(bool signedKeys) const {
  if (ascending()) {
    return signedKeys ? arith::CmpIPredicate::sle : arith::CmpIPredicate::ule;
  }
  return signedKeys ? arith::CmpIPredicate::sge : arith::CmpIPredicate::uge;
}

/// `maskConstant` returns the `arith.constant` that writes a select mask: an
/// `i1` vector with one entry per bit of `bits`. A caller names the mask and
/// hands over the bits, because the vector type and the dense attribute both
/// follow from the count of bits.
[[nodiscard]] inline Value maskConstant(OpBuilder &builder, Location loc,
                                        ArrayRef<bool> bits) {
  const auto type =
      VectorType::get({int64_t(bits.size())}, builder.getI1Type());
  return arith::ConstantOp::create(
      builder, loc, cast<TypedAttr>(DenseElementsAttr::get(type, bits)));
}

} // namespace mlir::sortnet::facets

#endif // SORTNET_LIB_FACETS_H
