//===- Facets.h - The policy choices of an apply -----------------*- C++
//-*-===//
//
// The policy choices of the lowering, one small unit each: the kind of the
// keys, how many keys the array holds, the order of the sort, the single side
// of a pair that a layer still needs, and the data hint of the op. Every other
// module asks a facet a question instead of reading a choice of the op or of
// the network (docs/design-rules.md rule 4). The module says what a choice
// means. The module plans no layer and reads no register table.
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_LIB_FACETS_H
#define SORTNET_LIB_FACETS_H

#include "sortnet/Sortnet.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"

#include <optional>

namespace mlir::sortnet::facets {

/// `ElementKind` is the type of the keys of an apply and the signedness of the
/// keys. `ElementKind` answers what a comparison of two keys is.
class ElementKind {
public:
  /// `selectsDoubles` asks for a compare and a select where the keys are 64-bit
  /// floats.
  explicit ElementKind(ApplyOp op, bool selectsDoubles = false)
      : keyType(op.getInput().getType().getElementType()),
        signedness(op.getSignedness()),
        selects(selectsDoubles && keyType.isF64()) {}

  /// `bits` is the width of one key.
  [[nodiscard]] unsigned bits() const {
    return keyType.getIntOrFloatBitWidth();
  }

  /// `lanes` returns how many keys fit in a register of `registerBits`.
  [[nodiscard]] int64_t lanes(unsigned registerBits) const {
    return registerBits / bits();
  }

  /// `isSigned` tells whether the keys are of a signed integer type.
  [[nodiscard]] bool isSigned() const {
    return signedness == Signedness::Signed;
  }

  /// `isFloat` tells whether the keys are of a float type. A float that sorts
  /// in the order of Rust's `f32::total_cmp` reaches the op as an integer key,
  /// so `isFloat` answers false for such a float (design decision D3).
  [[nodiscard]] bool isFloat() const { return isa<FloatType>(keyType); }

  /// `minimum` returns the smaller of `a` and `b` in each lane, and `maximum`
  /// the larger. The two vectors hold the two sides of every pair of one
  /// layer.
  ///
  /// An integer form answers with one of the two inputs of the form, so a sort
  /// of integers keeps every input value, bit for bit.
  ///
  /// The float forms carry `nnan`, the flag that says no key is a NaN, so LLVM
  /// lowers each form to one instruction of the type, such as `vminbf16`.
  /// Without the flag LLVM surrounds each op with a comparison and two masked
  /// moves, and a float layer costs half again what an integer layer costs.
  ///
  /// Where `selectsDoubles` holds, a layer of 64-bit floats takes a compare and
  /// a select in place of the float form (`docs/llvm-workarounds.md`).
  [[nodiscard]] Value minimum(OpBuilder &builder, Location loc, Value a,
                              Value b) const {
    if (selects) {
      return selected(builder, loc, arith::CmpFPredicate::OLT, a, b);
    }
    if (isFloat()) {
      return arith::MinNumFOp::create(builder, loc, a, b,
                                      arith::FastMathFlags::nnan);
    }
    return isSigned() ? arith::MinSIOp::create(builder, loc, a, b).getResult()
                      : arith::MinUIOp::create(builder, loc, a, b).getResult();
  }
  [[nodiscard]] Value maximum(OpBuilder &builder, Location loc, Value a,
                              Value b) const {
    if (selects) {
      return selected(builder, loc, arith::CmpFPredicate::OGT, a, b);
    }
    if (isFloat()) {
      return arith::MaxNumFOp::create(builder, loc, a, b,
                                      arith::FastMathFlags::nnan);
    }
    return isSigned() ? arith::MaxSIOp::create(builder, loc, a, b).getResult()
                      : arith::MaxUIOp::create(builder, loc, a, b).getResult();
  }

private:
  Type keyType;
  Signedness signedness;
  bool selects;

  /// `selected` returns `a` in each lane where `predicate` holds for `a` and
  /// `b`, and `b` in every other lane. The x86 minimum and maximum compute the
  /// pair of ops, so LLVM needs no flag to take one instruction.
  static Value selected(OpBuilder &builder, Location loc,
                        arith::CmpFPredicate predicate, Value a, Value b) {
    const Value first = arith::CmpFOp::create(builder, loc, predicate, a, b);
    return arith::SelectOp::create(builder, loc, first, a, b);
  }
};

/// `width` returns how many keys the vector holds that `op` sorts.
[[nodiscard]] inline int64_t width(ApplyOp op) {
  return op.getInput().getType().getDimSize(0);
}

/// `Direction` is the `order` of an apply: which position of a pair ends up
/// with the smaller of the two values of the pair.
class Direction {
public:
  explicit Direction(ApplyOp op)
      : increasing(op.getOrder() == Order::Ascending) {}

  /// `ascending` tells whether the smaller value goes to the lower position.
  [[nodiscard]] bool ascending() const { return increasing; }

  /// `minEnd` returns which end of a pair holds the minimum: `lower` for an
  /// ascending sort, `upper` for a descending one. The two ends are two
  /// positions, or the two lanes that reach the positions.
  [[nodiscard]] int64_t minEnd(int64_t lower, int64_t upper) const {
    return increasing ? lower : upper;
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

  /// `lowerPredicate` returns the integer compare that says whether `a` holds
  /// the value the lower position of a pair keeps, for keys that are signed
  /// when `isSigned`.
  [[nodiscard]] arith::CmpIPredicate lowerPredicate(bool isSigned) const {
    if (increasing) {
      return isSigned ? arith::CmpIPredicate::slt : arith::CmpIPredicate::ult;
    }
    return isSigned ? arith::CmpIPredicate::sgt : arith::CmpIPredicate::ugt;
  }

  /// `inOrderPredicate` returns the integer compare that says whether a key may
  /// stand at a lower position than a second key in the sorted result. Equal
  /// keys stand in order both ways.
  [[nodiscard]] arith::CmpIPredicate inOrderPredicate(bool isSigned) const {
    if (increasing) {
      return isSigned ? arith::CmpIPredicate::sle : arith::CmpIPredicate::ule;
    }
    return isSigned ? arith::CmpIPredicate::sge : arith::CmpIPredicate::uge;
  }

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
  /// `OneSided(network, index)` reads the side layer `index` of `network` still
  /// needs.
  OneSided(const NetworkAttr &network, uint32_t index)
      : side(network.onlySide(index)) {}

  /// `readsBoth` tells whether the rest of the network reads both positions of
  /// every pair, which is the case a select answers.
  [[nodiscard]] bool readsBoth() const { return !side.has_value(); }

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
  std::optional<bool> side;
};

/// `expectsSorted` tells whether the attribute `expect` of `op` says that the
/// keys often stand in order already. The hint of the tool that wrote the IR
/// lets a lowering build a shorter path for such keys; the result of the apply
/// stays the same.
[[nodiscard]] inline bool expectsSorted(ApplyOp op) {
  return op.getExpect() == Expect::Sorted;
}

/// `maskConstant` returns the constant of a select mask: an `i1` vector with
/// one entry per bit of `bits`.
[[nodiscard]] inline Value maskConstant(OpBuilder &builder, Location loc,
                                        ArrayRef<bool> bits) {
  const auto type =
      VectorType::get({int64_t(bits.size())}, builder.getI1Type());
  return arith::ConstantOp::create(builder, loc,
                                   DenseIntElementsAttr::get(type, bits));
}

} // namespace mlir::sortnet::facets

#endif // SORTNET_LIB_FACETS_H
