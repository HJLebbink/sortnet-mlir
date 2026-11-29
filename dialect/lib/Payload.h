//===- Payload.h - The carried vector of an apply ----------------*- C++
//-*-===//
//
// The carried vector of design decision D18: an apply that carries one moves
// the carried values of every layer beside the keys of that layer, and
// the answer of which lane moved comes from the keys alone. Both lowerings ask
// this module for the move, so the two shapes of it sit side by side here. The
// module moves a carried vector and answers what keys can carry one; it
// compares no keys, builds no minimum or maximum and chooses no lowering.
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_LIB_PAYLOAD_H
#define SORTNET_LIB_PAYLOAD_H

#include "Facets.h"
#include "Lowering.h"

#include "sortnet/Sortnet.h"

#include "mlir/IR/Builders.h"

#include "llvm/ADT/STLFunctionalExtras.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

namespace mlir::sortnet::payload {

/// `Payload` is the carried vector of an apply that carries one (design
/// decision D18). Every layer moves it beside the keys of that layer: a lane
/// whose key differs from the key it held before the layer took its key from
/// its partner, so it takes the carried value of that partner too. The answer
/// comes from the keys alone, so both positions of a pair take one decision,
/// which keeps both carried values of a pair of equal keys. An apply that
/// carries none leaves every method here to be asked nothing.
class Payload {
public:
  Payload() = default;

  Payload(ApplyOp op, facets::ElementKind kind)
      : carried(op.getPayload()), keys(kind) {}

  /// `operator bool` tells whether the apply carries a carried vector, which
  /// decides whether a layer moves one at all.
  explicit operator bool() const { return bool(carried); }

  /// `input` is the carried vector the apply starts from.
  Value input() const { return carried; }

  /// `keysCanCarry` tells whether keys of this kind can keep a value beside
  /// them. The decision that moves a carried value asks the keys whether they
  /// differ, which an integer compare answers. A float layer takes the hardware
  /// minimum and maximum of its type, and those answer with the second value
  /// for both results of a pair that holds a NaN or two zeros of opposite
  /// sign, so such a layer cannot keep a value beside its key (design decisions
  /// D3 and D18).
  bool keysCanCarry() const { return !keys.isFloat(); }

  /// `movedWithinVector` returns the carried vector of the whole array after
  /// one layer, whose keys were `before` and are now `keys`, and whose carried
  /// partners `partners` builds. The compare of the keys comes first, because
  /// the shuffle of a carried vector may read the keys.
  [[nodiscard]] Value
  movedWithinVector(OpBuilder &builder, lowering::NamedLoc named, Value keys,
                    Value before, Value ownCarried,
                    llvm::function_ref<Value()> partners) const;

  /// `movedWithinRegister` is `movedWithinVector` for one register of the
  /// tracked lowering, whose carried partners the caller has already shuffled.
  [[nodiscard]] Value movedWithinRegister(OpBuilder &builder,
                                          lowering::NamedLoc named, Value keys,
                                          Value before, Value ownCarried,
                                          Value partners) const;

  /// `blended` returns the carried value of one register of a two-register
  /// compare: `won` says which side of each pair kept its minimum, and the two
  /// blends that read it inversely send the carried values of a side to the
  /// register that kept that side's minimum, so a pair of equal keys keeps both
  /// of its carried values.
  [[nodiscard]] Value blended(OpBuilder &builder, lowering::NamedLoc named,
                              Value won, Value first, Value second) const;

private:
  Value carried;
  facets::ElementKind keys;
};

inline Value
Payload::movedWithinVector(OpBuilder &builder, lowering::NamedLoc named,
                           Value keys, Value before, Value ownCarried,
                           llvm::function_ref<Value()> partners) const {
  // The compare of the keys comes before the shuffle of the carried values,
  // which reads the same pattern as the keys of the layer, so LLVM answers a
  // narrow carried vector with the byte permute of the register it already
  // holds the carried values in.
  const Value moved = arith::CmpIOp::create(
      builder, named("_moved"), arith::CmpIPredicate::ne, keys, before);
  return arith::SelectOp::create(builder, named("_carried"), moved, partners(),
                                 ownCarried);
}

[[nodiscard]] inline Value
Payload::movedWithinRegister(OpBuilder &builder, lowering::NamedLoc named,
                             Value keys, Value before, Value ownCarried,
                             Value partners) const {
  return movedWithinVector(builder, named, keys, before, ownCarried,
                           [&] { return partners; });
}

[[nodiscard]] inline Value Payload::blended(OpBuilder &builder,
                                            lowering::NamedLoc named, Value won,
                                            Value first, Value second) const {
  return arith::SelectOp::create(builder, named("_carried"), won, first,
                                 second);
}

} // namespace mlir::sortnet::payload

#endif // SORTNET_LIB_PAYLOAD_H
