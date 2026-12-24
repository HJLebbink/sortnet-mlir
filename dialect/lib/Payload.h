//===- Payload.h - The carried vector of an apply ----------------*- C++
//-*-===//
//
// The move of the carried vector of design decision D18. A lane whose key
// differs from the key that the lane held before a layer took the key of the
// partner of the lane, so the lane takes the carried value of the partner too.
// The answer comes from the keys alone, so both positions of a pair take one
// decision, which keeps both carried values of a pair of equal keys.
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_LIB_PAYLOAD_H
#define SORTNET_LIB_PAYLOAD_H

#include "Lowering.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"

#include "llvm/ADT/STLFunctionalExtras.h"

namespace mlir::sortnet::payload {

/// `moved` returns the carried values of a vector of keys after one layer. The
/// keys were `before` and are now `keys`, the carried values were `carried`,
/// and `partners` builds the carried values of the partners. The compare of the
/// keys comes before the shuffle of a carried vector that `partners` builds, so
/// LLVM answers a narrow carried vector with the byte permute of the register
/// that already holds the carried values.
[[nodiscard]] inline Value moved(OpBuilder &builder, lowering::NamedLoc named,
                                 Value keys, Value before, Value carried,
                                 llvm::function_ref<Value()> partners) {
  const Value differs = arith::CmpIOp::create(
      builder, named("_moved"), arith::CmpIPredicate::ne, keys, before);
  return arith::SelectOp::create(builder, named("_carried"), differs,
                                 partners(), carried);
}

} // namespace mlir::sortnet::payload

#endif // SORTNET_LIB_PAYLOAD_H
