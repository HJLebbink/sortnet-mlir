//===- WholeVectorLowering.h - Lower a network as one vector -----*- C++
//-*-===//
//
// The entry of the whole-vector lowering. The pass hands an apply to it and
// gets the two values that replace its results, and the module builds the ops
// of every layer on one vector as wide as the array, which leaves the split
// into registers to LLVM. It does not read the lane table of the tracked path,
// and it does not decide which lowering an array takes: that is the measured
// policy of the pass.
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_LIB_WHOLEVECTORLOWERING_H
#define SORTNET_LIB_WHOLEVECTORLOWERING_H

#include "Lowering.h"

#include "sortnet/Sortnet.h"

#include "mlir/IR/Builders.h"

#include "Facets.h"
#include "MaskPolicy.h"
#include "Payload.h"
#include "Plan.h"
#include "Workarounds.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"

namespace mlir::sortnet::wholeVector {

/// `lowerWholeVector` lowers `op` as one vector as wide as the array and leaves
/// the split into registers to LLVM. `masks` is the mask policy the pass built
/// for the run, which the plan of a layer and the emitter of its mask both ask.
[[nodiscard]] inline lowering::Lowered
lowerWholeVector(OpBuilder &builder, ApplyOp op,
                 lowering::Workarounds workarounds,
                 const maskpolicy::MaskPolicy &masks) {
  const int64_t width = facets::Array(op).width();
  NetworkAttr network = op.getNetwork();
  facets::Direction order(op);
  facets::ElementKind keys(op);

  Value current = op.getInput();
  mlir::sortnet::payload::Payload payload(op, keys);
  Value carried = payload.input();
  /// The select mask of every layer that needed one, in layer order. The policy
  /// reads it so that a later layer can take its free bits from a mask the run
  /// has already written, and every layer adds the mask it writes.
  SmallVector<SmallVector<bool>> written;
  for (size_t index : llvm::seq<size_t>(0, network.getLayerCount())) {
    // A name location per value, such as `layer3_min`.
    const auto named = [&](StringRef suffix) -> Location {
      return NameLoc::get(
          builder.getStringAttr("layer" + Twine(index + 1) + suffix),
          op.getLoc());
    };

    planner::WholeLayerPlan plan = planner::planWholeLayer(
        network.getLayer(index), width, order, masks, written);
    Value mask = facets::maskConstant(
        builder, named(plan.selectsMax ? "_keep_max" : "_keep_min"),
        plan.selectMask);
    mask = masks.hideHalfMasks(builder, named, mask, plan.selectMask);
    // The partner of every position, for the keys and for the carried vector:
    // the carried shuffle reads the same pattern as the keys.
    const auto partnersOf = [&](Value source, StringRef suffix) -> Value {
      if (workarounds.permute) {
        if (Value permuted = mlir::sortnet::workarounds::buildAvx512Permute(
                builder, named, source, plan.partner)) {
          return permuted;
        }
      }
      return vector::ShuffleOp::create(
                 builder, named(suffix), source, source,
                 builder.getDenseI64ArrayAttr(plan.partner))
          .getResult();
    };
    const Value partners = partnersOf(current, "_partner");
    const Value min = keys.minimum(builder, named("_min"), current, partners);
    const Value max = keys.maximum(builder, named("_max"), current, partners);
    Value sorted =
        plan.selectsMax
            ? arith::SelectOp::create(builder, named(""), mask, max, min)
            : arith::SelectOp::create(builder, named(""), mask, min, max);
    if (payload) {
      carried = payload.movedWithinVector(
          builder, named, sorted, current, carried,
          [&] { return partnersOf(carried, "_carried_partner"); });
    }
    current = sorted;
  }
  return {current, carried};
}

} // namespace mlir::sortnet::wholeVector

#endif // SORTNET_LIB_WHOLEVECTORLOWERING_H
