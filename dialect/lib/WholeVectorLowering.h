//===- WholeVectorLowering.h - Lower a network as one vector -----*- C++
//-*-===//
//
// `lowerWholeVector` is the entry of the whole-vector lowering. The pass hands
// an apply to `lowerWholeVector`, and `lowerWholeVector` returns the two values
// that replace the results of the apply. The module builds the ops of every
// layer on one vector as wide as the array, which leaves the split into
// registers to LLVM. `lowerWholeVector` reads no lane table of the tracked path
// and decides no lowering: the measured policy of the pass picks the lowering
// of an array.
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
/// for the run, which the plan of a layer and the emitter of the mask of the
/// layer both ask.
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
  /// The select mask of every layer that needed a mask, in layer order. The
  /// policy reads the masks so that a later layer can take the free bits of the
  /// later layer from a mask the run has already written, and every layer adds
  /// the mask that the layer writes.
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
    mask = workarounds::hideHalfMasks(builder, named, mask, masks,
                                      plan.selectMask);
    // The partner of every position, for the keys and for the carried vector:
    // the carried shuffle reads the pattern that the keys read.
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
