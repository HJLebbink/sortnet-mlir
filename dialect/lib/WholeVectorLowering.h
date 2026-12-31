//===- WholeVectorLowering.h - Lower a network as one vector -----*- C++
//-*-===//
//
// `lowerWholeVector` is the entry of the whole-vector lowering. The pass hands
// an apply to `lowerWholeVector`, and `lowerWholeVector` returns the two values
// that replace the results of the apply. The module builds the ops of every
// layer on one vector as wide as the array, which leaves the split into
// registers to LLVM.
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_LIB_WHOLEVECTORLOWERING_H
#define SORTNET_LIB_WHOLEVECTORLOWERING_H

#include "Facets.h"
#include "Lowering.h"
#include "MaskPolicy.h"
#include "Payload.h"
#include "Plan.h"
#include "Workarounds.h"

#include "sortnet/Passes.h"
#include "sortnet/Sortnet.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"

namespace mlir::sortnet::wholeVector {

/// `lowerWholeVector` lowers `op` as one vector as wide as the array and leaves
/// the split into registers to LLVM. `masks` is the mask policy the pass built
/// for the run, and `selectsDoubles` is the answer of
/// `targets::selectsDoubles` for the registers of the run. A network that pairs
/// every position in every layer keeps the float minimum and maximum, because
/// LLVM then finds nothing to compare with itself.
[[nodiscard]] inline lowering::Lowered
lowerWholeVector(OpBuilder &builder, ApplyOp op, PermuteChoice permute,
                 const maskpolicy::MaskPolicy &masks, bool selectsDoubles) {
  NetworkAttr network = op.getNetwork();
  const facets::Direction order(op);
  // A layer names every position that the layer pairs.
  const bool leavesPositions = llvm::any_of(
      llvm::seq<size_t>(0, network.getLayerCount()), [&](size_t index) {
        return int64_t(network.getLayer(index).size()) < facets::width(op);
      });
  const facets::ElementKind keys(op, selectsDoubles && leavesPositions);
  Value current = op.getInput();
  Value carried = op.getPayload();
  /// The select mask of every layer so far, out of which the policy fills the
  /// free bits of a later layer.
  SmallVector<SmallVector<bool>> written;
  for (size_t index : llvm::seq<size_t>(0, network.getLayerCount())) {
    // A name location per value, such as `layer3_min`.
    const auto named = [&](StringRef suffix) -> Location {
      return NameLoc::get(
          builder.getStringAttr("layer" + Twine(index + 1) + suffix),
          op.getLoc());
    };
    const planner::WholeLayerPlan plan = planner::planWholeLayer(
        network.getLayer(index), facets::width(op), order, masks, written);
    Value mask = facets::maskConstant(
        builder, named(plan.selectsMax ? "_keep_max" : "_keep_min"),
        plan.selectMask);
    mask = workarounds::hideHalfMasks(builder, named, mask, masks,
                                      plan.selectMask);
    // The carried shuffle reads the pattern that the keys read.
    const auto partnersOf = [&](Value source, StringRef suffix) {
      return workarounds::shuffle(builder, named, suffix, source, source,
                                  plan.partner, permute);
    };
    const Value partners = partnersOf(current, "_partner");
    const Value min = keys.minimum(builder, named("_min"), current, partners);
    const Value max = keys.maximum(builder, named("_max"), current, partners);
    const Value sorted = arith::SelectOp::create(builder, named(""), mask,
                                                 plan.selectsMax ? max : min,
                                                 plan.selectsMax ? min : max);
    if (carried) {
      carried = payload::moved(builder, named, sorted, current, carried, [&] {
        return partnersOf(carried, "_carried_partner");
      });
    }
    current = sorted;
  }
  return {current, carried};
}

} // namespace mlir::sortnet::wholeVector

#endif // SORTNET_LIB_WHOLEVECTORLOWERING_H
