//===- SortnetToVectorPass.cpp - The pass --sortnet-to-vector ------*- C++
//-*-===//
//
// The pass of Passes.td: `SortnetToVector` walks every `sortnet.apply` of the
// operation, checks what the op promises, and picks the lowering of the op. An
// apply with the hint `expect = sorted` gets the guard of `OrderGuard.h` around
// the network where `orderguard::guards` says so.
// Which shape lowers faster is a measured policy per register width, which
// `Targets.h` holds as a table. The pass builds the mask policy of the run as
// well, from the options of the pass and the kind of key of the apply, so that
// the plan of a layer and the emitter of the ops of the layer ask one value
// what the target wants of a select mask.
//
//===----------------------------------------------------------------------===//

#include "sortnet/Passes.h"

#include "Facets.h"
#include "Lowering.h"
#include "MaskPolicy.h"
#include "OrderGuard.h"
#include "Payload.h"
#include "Targets.h"
#include "TrackedLowering.h"
#include "WholeVectorLowering.h"

// The pass declaration of Passes.h.inc names `mlir::LLVM::LLVMDialect` among
// the dialects the pass depends on, so that header is needed here.
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

namespace mlir::sortnet {
#define GEN_PASS_DEF_SORTNETTOVECTOR
#include "sortnet/Passes.h.inc"
} // namespace mlir::sortnet

namespace mlir::sortnet {

namespace {

/// `paysToTrack` tells whether the pass lowers `width` values of `keys` with
/// the tracked rules of design decision D5, in registers of `registerWidth`.
/// The measured limits of `targets::trackLimits` say where the tracked rules
/// lower faster than the whole-vector lowering.
///
/// `lowering` is the pass option `lowering`. A forced answer takes one of the
/// two lowerings whatever the limits say, which is how the generator lowers the
/// answer a limit refuses and lets the model of the feature set price the pair.
/// A run of no register width has no table of lanes to keep, so the tracked
/// lowering does not exist there, and such a run lowers whole whatever
/// `lowering` says.
[[nodiscard]] bool paysToTrack(const facets::ElementKind &keys, int64_t width,
                               RegisterWidth registerWidth,
                               LoweringChoice lowering) {
  const int64_t lanes = keys.lanes(bitsOf(registerWidth));
  if (lanes == 0) {
    return false;
  }
  switch (lowering) {
  case LoweringChoice::Auto:
    return targets::trackLimits(registerWidth)
        .windowOf(keys.bits())
        .holds(width, lanes);
  case LoweringChoice::Tracked:
    return true;
  case LoweringChoice::Whole:
    return false;
  }
  llvm_unreachable("an answer of the lowering option names no answer");
}

/// `lowerApply` builds the ops of every layer of `op` before `op` and returns
/// the value after the last layer, beside the reordered payload of an apply
/// that carries a vector. `workarounds` is the pass option `avx512-permute`.
/// `masks` is the mask policy that the pass built from the kind of key of `op`
/// and from the pass options `avx512-hide-mask`, `share-select-masks` and
/// `register-bits`.
///
/// `registerWidth` is the `register-bits` option, and `lowering` is the
/// `lowering` option, which [`paysToTrack`] reads beside the measured limits.
/// At no register width, and for the arrays `paysToTrack` rejects, the pass
/// lowers the whole vector at once and leaves the split into registers to
/// LLVM, which measures faster than the tracked rules at the rejected widths.
[[nodiscard]] lowering::Lowered lowerApply(OpBuilder &builder, ApplyOp op,
                                           lowering::Workarounds workarounds,
                                           const maskpolicy::MaskPolicy &masks,
                                           RegisterWidth registerWidth,
                                           LoweringChoice lowering) {
  facets::ElementKind keys(op);
  const int64_t width = facets::Array(op).width();
  if (!paysToTrack(keys, width, registerWidth, lowering)) {
    return wholeVector::lowerWholeVector(builder, op, workarounds, masks);
  }
  return tracked::lowerTracked(builder, op, keys.lanes(bitsOf(registerWidth)),
                               workarounds, masks);
}

struct SortnetToVector
    : public mlir::sortnet::impl::SortnetToVectorBase<SortnetToVector> {
  using SortnetToVectorBase::SortnetToVectorBase;

  void runOnOperation() override {
    SmallVector<ApplyOp> applies;
    getOperation()->walk([&](ApplyOp op) { applies.push_back(op); });
    for (ApplyOp op : applies) {
      facets::ElementKind keys(op);
      mlir::sortnet::payload::Payload payload(op, keys);
      if (payload && !payload.keysCanCarry()) {
        op.emitOpError("does not lower a payload beside keys of floats");
        return signalPassFailure();
      }
      OpBuilder builder(op);
      lowering::Workarounds workarounds{/*permute=*/avx512Permute ==
                                        PermuteChoice::Intrinsic};
      const maskpolicy::MaskPolicy masks{
          /*hidesHalfMasks=*/avx512HideMask == HalfMask::Hidden,
          /*sharesMasks=*/shareSelectMasks == SelectMaskSharing::SharedMask &&
              targets::keepsMasksInMaskRegisters(registerBits),
          keys};
      const auto lowerNetwork = [&](OpBuilder &at) {
        return lowerApply(at, op, workarounds, masks, registerBits, lowering);
      };
      const lowering::Lowered lowered =
          orderguard::guards(op, registerBits)
              ? orderguard::lowerGuarded(
                    builder, op, keys.lanes(bitsOf(registerBits)), lowerNetwork)
              : lowerNetwork(builder);
      op.getResult().replaceAllUsesWith(lowered.keys);
      if (Value carried = op.getCarried()) {
        carried.replaceAllUsesWith(lowered.carried);
      }
      op.erase();
    }
  }
};

} // namespace

} // namespace mlir::sortnet
