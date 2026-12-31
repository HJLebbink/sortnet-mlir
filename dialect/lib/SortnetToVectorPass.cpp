//===- SortnetToVectorPass.cpp - The pass --sortnet-to-vector ------*- C++
//-*-===//
//
// The pass of Passes.td: `SortnetToVector` walks every `sortnet.apply` of the
// operation, checks what the op promises, and picks the lowering of the op. An
// apply with the hint `expect = sorted` gets the guard of `OrderGuard.h` around
// the network where `orderguard::guards` says so. Which shape lowers faster is
// a measured policy per register width, which `Targets.h` holds as a table.
//
//===----------------------------------------------------------------------===//

#include "sortnet/Passes.h"

#include "Facets.h"
#include "Lowering.h"
#include "MaskPolicy.h"
#include "OrderGuard.h"
#include "Targets.h"
#include "TrackedLowering.h"
#include "WholeVectorLowering.h"

// The pass declaration of Passes.h.inc names `mlir::LLVM::LLVMDialect` among
// the dialects the pass depends on, so that header is needed here.
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

namespace mlir::sortnet {
#define GEN_PASS_DEF_SORTNETTOVECTOR
#include "sortnet/Passes.h.inc"

namespace {

/// `paysToTrack` tells whether the pass lowers `width` values of `keys` with
/// the tracked rules of design decision D5, in registers of `registerWidth`.
/// `lowering` is the pass option `lowering`: a forced answer takes one of the
/// two lowerings whatever the measured limits of `targets::trackLimits` say,
/// which is how the generator lowers the answer a limit refuses and lets the
/// model of the feature set price the pair. A run of no register width has no
/// table of lanes to keep, so such a run lowers whole whatever `lowering` says.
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

struct SortnetToVector : public impl::SortnetToVectorBase<SortnetToVector> {
  using SortnetToVectorBase::SortnetToVectorBase;

  void runOnOperation() override {
    SmallVector<ApplyOp> applies;
    getOperation()->walk([&](ApplyOp op) { applies.push_back(op); });
    for (ApplyOp op : applies) {
      const facets::ElementKind keys(op);
      // The hardware minimum and maximum of a float type answer with the second
      // value for both results of a pair that holds a NaN or two zeros of
      // opposite sign, so a compare of the keys cannot say which key moved
      // (design decisions D3 and D18).
      if (op.getPayload() && keys.isFloat()) {
        op.emitOpError("does not lower a payload beside keys of floats");
        return signalPassFailure();
      }
      OpBuilder builder(op);
      const int64_t lanes = keys.lanes(bitsOf(registerBits));
      const maskpolicy::MaskPolicy masks{
          /*hidesHalfMasks=*/avx512HideMask == HalfMask::Hidden,
          /*sharesMasks=*/shareSelectMasks == SelectMaskSharing::SharedMask &&
              targets::keepsMasksInMaskRegisters(registerBits),
          keys};
      const auto lowerNetwork = [&](OpBuilder &at) {
        return paysToTrack(keys, facets::width(op), registerBits, lowering)
                   ? tracked::lowerTracked(at, op, lanes, avx512Permute, masks)
                   : wholeVector::lowerWholeVector(
                         at, op, avx512Permute, masks,
                         targets::selectsDoubles(registerBits));
      };
      const lowering::Lowered lowered =
          orderguard::guards(op, registerBits)
              ? orderguard::lowerGuarded(builder, op, lanes, lowerNetwork)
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
