//===- SortnetToVectorPass.cpp - The pass --sortnet-to-vector ------*- C++
//-*-===//
//
// The pass of Passes.td: `SortnetToVector` walks every `sortnet.apply` of the
// operation, checks what the op promises, and picks the lowering of the op.
// Which shape lowers faster is a measured policy per register width, and the
// policy lives here. The pass builds the mask policy of the run as well, from
// the options of the pass and the kind of key of the apply, so that the plan of
// a layer and the emitter of the ops of the layer ask one value what the target
// wants of a select mask.
//
//===----------------------------------------------------------------------===//

#include "sortnet/Passes.h"

#include "Facets.h"
#include "Lowering.h"
#include "MaskPolicy.h"
#include "Payload.h"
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

/// The register widths that the option `register-bits` names besides 512 (the
/// AVX-512 level) and 0 (the whole vector): the AVX2 level, and the three
/// 128-bit levels SSE4.2, NEON and SVE2, which share one set of limits.
constexpr unsigned avx2RegisterBits = 256;
constexpr unsigned narrowRegisterBits = 128;

/// `paysToTrack` tells whether the tracked rules of design decision D5 lower
/// `width` values of `keys` faster than the whole-vector lowering, in registers
/// of `registerBits` bits. The limits below come from `llvm-mca` over every
/// generated function of the level, and the limits are the reason the pass has
/// an option for the register width instead of one rule for every level.
[[nodiscard]] bool paysToTrack(const facets::ElementKind &keys, int64_t width,
                               unsigned registerBits) {
  int64_t lanes = keys.lanes(registerBits);
  const unsigned bits = keys.bits();
  // The tracked rules take the shuffles of a layer away from every register
  // that the layer touches and give the shuffles only to the two registers of a
  // pair, so the tracked rules pay for the extra work once a real share of the
  // pairs cross a register. `llvm-mca` over every generated AVX-512 function of
  // the crate says that the crossing happens from three registers upwards for
  // an element of 16 bits or more, and from two registers for an element of 64
  // bits whose second register holds at least half a register of values: the
  // sorts of 12 and of 16 values of such an element are 3.8 to 5.7% faster. Two
  // registers of a narrower element do not pay, up to 86% slower for 17 values
  // of 32 bits, and neither does a second register that holds fewer than half a
  // register of 64-bit values, up to 2.0% slower for 10 such values. With an
  // element narrower than 16 bits, a shuffle of a whole register costs several
  // instructions instead of one, so the tracked rules save a shuffle that was
  // never one instruction: the 8-bit sorts of 256 and of 512 values are up to
  // 9.4% and up to 5.6% slower.
  const bool fitsOneRegister = width <= lanes;
  const bool twoRegistersPay = bits == 64 && width - lanes >= lanes / 2;
  const bool tooFewRegisters = !twoRegistersPay && width < 3 * lanes;
  const bool tooNarrowAnElement = bits < 16;
  // At the 256-bit level, one further sweep over every generated AVX2 function
  // sets other limits. Here `width` counts the padded array, whose
  // registers are a power of two. An element of 32 or 64 bits pays from eight
  // registers: `llvm-mca` on alderlake models the sorts up to 15.5% and
  // 19.2% faster, and znver3 models the sorts faster too. Below eight the two
  // models disagree on a group, so the group keeps the whole-vector lowering:
  // with four registers the sorts of 20 values of 32 bits model 8.6% slower on
  // znver3, and the sorts of 10 values of 64 bits 6.2% slower on alderlake. An
  // element of 16 bits pays from three registers, the limit above, up to 13.7%
  // faster, and stops paying past 16 registers: the sorts of 512 values of such
  // an element model 12.9% faster on alderlake and 11.9% slower on znver3.
  bool outsideTheAvx2Range =
      registerBits == avx2RegisterBits &&
      (bits == 16 ? width < 3 * lanes || width > 16 * lanes
                  : width < 8 * lanes);
  // At the 128-bit levels, where SSE4.2, NEON and SVE2 share one pass, one
  // limit serves every element of at least 16 bits: eight registers. `llvm-mca`
  // models the split faster there on every one of the
  // three models, and no row of such a group is slower by more than 1.7%. The
  // gains of alderlake reach 15.6%, 18.1% and 38.4%, and the gains of
  // cortex-x925 reach 22.5%, 21.9% and 74.8%, for an element of 16, 32 and 64
  // bits; the 64-bit figure is the sort of 512 values, whose shuffles
  // cortex-x925 moves through the stack when the vector stays wide. Below eight
  // registers the models do not agree on a group, so the group keeps the
  // whole-vector lowering: with four registers the sorts of 17 to 32 values of
  // 16 bits model up to 14.0% slower on alderlake, the descending sort of 6
  // values of 64 bits 2.4% slower, and the sort of 10 values of 32 bits 8.7%
  // slower because the model then prefers the network of `data/` over the
  // matrix network. With two registers the sorts of 4 values of 64 bits model
  // up to 0.7% slower on cortex-x925, so the half-full second register that
  // pays at 512 bits does not pay here.
  bool outsideThe128BitRange =
      registerBits == narrowRegisterBits && width < 8 * lanes;
  return !(registerBits == 0 || lanes == 0 || fitsOneRegister ||
           tooFewRegisters || tooNarrowAnElement || outsideTheAvx2Range ||
           outsideThe128BitRange);
}

/// `lowerApply` builds the ops of every layer of `op` before `op` and returns
/// the value after the last layer, beside the reordered payload of an apply
/// that carries a vector. `workarounds` is the pass option `avx512-permute`,
/// and `masks` the mask policy that the pass built from the two other options
/// of the pass.
///
/// `registerBits` is the width of one register in bits, which [`bitsOf`] reads
/// from the `register-bits` option. At 0, and for the arrays `paysToTrack`
/// rejects, the pass lowers the whole vector at once and leaves the split into
/// registers to LLVM, which measures faster than the tracked rules at the
/// rejected widths.
[[nodiscard]] lowering::Lowered lowerApply(OpBuilder &builder, ApplyOp op,
                                           lowering::Workarounds workarounds,
                                           const maskpolicy::MaskPolicy &masks,
                                           unsigned registerBits) {
  facets::ElementKind keys(op);
  const int64_t width = facets::Array(op).width();
  if (!paysToTrack(keys, width, registerBits)) {
    return wholeVector::lowerWholeVector(builder, op, workarounds, masks);
  }
  return tracked::lowerTracked(builder, op, keys.lanes(registerBits),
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
      lowering::Workarounds workarounds{/*permute=*/avx512Permute};
      const maskpolicy::MaskPolicy masks{/*hideHalfMasks=*/avx512HideMask,
                                         /*shareSelectMasks=*/shareSelectMasks,
                                         registerBits, keys};
      lowering::Lowered lowered =
          lowerApply(builder, op, workarounds, masks, bitsOf(registerBits));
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
