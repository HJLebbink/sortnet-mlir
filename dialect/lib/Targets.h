//===- Targets.h - The facts of the CPU feature sets -------------*- C++
//-*-===//
//
// `targets` holds what the passes of the dialect know about a CPU feature set:
// the row of each feature set, and the measured limits of the tracked lowering
// for each register width. A pass reads a fact here and nowhere else, so a
// listing and the `llvm-mca` run that models the listing cannot name two
// widths for one feature set (design decision D22).
//
// A new CPU feature set touches the places below, and no other place of the
// dialect:
//
// 1. `CpuFeatureSet` in `sortnet/Passes.h`, and the answers of `feature-set` in
//    `Passes.td`.
// 2. A row of `CpuTarget` below, and the case of `cpuTarget`.
// 3. `trackLimits` below, where the feature set has a register width that no
//    row has yet.
// 4. `latencyOf` in `BlockProgram.h`, where the scheduling model of the feature
//    set waits longer for an instruction class than the table says.
// 5. The generator: the row of the feature set in
//    `xtask/src/generation/feature_sets.rs`,
//    and the copy of the limits in `xtask/src/generation/candidates.rs`, which
//    `cargo xtask test-mlir` holds to `trackLimits`.
//
// The module holds facts and answers questions about the facts: the module
// builds no op, runs no pass and reads no pass option.
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_LIB_TARGETS_H
#define SORTNET_LIB_TARGETS_H

#include "sortnet/Passes.h"

#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"

#include "llvm/Support/ErrorHandling.h"

#include <cstdint>
#include <limits>
#include <optional>

namespace mlir::sortnet::targets {

/// `CpuTarget` is the row of one CPU feature set: the register width, the
/// register counts and the LLVM workarounds of the feature set, beside the
/// convention a listing of the feature set follows. The generator names the
/// feature set and nothing of the row.
struct CpuTarget {
  /// The width `--sortnet-to-vector` lowers one register at a time, which is
  /// the `register-bits` answer of the pass. `Whole` names no register at all,
  /// and no feature set of the project lowers that way.
  RegisterWidth registerWidth;
  /// The count of vector registers, which is how many values of one register
  /// the order pass keeps alive before a value has to leave for memory.
  unsigned vectorRegisters;
  /// The count of mask registers a mask may occupy, or 0 where a mask occupies
  /// a vector register.
  unsigned maskRegisters;
  /// Whether the pass calls an x86 permute where LLVM lowers a shuffle of 8-bit
  /// or 16-bit values slowly, which is the `avx512-permute` answer of
  /// the pass (`docs/llvm-workarounds.md`).
  PermuteChoice permute;
  /// Whether the pass hides a select mask that LLVM turns into a shuffle,
  /// which is the `avx512-hide-mask` answer of the pass.
  HalfMask hideMask;
  /// The convention a listing follows, or nothing where the C convention of the
  /// target serves, which is the case of the Arm feature sets: the listings of
  /// an Arm feature set build for AArch64 Linux, whose convention is the C
  /// convention.
  std::optional<LLVM::cconv::CConv> listingConvention;
};

/// The mask registers that a mask of AVX-512 may occupy: `k1` to `k7`, because
/// a mask operand of an instruction cannot name `k0`.
constexpr unsigned avx512MaskRegisters = 7;

/// The three 512-bit x86 feature sets lower alike: AVX-512, the FP16 set that
/// adds the half-precision instructions, and AVX10.2. Sapphire Rapids and
/// Granite Rapids, which the `llc` and `llvm-mca` flags name, both hold 32 of
/// the wide registers, and a mask of a 512-bit register lives in a mask
/// register.
constexpr CpuTarget wideX86Target{
    RegisterWidth::Bits512, 32,
    avx512MaskRegisters,    PermuteChoice::Intrinsic,
    HalfMask::Hidden,       LLVM::cconv::CConv::X86_64_SysV};

/// The 256-bit x86 feature set: the 16 AVX2 registers of `xmm0` to `xmm15`, and
/// no mask register, because a mask of a narrower register is a vector. A
/// listing of the feature set follows the System V convention, like every x86
/// listing.
constexpr CpuTarget avx2Target{RegisterWidth::Bits256,
                               16,
                               0,
                               PermuteChoice::Shuffle,
                               HalfMask::Written,
                               LLVM::cconv::CConv::X86_64_SysV};

/// The 128-bit x86 feature set, whose 16 registers are the SSE registers.
constexpr CpuTarget sse42Target{RegisterWidth::Bits128,
                                16,
                                0,
                                PermuteChoice::Shuffle,
                                HalfMask::Written,
                                LLVM::cconv::CConv::X86_64_SysV};

/// The two Arm feature sets lower at 128 bits in the 32 registers of AArch64,
/// and the C convention of AArch64 Linux needs no attribute: `llc` reads the
/// convention of that target from the triple that the generator names.
constexpr CpuTarget armTarget{
    RegisterWidth::Bits128, 32,          0, PermuteChoice::Shuffle,
    HalfMask::Written,      std::nullopt};

/// `cpuTarget` returns the row that `featureSet` names. The switch holds no
/// default, so a feature set added to the enum without a row here fails the
/// build (rule 5 of `docs/design-rules.md`).
[[nodiscard]] inline const CpuTarget &cpuTarget(CpuFeatureSet featureSet) {
  switch (featureSet) {
  case CpuFeatureSet::Avx512:
  case CpuFeatureSet::Avx512Fp16:
  case CpuFeatureSet::Avx102:
    return wideX86Target;
  case CpuFeatureSet::Avx2:
    return avx2Target;
  case CpuFeatureSet::Sse42:
    return sse42Target;
  case CpuFeatureSet::Neon:
  case CpuFeatureSet::Sve2:
    return armTarget;
  }
  llvm_unreachable("a CPU feature set of the pipeline names no table row");
}

/// `keepsMasksInMaskRegisters` tells whether a register of `width` keeps the
/// mask of a select in a mask register, an operation that holds nothing else.
/// Only a 512-bit register does, so only a run of that width gains from a
/// select mask that several layers share.
[[nodiscard]] constexpr bool keepsMasksInMaskRegisters(RegisterWidth width) {
  return width == RegisterWidth::Bits512;
}

/// `selectsDoubles` tells whether the whole-vector lowering for registers of
/// `width` may build a compare and a select for 64-bit floats in place of
/// `arith.minnumf` and `arith.maxnumf` (`docs/llvm-workarounds.md`). Both
/// widths that do belong to x86. At 128 bits, LLVM writes longer code for the
/// select on Arm.
[[nodiscard]] constexpr bool selectsDoubles(RegisterWidth width) {
  return width == RegisterWidth::Bits256 || width == RegisterWidth::Bits512;
}

/// `orderGuardRegisters` returns the most registers of keys whose apply reads
/// the order of the keys first when the apply carries the hint
/// `expect = sorted`, at a register of `width`. Zero means no guard at that
/// width.
///
/// A 512-bit register compares every key with the next key in one shift and
/// one compare into a mask register, and one test reads the mask. The guard
/// stops at two registers because the drop-in sort reads the order of a longer
/// slice before the listing runs (`order.rs`, more than 128 bytes), and the
/// guard would read the order a second time.
[[nodiscard]] constexpr int64_t orderGuardRegisters(RegisterWidth width) {
  return width == RegisterWidth::Bits512 ? 2 : 0;
}

/// `TrackWindow` is the sizes of an array for which the tracked rules of design
/// decision D5 lower faster than the whole-vector lowering, counted in half
/// registers of the array: an array of one and a half registers counts 3.
struct TrackWindow {
  /// The fewest half registers of an array that pays.
  int64_t from;
  /// The most half registers of an array that pays.
  int64_t to;

  /// `holds` tells whether an array of `width` values lies in the window, in
  /// registers of `lanes` values.
  [[nodiscard]] constexpr bool holds(int64_t width, int64_t lanes) const {
    return 2 * width >= from * lanes && 2 * width <= to * lanes;
  }
};

/// The upper end of a window that no measured size closes. The number leaves
/// room for the product with the lanes of a register.
constexpr int64_t noUpperEnd = std::numeric_limits<int64_t>::max() / 1024;

/// The window of an array that never pays: no size lies in the window.
constexpr TrackWindow neverPays{1, 0};

/// `TrackLimits` holds the window of one register width for each width of a
/// key. A key narrower than 16 bits never pays: a shuffle of a whole register
/// of such keys costs several instructions instead of one, so the tracked
/// rules save a shuffle that was never one instruction. The 8-bit sorts of 256
/// and of 512 values are up to 9.4% and up to 5.6% slower at 512 bits.
struct TrackLimits {
  TrackWindow keys16;
  TrackWindow keys32;
  TrackWindow keys64;

  /// `windowOf` returns the window of a key of `keyBits` bits.
  [[nodiscard]] constexpr TrackWindow windowOf(unsigned keyBits) const {
    if (keyBits < 16) {
      return neverPays;
    }
    return keyBits == 16 ? keys16 : keyBits == 64 ? keys64 : keys32;
  }
};

/// `trackLimits` returns the limits of the register width `width`. The limits
/// come from `llvm-mca` over every generated function of the feature sets of
/// the width, and the limits are the reason the pass takes the register width
/// as an option instead of one rule for every width. A run of no register width
/// has no tracked lowering, so no size pays there.
///
/// At 512 bits, the tracked rules take the shuffles of a layer away from every
/// register that the layer touches and give the shuffles only to the two
/// registers of a pair, so the rules pay for the extra work once a real share
/// of the pairs cross a register. That happens from three registers upwards
/// for a key of 16 or of 32 bits, and from one and a half registers for a key
/// of 64 bits: the sorts of 12 and of 16 values of such a key are 3.8 to 5.7%
/// faster. Two registers of a narrower key do not pay, up to 86% slower for 17
/// values of 32 bits, and neither does a second register that holds fewer than
/// half a register of 64-bit values, up to 2.0% slower for 10 such values.
///
/// At 256 bits, the width of an array counts the padded array, whose registers
/// are a power of two. A key of 32 or 64 bits pays from eight registers:
/// `llvm-mca` on alderlake models the sorts up to 15.5% and 19.2% faster, and
/// znver3 models the sorts faster too. Below eight the two models disagree on
/// a group, so the group keeps the whole-vector lowering: with four registers
/// the sorts of 20 values of 32 bits model 8.6% slower on znver3, and the
/// sorts of 10 values of 64 bits 6.2% slower on alderlake. A key of 16 bits
/// pays from three registers, up to 13.7% faster, and stops paying past 16
/// registers: the sorts of 512 values of such a key model 12.9% faster on
/// alderlake and 11.9% slower on znver3.
///
/// At 128 bits, where SSE4.2, NEON and SVE2 share one set of limits, one
/// window serves every key of at least 16 bits: from eight registers.
/// `llvm-mca` models the split faster there on every one of the three models,
/// and no row of such a group is slower by more than 1.7%. The gains of
/// alderlake reach 15.6%, 18.1% and 38.4%, and the gains of cortex-x925 reach
/// 22.5%, 21.9% and 74.8%, for a key of 16, 32 and 64 bits; the 64-bit figure
/// is the sort of 512 values, whose shuffles cortex-x925 moves through the
/// stack when the vector stays wide. Below eight registers the models do not
/// agree on a group, so the group keeps the whole-vector lowering: with four
/// registers the sorts of 17 to 32 values of 16 bits model up to 14.0% slower
/// on alderlake, the descending sort of 6 values of 64 bits 2.4% slower, and
/// the sort of 10 values of 32 bits 8.7% slower because the model then prefers
/// the network of `data/` over the matrix network. With two registers the
/// sorts of 4 values of 64 bits model up to 0.7% slower on cortex-x925, so the
/// second register that pays at 512 bits does not pay here.
[[nodiscard]] constexpr TrackLimits trackLimits(RegisterWidth width) {
  switch (width) {
  case RegisterWidth::Whole:
    return {neverPays, neverPays, neverPays};
  case RegisterWidth::Bits128:
    return {{16, noUpperEnd}, {16, noUpperEnd}, {16, noUpperEnd}};
  case RegisterWidth::Bits256:
    return {{6, 32}, {16, noUpperEnd}, {16, noUpperEnd}};
  case RegisterWidth::Bits512:
    return {{6, noUpperEnd}, {6, noUpperEnd}, {3, noUpperEnd}};
  }
  llvm_unreachable("a register width of the pass names no limits");
}

} // namespace mlir::sortnet::targets

#endif // SORTNET_LIB_TARGETS_H
