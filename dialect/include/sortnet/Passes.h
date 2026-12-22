//===- Passes.h - The passes of the sortnet dialect ---------------*- C++
//-*-===//
//
// Declares the passes of Passes.td and the function that registers the passes.
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_PASSES_H
#define SORTNET_PASSES_H

// The declarations below name the calling convention of the LLVM dialect and
// the pass classes of MLIR, and nothing else of MLIR. The source of a pass
// includes the dialects that the pass depends on.
#include "mlir/Dialect/LLVMIR/LLVMAttrs.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"

#include "llvm/Support/ErrorHandling.h"

namespace mlir::sortnet {

/// `RegisterWidth` is a register width that the `register-bits` option of
/// `--sortnet-to-vector` names. The pass lowers a vector wider than one
/// register of that width one register at a time, keeping the table of the
/// array position each lane holds (design decision D5). `Whole` names no
/// register: the pass then lowers the vector at once and leaves the split of
/// the vector into registers to LLVM, which is the faster choice for the arrays
/// that the measured limits reject.
///
/// The option takes one of the four widths and nothing else, so a run cannot
/// lower at a width that no `llvm-mca` sweep ever measured.
enum class RegisterWidth {
  /// Lower the whole vector at once, naming no register.
  Whole,
  /// One register of 128 bits, which is the width SSE4.2, NEON and SVE2 have.
  Bits128,
  /// One register of 256 bits, which is the width AVX2 has.
  Bits256,
  /// One register of 512 bits, which is the width AVX-512 has.
  Bits512,
};

/// `bitsOf` returns the width of `width` in bits, which is 0 for `Whole`.
constexpr unsigned bitsOf(RegisterWidth width) {
  switch (width) {
  case RegisterWidth::Whole:
    return 0;
  case RegisterWidth::Bits128:
    return 128;
  case RegisterWidth::Bits256:
    return 256;
  case RegisterWidth::Bits512:
    return 512;
  }
  llvm_unreachable("a register width of the pass names no width");
}

/// `LoweringChoice` is an answer of the `lowering` option of
/// `--sortnet-to-vector`, which says which of the two lowerings of design
/// decision D5 the pass takes for an array of a run of a register width. `Auto`
/// leaves the choice to the measured limits of the pass, which is what every
/// run of the generator uses. `Tracked` takes the tracked rules of design
/// decision D5 whatever those limits say, and `Whole` hands the array to the
/// whole-vector lowering. The generator lowers both forced answers beside the
/// automatic one, so that the model of the feature set decides a limit that the
/// measured limits only estimate.
///
/// The forced answers lower the array correctly: each of the two lowerings
/// sorts every network, so a forced answer only picks the faster route, never a
/// different result.
enum class LoweringChoice {
  /// Take the lowering that the measured limits of the pass prefer.
  Auto,
  /// Lower the array with the tracked rules of design decision D5, even where
  /// the limits say the whole-vector lowering measures faster.
  Tracked,
  /// Lower the array as one vector, even where the limits say the tracked rules
  /// measure faster.
  Whole,
};

/// `PermuteChoice` is an answer of the `avx512-permute` option of
/// `--sortnet-to-vector`, which says how the pass pairs the lanes of a layer
/// whose keys are 8-bit or 16-bit values. LLVM lowers such a shuffle slowly,
/// and the AVX-512 byte permute intrinsic measures faster
/// (`docs/llvm-workarounds.md`).
enum class PermuteChoice {
  /// Pair the lanes with `vector.shuffle` ops and leave the instructions to
  /// LLVM.
  Shuffle,
  /// Pair the lanes with the AVX-512 byte permute intrinsic.
  Intrinsic,
};

/// `HalfMask` is an answer of the `avx512-hide-mask` option of
/// `--sortnet-to-vector`, which says what the pass writes for the select mask
/// of a 512-bit register that splits into a minimum half and a maximum half.
/// LLVM turns such a select into a shuffle (`docs/llvm-workarounds.md`).
enum class HalfMask {
  /// Write the mask as the constant that a select reads.
  Written,
  /// Hide the mask behind an `llvm.inline_asm` that reads an empty mask.
  Hidden,
};

/// `SelectMaskSharing` is an answer of the `share-select-masks` option of
/// `--sortnet-to-vector`, which says whether several layers take one written
/// select mask. Only a 512-bit register keeps the mask of a select in an
/// operation that holds nothing else, so the pass shares at that width alone.
enum class SelectMaskSharing {
  /// Every layer writes a select mask of its own.
  OwnMask,
  /// A layer whose pairs leave a position alone takes the bit of that position
  /// from a mask the run already writes, so one mask register serves several
  /// layers.
  SharedMask,
};

/// `TieBreak` is an answer of the `overlap` option of
/// `--sortnet-order-for-registers`, which says what the search does when two
/// orders of a block take an equal number of memory trips.
enum class TieBreak {
  /// Keep the order the search reached first: the trips alone decide.
  Trips,
  /// Break the tie by the wait for a result and then by the longest path left
  /// in the block, the ranking of list scheduling.
  Schedule,
};

/// `CpuFeatureSet` is a CPU feature set of design decision D6, named by the
/// answer a run gives to the `feature-set` option of `--sortnet-lower-cpu`. The
/// row of the feature set in the table of `Targets.h` holds the register width,
/// the register counts and the LLVM workarounds of the lowering, so the name is
/// the only fact a run of the pipeline carries.
enum class CpuFeatureSet {
  /// 512-bit registers with AVX-512 F, CD, BW, DQ, VL and VBMI.
  Avx512,
  /// 512-bit registers that add the FP16 instructions, which `f16` needs.
  Avx512Fp16,
  /// 512-bit registers that add AVX10.2, which `bf16` needs.
  Avx102,
  /// 256-bit registers of AVX2.
  Avx2,
  /// 128-bit registers of SSE4.2.
  Sse42,
  /// 128-bit NEON registers of every 64-bit Arm CPU.
  Neon,
  /// 128-bit SVE2 registers, which a CPU with SVE2 runs.
  Sve2,
};

/// `OrderingChoice` is an answer of the `ordering` option of
/// `--sortnet-lower-cpu`, which says who puts the operations of the listing in
/// their order (design decision D5).
enum class OrderingChoice {
  /// No pass of the dialect orders the operations: the machine scheduler of
  /// `llc` puts them in an order of its own.
  Machine,
  /// `--sortnet-order-for-registers` orders the operations by the fewest memory
  /// trips that its search finds.
  Trips,
  /// `--sortnet-order-for-registers` orders the operations as `Trips` does and
  /// breaks a tie of the trips by the wait for a result, which is the `overlap`
  /// answer of the order pass.
  Overlap,
};

#define GEN_PASS_DECL
#include "sortnet/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "sortnet/Passes.h.inc"

} // namespace mlir::sortnet

#endif // SORTNET_PASSES_H
