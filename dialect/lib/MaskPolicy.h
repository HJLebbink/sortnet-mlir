//===- MaskPolicy.h - What a run asks of a select mask -----------*- C++
//-*-===//
//
// The mask policy of one lowering run: what the run asks of the mask of a
// layer's select beyond keeping the minimum where the bit is true, and which
// value the bits that no pair of the layer decides take. The pass builds one
// policy per apply and hands the policy to the plan of a layer and to the
// emitter of the ops of the layer, so the two cannot disagree. The module
// answers questions about the bits of a mask and builds no value.
// `Workarounds.h` builds the mask that the answers ask for.
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_LIB_MASKPOLICY_H
#define SORTNET_LIB_MASKPOLICY_H

#include "Facets.h"

#include "sortnet/Passes.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <array>
#include <optional>

namespace mlir::sortnet::maskpolicy {

/// `HalfSplits` lists the first position of every 512-bit register whose mask
/// is true in one 256-bit half and false in the other half. Index 1 holds the
/// registers whose low half is true, index 0 holds the rest. LLVM lowers a
/// select with such a mask slowly (`docs/llvm-workarounds.md`).
using HalfSplits = std::array<SmallVector<int64_t>, 2>;

/// `MaskPolicy` is what one lowering run asks of the mask of a layer's select.
/// A plain select keeps the minimum where the bit of the select is true, and
/// the mask of a plain select is the constant that the pairs of the layer say.
class MaskPolicy {
public:
  /// `MaskPolicy()` is the policy of a run that asks nothing beyond the plain
  /// select mask, such as the GPU lowering, whose ops no x86 lowering reads.
  MaskPolicy() = default;

  /// `MaskPolicy(hidesHalfMasks, sharesMasks, keys)` is the policy of a run of
  /// the CPU lowering that compares `keys`. With `hidesHalfMasks` the run hides
  /// the mask of every register that splits. With `sharesMasks` the run takes
  /// the free bits of a select mask from a mask the run already writes. The
  /// pass grants sharing only where a written mask costs an operation that
  /// holds nothing else: a run at every other register width folds the select
  /// into the compares of the layer and gains nothing from a shared mask.
  MaskPolicy(bool hidesHalfMasks, bool sharesMasks,
             const facets::ElementKind &keys)
      : hiddenLanes(hidesHalfMasks ? keys.lanes(bitsOf(RegisterWidth::Bits512))
                                   : 0),
        sharesMasks(sharesMasks) {}

  /// `splitLanes` returns how many keys fill one 512-bit register, or 0 for a
  /// run that hides no mask.
  [[nodiscard]] int64_t splitLanes() const { return hiddenLanes; }

  /// `halfSplits` returns where the select mask `bits` splits a register, which
  /// is nowhere for a run that hides no mask. A register that `bits` fills only
  /// in part does not count.
  [[nodiscard]] HalfSplits halfSplits(ArrayRef<bool> bits) const {
    HalfSplits splits;
    if (hiddenLanes == 0) {
      return splits;
    }
    const int64_t half = hiddenLanes / 2;
    for (int64_t start = 0; start + hiddenLanes <= int64_t(bits.size());
         start += hiddenLanes) {
      const bool low = bits[start];
      if (llvm::all_equal(bits.slice(start, half)) &&
          llvm::all_equal(bits.slice(start + half, half)) &&
          bits[start + half] != low) {
        splits[low].push_back(start);
      }
    }
    return splits;
  }

  /// `prefersMaximum` tells whether the select of a layer whose mask keeps the
  /// minimum where `keepMin` is true should keep the maximum instead. LLVM sets
  /// a mask register whose low half is true with `kxnor`, on port 0, which also
  /// runs the minimum and the maximum of 32-bit and narrower values. A mask
  /// whose high half is true comes from a general register through `kmov`, on
  /// port 5. So where every split register keeps the minimum in the low half,
  /// the select takes the maximum instead and every mask keeps the cheap form.
  [[nodiscard]] bool prefersMaximum(ArrayRef<bool> keepMin) const {
    const HalfSplits splits = halfSplits(keepMin);
    return splits[0].empty() && !splits[1].empty();
  }

  /// `sharedMask` returns the bits to write for the mask of a select whose
  /// plain mask is `plain`. `sharedMask` copies the bits that `free` marks from
  /// one of the `written` masks, so one written mask register serves several
  /// layers. A position that `free` marks is a position no pair of the layer
  /// touches, where the minimum and the maximum are equal, so the copy changes
  /// no value of the sort. Of the masks that fit, the run takes the mask that
  /// changes the fewest free bits, so two layers with equal plain masks still
  /// take the bits of one earlier mask and stay equal. Where no mask fits, and
  /// for a run that asks for no sharing, `sharedMask` returns `plain`.
  [[nodiscard]] SmallVector<bool>
  sharedMask(ArrayRef<bool> plain, ArrayRef<bool> free,
             ArrayRef<SmallVector<bool>> written) const {
    ArrayRef<bool> best = plain;
    std::optional<int64_t> fewest;
    if (sharesMasks) {
      for (const SmallVector<bool> &candidate : written) {
        const std::optional<int64_t> changes =
            freeBitChanges(plain, free, candidate);
        if (changes && (!fewest || *changes < *fewest)) {
          best = candidate;
          fewest = changes;
        }
      }
    }
    return SmallVector<bool>(best);
  }

private:
  /// The keys of one 512-bit register whose mask the run hides, or 0.
  int64_t hiddenLanes = 0;
  /// Whether the run takes the free bits of a mask from an earlier mask.
  bool sharesMasks = false;

  /// `freeBitChanges` returns how many of the positions that `free` marks hold
  /// another bit in the mask `candidate` than in `plain`, or nothing where
  /// `candidate` cannot stand where `plain` stands. A candidate must hold an
  /// equal bit at every other position, and must split the registers as `plain`
  /// does, so the sharing neither gains nor loses a hidden mask. `free` may
  /// leave the end of the mask out, which the pairs then decide.
  [[nodiscard]] std::optional<int64_t>
  freeBitChanges(ArrayRef<bool> plain, ArrayRef<bool> free,
                 ArrayRef<bool> candidate) const {
    if (candidate.size() != plain.size()) {
      return {};
    }
    int64_t changes = 0;
    for (auto [at, bit] : llvm::enumerate(plain)) {
      if (bit == candidate[at]) {
        continue;
      }
      if (at >= free.size() || !free[at]) {
        return {};
      }
      ++changes;
    }
    if (halfSplits(plain) != halfSplits(candidate)) {
      return {};
    }
    return changes;
  }
};

} // namespace mlir::sortnet::maskpolicy

#endif // SORTNET_LIB_MASKPOLICY_H
