//===- MaskPolicy.h - What a run asks of a select mask -----------*- C++
//-*-===//
//
// The mask policy of one lowering run: what the run asks of the mask of a
// layer's select beyond keeping the minimum where the bit is true, and which
// value the bits that no pair of the layer decides take. The pass builds one
// policy per apply and hands the policy to the plan of a layer and to the
// emitter of the ops of the layer, so the answer about one target stands in
// one value that the planner and the emitter both read. The module answers
// questions about the bits of a mask and builds no value: the module holds no
// builder, names no pair, compares no keys, opens no pass option, chooses no
// lowering and keeps no lane table. `Workarounds.h` builds the mask that the
// answers ask for.
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_LIB_MASKPOLICY_H
#define SORTNET_LIB_MASKPOLICY_H

#include "Facets.h"
#include "HalfSplits.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"

#include <optional>

namespace mlir::sortnet::maskpolicy {

/// `MaskPolicy` is what one lowering run asks of the mask of a layer's select.
/// A plain select keeps the minimum where the bit of the select is true, and
/// the mask of a plain select is the constant that the pairs of the layer say.
/// A run that hides a mask asks for two things more, which
/// `docs/llvm-workarounds.md` explains: a mask that fills one 256-bit half of a
/// 512-bit register with the minimum and the other half with the maximum goes
/// through an empty inline assembly statement, and a layer whose split
/// registers all keep the minimum in the low half takes the maximum instead,
/// for the reason `halfsplits::prefersMaximum` gives. Only a register that is
/// exactly one 512-bit register has two halves to split, which is why the
/// policy holds the kind of key of the apply.
///
/// A position that no pair of a layer touches keeps the value of the position,
/// because the minimum and the maximum are both the value, so the bit of the
/// select mask there is free. The run that asks for sharing takes the free bits
/// from a mask the run already writes, which is how one written mask register
/// serves several layers; see `sharedMask`.
///
/// The pass builds one policy per apply, from the options of the pass and the
/// kind of key, and hands the policy to `planner::planWholeLayer` and to the
/// emitter of the layer. A run that asks nothing beyond the plain select mask,
/// such as the GPU lowering, asks for `plain`. Every question of `MaskPolicy`
/// then answers for a plain mask before `MaskPolicy` reads the kind of key.
class MaskPolicy {
public:
  /// `MaskPolicy(hidesHalfMasks, sharesMasks, keys)` is the policy of a run of
  /// the CPU lowering. With `hidesHalfMasks` the run hides the mask of every
  /// register that splits. With `sharesMasks` the run takes the free bits of a
  /// select mask from a mask the run already writes. The pass grants sharing
  /// only where a written mask costs an operation that holds nothing else: a
  /// run at every other register width folds the select into the compares of
  /// the layer, writes no mask register, and gains nothing from a shared mask.
  /// `keys` is the kind of key the layers of the apply compare.
  MaskPolicy(bool hidesHalfMasks, bool sharesMasks, facets::ElementKind keys)
      : hides(hidesHalfMasks), sharesMasks(sharesMasks), keys(keys) {}

  /// `sharedMask` returns the bits to write for the mask of a select whose
  /// plain mask is `plain`. `sharedMask` copies the bits that `free` marks from
  /// one of the `written` masks of equal length, so one written mask register
  /// serves several layers. A position that `free` marks is a position no pair
  /// of the layer touches, where the minimum and the maximum are equal and
  /// either bit gives an equal value, so the copy changes no value of the sort.
  ///
  /// A candidate fits when the candidate agrees with `plain` at every position
  /// that `free` does not mark, and when the run would build the candidate the
  /// way the run builds `plain`. A candidate that hides a half mask where
  /// `plain` needs none is refused, and so is the reverse, because such a
  /// candidate hides a mask that the plain mask does not need hidden. Of the
  /// candidates that fit, the run takes the candidate that changes the fewest
  /// free bits, so two layers with equal plain masks still take the bits from
  /// an equal earlier mask and stay equal. Where no candidate fits, and for a
  /// run that asks for no sharing or lowers to a width that writes no mask
  /// register, `sharedMask` returns `plain` unchanged.
  [[nodiscard]] SmallVector<bool>
  sharedMask(ArrayRef<bool> plain, ArrayRef<bool> free,
             ArrayRef<SmallVector<bool>> written) const {
    if (!sharesMasks) {
      return SmallVector<bool>(plain.begin(), plain.end());
    }
    const SmallVector<bool> *best = nullptr;
    int64_t bestChanges = 0;
    for (const SmallVector<bool> &candidate : written) {
      const std::optional<int64_t> changes =
          freeBitChanges(plain, free, candidate);
      if (!changes || (best && *changes >= bestChanges)) {
        continue;
      }
      best = &candidate;
      bestChanges = *changes;
    }
    return best ? *best : SmallVector<bool>(plain.begin(), plain.end());
  }

  /// `plain` is the policy of a run that asks nothing beyond the plain select
  /// mask: every select keeps the minimum where the bit of the select is true,
  /// every mask stays the constant that the pairs of the layer say, and no
  /// layer borrows the mask of a second layer. The GPU lowering asks for
  /// `plain`, because no x86 lowering reads the ops of the GPU lowering.
  [[nodiscard]] static MaskPolicy plain() { return MaskPolicy(); }

  /// `prefersMaximum` tells whether the select of a layer whose mask keeps the
  /// minimum where `keepMin` is true should keep the maximum instead, which is
  /// the case where every register that the mask splits has the minimum of the
  /// register in the low half. `halfsplits::prefersMaximum` gives the reason,
  /// and a run that hides no mask keeps the minimum.
  [[nodiscard]] bool prefersMaximum(ArrayRef<bool> keepMin) const {
    if (!hides) {
      return false;
    }
    return halfsplits::prefersMaximum(
        halfsplits::findHalfSplits(keepMin, keys));
  }

  /// `hidesHalfMasks` tells whether the run hides the mask of every register
  /// that splits, which the build step of `Workarounds.h` asks before the step
  /// builds a hidden mask.
  [[nodiscard]] bool hidesHalfMasks() const { return hides; }

  /// `keyKind` returns the kind of key the layers of the apply compare, which
  /// says how many keys fill one 512-bit register.
  [[nodiscard]] const facets::ElementKind &keyKind() const { return keys; }

  /// `halfSplitOf` reports which half of one register the select mask `keep`
  /// fills with the minimum, or nothing where no mask needs hiding: because the
  /// run hides none, because the register is not one 512-bit register of `keep`
  /// keys, or because the mask holds one value in both halves.
  [[nodiscard]] std::optional<bool> halfSplitOf(ArrayRef<bool> keep) const {
    if (!hides || !halfsplits::fillsSplitRegister(int64_t(keep.size()), keys)) {
      return {};
    }
    return halfsplits::halfSplit(keep);
  }

private:
  /// `freeBitChanges` returns how many of the positions that `free` marks the
  /// mask `candidate` fills with a bit other than the plain mask `plain` holds
  /// there, or nothing where the candidate cannot stand where `plain` stands. A
  /// candidate must hold an equal bit at every position that `free` leaves the
  /// pairs to decide, and the run must build the candidate the way the run
  /// builds `plain`. `free` may leave the end of the mask out, which the pairs
  /// then decide.
  [[nodiscard]] std::optional<int64_t>
  freeBitChanges(ArrayRef<bool> plain, ArrayRef<bool> free,
                 ArrayRef<bool> candidate) const {
    if (candidate.size() != plain.size()) {
      return {};
    }
    int64_t changes = 0;
    for (size_t at : llvm::seq<size_t>(0, plain.size())) {
      if (at < free.size() && free[at]) {
        changes += plain[at] != candidate[at];
        continue;
      }
      if (plain[at] != candidate[at]) {
        return {};
      }
    }
    if (!sameHalfSplits(plain, candidate)) {
      return {};
    }
    return changes;
  }

  /// `sameHalfSplits` tells whether the masks `a` and `b` split the registers
  /// of the masks in an equal way, which is what decides which mask the run
  /// hides. The answer always agrees for a run that hides no mask, so a run
  /// that reads no kind of key never refuses a candidate for that reason.
  [[nodiscard]] bool sameHalfSplits(ArrayRef<bool> a, ArrayRef<bool> b) const {
    if (!hides) {
      return true;
    }
    return halfsplits::findHalfSplits(a, keys) ==
           halfsplits::findHalfSplits(b, keys);
  }

  /// The policy of a run that asks nothing beyond the plain select mask, which
  /// `plain` hands out. The default policy holds no kind of key, and no
  /// question reads the kind of key while nothing is hidden and nothing is
  /// shared.
  MaskPolicy() = default;

  /// Whether the run hides the mask of every register that splits.
  bool hides = false;
  /// Whether the run takes the free bits of a mask from a mask the run already
  /// writes. A pass option asks for sharing, and the pass grants sharing only
  /// where a written mask costs an operation that holds nothing else.
  bool sharesMasks = false;
  /// The kind of key the layers compare, which says how many keys fill one
  /// 512-bit register. The run reads the kind of key only while the run hides a
  /// mask.
  facets::ElementKind keys;
};

} // namespace mlir::sortnet::maskpolicy

#endif // SORTNET_LIB_MASKPOLICY_H
