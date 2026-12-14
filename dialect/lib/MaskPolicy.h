//===- MaskPolicy.h - What a run asks of a select mask -----------*- C++
//-*-===//
//
// The mask policy of one lowering run: what the run asks of the mask of a
// layer's select beyond keeping the minimum where the bit is true, how to build
// the asked mask, and which value the bits that no pair of the layer decides
// take. The pass builds one policy per apply and hands the policy to the plan
// of a layer and to the emitter of the ops of the layer, so the answer about
// one target stands in one value that the planner and the emitter both read.
// The module answers the questions and builds the mask that needs the answers:
// the module names no pair, compares no keys, opens no pass option, chooses no
// lowering and keeps no lane table.
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_LIB_MASKPOLICY_H
#define SORTNET_LIB_MASKPOLICY_H

#include "sortnet/Passes.h"

#include "Facets.h"
#include "Lowering.h"
#include "Workarounds.h"

#include "mlir/IR/Builders.h"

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
/// for the reason `workarounds::prefersMaximum` gives. Only a register that is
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
  /// `MaskPolicy(hideHalfMasks, shareSelectMasks, registerWidth, keys)` is the
  /// policy of a run of the CPU lowering. The run hides the mask of every
  /// register that splits when `hideHalfMasks` is true, and the run takes the
  /// free bits of a select mask from a mask the run already writes when
  /// `shareSelectMasks` is true. `registerWidth` is the width of the register
  /// the run lowers to, which says whether a written mask costs an operation
  /// that holds nothing else. Only a 512-bit register keeps the mask of a
  /// select in an operation that holds nothing else, so the policy refuses
  /// sharing at every other width: a run there folds the select into the
  /// compares of the layer, writes no mask register, and gains nothing from a
  /// shared mask. `keys` is the kind of key the layers of the apply compare.
  MaskPolicy(bool hideHalfMasks, bool shareSelectMasks,
             RegisterWidth registerWidth, facets::ElementKind keys)
      : hidesHalfMasks(hideHalfMasks),
        sharesMasks(shareSelectMasks &&
                    registerWidth == RegisterWidth::Bits512),
        keys(keys) {}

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
  /// register in the low half. `workarounds::prefersMaximum` gives the reason,
  /// and a run that hides no mask keeps the minimum.
  [[nodiscard]] bool prefersMaximum(ArrayRef<bool> keepMin) const {
    if (!hidesHalfMasks) {
      return false;
    }
    return workarounds::prefersMaximum(
        workarounds::findHalfSplits(keepMin, keys));
  }

  /// `hideHalfMasks` returns the select mask `mask` with the part of every
  /// register that splits taken from the hidden constant of that half rather
  /// than from the constant the pairs say. `bits` are the bits of `mask`, which
  /// say which registers split. A run that hides no mask, and a layer whose
  /// mask splits no register, get `mask` back.
  [[nodiscard]] Value hideHalfMasks(OpBuilder &builder,
                                    lowering::NamedLoc named, Value mask,
                                    ArrayRef<bool> bits) const {
    if (!hidesHalfMasks) {
      return mask;
    }
    return workarounds::hideHalfMasks(
        builder, named, mask, workarounds::findHalfSplits(bits, keys), keys);
  }

  /// `halfSplitOf` reports which half of one register the select mask `keep`
  /// fills with the minimum, or nothing where no mask needs hiding: because the
  /// run hides none, because the register is not one 512-bit register of `keep`
  /// keys, or because the mask holds one value in both halves.
  [[nodiscard]] std::optional<bool> halfSplitOf(ArrayRef<bool> keep) const {
    if (!hidesHalfMasks ||
        !workarounds::fillsSplitRegister(int64_t(keep.size()), keys)) {
      return {};
    }
    return workarounds::halfSplit(keep);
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
    if (!hidesHalfMasks) {
      return true;
    }
    return workarounds::findHalfSplits(a, keys) ==
           workarounds::findHalfSplits(b, keys);
  }

  /// The policy of a run that asks nothing beyond the plain select mask, which
  /// `plain` hands out. The default policy holds no kind of key, and no
  /// question reads the kind of key while nothing is hidden and nothing is
  /// shared.
  MaskPolicy() = default;

  /// Whether the run hides the mask of every register that splits.
  bool hidesHalfMasks = false;
  /// Whether the run takes the free bits of a mask from a mask the run already
  /// writes. A pass option asks for sharing, and only a 512-bit register grants
  /// sharing, because only there does a written mask cost an operation that
  /// holds nothing else.
  bool sharesMasks = false;
  /// The kind of key the layers compare, which says how many keys fill one
  /// 512-bit register. The run reads the kind of key only while the run hides a
  /// mask.
  facets::ElementKind keys;
};

} // namespace mlir::sortnet::maskpolicy

#endif // SORTNET_LIB_MASKPOLICY_H
