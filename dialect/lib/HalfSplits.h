//===- HalfSplits.h - A select mask that splits a 512-bit register -*- C++
//-*-===//
//
// `halfsplits` answers where the select mask of a layer splits a 512-bit
// register: where the mask is true in one 256-bit half of the register and
// false in the other half. LLVM lowers a select with such a mask slowly:
// `docs/llvm-workarounds.md` names the releases of LLVM that do, and says when
// the questions can go. The mask policy of `MaskPolicy.h` asks the questions
// for the plan of a layer, and `Workarounds.h` builds the hidden mask for the
// answers.
//
// The module reads the bits of a mask and the kind of key, and nothing else:
// the module holds no builder, names no op and reads no pass option.
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_LIB_HALFSPLITS_H
#define SORTNET_LIB_HALFSPLITS_H

#include "Facets.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"

#include <array>
#include <cstdint>
#include <optional>

namespace mlir::sortnet::halfsplits {

/// `HalfSplits` lists the first position of every 512-bit register whose mask
/// is true in one 256-bit half and false in the other half. Index 1 holds the
/// registers whose low half is true, index 0 holds the rest. The list leaves
/// out a register that the vector fills only in part.
using HalfSplits = std::array<SmallVector<int64_t>, 2>;

/// `splitRegisterBits` is the width of the register whose select mask LLVM can
/// split into a minimum half and a maximum half, which is the case the
/// hidden-mask workaround of `Workarounds.h` hides from `llc`.
constexpr unsigned splitRegisterBits = 512;

/// `splitLanes` returns how many keys of `keys` fill one register of
/// `splitRegisterBits` bits, which is the register one hidden half mask covers.
/// The width of a key is a fact of the element kind, so `splitLanes` asks
/// `facets::ElementKind` rather than dividing the register width.
[[nodiscard]] inline int64_t splitLanes(const facets::ElementKind &keys) {
  return keys.lanes(splitRegisterBits);
}

/// `fillsSplitRegister` tells whether `lanes` keys of `keys` are exactly one
/// register of `splitRegisterBits` bits. Only such a register has two halves
/// for a mask to split, so the last register of an array, which is often short,
/// keeps the constant of a plain select mask.
[[nodiscard]] inline bool fillsSplitRegister(int64_t lanes,
                                             const facets::ElementKind &keys) {
  return lanes == splitLanes(keys);
}

/// `halfSplit` reports which half of one register the mask `bits` fills with
/// true: true for the low half, false for the high half, and nothing for a mask
/// that holds one value in both halves or that changes inside a half.
inline std::optional<bool> halfSplit(ArrayRef<bool> bits) {
  int64_t half = bits.size() / 2;
  if (half == 0 || static_cast<int64_t>(bits.size()) != 2 * half ||
      bits[0] == bits[half]) {
    return {};
  }
  const bool low = bits[0];
  for (int64_t at : llvm::seq<int64_t>(0, half)) {
    if (bits[at] != low) {
      return {};
    }
  }
  for (int64_t at : llvm::seq<int64_t>(half, bits.size())) {
    if (bits[at] != !low) {
      return {};
    }
  }
  return low;
}

/// `findHalfSplits` returns the `HalfSplits` of the select mask `selectMask` of
/// a layer whose keys are `keys`: the first position of every register whose
/// mask is true in one half and false in the other.
inline HalfSplits findHalfSplits(ArrayRef<bool> selectMask,
                                 const facets::ElementKind &keys) {
  const int64_t lanes = splitLanes(keys);
  HalfSplits splits;
  for (int64_t start = 0; start + lanes <= int64_t(selectMask.size());
       start += lanes) {
    if (std::optional<bool> low = halfSplit(selectMask.slice(start, lanes))) {
      splits[*low].push_back(start);
    }
  }
  return splits;
}

/// `prefersMaximum` tells whether a select whose mask splits as `splits` costs
/// fewer mask-register moves when the select keeps the maximum rather than the
/// minimum, which is the reason `planner::planWholeLayer` picks one of the two.
/// LLVM sets a mask register whose low half is true with `kxnor`, on
/// port 0, which also runs the minimum and the maximum of 32-bit and narrower
/// values.
/// A mask whose high half is true comes from a general register through `kmov`,
/// on port 5. So where every split register keeps the minimum in the low half
/// of the register, the select takes the maximum instead and every mask keeps
/// the cheap form of the mask.
[[nodiscard]] inline bool prefersMaximum(const HalfSplits &splits) {
  return splits[0].empty() && !splits[1].empty();
}

} // namespace mlir::sortnet::halfsplits

#endif // SORTNET_LIB_HALFSPLITS_H
