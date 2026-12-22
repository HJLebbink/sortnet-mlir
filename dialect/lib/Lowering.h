//===- Lowering.h - The values the lowering modules share ---------*- C++
//-*-===//
//
// `lowering` holds the three values that pass from one module of
// --sortnet-to-vector to the next: the name location maker, the pair of results
// of an apply, and the pass option that selects the permute workaround.
// `lowering` is the shared vocabulary of the modules. `lowering` adds no rule:
// `lowering` answers no question about a layer, a register or an element, and
// `lowering` builds no op. The declarations of every other module sit in the
// header of that module, and the interface of the dialect library is Passes.h
// and Sortnet.h (docs/design-rules.md rule 7).
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_LIB_LOWERING_H
#define SORTNET_LIB_LOWERING_H

#include "mlir/IR/Builders.h"

#include "llvm/ADT/STLFunctionalExtras.h"

namespace mlir::sortnet::lowering {

/// `NamedLoc` makes the name location of one value a lowering creates, such as
/// `_min`, nested in the location of the op. The whole-vector path names a
/// value of layer 3 `layer3_min`, the tracked path `layer3_r2_min`.
using NamedLoc = llvm::function_ref<Location(StringRef)>;

/// `Lowered` holds the values that take the place of the two results of an
/// apply. `carried` is the reordered carried vector, or null for an apply that
/// carries no vector.
struct Lowered {
  Value keys;
  Value carried;
};

/// `Workarounds` holds the pass option of `docs/llvm-workarounds.md` that a
/// path reads as a plain bool: a path reads the option where the workaround
/// pays and ignores the option otherwise. The option that asks what a select
/// mask is made of reaches a path as the mask policy of `MaskPolicy.h`, which
/// holds the answer beside the question. The `workarounds` module holds the
/// workarounds.
struct Workarounds {
  /// `permute` asks for the AVX-512 byte permute intrinsic where LLVM lowers a
  /// shuffle of 8-bit or 16-bit values slowly.
  bool permute = false;
};

} // namespace mlir::sortnet::lowering

#endif // SORTNET_LIB_LOWERING_H
