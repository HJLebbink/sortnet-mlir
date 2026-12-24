//===- Lowering.h - The values the lowering modules share ---------*- C++
//-*-===//
//
// `lowering` holds the two values that pass from one module of
// --sortnet-to-vector to the next: the name location maker and the pair of
// results of an apply. The declarations of every other module sit in the header
// of that module, and the interface of the dialect library is Passes.h and
// Sortnet.h (docs/design-rules.md rule 7).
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

} // namespace mlir::sortnet::lowering

#endif // SORTNET_LIB_LOWERING_H
