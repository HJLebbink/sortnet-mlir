//===- SortnetSplitRegisterMovesPass.cpp - --sortnet-split-register-moves -*-
// C++ -*-===//
//
// The pass of Passes.td: `SortnetSplitRegisterMoves` gives every register of
// an array a read and a write that carry that register alone, with the rewrite
// of RegisterMoves.h. `--sortnet-order-for-registers` runs after the pass and
// places each load and each store beside the compares.
//
//===----------------------------------------------------------------------===//

#include "sortnet/Passes.h"

#include "RegisterMoves.h"

namespace mlir::sortnet {
#define GEN_PASS_DEF_SORTNETSPLITREGISTERMOVES
#include "sortnet/Passes.h.inc"
} // namespace mlir::sortnet

namespace mlir::sortnet {

namespace {

struct SortnetSplitRegisterMoves
    : public impl::SortnetSplitRegisterMovesBase<SortnetSplitRegisterMoves> {
  using SortnetSplitRegisterMovesBase::SortnetSplitRegisterMovesBase;

  void runOnOperation() override {
    // The module of the pass counts a register in bits, so the option leaves
    // the pass here.
    const unsigned bits = bitsOf(registerBits);
    if (bits == 0) {
      return;
    }
    registermoves::splitWideMoves(getOperation(), bits);
    registermoves::foldRegisterCopies(getOperation());
  }
};

} // namespace

} // namespace mlir::sortnet
