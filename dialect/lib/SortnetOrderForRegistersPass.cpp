//===- SortnetOrderForRegistersPass.cpp - --sortnet-order-for-registers -*- C++
//-*-===//
//
// The pass of Passes.td: `SortnetOrderForRegisters` puts the ops of every block
// of straight-line code in the order with the fewest memory trips that the
// search of RegisterOrder.h finds. The pass reads the block as a program of
// steps (BlockProgram.h), asks the search for an order, and moves the ops into
// that order. The pass keeps the order of the block where the search finds no
// order with fewer trips.
//
// `--sortnet-split-register-moves` runs before the pass and gives every
// register of an array a read and a write that carry that register alone, so
// the search can place each load and each store beside the compares.
//
//===----------------------------------------------------------------------===//

#include "sortnet/Passes.h"

#include "BlockProgram.h"
#include "RegisterOrder.h"

#include "mlir/IR/Block.h"
#include "mlir/Interfaces/FunctionInterfaces.h"

#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::sortnet {
#define GEN_PASS_DEF_SORTNETORDERFORREGISTERS
#include "sortnet/Passes.h.inc"
} // namespace mlir::sortnet

namespace mlir::sortnet {

namespace {

/// The count of walks of the greedy search beside its first walk.
constexpr unsigned greedyWalks = 16;

/// `orderBlock` moves the ops of `block` into the order with the fewest trips
/// the search finds, when that order has fewer trips than the block has. With
/// `weighWaits` set to `Schedule` the search also weighs the wait for a result
/// (`GreedySearch`).
void orderBlock(Block &block, unsigned registerBits,
                const registerorder::Registers &registers,
                TieBreak weighWaits) {
  if (block.empty() || !block.mightHaveTerminator()) {
    return;
  }
  blockprogram::ProgramBuilder builder(registerBits, registers.mask > 0);
  blockprogram::BlockProgram built = builder.build(block);
  const unsigned stepCount = built.ops.size();
  if (stepCount < 2) {
    return;
  }
  SmallVector<unsigned> given;
  for (unsigned step : llvm::seq<unsigned>(0, stepCount)) {
    given.push_back(step);
  }
  const unsigned givenTrips =
      registerorder::tripsOf(built.program, given, registers);
  if (givenTrips == 0) {
    return;
  }
  const registerorder::GreedySearch search(greedyWalks,
                                           weighWaits == TieBreak::Schedule);
  const registerorder::Found found = search.order(built.program, registers);
  if (found.order.size() != stepCount || found.trips >= givenTrips) {
    return;
  }
  Operation *terminator = block.getTerminator();
  for (unsigned step : found.order) {
    built.ops[step]->moveBefore(terminator);
  }
}

struct SortnetOrderForRegisters
    : public impl::SortnetOrderForRegistersBase<SortnetOrderForRegisters> {
  using SortnetOrderForRegistersBase::SortnetOrderForRegistersBase;

  void runOnOperation() override {
    // The modules of the pass count a register in bits, so the option leaves
    // the pass here.
    const unsigned bits = bitsOf(registerBits);
    if (registers == 0 || bits == 0) {
      return;
    }
    const registerorder::Registers files{registers, maskRegisters};
    SmallVector<Block *> blocks;
    getOperation()->walk([&](FunctionOpInterface function) {
      function->walk([&](Block *block) { blocks.push_back(block); });
    });
    for (Block *block : blocks) {
      orderBlock(*block, bits, files, overlap);
    }
  }
};

} // namespace

} // namespace mlir::sortnet
