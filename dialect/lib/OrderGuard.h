//===- OrderGuard.h - The read of the order before a network ------*- C++
//-*-===//
//
// `orderguard` builds the guard of the hint `expect = sorted`: one read of the
// keys that says whether every key already stands in order beside the next
// key, and an `scf.if` that returns the input unchanged when the keys stand in
// order and runs the network otherwise. The guard reads no memory: the keys
// are the input of the apply, in registers. The result of the apply stays the
// same either way, because keys in order are the sorted keys and the carried
// vector stays beside the keys.
//
// The drop-in sort fills the lanes behind a slice with the key that sorts last
// (design decision D21), and that padding stands in order behind any slice, so
// the guard reads the padded keys unchanged.
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_LIB_ORDERGUARD_H
#define SORTNET_LIB_ORDERGUARD_H

#include "Facets.h"
#include "Lowering.h"
#include "Targets.h"

#include "sortnet/Sortnet.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"

#include <algorithm>

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/Sequence.h"

namespace mlir::sortnet::orderguard {

/// `guards` tells whether the lowering of `op` at registers of `width` reads
/// the order of the keys before the network: the op carries the hint
/// `expect = sorted`, and the keys fill at most `targets::orderGuardRegisters`
/// registers of that width.
[[nodiscard]] inline bool guards(ApplyOp op, RegisterWidth width) {
  const int64_t lanes = facets::ElementKind(op).lanes(bitsOf(width));
  if (!facets::Hint(op).expectsSorted() || lanes == 0) {
    return false;
  }
  const int64_t registers = llvm::divideCeil(facets::Array(op).width(), lanes);
  return registers <= targets::orderGuardRegisters(width);
}

/// `keysInOrder` returns an `i1` that holds when every key of the input of
/// `op` stands in the order of `op` beside the next key.
///
/// The read compares the keys with the keys shifted down by one lane. An array
/// that fills the last register only in part reads as whole registers, with the
/// last key repeated in the empty lanes, and a repeated key stands in order
/// beside itself. For 10 `i32` keys LLVM 23.1.7 builds about 20 mask operations
/// for a compare of the 10 lanes alone, and 2 permutes, 1 compare and 1 test
/// for the widened keys. Empty lanes left as poison need a mask that LLVM can
/// only build safely with a second permute as well, because a poison lane
/// spreads through an `or` into the answer.
[[nodiscard]] inline Value keysInOrder(OpBuilder &builder,
                                       lowering::NamedLoc named, ApplyOp op,
                                       int64_t lanes) {
  const Value keys = op.getInput();
  const int64_t width = facets::Array(op).width();
  const int64_t wide = llvm::divideCeil(width, lanes) * lanes;
  SmallVector<int64_t> here;
  SmallVector<int64_t> next;
  for (int64_t lane : llvm::seq<int64_t>(0, wide)) {
    here.push_back(std::min(lane, width - 1));
    next.push_back(std::min(lane + 1, width - 1));
  }
  const Value current =
      wide == width
          ? keys
          : vector::ShuffleOp::create(builder, named("order_keys"), keys, keys,
                                      builder.getDenseI64ArrayAttr(here))
                .getResult();
  const Value following =
      vector::ShuffleOp::create(builder, named("order_next"), keys, keys,
                                builder.getDenseI64ArrayAttr(next))
          .getResult();
  const facets::Direction order(op);
  const facets::ElementKind kind(op);
  const Value pairs =
      arith::CmpIOp::create(builder, named("order_pairs"),
                            order.inOrderPredicate(kind.isSigned()), current,
                            following)
          .getResult();
  return vector::ReductionOp::create(builder, named("order_all"),
                                     vector::CombiningKind::AND, pairs)
      .getResult();
}

/// `lowerGuarded` builds the guard of `op` before `op` and returns the results
/// of the `scf.if`: the input of `op` when the keys stand in order, and the
/// values of `lowerNetwork` otherwise. `lowerNetwork` builds the network at the
/// position of the builder, which is the start of the branch that sorts.
[[nodiscard]] inline lowering::Lowered
lowerGuarded(OpBuilder &builder, ApplyOp op, int64_t lanes,
             llvm::function_ref<lowering::Lowered(OpBuilder &)> lowerNetwork) {
  const auto named = [&](StringRef suffix) -> Location {
    return NameLoc::get(builder.getStringAttr(suffix), op.getLoc());
  };
  const Value inOrder = keysInOrder(builder, named, op, lanes);
  SmallVector<Type, 2> types{op.getInput().getType()};
  SmallVector<Value, 2> unchanged{op.getInput()};
  if (Value payload = op.getPayload()) {
    types.push_back(payload.getType());
    unchanged.push_back(payload);
  }
  auto guard = scf::IfOp::create(builder, named("order_guard"), types, inOrder,
                                 /*withElseRegion=*/true);
  OpBuilder::InsertionGuard restore(builder);
  builder.setInsertionPointToStart(guard.thenBlock());
  scf::YieldOp::create(builder, named("order_kept"), unchanged);
  builder.setInsertionPointToStart(guard.elseBlock());
  const lowering::Lowered sorted = lowerNetwork(builder);
  SmallVector<Value, 2> results{sorted.keys};
  if (sorted.carried) {
    results.push_back(sorted.carried);
  }
  scf::YieldOp::create(builder, named("order_sorted"), results);
  return {guard.getResult(0), op.getPayload() ? guard.getResult(1) : Value()};
}

} // namespace mlir::sortnet::orderguard

#endif // SORTNET_LIB_ORDERGUARD_H
