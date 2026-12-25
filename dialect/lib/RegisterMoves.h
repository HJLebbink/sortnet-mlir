//===- RegisterMoves.h - One read and one write per register -----*- C++
//-*-===//
//
// `registermoves` rewrites the moves between the memory of an array and the
// registers, so that every register of an array has a read and a write that
// carry that register alone. `splitWideMoves` replaces a read or a write of a
// whole array with one move per register. `foldRegisterCopies` then removes
// the copies between the registers of an array and the wide vector of the
// whole array: a strided slice that reads back what an insert of that very
// slice wrote becomes the inserted value. A load of one register then feeds
// the first compare of that register, and the last compare of a register
// feeds the store of that register, so the order search of RegisterOrder.h
// can place each load and each store beside the compares.
//
// The module rewrites moves and nothing else: the module orders no op, reads
// no pass option and holds no register count.
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_LIB_REGISTERMOVES_H
#define SORTNET_LIB_REGISTERMOVES_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Iterators.h"
#include "mlir/IR/Operation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/VectorInterfaces.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"

#include <cstdint>
#include <optional>

namespace mlir::sortnet::registermoves {

namespace {

/// The most folds of one strided slice. One fold walks the whole chain of
/// inserts behind the slice and makes the slice read the value that the insert
/// of the lanes of the slice stored, so a further fold follows only where the
/// stored value is the result of a further insert.
constexpr unsigned maxFoldsOfOneSlice = 64;

/// `Division` says how a wide vector of one element type divides into
/// registers.
struct Division {
  /// The lanes of one register.
  int64_t lanes = 0;
  /// The count of registers of the vector.
  int64_t count = 0;
};

/// `divisionOf` returns how `type` divides into registers of `registerBits`
/// bits, or `std::nullopt` for a vector that fits one register or does not
/// fill whole registers.
[[nodiscard]] std::optional<Division> divisionOf(VectorType type,
                                                 unsigned registerBits) {
  if (!type || type.getRank() != 1 || type.isScalable() ||
      !type.getElementType().isIntOrFloat()) {
    return std::nullopt;
  }
  const unsigned elementBits = type.getElementType().getIntOrFloatBitWidth();
  if (elementBits == 0 || registerBits % elementBits != 0) {
    return std::nullopt;
  }
  const int64_t lanes = registerBits / elementBits;
  const int64_t width = type.getNumElements();
  if (width <= lanes || width % lanes != 0) {
    return std::nullopt;
  }
  return Division{lanes, width / lanes};
}

/// `overwritesEveryRegister` tells whether the chain of inserts that starts at
/// `insert` writes every register of the vector of the chain, so that nothing
/// of the vector that the chain starts from survives to the end of the chain.
/// The tracked lowering builds the answer on top of the vector that the tracked
/// lowering read.
[[nodiscard]] bool overwritesEveryRegister(vector::InsertStridedSliceOp insert,
                                           const Division &division) {
  SmallVector<bool> written(division.count, false);
  while (insert) {
    auto offsets = insert.getOffsets();
    const auto inserted = insert.getSourceVectorType();
    if (offsets.size() != 1 || inserted.getRank() != 1) {
      return false;
    }
    const int64_t first = cast<IntegerAttr>(offsets[0]).getInt();
    const int64_t width = inserted.getNumElements();
    if (first % division.lanes != 0 || width % division.lanes != 0) {
      return false;
    }
    for (int64_t slot = first / division.lanes;
         slot < (first + width) / division.lanes; ++slot) {
      written[slot] = true;
    }
    Value result = insert.getResult();
    if (!result.hasOneUse()) {
      break;
    }
    insert = dyn_cast<vector::InsertStridedSliceOp>(*result.user_begin());
    if (insert && insert.getDest() != result) {
      break;
    }
  }
  return !llvm::is_contained(written, false);
}

/// `readsWholeRegisters` tells whether every op that reads `value` takes one
/// whole register of `value`, which is what the tracked lowering of
/// `--sortnet-to-vector` does, or starts a chain of inserts that overwrites
/// every register. A vector that the whole-vector lowering reads stays one
/// wide move, because LLVM itself divides the vector.
[[nodiscard]] bool readsWholeRegisters(Value value, const Division &division) {
  return !value.use_empty() &&
         llvm::all_of(value.getUsers(), [&](Operation *user) {
           if (auto insert = dyn_cast<vector::InsertStridedSliceOp>(user)) {
             return insert.getDest() == value &&
                    insert.getValueToStore() != value &&
                    overwritesEveryRegister(insert, division);
           }
           auto slice = dyn_cast<vector::ExtractStridedSliceOp>(user);
           if (!slice || slice.getSizes().size() != 1) {
             return false;
           }
           const int64_t offset =
               cast<IntegerAttr>(slice.getOffsets()[0]).getInt();
           const int64_t size = cast<IntegerAttr>(slice.getSizes()[0]).getInt();
           return size == division.lanes && offset % division.lanes == 0;
         });
}

/// `indexAt` returns `index` plus `step` places.
[[nodiscard]] Value indexAt(OpBuilder &builder, Location loc, Value index,
                            int64_t step) {
  if (step == 0) {
    return index;
  }
  if (std::optional<int64_t> fixed = getConstantIntValue(index)) {
    return arith::ConstantIndexOp::create(builder, loc, *fixed + step);
  }
  Value distance = arith::ConstantIndexOp::create(builder, loc, step);
  return arith::AddIOp::create(builder, loc, index, distance);
}

/// `lengthOf` returns the operand of the `vector.create_mask` that `mask`
/// comes from, the count of places the masked move reaches, or null for a
/// mask of another origin.
[[nodiscard]] Value lengthOf(Value mask) {
  auto create = mask ? mask.getDefiningOp<vector::CreateMaskOp>() : nullptr;
  if (!create || create.getOperands().size() != 1) {
    return {};
  }
  return create.getOperands().front();
}

/// `registerMask` returns the mask of register `slot` of a masked move of
/// `length` places, in registers of `lanes` lanes, or null where `length` is
/// null because the move has no mask. A read and a write of one
/// register take the mask in two forms that the compiler cannot merge: a read
/// compares the length with the places of the register, a write compares the
/// places left for the register with the lanes. One merged mask would stay
/// alive from the read to the write of the register, and AVX-512 holds only
/// seven masks, so the merged masks would leave the registers for memory.
[[nodiscard]] Value registerMask(OpBuilder &builder, Location loc, Value length,
                                 int64_t lanes, int64_t slot, bool forWrite) {
  if (!length) {
    return {};
  }
  const Type word = builder.getI32Type();
  const auto words = VectorType::get({lanes}, word);
  Value left = forWrite ? indexAt(builder, loc, length, -slot * lanes) : length;
  Value count = arith::IndexCastOp::create(builder, loc, word, left);
  Value counts = vector::BroadcastOp::create(builder, loc, words, count);
  SmallVector<int32_t> places;
  for (int64_t lane : llvm::seq<int64_t>(0, lanes)) {
    places.push_back(
        static_cast<int32_t>(forWrite ? lane : slot * lanes + lane));
  }
  Value placesValue = arith::ConstantOp::create(
      builder, loc, DenseIntElementsAttr::get(words, ArrayRef(places)));
  return arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::sgt, counts,
                               placesValue);
}

/// `WideMove` is what the moves of the registers take from the read or the
/// write of a whole array.
struct WideMove {
  /// The place in memory where the array starts.
  Value index;
  /// The count of places that a masked move reaches, or null for a move
  /// without a mask.
  Value length;
};

/// `wideMoveOf` returns the `WideMove` of `move`, a read or a write of a
/// vector, or `std::nullopt` for a move that does not split into registers: a
/// move of more than one index, a transfer that permutes places or leaves the
/// bounds, a mask of unknown origin, or a write that returns a tensor.
[[nodiscard]] std::optional<WideMove> wideMoveOf(Operation *move) {
  if (auto transfer = dyn_cast<VectorTransferOpInterface>(move)) {
    const Value length = lengthOf(transfer.getMask());
    if (transfer.getIndices().size() != 1 ||
        !transfer.getPermutationMap().isMinorIdentity() ||
        transfer.hasOutOfBoundsDim() || (transfer.getMask() && !length) ||
        (isa<vector::TransferWriteOp>(move) && move->getNumResults() != 0)) {
      return std::nullopt;
    }
    return WideMove{transfer.getIndices().front(), length};
  }
  auto load = dyn_cast<vector::LoadOp>(move);
  const OperandRange indices =
      load ? load.getIndices() : cast<vector::StoreOp>(move).getIndices();
  if (indices.size() != 1) {
    return std::nullopt;
  }
  return WideMove{indices.front(), {}};
}

/// `alignPart` gives `part`, the move of one register, the alignment that
/// remains of the alignment of `whole` at `distance` bytes behind the start of
/// the array.
template <typename MoveOp>
void alignPart(MoveOp whole, MoveOp part, int64_t distance) {
  if (const std::optional<uint64_t> alignment = whole.getAlignment()) {
    part.setAlignment(llvm::MinAlign(*alignment, uint64_t(distance)));
  }
}

/// `splitRead` replaces a read of a whole array, `read`, with one read per
/// register, where the code reads the array one register at a time. The reads
/// of the registers keep the meaning of the wide read: the same places, the
/// same padding behind the mask.
void splitRead(Operation *read, unsigned registerBits) {
  Value result = read->getResult(0);
  auto type = dyn_cast<VectorType>(result.getType());
  const std::optional<Division> division = divisionOf(type, registerBits);
  const std::optional<WideMove> wide = wideMoveOf(read);
  if (!division || !wide || !readsWholeRegisters(result, *division)) {
    return;
  }
  OpBuilder builder(read);
  const Location loc = read->getLoc();
  const auto registerType =
      VectorType::get({division->lanes}, type.getElementType());
  SmallVector<Value> parts;
  for (int64_t slot : llvm::seq<int64_t>(0, division->count)) {
    const Value index =
        indexAt(builder, loc, wide->index, slot * division->lanes);
    if (auto load = dyn_cast<vector::LoadOp>(read)) {
      auto part = vector::LoadOp::create(builder, loc, registerType,
                                         load.getBase(), ValueRange{index});
      alignPart(load, part, slot * registerBits / 8);
      parts.push_back(part);
      continue;
    }
    auto transfer = cast<vector::TransferReadOp>(read);
    const Value mask = registerMask(builder, loc, wide->length, division->lanes,
                                    slot, /*forWrite=*/false);
    parts.push_back(vector::TransferReadOp::create(
        builder, loc, registerType, transfer.getBase(), ValueRange{index},
        transfer.getPermutationMapAttr(), transfer.getPadding(), mask,
        builder.getBoolArrayAttr({true})));
  }
  for (Operation *user : llvm::make_early_inc_range(result.getUsers())) {
    if (auto insert = dyn_cast<vector::InsertStridedSliceOp>(user)) {
      // The chain overwrites every register, so the vector that the chain
      // starts from only gives the chain the type of the vector: a constant
      // does that without a load.
      Value placeholder = arith::ConstantOp::create(builder, loc, type,
                                                    builder.getZeroAttr(type));
      insert.getDestMutable().assign(placeholder);
      continue;
    }
    auto slice = cast<vector::ExtractStridedSliceOp>(user);
    const int64_t offset = cast<IntegerAttr>(slice.getOffsets()[0]).getInt();
    slice.getResult().replaceAllUsesWith(parts[offset / division->lanes]);
    slice->erase();
  }
  read->erase();
}

/// `splitWrite` replaces a write of a whole array, `write`, with one write per
/// register. Only a vector that the tracked lowering builds one register at a
/// time is split: the slice of each register then folds to the register.
void splitWrite(Operation *write, unsigned registerBits) {
  auto store = dyn_cast<vector::StoreOp>(write);
  auto transfer = dyn_cast<vector::TransferWriteOp>(write);
  Value written = store ? store.getValueToStore() : transfer.getVector();
  const std::optional<Division> division =
      divisionOf(cast<VectorType>(written.getType()), registerBits);
  const std::optional<WideMove> wide = wideMoveOf(write);
  if (!division || !wide ||
      !written.getDefiningOp<vector::InsertStridedSliceOp>()) {
    return;
  }
  OpBuilder builder(write);
  const Location loc = write->getLoc();
  for (int64_t slot : llvm::seq<int64_t>(0, division->count)) {
    const int64_t start = slot * division->lanes;
    Value part = vector::ExtractStridedSliceOp::create(
        builder, loc, written, ArrayRef<int64_t>{start},
        ArrayRef<int64_t>{division->lanes}, ArrayRef<int64_t>{1});
    const Value index = indexAt(builder, loc, wide->index, start);
    if (store) {
      auto partStore = vector::StoreOp::create(
          builder, loc, part, store.getBase(), ValueRange{index});
      alignPart(store, partStore, slot * registerBits / 8);
      continue;
    }
    const Value mask = registerMask(builder, loc, wide->length, division->lanes,
                                    slot, /*forWrite=*/true);
    vector::TransferWriteOp::create(builder, loc, Type(), part,
                                    transfer.getBase(), ValueRange{index},
                                    transfer.getPermutationMapAttr(), mask,
                                    builder.getBoolArrayAttr({true}));
  }
  write->erase();
}

} // namespace

/// `splitWideMoves` gives every register of an array a read and a write of that
/// register alone, so the order search can place the read of a register beside
/// the first op that reads the register, and the write beside the last op that
/// writes the register.
inline void splitWideMoves(Operation *root, unsigned registerBits) {
  SmallVector<Operation *> moves;
  root->walk([&](Operation *op) {
    if (isa<vector::LoadOp, vector::TransferReadOp, vector::StoreOp,
            vector::TransferWriteOp>(op)) {
      moves.push_back(op);
    }
  });
  for (Operation *move : moves) {
    if (isa<vector::LoadOp, vector::TransferReadOp>(move)) {
      splitRead(move, registerBits);
    } else {
      splitWrite(move, registerBits);
    }
  }
}

/// `foldRegisterCopies` replaces every strided slice of `root` that reads back
/// an inserted slice with the inserted value, and erases the ops that nothing
/// reads any more.
inline void foldRegisterCopies(Operation *root) {
  SmallVector<vector::ExtractStridedSliceOp> slices;
  root->walk(
      [&](vector::ExtractStridedSliceOp slice) { slices.push_back(slice); });
  for (vector::ExtractStridedSliceOp slice : slices) {
    // A fold may rewrite the slice in place to read an inner insert, and the
    // slice of the inner insert may fold again, so the fold repeats until the
    // slice folds to another value or folds no further. A repeat follows only
    // where an insert stores the result of a further insert, and
    // `maxFoldsOfOneSlice` bounds the repeats.
    for (unsigned attempt = 0; attempt < maxFoldsOfOneSlice; ++attempt) {
      // A slice of a whole vector is the vector.
      if (slice.getSourceVectorType() == slice.getType()) {
        slice.getResult().replaceAllUsesWith(slice.getSource());
        break;
      }
      SmallVector<OpFoldResult, 1> folded;
      if (failed(slice->fold(folded))) {
        break;
      }
      // A fold in place reports success and leaves `folded` empty.
      if (folded.empty()) {
        continue;
      }
      if (auto value = dyn_cast<Value>(folded.front())) {
        slice.getResult().replaceAllUsesWith(value);
      }
      break;
    }
  }
  // The pass runs on structured code, where a reader stands behind the value.
  // The reverse walk meets the reader first, so one walk erases every chain of
  // ops that nothing reads.
  root->walk<WalkOrder::PostOrder, ReverseIterator>([&](Operation *op) {
    if (op != root && isOpTriviallyDead(op)) {
      op->erase();
    }
  });
}

} // namespace mlir::sortnet::registermoves

#endif // SORTNET_LIB_REGISTERMOVES_H
