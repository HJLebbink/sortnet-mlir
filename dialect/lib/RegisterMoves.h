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
#include "mlir/IR/Operation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallVector.h"

#include <algorithm>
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
/// `insert` writes every register of its vector, so that nothing of the vector
/// that the chain starts from survives to the end of the chain. The tracked
/// lowering builds its answer that way, on top of the vector it read.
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
    auto next = dyn_cast<vector::InsertStridedSliceOp>(*result.user_begin());
    insert = next && next.getDest() == result ? next
                                              : vector::InsertStridedSliceOp();
  }
  return llvm::all_of(written, [](bool slot) { return slot; });
}

/// `readsWholeRegisters` tells whether every op that reads `value` takes one
/// whole register of it, which is what the tracked lowering of
/// `--sortnet-to-vector` does, or starts a chain of inserts that overwrites
/// every register. A vector that the whole-vector lowering reads stays one
/// wide move, because LLVM divides that vector itself.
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
/// `length` places, in registers of `lanes` lanes. A read and a write of one
/// register take the mask in two forms that the compiler cannot merge: a read
/// compares the length with the places of the register, a write compares the
/// places left for the register with the lanes. One merged mask would stay
/// alive from the read to the write of the register, and AVX-512 holds only
/// seven masks, so the merged masks would leave the registers for memory.
[[nodiscard]] Value registerMask(OpBuilder &builder, Location loc, Value length,
                                 int64_t lanes, int64_t slot, bool forWrite) {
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

/// `splitRead` replaces a read of a whole array, `read`, with one read per
/// register, and returns whether it did. The reads of the registers keep the
/// meaning of the wide read: the same places, the same padding behind the mask.
[[nodiscard]] bool splitRead(Operation *read, unsigned registerBits) {
  auto load = dyn_cast<vector::LoadOp>(read);
  auto transfer = dyn_cast<vector::TransferReadOp>(read);
  Value result = read->getResult(0);
  auto type = dyn_cast<VectorType>(result.getType());
  std::optional<Division> division = divisionOf(type, registerBits);
  if (!division || !readsWholeRegisters(result, *division)) {
    return false;
  }
  Value length;
  if (transfer) {
    if (transfer.getIndices().size() != 1 ||
        !transfer.getPermutationMap().isMinorIdentity() ||
        !transfer.getInBoundsValues().front()) {
      return false;
    }
    length = lengthOf(transfer.getMask());
    if (transfer.getMask() && !length) {
      return false;
    }
  } else if (!load || load.getIndices().size() != 1) {
    return false;
  }
  OpBuilder builder(read);
  const Location loc = read->getLoc();
  const auto registerType =
      VectorType::get({division->lanes}, type.getElementType());
  const int64_t bytes =
      division->lanes * type.getElementType().getIntOrFloatBitWidth() / 8;
  SmallVector<Value> parts;
  for (int64_t slot : llvm::seq<int64_t>(0, division->count)) {
    if (load) {
      Value index = indexAt(builder, loc, load.getIndices().front(),
                            slot * division->lanes);
      auto part = vector::LoadOp::create(builder, loc, registerType,
                                         load.getBase(), ValueRange{index});
      if (std::optional<uint64_t> alignment = load.getAlignment()) {
        // A register at a multiple of the alignment keeps the alignment; any
        // other register keeps the alignment its distance allows.
        const uint64_t distance = static_cast<uint64_t>(slot * bytes);
        const uint64_t kept =
            distance == 0
                ? *alignment
                : std::min<uint64_t>(*alignment, distance & (~distance + 1));
        part.setAlignment(kept);
      }
      parts.push_back(part);
      continue;
    }
    Value index = indexAt(builder, loc, transfer.getIndices().front(),
                          slot * division->lanes);
    Value mask = length ? registerMask(builder, loc, length, division->lanes,
                                       slot, /*forWrite=*/false)
                        : Value();
    parts.push_back(vector::TransferReadOp::create(
        builder, loc, registerType, transfer.getBase(), ValueRange{index},
        transfer.getPermutationMapAttr(), transfer.getPadding(), mask,
        builder.getBoolArrayAttr({true})));
  }
  for (Operation *user : llvm::make_early_inc_range(result.getUsers())) {
    if (auto insert = dyn_cast<vector::InsertStridedSliceOp>(user)) {
      // The chain overwrites every register, so the vector it starts from
      // only gives the chain its type: a constant does that without a load.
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
  return true;
}

/// `splitWrite` replaces a write of a whole array, `write`, with one write per
/// register, and returns whether it did. Only a vector that the tracked
/// lowering builds one register at a time is split: the slice of each
/// register then folds to the register.
[[nodiscard]] bool splitWrite(Operation *write, unsigned registerBits) {
  auto store = dyn_cast<vector::StoreOp>(write);
  auto transfer = dyn_cast<vector::TransferWriteOp>(write);
  Value written = store ? store.getValueToStore()
                        : (transfer ? transfer.getVector() : Value());
  if (!written || !written.getDefiningOp<vector::InsertStridedSliceOp>()) {
    return false;
  }
  auto type = dyn_cast<VectorType>(written.getType());
  std::optional<Division> division = divisionOf(type, registerBits);
  if (!division) {
    return false;
  }
  Value length;
  if (transfer) {
    if (transfer.getIndices().size() != 1 ||
        !transfer.getPermutationMap().isMinorIdentity() ||
        !transfer.getInBoundsValues().front() ||
        transfer->getNumResults() != 0) {
      return false;
    }
    length = lengthOf(transfer.getMask());
    if (transfer.getMask() && !length) {
      return false;
    }
  } else if (store.getIndices().size() != 1) {
    return false;
  }
  OpBuilder builder(write);
  const Location loc = write->getLoc();
  const int64_t bytes =
      division->lanes * type.getElementType().getIntOrFloatBitWidth() / 8;
  for (int64_t slot : llvm::seq<int64_t>(0, division->count)) {
    Value part = vector::ExtractStridedSliceOp::create(
        builder, loc, written, ArrayRef<int64_t>{slot * division->lanes},
        ArrayRef<int64_t>{division->lanes}, ArrayRef<int64_t>{1});
    if (store) {
      Value index = indexAt(builder, loc, store.getIndices().front(),
                            slot * division->lanes);
      auto partStore = vector::StoreOp::create(
          builder, loc, part, store.getBase(), ValueRange{index});
      if (std::optional<uint64_t> alignment = store.getAlignment()) {
        const uint64_t distance = static_cast<uint64_t>(slot * bytes);
        const uint64_t kept =
            distance == 0
                ? *alignment
                : std::min<uint64_t>(*alignment, distance & (~distance + 1));
        partStore.setAlignment(kept);
      }
      continue;
    }
    Value index = indexAt(builder, loc, transfer.getIndices().front(),
                          slot * division->lanes);
    Value mask = length ? registerMask(builder, loc, length, division->lanes,
                                       slot, /*forWrite=*/true)
                        : Value();
    vector::TransferWriteOp::create(builder, loc, Type(), part,
                                    transfer.getBase(), ValueRange{index},
                                    transfer.getPermutationMapAttr(), mask,
                                    builder.getBoolArrayAttr({true}));
  }
  write->erase();
  return true;
}

} // namespace

/// `splitWideMoves` gives every register of an array a read and a write of its
/// own, so the order search can place the read of a register beside the first
/// op that reads the register, and the write beside the last op that writes
/// it.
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
      (void)splitRead(move, registerBits);
    } else {
      (void)splitWrite(move, registerBits);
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
      if (folded.size() != 1) {
        break;
      }
      auto value = dyn_cast<Value>(folded.front());
      if (!value) {
        break;
      }
      if (value != slice.getResult()) {
        slice.getResult().replaceAllUsesWith(value);
        break;
      }
    }
  }
  bool erased = true;
  while (erased) {
    erased = false;
    SmallVector<Operation *> dead;
    root->walk([&](Operation *op) {
      if (op != root && op->use_empty() && isOpTriviallyDead(op)) {
        dead.push_back(op);
      }
    });
    for (Operation *op : dead) {
      op->erase();
      erased = true;
    }
  }
}

} // namespace mlir::sortnet::registermoves

#endif // SORTNET_LIB_REGISTERMOVES_H
