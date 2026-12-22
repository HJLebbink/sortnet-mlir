//===- BlockProgram.h - A block of ops as a program of steps -----*- C++
//-*-===//
//
// `blockprogram` reads one block of straight-line code into the `Program` of
// RegisterOrder.h: one step per op, with the values the step reads and writes,
// the register class of each value, the places in memory the step touches,
// and the wait for the result of the step. `ProgramBuilder` holds what a
// target asks of a value: how many registers a vector fills, and whether a
// mask lives in a mask register. The wait of a step comes from the class of
// machine instruction that the op of the step lowers to.
//
// The module reads a block and nothing else: the module moves no op, searches
// no order and reads no pass option.
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_LIB_BLOCKPROGRAM_H
#define SORTNET_LIB_BLOCKPROGRAM_H

#include "RegisterOrder.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/Utils/MemRefUtils.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Operation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/RegionUtils.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <utility>

namespace mlir::sortnet::blockprogram {

namespace {

/// The bits of the register that holds a mask lane where the masks share the
/// vector registers: the narrowest key that a lowering compares with a mask of
/// its own.
constexpr unsigned maskLaneBits = 32;

/// The lanes of one mask register of AVX-512.
constexpr unsigned maskRegisterLanes = 64;

/// The bits of an `index` on the targets of the project, all of them 64-bit.
constexpr unsigned indexBits = 64;

/// `OpClass` groups the ops of a block by the class of machine instruction that
/// the lowering of the op produces. The search weighs a step by the cycles of
/// its class.
enum class OpClass {
  /// A min or a max of a vector: `arith.minsi`, `arith.maxsi`, and the
  /// matching ops of the other element kinds.
  MinMax,
  /// A lane-wise pick of one of two vectors: `arith.select`.
  Select,
  /// A move of lanes across the register: `vector.shuffle`.
  Shuffle,
  /// A compare whose result is a mask: `arith.cmpi` or `arith.cmpf`.
  Compare,
  /// A move that brings a register of the array out of memory.
  Load,
  /// A move that writes a register of the array to memory.
  Store,
  /// A value that the code materialises out of nothing: `arith.constant`.
  Constant,
  /// An op of none of the classes above: a bitcast, a broadcast, a slice at a
  /// register boundary, an index calculation, or the terminator.
  Other,
};

/// `latencyOf` returns the cycles from the issue of an instruction of `opClass`
/// to the earliest cycle at which an instruction that reads the result issues.
/// The numbers are the latencies of the scheduling models of LLVM 23.1.7 for
/// the two CPUs that the project models, read out of `llvm-mca
/// --instruction-tables` with `-mcpu=cortex-x925` for the Arm feature sets and
/// `-mcpu=sapphirerapids` for the AVX-512 feature sets. Where the two models
/// differ, the row holds the larger number, so the search never understates a
/// wait. The modelled numbers follow each row, Arm first:
///
/// - min, max: 2 for `umin` and `umax`; 1 for `vpminud`, and 4 for `vminps`.
/// - select: 2 for `bsl`; 1 for `vpblendmd`.
/// - shuffle: 2 for `tbl` and `zip1`; 3 for `vpermt2d`.
/// - compare: 2 for `cmhi`; 1 for `vpcmpeqd`.
/// - load: 6 for `ldr q`; 8 for `vmovdqu64` of a whole register.
/// - store: 2 for `str q`; 12 for `vmovdqu64`, which is the wait of the next
///   read of the place written, the store-to-load forwarding of the model.
/// - constant: 2 for `movi`; 1 for `vmovaps`.
/// - other: 2 for a vector `orr`; 1 for `vpandd` and for a scalar `add`.
[[nodiscard]] constexpr unsigned latencyOf(OpClass opClass) {
  switch (opClass) {
  case OpClass::MinMax:
    return 2;
  case OpClass::Select:
    return 2;
  case OpClass::Shuffle:
    return 3;
  case OpClass::Compare:
    return 2;
  case OpClass::Load:
    return 8;
  case OpClass::Store:
    return 12;
  case OpClass::Constant:
    return 2;
  case OpClass::Other:
    return 2;
  }
  llvm_unreachable("an op class names no latency");
}

/// `classOf` returns the class of machine instruction that `op` produces.
[[nodiscard]] OpClass classOf(Operation *op) {
  if (isa<arith::MinSIOp, arith::MaxSIOp, arith::MinUIOp, arith::MaxUIOp,
          arith::MinNumFOp, arith::MaxNumFOp, arith::MinimumFOp,
          arith::MaximumFOp>(op)) {
    return OpClass::MinMax;
  }
  if (isa<arith::SelectOp>(op)) {
    return OpClass::Select;
  }
  if (isa<vector::ShuffleOp>(op)) {
    return OpClass::Shuffle;
  }
  if (isa<arith::CmpIOp, arith::CmpFOp>(op)) {
    return OpClass::Compare;
  }
  if (isa<arith::ConstantOp, arith::ConstantIndexOp>(op)) {
    return OpClass::Constant;
  }
  if (auto effects = dyn_cast<MemoryEffectOpInterface>(op)) {
    if (effects.onlyHasEffect<MemoryEffects::Read>()) {
      return OpClass::Load;
    }
    if (!isMemoryEffectFree(op) && op->getNumResults() == 0) {
      return OpClass::Store;
    }
  }
  return OpClass::Other;
}

} // namespace

/// `BlockProgram` is the program of RegisterOrder.h for one block, beside the
/// ops of the steps.
struct BlockProgram {
  registerorder::Program program;
  SmallVector<Operation *> ops;
};

/// `ProgramBuilder` reads one block into a `BlockProgram`.
class ProgramBuilder {
public:
  ProgramBuilder(unsigned registerBits, bool maskRegisters)
      : registerBits(registerBits), maskRegisters(maskRegisters) {}

  [[nodiscard]] BlockProgram build(Block &block) {
    BlockProgram result;
    for (Operation &op : block.without_terminator()) {
      stepOf[&op] = result.ops.size();
      result.ops.push_back(&op);
    }
    for (Operation *op : result.ops) {
      result.program.steps.push_back(stepFor(op, result.program));
    }
    orderMemory(result);
    // A value that an op outside the block reads, or the terminator, stays
    // alive to the end of the block.
    for (Operation *op : result.ops) {
      for (Value value : op->getResults()) {
        if (llvm::any_of(value.getUsers(), [&](Operation *user) {
              return !stepOf.contains(block.findAncestorOpInBlock(*user));
            })) {
          result.program.liveOut.push_back(idOf(value, result.program));
        }
      }
    }
    return result;
  }

private:
  unsigned registerBits;
  bool maskRegisters;
  DenseMap<Operation *, unsigned> stepOf;
  DenseMap<Value, unsigned> ids;
  /// The values that the code computes again wherever the values are read.
  DenseSet<Value> rebuilt;

  /// `elementBits` returns the bits that one lane of `element` occupies in a
  /// register: 64 for an `index`, which the 64-bit targets lower to a 64-bit
  /// integer, and a whole register for an element of another kind, which
  /// overstates the registers of such a vector and never understates them.
  [[nodiscard]] unsigned elementBits(Type element) const {
    if (element.isIndex()) {
      return indexBits;
    }
    if (element.isIntOrFloat()) {
      return element.getIntOrFloatBitWidth();
    }
    return registerBits;
  }

  /// `infoOf` returns what the search needs to know of `value`.
  [[nodiscard]] registerorder::ValueInfo infoOf(Value value) const {
    auto vector = dyn_cast<VectorType>(value.getType());
    if (!vector || rebuilt.contains(value) || registerBits == 0) {
      return {};
    }
    const unsigned lanes = vector.getNumElements();
    if (vector.getElementType().isInteger(1)) {
      if (maskRegisters) {
        return {registerorder::RegisterClass::Mask,
                (lanes + maskRegisterLanes - 1) / maskRegisterLanes};
      }
      const unsigned perRegister = registerBits / maskLaneBits;
      return {registerorder::RegisterClass::Vector,
              (lanes + perRegister - 1) / perRegister};
    }
    const unsigned bits = lanes * elementBits(vector.getElementType());
    return {registerorder::RegisterClass::Vector,
            (bits + registerBits - 1) / registerBits};
  }

  /// `idOf` returns the number of `value` in `program`, and adds the value
  /// on first sight.
  [[nodiscard]] unsigned idOf(Value value, registerorder::Program &program) {
    auto [found, added] = ids.try_emplace(value, program.values.size());
    if (added) {
      program.values.push_back(infoOf(value));
    }
    return found->second;
  }

  /// `readsOf` returns the values `op` reads: the operands, and the values
  /// from outside that the regions of `op` read.
  [[nodiscard]] static SmallVector<Value> readsOf(Operation *op) {
    SmallVector<Value> reads(op->getOperands());
    llvm::SetVector<Value> above;
    for (Region &region : op->getRegions()) {
      getUsedValuesDefinedAbove(region, above);
    }
    reads.append(above.begin(), above.end());
    return reads;
  }

  /// `stepFor` builds the step of `op`, and decides where the search puts
  /// the step.
  registerorder::Step stepFor(Operation *op, registerorder::Program &program) {
    registerorder::Step step;
    step.latency = latencyOf(classOf(op));
    const SmallVector<Value> reads = readsOf(op);
    const bool pure = isMemoryEffectFree(op) && op->getNumRegions() == 0;
    const bool freeInputs = llvm::all_of(
        reads, [&](Value value) { return infoOf(value).weight == 0; });
    if (pure && freeInputs) {
      // A value computed from free values alone costs no register in the
      // model, because the code computes the value where it is read: a
      // constant, a broadcast of a scalar, or a mask from those two.
      for (Value value : op->getResults()) {
        rebuilt.insert(value);
      }
      step.placement = registerorder::Placement::Late;
    } else if (auto effects = dyn_cast<MemoryEffectOpInterface>(op)) {
      if (effects.onlyHasEffect<MemoryEffects::Read>()) {
        step.placement = registerorder::Placement::Late;
      } else if (op->getNumResults() == 0) {
        step.placement = registerorder::Placement::Early;
      }
    }
    for (Value value : reads) {
      step.reads.push_back(idOf(value, program));
    }
    for (Value value : op->getResults()) {
      step.writes.push_back(idOf(value, program));
    }
    return step;
  }

  /// `Span` is the places of an array that one load or store moves: from
  /// `first` up to, not including, `end`. A move whose places the pass cannot
  /// read covers the whole array.
  struct Span {
    int64_t first = 0;
    int64_t end = std::numeric_limits<int64_t>::max();

    [[nodiscard]] bool overlaps(const Span &other) const {
      return first < other.end && other.first < end;
    }
  };

  /// `spanOf` returns the places of its array that `op` moves: a move of one
  /// vector of a fixed width at an index the code fixes. Every other move
  /// covers the whole array.
  [[nodiscard]] static Span spanOf(Operation *op) {
    Value index;
    VectorType moved;
    if (auto read = dyn_cast<vector::TransferReadOp>(op)) {
      if (read.getIndices().size() == 1) {
        index = read.getIndices().front();
      }
      moved = read.getVectorType();
    } else if (auto write = dyn_cast<vector::TransferWriteOp>(op)) {
      if (write.getIndices().size() == 1) {
        index = write.getIndices().front();
      }
      moved = write.getVectorType();
    } else if (auto load = dyn_cast<vector::LoadOp>(op)) {
      if (load.getIndices().size() == 1) {
        index = load.getIndices().front();
      }
      moved = load.getVectorType();
    } else if (auto store = dyn_cast<vector::StoreOp>(op)) {
      if (store.getIndices().size() == 1) {
        index = store.getIndices().front();
      }
      moved = store.getVectorType();
    }
    if (!index || !moved || moved.getRank() != 1 || moved.isScalable()) {
      return {};
    }
    std::optional<int64_t> first = getConstantIntValue(index);
    if (!first) {
      return {};
    }
    return {*first, *first + moved.getNumElements()};
  }

  /// `Move` is one load or store of an array: the step, the memref value that
  /// the op names, and the places.
  struct Move {
    unsigned step = 0;
    Value memref;
    Span span;

    /// `overlaps` tells whether the two moves of one array can touch one place.
    /// Two memref values can count the places of one array from different
    /// starts, so moves through two values always count as overlapping.
    [[nodiscard]] bool overlaps(const Move &other) const {
      return memref != other.memref || span.overlaps(other.span);
    }
  };

  /// `arrayOf` returns the memref value that `memref` is a view of, through any
  /// number of casts and subviews, or `memref` for a value that is no view.
  [[nodiscard]] static Value arrayOf(Value memref) {
    auto view = dyn_cast<MemrefValue>(memref);
    return view ? Value(memref::skipViewLikeOps(view)) : memref;
  }

  /// `orderMemory` adds the waits that keep the meaning of the loads and
  /// stores: a store waits for every earlier load and store of its array whose
  /// places overlap its own, a load waits for every earlier store of its array
  /// whose places overlap its own, and an op whose effects the pass cannot read
  /// keeps the place of the op among every load and store. An op that frees a
  /// memref value waits as a store of the whole array through the memref value
  /// does.
  void orderMemory(BlockProgram &result) {
    // The moves so far that read or write each array, and the steps of effects
    // the pass cannot read.
    DenseMap<Value, SmallVector<Move>> readers;
    DenseMap<Value, SmallVector<Move>> writers;
    SmallVector<unsigned> unknown;
    SmallVector<unsigned> touching;
    auto waitFor = [](registerorder::Step &step, ArrayRef<Move> earlier,
                      const Move &move) {
      for (const Move &other : earlier) {
        if (other.overlaps(move)) {
          step.after.push_back(other.step);
        }
      }
    };
    for (auto [index, op] : llvm::enumerate(result.ops)) {
      registerorder::Step &step = result.program.steps[index];
      if (isMemoryEffectFree(op) && op->getNumRegions() == 0) {
        continue;
      }
      auto interface = dyn_cast<MemoryEffectOpInterface>(op);
      SmallVector<MemoryEffects::EffectInstance> effects;
      if (interface) {
        interface.getEffects(effects);
      }
      const bool known =
          interface && op->getNumRegions() == 0 &&
          llvm::all_of(effects, [](const MemoryEffects::EffectInstance &e) {
            return e.getValue() != nullptr;
          });
      if (!known) {
        step.after.append(touching.begin(), touching.end());
        step.after.append(unknown.begin(), unknown.end());
        unknown.push_back(index);
        touching.push_back(index);
        continue;
      }
      step.after.append(unknown.begin(), unknown.end());
      const Span span = spanOf(op);
      // An effect that is no read counts as a store: a write, and also the
      // release of an array, which must stay behind every move of the array.
      for (const MemoryEffects::EffectInstance &effect : effects) {
        const Move move{static_cast<unsigned>(index), effect.getValue(), span};
        const Value array = arrayOf(move.memref);
        if (!isa<MemoryEffects::Read>(effect.getEffect())) {
          waitFor(step, readers[array], move);
        }
        waitFor(step, writers[array], move);
      }
      for (const MemoryEffects::EffectInstance &effect : effects) {
        const Move move{static_cast<unsigned>(index), effect.getValue(), span};
        const bool reads = isa<MemoryEffects::Read>(effect.getEffect());
        (reads ? readers : writers)[arrayOf(move.memref)].push_back(move);
      }
      touching.push_back(index);
    }
  }
};

} // namespace mlir::sortnet::blockprogram

#endif // SORTNET_LIB_BLOCKPROGRAM_H
