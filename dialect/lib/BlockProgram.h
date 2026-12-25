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
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/MathExtras.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <utility>

namespace mlir::sortnet::blockprogram {

namespace {

/// The bits of the register that holds a mask lane where the masks share the
/// vector registers: the narrowest key that a lowering compares with a mask of
/// the key.
constexpr unsigned maskLaneBits = 32;

/// The lanes of one mask register of AVX-512.
constexpr unsigned maskRegisterLanes = 64;

/// The bits of an `index`: every target of the project is a 64-bit target.
constexpr unsigned indexBits = 64;

/// `latencyOf` returns the cycles from the issue of `op` to the earliest cycle
/// at which an instruction that reads the result issues. The numbers are the
/// latencies of the scheduling models of LLVM 23.1.7 for the two CPUs that the
/// project models, read out of `llvm-mca --instruction-tables` with
/// `-mcpu=cortex-x925` for the Arm feature sets and `-mcpu=sapphirerapids` for
/// the AVX-512 feature sets. Where the two models differ, the answer is the
/// larger number, so the search understates no wait. The exception is a float
/// minimum: a minimum gets the number of an integer minimum, because almost
/// every float sorts through integer keys (design decision D3). The modelled
/// numbers follow each kind of op, Arm first:
///
/// - load: 6 for `ldr q`; 8 for `vmovdqu64` of a whole register.
/// - store: 2 for `str q`; 12 for `vmovdqu64`, which is the wait of the next
///   read of the place written, the store-to-load forwarding of the model.
/// - shuffle: 2 for `tbl` and `zip1`; 3 for `vpermt2d`.
/// - min, max: 2 for `umin` and `umax`; 1 for `vpminud`, and 4 for `vminps`.
/// - select: 2 for `bsl`; 1 for `vpblendmd`.
/// - compare: 2 for `cmhi`; 1 for `vpcmpeqd`.
/// - constant: 2 for `movi`; 1 for `vmovaps`.
/// - other: 2 for a vector `orr`; 1 for `vpandd` and for a scalar `add`.
[[nodiscard]] unsigned latencyOf(Operation *op) {
  if (auto effects = dyn_cast<MemoryEffectOpInterface>(op)) {
    if (effects.onlyHasEffect<MemoryEffects::Read>()) {
      return 8;
    }
    if (!isMemoryEffectFree(op) && op->getNumResults() == 0) {
      return 12;
    }
  }
  return isa<vector::ShuffleOp>(op) ? 3 : 2;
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
  /// integer, and a whole register for an element of another kind, which can
  /// overstate the count of registers of such a vector and never understates
  /// the count.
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
    const bool isMask = vector.getElementType().isInteger(1);
    if (isMask && maskRegisters) {
      return {registerorder::RegisterClass::Mask,
              llvm::divideCeil(lanes, maskRegisterLanes)};
    }
    const unsigned bits =
        lanes * (isMask ? maskLaneBits : elementBits(vector.getElementType()));
    return {registerorder::RegisterClass::Vector,
            llvm::divideCeil(bits, registerBits)};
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
    step.latency = latencyOf(op);
    const SmallVector<Value> reads = readsOf(op);
    const bool pure = isMemoryEffectFree(op) && op->getNumRegions() == 0;
    const bool freeInputs = llvm::all_of(
        reads, [&](Value value) { return infoOf(value).weight == 0; });
    if (pure && freeInputs) {
      // A value computed from free values alone costs no register in the model,
      // because the code computes the value where the value is read: a
      // constant, a broadcast of a scalar, or a mask from a constant and a
      // broadcast.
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

  /// `spanOf` returns the places of the array that `op` moves: a move of one
  /// vector of a fixed width at an index the code fixes. Every other move
  /// covers the whole array.
  [[nodiscard]] static Span spanOf(Operation *op) {
    return llvm::TypeSwitch<Operation *, Span>(op)
        .Case<vector::TransferReadOp, vector::TransferWriteOp, vector::LoadOp,
              vector::StoreOp>([](auto move) -> Span {
          const VectorType moved = move.getVectorType();
          if (move.getIndices().size() != 1 || moved.getRank() != 1 ||
              moved.isScalable()) {
            return {};
          }
          const std::optional<int64_t> first =
              getConstantIntValue(move.getIndices().front());
          return first ? Span{*first, *first + moved.getNumElements()} : Span();
        })
        .Default(Span());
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
  /// stores: a store waits for every earlier load and store of the same array
  /// that cover a place of the store, a load waits for every earlier store of
  /// the same array that covers a place of the load, and an op whose effects
  /// the pass cannot read keeps the place of the op among every load and
  /// store. An op that frees a memref value waits as a store of the whole
  /// array through the memref value does.
  void orderMemory(BlockProgram &result) {
    // The moves so far that read or write each array, the steps of effects the
    // pass cannot read, and every step that touches memory.
    DenseMap<Value, SmallVector<Move>> readers;
    DenseMap<Value, SmallVector<Move>> writers;
    SmallVector<unsigned> unknown;
    SmallVector<unsigned> touching;
    auto waitFor = [](registerorder::Step &step, ArrayRef<Move> earlier,
                      const Move &move) {
      for (const Move &other : earlier) {
        if (other.step != move.step && other.overlaps(move)) {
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
      llvm::append_range(step.after, known ? unknown : touching);
      touching.push_back(index);
      if (!known) {
        unknown.push_back(index);
        continue;
      }
      const Span span = spanOf(op);
      // An effect that is no read counts as a store: a write, and also the
      // release of an array, which must stay behind every move of the array.
      for (const MemoryEffects::EffectInstance &effect : effects) {
        const Move move{static_cast<unsigned>(index), effect.getValue(), span};
        const Value array = arrayOf(move.memref);
        const bool reads = isa<MemoryEffects::Read>(effect.getEffect());
        if (!reads) {
          waitFor(step, readers[array], move);
        }
        waitFor(step, writers[array], move);
        (reads ? readers : writers)[array].push_back(move);
      }
    }
  }
};

} // namespace mlir::sortnet::blockprogram

#endif // SORTNET_LIB_BLOCKPROGRAM_H
