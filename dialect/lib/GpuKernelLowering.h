//===- GpuKernelLowering.h - Lower a network as one GPU kernel -*- C++ -*-===//
//
// `lowerKernel` is the entry of the GPU lowering. The pass hands one apply to
// `lowerKernel`, and `lowerKernel` returns the kernel that sorts many arrays in
// one launch. Several threads of a warp hold one array, each in the registers
// of the thread, and the rest of the warp holds the other arrays of the launch
// (design decision D11, option B, and docs/gpu-lowering.md). The module reads
// the layer plan of the whole-vector CPU path, `planner::planWholeLayer`, and
// builds scalars where the CPU path builds vectors: one `gpu.shuffle xor`
// brings a partner key, and the lane number of the thread tells the two ends of
// a pair apart. The array size says how many keys one thread holds, which sets
// how many threads share an array. `lowerKernel` chooses no block size, names
// no launch, and lowers nothing but the case the pass accepted.
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_LIB_GPUKERNELLOWERING_H
#define SORTNET_LIB_GPUKERNELLOWERING_H

#include "Facets.h"
#include "MaskPolicy.h"
#include "Plan.h"

#include "sortnet/Sortnet.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <array>
#include <utility>

namespace mlir::sortnet::gpuKernel {

namespace {

/// The most keys one thread holds. Sixteen registers per thread is the widest
/// register file that won the measurement of `docs/research-cuda.md`, at 32 and
/// at 64 keys.
constexpr int64_t widestThread = 16;

/// The threads of one warp, which is the widest a shuffle may reach.
constexpr int64_t warpThreads = 32;

/// `threadsOf` returns how many threads hold an array of `keys` keys: at least
/// two, and as many as leave no thread with more than `widestThread` keys.
[[nodiscard]] constexpr int64_t threadsOf(int64_t keys) {
  return keys / std::min(keys / 2, widestThread);
}

/// `threadsFitTheWarp` tells whether the threads of one array of `keys` keys
/// are a power of two that divides the warp. The lane number of a thread is the
/// low bits of the thread number, and the shuffle that exchanges a pair across
/// threads xors lane numbers, so the layout needs both facts.
[[nodiscard]] constexpr bool threadsFitTheWarp(int64_t keys) {
  return llvm::isPowerOf2_64(threadsOf(keys)) &&
         warpThreads % threadsOf(keys) == 0;
}
static_assert(threadsFitTheWarp(16) && threadsFitTheWarp(32) &&
                  threadsFitTheWarp(64),
              "every array size of the pass maps to a power of two of threads");

/// `KernelBuilder` writes the body of the kernel of one apply: the index math,
/// the loads of the keys of the thread, every layer of the network, and the
/// stores. The pass has checked that the apply is a case the GPU lowering
/// answers.
class KernelBuilder {
public:
  KernelBuilder(OpBuilder &builder, ApplyOp op)
      : builder(builder), loc(op.getLoc()), keyKind(op), direction(op),
        network(op.getNetwork()), keysPerArray(facets::width(op)),
        threadsPerArray(threadsOf(keysPerArray)),
        keysPerThread(keysPerArray / threadsPerArray) {}

  /// `build` writes the body into the entry block of the kernel. The caller
  /// made the block with two arguments: the keys of the whole batch and the
  /// number of arrays in the batch.
  void build(Block &body) {
    builder.setInsertionPointToStart(&body);
    keysMem = body.getArgument(0);
    const Value arrays = body.getArgument(1);
    // C++ leaves the order in which a compiler evaluates the arguments of a
    // call. The code builds the two operations that the product reads here, so
    // the kernel prints the two operations in the order of the source.
    const Value blockDim =
        indexTo32(gpu::BlockDimOp::create(builder, loc, gpu::Dimension::x));
    const Value blockId =
        indexTo32(gpu::BlockIdOp::create(builder, loc, gpu::Dimension::x));
    const Value blockStart =
        arith::MulIOp::create(builder, name("block_start"), blockId, blockDim);
    const Value thread = arith::AddIOp::create(
        builder, name("thread"), blockStart,
        indexTo32(gpu::ThreadIdOp::create(builder, loc, gpu::Dimension::x)));
    // The threads of one array are neighbours in the warp, so the lane of a
    // thread is the low bits of the thread number, and the array of the thread
    // is the rest of the thread number.
    lane = arith::AndIOp::create(builder, name("lane"), thread,
                                 constant(threadsPerArray - 1, "lane_mask"));
    // The test asks for a single bit of the lane rather than for a non-zero
    // lane, because one compare ends on a single bit of the number.
    for (int64_t mask = 1; mask < threadsPerArray; mask *= 2) {
      const Value tested = arith::AndIOp::create(
          builder, name("lane_bit"), lane, counted(mask, "lane_bit_mask"));
      laneBits.push_back(arith::CmpIOp::create(
          builder, name(mask == 1 ? "is_upper" : "in_upper_half"),
          arith::CmpIPredicate::ne, tested, constant(0, "zero")));
    }
    const Value array =
        arith::DivUIOp::create(builder, name("array"), thread,
                               constant(threadsPerArray, "threads_per_array"));
    auto guard = scf::IfOp::create(
        builder, loc,
        arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::ult, array,
                              arrays),
        /*withElseRegion=*/false);
    // A launch whose last block starts past the last array leaves the threads
    // of the block with nothing to sort. Leaving early is safe because the
    // kernel holds no barrier.
    builder.setInsertionPointToStart(guard.thenBlock());
    sort(array);
    builder.setInsertionPointAfter(guard);
    gpu::ReturnOp::create(builder, loc, ValueRange{});
  }

private:
  OpBuilder &builder;
  Location loc;
  facets::ElementKind keyKind;
  facets::Direction direction;
  NetworkAttr network;
  /// The shape of the array. Position `r * threadsPerArray + lane` of the array
  /// is register `r` of thread `lane`, the layout of the matrix construction of
  /// design decision D1.
  int64_t keysPerArray;
  int64_t threadsPerArray;
  int64_t keysPerThread;
  /// The batch the kernel sorts, in place.
  Value keysMem;
  /// The number of a thread within the array of the thread.
  Value lane;
  /// One predicate per bit of the lane number, true in the threads whose lane
  /// has that bit set.
  SmallVector<Value> laneBits;
  /// The constants the layers share, each under the value and the name of the
  /// role. The width of a warp and the width of an array are both 32 and mean
  /// different things, so a reader of the kernel must see which constant is
  /// which.
  llvm::DenseMap<std::pair<int64_t, StringAttr>, Value> constants;
  /// The maximums (index 0) and the minimums (index 1) already built, each
  /// under the two keys: the threads of an array ask for the two ends of one
  /// compare from one pair of keys.
  std::array<llvm::DenseMap<std::pair<Value, Value>, Value>, 2> extremes;

  [[nodiscard]] int64_t registerOf(int64_t position) const {
    return position / threadsPerArray;
  }
  [[nodiscard]] int64_t laneOf(int64_t position) const {
    return position % threadsPerArray;
  }

  /// `pickLane` returns the value of `table` at the lane number of the thread,
  /// where `table` holds one entry per thread or one half of such a table per
  /// lane bit that a caller has already told apart. Entries that agree need no
  /// select, which is the common case: a layer often asks every thread for one
  /// value.
  [[nodiscard]] Value pickLane(ArrayRef<Value> table, Location at) {
    if (llvm::all_equal(table)) {
      return table[0];
    }
    const size_t half = table.size() / 2;
    const Value below = pickLane(table.take_front(half), at);
    const Value above = pickLane(table.drop_front(half), at);
    return arith::SelectOp::create(builder, at, laneBits[llvm::Log2_64(half)],
                                   above, below);
  }

  /// `sort` loads the keys of the array of the thread, walks the layers of the
  /// network, and stores the keys back where the keys came from.
  void sort(Value array) {
    const Value base = arith::MulIOp::create(
        builder, name("base"), array, constant(keysPerArray, "keys_per_array"));
    const Value start =
        arith::AddIOp::create(builder, name("start"), base, lane);
    SmallVector<Value> registers;
    SmallVector<Value> positions;
    for (int64_t r : llvm::seq<int64_t>(0, keysPerThread)) {
      Value offset = start;
      if (r != 0) {
        offset = arith::AddIOp::create(builder, loc, start,
                                       counted(threadsPerArray * r, "step"));
      }
      positions.push_back(arith::IndexCastOp::create(
          builder, loc, builder.getIndexType(), offset));
      registers.push_back(memref::LoadOp::create(
          builder, name("key_r" + Twine(r)), keysMem, positions[r]));
    }
    for (size_t index : llvm::seq<size_t>(0, network.getLayerCount())) {
      lowerLayer(index, registers);
    }
    for (auto [value, position] : llvm::zip_equal(registers, positions)) {
      memref::StoreOp::create(builder, loc, value, keysMem, position);
    }
  }

  /// `lowerLayer` writes one layer of the network into `registers`.
  ///
  /// The threads of the array end the layer with different values for one
  /// register, so the lane number of the thread picks the value. The pick of a
  /// register follows the last compare that writes the register rather than the
  /// end of the layer, because the keys that the compare spent die there. The
  /// widest layer of a 64-key array of 64-bit keys then holds the keys of the
  /// thread once instead of twice over: 64 registers per thread and four blocks
  /// of 256 threads on one streaming multiprocessor, where the picks at the end
  /// of the layer cost 131 and one.
  void lowerLayer(size_t index, SmallVectorImpl<Value> &registers) {
    // The policy of the run shares no mask, so no layer reads `written`.
    SmallVector<SmallVector<bool>> written;
    const planner::WholeLayerPlan plan =
        planner::planWholeLayer(network.getLayer(index), keysPerArray,
                                direction, maskpolicy::MaskPolicy(), written);
    // What each thread of the array ends the layer with, per register. A thread
    // that the layer leaves alone keeps the value already in the register.
    SmallVector<SmallVector<Value>> next;
    for (Value held : registers) {
      next.push_back(SmallVector<Value>(threadsPerArray, held));
    }
    // The positions of each register that the layer still has to write. A
    // register whose count reached zero holds no key that the layer reads
    // again.
    SmallVector<int64_t> pending(keysPerThread, 0);
    for (int64_t position : llvm::seq<int64_t>(0, keysPerArray)) {
      pending[registerOf(position)] += plan.partner[position] != position;
    }
    for (int64_t lo : llvm::seq<int64_t>(0, keysPerArray)) {
      const int64_t hi = plan.partner[lo];
      if (hi <= lo) {
        continue;
      }
      // The two keys of the pair, as the thread that writes one end of the pair
      // sees the two keys. An inside compare asks every thread of the array for
      // identical keys in an identical order, so one minimum and one maximum
      // serve every thread. A compare that crosses two threads asks each thread
      // for the key of the thread and the key the shuffle brought.
      const bool crosses = laneOf(lo) != laneOf(hi);
      const Value fetched =
          crosses ? exchange(index, lo, hi, registers) : Value();
      const Value lowKey = registers[registerOf(lo)];
      const Value highKey = registers[registerOf(hi)];
      for (int64_t position : {lo, hi}) {
        const Value own = registers[registerOf(position)];
        const bool keepsMinimum = plan.selectMask[position] != plan.selectsMax;
        next[registerOf(position)][laneOf(position)] = extreme(
            keepsMinimum, layerName(index, lo, keepsMinimum ? "_min" : "_max"),
            crosses ? own : lowKey, crosses ? fetched : highKey);
      }
      for (int64_t position : {lo, hi}) {
        const int64_t r = registerOf(position);
        if (--pending[r] == 0) {
          registers[r] = pickLane(next[r], layerName(index, position, ""));
        }
      }
    }
  }

  /// `exchange` returns the key that a thread needs from the partner thread of
  /// the array, for one compare whose two positions sit in two different
  /// threads. Every thread of the warp runs one shuffle: each of the two
  /// threads that hold the pair sends the key the partner lacks and reads the
  /// key the partner sent, and a thread that holds neither position sends a key
  /// nobody reads. No key ever leaves a register.
  [[nodiscard]] Value exchange(size_t index, int64_t lo, int64_t hi,
                               ArrayRef<Value> registers) {
    SmallVector<Value> send(threadsPerArray, registers[registerOf(lo)]);
    send[laneOf(hi)] = registers[registerOf(hi)];
    const Value payload = pickLane(send, layerName(index, lo, "_send"));
    // The two lanes of the pair are two equal numbers in every array of the
    // warp, so one xor reaches each partner from the other. The xor stays below
    // the number of threads of one array, so the xor never leaves the group of
    // threads that holds an array, and a thread outside the pair reads a key
    // that the thread then drops.
    // The order of the arguments of a call is the compiler's choice, so the
    // code builds the two constants that the shuffle names here, in the order
    // the kernel prints the two constants in.
    const Value warpWidth = constant(warpThreads, "warp_threads");
    const Value laneXor = counted(laneOf(lo) ^ laneOf(hi), "xor");
    return gpu::ShuffleOp::create(builder, layerName(index, lo, "_partner"),
                                  payload, laneXor, warpWidth,
                                  gpu::ShuffleMode::XOR)
        .getResult(0);
  }

  /// `extreme` returns the minimum or the maximum of two keys, built once.
  [[nodiscard]] Value extreme(bool minimum, Location at, Value a, Value b) {
    Value &value = extremes[minimum][{a, b}];
    if (!value) {
      value = minimum ? keyKind.minimum(builder, at, a, b)
                      : keyKind.maximum(builder, at, a, b);
    }
    return value;
  }

  /// `constant` returns an `i32` constant, built once under the name of the
  /// role.
  [[nodiscard]] Value constant(int64_t value, const Twine &role) {
    Value &made = constants[{value, builder.getStringAttr(role)}];
    if (!made) {
      made = arith::ConstantOp::create(builder, name(role),
                                       builder.getI32IntegerAttr(value));
    }
    return made;
  }

  /// `counted` returns the constant of a role that takes several values, named
  /// with the value: the bit of a lane, the step between two registers and the
  /// xor of a shuffle.
  [[nodiscard]] Value counted(int64_t value, StringRef role) {
    return constant(value, role + "_" + Twine(value));
  }

  Value indexTo32(Value index) {
    return arith::IndexCastOp::create(builder, loc, builder.getI32Type(),
                                      index);
  }

  /// `layerName` gives a value the name that the CPU lowering would give the
  /// matching step, with the layer and the register of `position` inside the
  /// name, such as `layer7_r3_min`.
  [[nodiscard]] Location layerName(size_t index, int64_t position,
                                   StringRef suffix) {
    return name("layer" + Twine(index + 1) + "_r" +
                Twine(registerOf(position)) + suffix);
  }

  [[nodiscard]] Location name(const Twine &name) {
    return NameLoc::get(builder.getStringAttr(name), loc);
  }
};

} // namespace

/// `lowerKernel` builds the kernel of `op` into `module`, named `name`. The
/// kernel sorts every array of one batch in place. Thread `t` of the grid takes
/// array `t / n` and lane `t % n`, where `n` is the number of threads per
/// array: 2 for 16 and 32 keys, 4 for 64 keys. The caller launches `n` threads
/// per array.
inline void lowerKernel(OpBuilder &builder, gpu::GPUModuleOp module, ApplyOp op,
                        StringRef name) {
  const auto keys = MemRefType::get({ShapedType::kDynamic},
                                    op.getInput().getType().getElementType());
  const auto type = builder.getFunctionType({keys, builder.getI32Type()}, {});
  builder.setInsertionPointToStart(module.getBody());
  auto kernel = gpu::GPUFuncOp::create(builder, op.getLoc(), name, type);
  kernel.setKernel(true);
  KernelBuilder(builder, op).build(kernel.getBody().front());
}

} // namespace mlir::sortnet::gpuKernel

#endif // SORTNET_LIB_GPUKERNELLOWERING_H
