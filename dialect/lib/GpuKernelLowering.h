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
// how many threads share an array. `lowerKernel` keeps no lane table of the
// tracked path, chooses no block size, names no launch, and lowers nothing but
// the case the pass accepted.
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

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>

namespace mlir::sortnet::gpuKernel {

namespace {

/// The keys one thread holds. Sixteen registers per thread is the widest
/// register file that won the measurement of `docs/research-cuda.md`, and the
/// sixteen-register file won at 32 and at 64 keys.
constexpr int64_t widestThread = 16;

/// `keysPerThreadOf` returns how many keys one thread holds for an array of
/// `keys` keys: the widest thread count the measurement won with, or half the
/// array where the array is too small to fill a widest thread. An array of 16
/// keys is the case of half the array.
[[nodiscard]] constexpr int64_t keysPerThreadOf(int64_t keys) {
  return std::min(keys / 2, widestThread);
}

/// The threads of one warp, which is the widest a shuffle may reach.
constexpr int64_t warpThreads = 32;

/// `threadsFitTheWarp` tells whether the threads of one array of `keys` keys
/// are a power of two that divides the warp. The lane number of a thread is the
/// low bits of the thread number, and the shuffle that exchanges a pair across
/// threads xors lane numbers, so the layout needs both facts.
[[nodiscard]] constexpr bool threadsFitTheWarp(int64_t keys) {
  int64_t threads = keys / keysPerThreadOf(keys);
  return llvm::isPowerOf2_64(threads) && warpThreads % threads == 0;
}
static_assert(llvm::isPowerOf2_64(warpThreads), "a warp is a power of two");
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
        network(op.getNetwork()), keysPerArray(facets::Array(op).width()),
        keysPerThread(keysPerThreadOf(keysPerArray)),
        threadsPerArray(keysPerArray / keysPerThread),
        laneBitCount(llvm::Log2_64(threadsPerArray)) {}

  /// `build` writes the body into the entry block of the kernel. The caller
  /// made the block with two arguments: the keys of the whole batch and the
  /// number of arrays in the batch.
  void build(Block &body) {
    // The builder arrives pointing at the module, where the pass wrote the
    // kernel.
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
    // The bits of the lane say which thread of the array a thread is, which is
    // what tells the two ends of a compare apart at the end of a layer.
    laneBits.resize(laneBitCount);
    for (int64_t bit : llvm::seq<int64_t>(0, laneBitCount)) {
      laneBits[bit] = buildLaneBit(bit);
    }
    Value array =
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
  /// The builder the ops go to.
  OpBuilder &builder;
  Location loc;
  facets::ElementKind keyKind;
  facets::Direction direction;
  NetworkAttr network;
  /// The batch the kernel sorts, in place.
  Value keysMem;
  /// The lane of a thread within the array of the thread, of the layout that
  /// `threadOf` and `laneOf` read.
  Value lane;
  /// The shape of the array: the count of keys, the keys of one thread, the
  /// threads of one array, and how many bits of the thread number tell the
  /// threads apart.
  int64_t keysPerArray;
  int64_t keysPerThread;
  int64_t threadsPerArray;
  int64_t laneBitCount;
  /// One predicate per lane bit, true in the threads whose lane has that bit
  /// set.
  SmallVector<Value> laneBits;

  /// `buildLaneBit` writes the predicate that is true in the threads whose lane
  /// number has bit `bit` set. Bit 0 splits the array into the odd and the even
  /// positions of a compare, the split a layer ends on more often than any
  /// other split. The test asks for a single bit rather than for a non-zero
  /// lane, because a thread of an array of more than two threads has a lane
  /// number with several bits, and one compare ends on a single bit of the
  /// number.
  [[nodiscard]] Value buildLaneBit(int64_t bit) {
    Value tested =
        arith::AndIOp::create(builder, name("lane_bit"), lane,
                              counted(int64_t{1} << bit, "lane_bit_mask"));
    return arith::CmpIOp::create(
        builder, name(bit == 0 ? "is_upper" : "in_upper_half"),
        arith::CmpIPredicate::ne, tested, constant(0, "zero"));
  }

  /// `laneBit` returns the predicate that is true in the threads whose lane
  /// number has bit `bit` set.
  [[nodiscard]] Value laneBit(int64_t bit) const { return laneBits[bit]; }

  /// `threadOf` returns the thread of the array that holds position `position`.
  /// Position `r * threadsPerArray + lane` of the array is register `r` of
  /// thread `lane`, the layout of the matrix construction of design decision
  /// D1.
  [[nodiscard]] int64_t threadOf(int64_t position) const {
    return position / threadsPerArray;
  }

  /// `laneOf` returns the lane of the array that holds position `position`, the
  /// other half of the layout of `threadOf`.
  [[nodiscard]] int64_t laneOf(int64_t position) const {
    return position % threadsPerArray;
  }

  /// `pickLane` returns the value of `table` at the lane number of the thread.
  /// `table` holds one entry per thread of the array, and `base` and `bit` are
  /// the range of entries a call answers: the whole table at first, then half
  /// of the range per lane bit. A range whose entries agree needs no select,
  /// which is the common case: the warp runs one layer at a time for every
  /// array, so a layer reaches an equal lane number of each array.
  [[nodiscard]] Value pickLane(ArrayRef<Value> table, int64_t base, int64_t bit,
                               Location at) {
    if (bit < 0) {
      return table[base];
    }
    if (llvm::all_of(table.slice(base, int64_t{1} << (bit + 1)),
                     [&](Value held) { return held == table[base]; })) {
      return table[base];
    }
    const Value below = pickLane(table, base, bit - 1, at);
    const Value above =
        pickLane(table, base + (int64_t{1} << bit), bit - 1, at);
    return arith::SelectOp::create(builder, at, laneBit(bit), above, below);
  }
  /// The constants the layers share. `constant` builds each value once, under
  /// the name of the role of the value.
  SmallVector<std::pair<std::pair<int64_t, StringRef>, Value>> constants;
  /// The minimum and the maximum already built for two keys, so that the two
  /// threads of one array pay one instruction pair for a compare rather than
  /// two.
  SmallVector<std::pair<std::pair<Value, Value>, Value>> mins;
  SmallVector<std::pair<std::pair<Value, Value>, Value>> maxes;

  /// `sort` loads the keys of the array of the thread, walks the layers of the
  /// network, and stores the keys back where the keys came from.
  void sort(Value array) {
    const Value base = arith::MulIOp::create(
        builder, name("base"), array, constant(keysPerArray, "keys_per_array"));
    const Value start =
        arith::AddIOp::create(builder, name("start"), base, lane);
    SmallVector<Value> registers(keysPerThread);
    SmallVector<Value> positions(keysPerThread);
    for (int64_t r : llvm::seq<int64_t>(0, keysPerThread)) {
      // Position `r * threadsPerArray + lane` of the array is register `r` of
      // the thread.
      Value offset =
          r == 0 ? start
                 : arith::AddIOp::create(builder, loc, start,
                                         counted(threadsPerArray * r, "step"));
      positions[r] = arith::IndexCastOp::create(builder, loc,
                                                builder.getIndexType(), offset);
      registers[r] =
          memref::LoadOp::create(builder, valueName(r), keysMem, positions[r]);
    }
    for (size_t index : llvm::seq<size_t>(0, network.getLayerCount())) {
      lowerLayer(index, registers);
    }
    for (int64_t r : llvm::seq<int64_t>(0, keysPerThread)) {
      memref::StoreOp::create(builder, loc, registers[r], keysMem,
                              positions[r]);
    }
  }

  /// `lowerLayer` writes one layer of the network. Every register ends the
  /// layer with the value the network asks of the register, and no op writes a
  /// register that the layer leaves alone.
  ///
  /// The lane pick of a register follows the last compare that writes the
  /// register rather than the end of the layer, because the keys that the
  /// compare spent die there. The widest layer of a 64-key array of 64-bit keys
  /// then holds the keys of the thread once instead of twice over: 64 registers
  /// per thread and four blocks of 256 threads on one streaming multiprocessor,
  /// where the picks at the end of the layer cost 131 and one.
  void lowerLayer(size_t index, SmallVectorImpl<Value> &registers) {
    planner::WholeLayerPlan plan =
        planner::planWholeLayer(network.getLayer(index), keysPerArray,
                                direction, maskpolicy::MaskPolicy::plain());
    // What each thread of the array ends the layer with, per register. A thread
    // that the layer leaves alone keeps the value already in the register.
    SmallVector<SmallVector<Value>> next(
        threadsPerArray,
        SmallVector<Value>(registers.begin(), registers.end()));
    // The compares of the layer that still have to write each register. The
    // pairs of a layer are disjoint, so one compare writes a register once per
    // thread of the array, and a register whose count reached zero holds no key
    // that the layer reads again.
    SmallVector<int64_t> pending(keysPerThread, 0);
    for (int64_t lo : llvm::seq<int64_t>(0, keysPerArray)) {
      if (int64_t hi = plan.partner[lo]; hi > lo) {
        pending[threadOf(lo)] += 1;
        pending[threadOf(hi)] += 1;
      }
    }
    for (int64_t lo : llvm::seq<int64_t>(0, keysPerArray)) {
      int64_t hi = plan.partner[lo];
      if (hi <= lo) {
        continue;
      }
      int64_t lowRegister = threadOf(lo);
      int64_t highRegister = threadOf(hi);
      const Value lowKey = registers[lowRegister];
      const Value highKey = registers[highRegister];
      const bool crosses = laneOf(lo) != laneOf(hi);
      // The thread that writes a position is the thread that holds the
      // position, which is also the thread that lacks the other key of the
      // pair. So each of the two threads of a crossing pair sends the key of
      // the position the thread holds, and reads the key that the partner
      // thread sent.
      const Value fetched =
          crosses ? exchange(index, lo, hi, registers) : Value();
      for (int64_t position : {lo, hi}) {
        // The two keys of the pair, as the thread that writes one end of the
        // pair sees the two keys. An inside compare asks every thread of the
        // array for identical keys in an identical order, so one minimum and
        // one maximum serve every thread. A compare that crosses asks each
        // thread for the key of the thread and the key the shuffle brought,
        // which is why the code writes the two ends in the thread that holds
        // the end.
        const Value own = registers[threadOf(position)];
        const Value first = crosses ? own : lowKey;
        const Value second = crosses ? fetched : highKey;
        const bool keepsMinimum = plan.selectMask[position] != plan.selectsMax;
        const Value chosen = keepsMinimum ? minOf(index, lo, first, second)
                                          : maxOf(index, lo, first, second);
        next[laneOf(position)][threadOf(position)] = chosen;
      }
      // The two registers of the pair are whole again as soon as no compare of
      // the layer has to write the two registers, which is the earliest point
      // that the value of a register is known. A pair of two positions inside
      // one register spends the count of the register twice.
      if (lowRegister == highRegister) {
        pending[lowRegister] -= 2;
        if (pending[lowRegister] == 0) {
          pickRegister(index, lowRegister, next, registers);
        }
      } else {
        if (--pending[lowRegister] == 0) {
          pickRegister(index, lowRegister, next, registers);
        }
        if (--pending[highRegister] == 0) {
          pickRegister(index, highRegister, next, registers);
        }
      }
    }
  }

  /// `pickRegister` writes the lane pick of one register whose compares all
  /// stand: the threads of the array end the layer with different values for
  /// the register, so the lane number of the thread picks which value the
  /// register takes. Every thread runs every op of the layer, including the ops
  /// of the other arrays of the warp.
  void pickRegister(size_t index, int64_t reg,
                    const SmallVectorImpl<SmallVector<Value>> &next,
                    SmallVectorImpl<Value> &registers) {
    SmallVector<Value> table(threadsPerArray);
    for (int64_t thread : llvm::seq<int64_t>(0, threadsPerArray)) {
      table[thread] = next[thread][reg];
    }
    registers[reg] = pickLane(table, /*base=*/0, laneBitCount - 1,
                              layerName(index, reg, ""));
  }

  /// `exchange` returns the key that a thread needs from the partner thread of
  /// the array, for one compare whose two positions sit in two different
  /// threads. Every thread of the warp runs one shuffle: each of the two
  /// threads that hold the pair sends the key the partner lacks and reads the
  /// key the partner sent, and a thread that holds neither position sends a key
  /// nobody reads. No key ever leaves a register.
  [[nodiscard]] Value exchange(size_t index, int64_t lo, int64_t hi,
                               ArrayRef<Value> registers) {
    const int64_t lowRegister = threadOf(lo);
    // A thread that holds neither position of the pair may send anything, so
    // such a thread sends the key of the lower position, which one of the two
    // threads of the pair needs anyway.
    SmallVector<Value> send(threadsPerArray, registers[lowRegister]);
    send[laneOf(hi)] = registers[threadOf(hi)];
    const Value payload = pickLane(send, /*base=*/0, laneBitCount - 1,
                                   layerName(index, lowRegister, "_send"));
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
    auto shuffle = gpu::ShuffleOp::create(
        builder, layerName(index, lowRegister, "_partner"), payload, laneXor,
        warpWidth, gpu::ShuffleMode::XOR);
    return shuffle.getResult(0);
  }

  [[nodiscard]] Value minOf(size_t index, int64_t pair, Value a, Value b) {
    return buildOf(mins, index, pair, a, b, /*minimum=*/true);
  }

  [[nodiscard]] Value maxOf(size_t index, int64_t pair, Value a, Value b) {
    return buildOf(maxes, index, pair, a, b, /*minimum=*/false);
  }

  /// `buildOf` returns the minimum or the maximum of two keys, and builds one
  /// value per pair of keys: the threads of an array ask for the two ends of
  /// one compare from one pair of keys.
  Value
  buildOf(SmallVectorImpl<std::pair<std::pair<Value, Value>, Value>> &built,
          size_t index, int64_t pair, Value a, Value b, bool minimum) {
    const auto found = llvm::find_if(built, [&](const auto &held) {
      return held.first.first == a && held.first.second == b;
    });
    if (found != built.end()) {
      return found->second;
    }
    Location at = layerName(index, threadOf(pair), minimum ? "_min" : "_max");
    const Value value = minimum ? keyKind.minimum(builder, at, a, b)
                                : keyKind.maximum(builder, at, a, b);
    built.push_back({{a, b}, value});
    return value;
  }

  /// `constant` returns an `i32` constant, built once under the name of the
  /// role: the width of a warp and the width of an array are both 32 and mean
  /// different things, so a reader of the kernel must see which constant is
  /// which.
  [[nodiscard]] Value constant(int64_t value, StringRef name) {
    const auto found = llvm::find_if(constants, [&](const auto &held) {
      return held.first.first == value && held.first.second == name;
    });
    if (found != constants.end()) {
      return found->second;
    }
    const Value made = arith::ConstantOp::create(
        builder, this->name(name), builder.getI32IntegerAttr(value));
    constants.push_back({{value, name}, made});
    return made;
  }

  /// `counted` returns an `i32` constant of one role, named with the value of
  /// the role: the threads of an array, the step between two registers of the
  /// array and the xor of a shuffle all follow from the size of the array, so a
  /// reader must see which constant is which.
  [[nodiscard]] Value counted(int64_t value, StringRef role) {
    return constant(value,
                    builder.getStringAttr(llvm::formatv("{0}_{1}", role, value))
                        .getValue());
  }

  Value indexTo32(Value index) {
    return arith::IndexCastOp::create(builder, loc, builder.getI32Type(),
                                      index);
  }

  /// `layerName` gives a value the name that the CPU lowering would give the
  /// matching step, with the layer and the register inside the name, such as
  /// `layer7_r3_min`.
  [[nodiscard]] Location layerName(size_t index, int64_t reg,
                                   StringRef suffix) {
    return NameLoc::get(builder.getStringAttr("layer" + Twine(index + 1) +
                                              "_r" + Twine(reg) + suffix),
                        loc);
  }

  /// `valueName` names the key a thread loads into one register, such as
  /// `key_r3`.
  [[nodiscard]] Location valueName(int64_t reg) {
    return NameLoc::get(builder.getStringAttr("key_r" + Twine(reg)), loc);
  }

  /// `name` names a value of the prologue, such as `lane` or `array`.
  [[nodiscard]] Location name(StringRef name) {
    return NameLoc::get(builder.getStringAttr(name), loc);
  }
};

} // namespace

/// `lowerKernel` builds the kernel of `op` into `module`, named `name`. The
/// kernel sorts every array of one batch in place. Thread `t` of the grid takes
/// array `t / n` and lane `t % n`, where `n` is the number of threads per
/// array: 2 for 16 and 32 keys, 4 for 64 keys. The caller launches `n` threads
/// per array. The caller has checked that `op` is a case the GPU lowering
/// answers.
inline void lowerKernel(OpBuilder &builder, gpu::GPUModuleOp module, ApplyOp op,
                        StringRef name) {
  const Location loc = op.getLoc();
  const Type keyType =
      cast<VectorType>(op.getInput().getType()).getElementType();
  const auto keys = MemRefType::get({ShapedType::kDynamic}, keyType);
  const auto type = builder.getFunctionType({keys, builder.getI32Type()}, {});
  builder.setInsertionPointToStart(module.getBody());
  auto kernel = gpu::GPUFuncOp::create(builder, loc, name, type);
  kernel.setKernel(true);
  KernelBuilder(builder, op).build(kernel.getBody().front());
}

} // namespace mlir::sortnet::gpuKernel

#endif // SORTNET_LIB_GPUKERNELLOWERING_H
