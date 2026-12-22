//===- SortnetToGpuPass.cpp - The pass --sortnet-to-gpu ----------*- C++
//-*-===//
//
// The pass of Passes.td for the GPU target. `SortnetToGpu` finds the single
// `sortnet.apply` a module lowers, checks that the op is a case design decision
// D11 picked for the GPU lowering, and writes the kernel in the place of the
// function that held the apply. Every rule of the cases is a check below, with
// the message that names what the rule breaks. `gpuKernel` builds the ops, and
// `gpuKernel` shares the layer expansion with the CPU paths.
//
//===----------------------------------------------------------------------===//

#include "sortnet/Passes.h"

#include "Facets.h"
#include "GpuKernelLowering.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/SymbolTable.h"

namespace mlir::sortnet {
#define GEN_PASS_DEF_SORTNETTOGPU
#include "sortnet/Passes.h.inc"
} // namespace mlir::sortnet

namespace mlir::sortnet {

namespace {

/// `sizeOfTheCase` tells whether an array of `keys` keys is a size the GPU
/// lowering answers: 16, 32 and 64 keys, the three sizes whose winning mapping
/// the trials of `docs/research-cuda.md` timed (design decision D11, option B).
[[nodiscard]] bool sizeOfTheCase(int64_t keys) {
  return keys == 16 || keys == 32 || keys == 64;
}

/// The width of a key that the pass answers at every size, the width that the
/// pass answers at 64 keys alone, and the size at which the pass answers the
/// wide width. A warp shuffle carries a key of at least 32 bits, which is what
/// keeps a key of 16 or 8 bits out of the pass.
constexpr unsigned bitsOfTheCase = 32;
constexpr unsigned wideBitsOfTheCase = 64;
constexpr int64_t wideKeysOfTheCase = 64;

/// `arrayHolder` returns the top-level operation that holds `op`. The holder
/// has to be a named symbol, because the name of the holder becomes the name of
/// the kernel, and the pass erases the holder once the pass writes the kernel.
FailureOr<Operation *> arrayHolder(ApplyOp op) {
  Operation *holder = op;
  while (Operation *parent = holder->getParentOp()) {
    if (isa<ModuleOp>(parent)) {
      break;
    }
    holder = parent;
  }
  if (holder == op.getOperation() || !isa<SymbolOpInterface>(holder)) {
    return failure();
  }
  return holder;
}

/// `checkCase` returns the function that holds `op`, or the reason `op` is not
/// a case that the GPU lowering answers. The rules name what the kernel path
/// does not answer: a size above the sizes that mapping B won at, a key that a
/// warp shuffle cannot carry, a float key, a payload, and a selection. Both
/// orders and both signednesses of an integer key are cases, because the layer
/// plan and the two facets of `Facets.h` already answer the two choices. The op
/// verifier has already ruled out a vector that is not one-dimensional and a
/// network that names one side of a pair without keeping positions.
FailureOr<Operation *> checkCase(ApplyOp op) {
  facets::ElementKind key(op);
  const int64_t keys = facets::Array(op).width();
  if (!sizeOfTheCase(keys)) {
    return op.emitOpError(
        "lowers 16, 32 or 64 keys per array alone: above 64 keys the "
        "measurement hands the array to mapping C of design decision "
        "D11, which needs shared memory and a barrier");
  }
  if (key.isFloat()) {
    return op.emitOpError(
        "lowers integer keys alone: a float key sorts in the order of "
        "Rust's total_cmp, which asks for the bit mapping of design "
        "decision D3");
  }
  const unsigned bits = key.bits();
  if (bits != bitsOfTheCase && bits != wideBitsOfTheCase) {
    return op.emitOpError(
        "lowers keys of 32 or 64 bits alone: a warp shuffle carries no "
        "key of fewer than 32 bits, so a narrower key waits for a rule "
        "on how its neighbours share one shuffle");
  }
  if (bits == wideBitsOfTheCase && keys != wideKeysOfTheCase) {
    return op.emitOpError(
        "lowers 64-bit keys at 64 keys alone: it is the one 64-bit size "
        "the trials of docs/research-cuda.md timed");
  }
  if (op.getCarried()) {
    return op.emitOpError(
        "carries a payload: a layer that crosses the threads of an "
        "array would need a second shuffle to move it");
  }
  if (op.getNetwork().selects()) {
    return op.emitOpError(
        "lowers no selection network: leaving one position of a pair "
        "unwritten saves instructions in a register, not in a lane");
  }
  FailureOr<Operation *> holder = arrayHolder(op);
  if (failed(holder)) {
    return op.emitOpError("lowers an apply of a function of the module alone");
  }
  return holder;
}

struct SortnetToGpu
    : public mlir::sortnet::impl::SortnetToGpuBase<SortnetToGpu> {
  using SortnetToGpuBase::SortnetToGpuBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    SmallVector<ApplyOp> applies;
    module->walk([&](ApplyOp apply) { applies.push_back(apply); });
    if (applies.size() > 1) {
      // The message goes on the first apply, so a reader sees the extra apply
      // beside the apply that carries the message.
      applies.front()->emitError(
          "lowers one sortnet.apply alone; this module holds " +
          Twine(applies.size()) + " of them");
      return signalPassFailure();
    }
    if (applies.empty()) {
      return;
    }
    ApplyOp op = applies.front();
    FailureOr<Operation *> found = checkCase(op);
    if (failed(found)) {
      return signalPassFailure();
    }
    Operation *holder = *found;
    StringAttr kernel =
        holder->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName());
    // The kernel goes beside the function that held the apply, not inside the
    // function: the apply names what to sort, and the kernel is a symbol of the
    // module that a host launch calls.
    OpBuilder builder(module.getContext());
    builder.setInsertionPointToStart(&module->getRegion(0).front());
    auto gpuModule =
        gpu::GPUModuleOp::create(builder, op.getLoc(), "sortnet_gpu");
    gpuKernel::lowerKernel(builder, gpuModule, op, kernel.getValue());
    holder->erase();
  }
};

} // namespace

} // namespace mlir::sortnet
