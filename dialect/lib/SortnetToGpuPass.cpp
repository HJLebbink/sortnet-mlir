//===- SortnetToGpuPass.cpp - The pass --sortnet-to-gpu ----------*- C++
//-*-===//
//
// The pass of Passes.td for the GPU target. `SortnetToGpu` finds the single
// `sortnet.apply` a module lowers, checks that the op is a case design decision
// D11 picked for the GPU lowering, and writes the kernel in the place of the
// function that held the apply. Every rule of the cases is a check below, with
// the message that names what the rule breaks.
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
#include "mlir/Interfaces/FunctionInterfaces.h"

namespace mlir::sortnet {
#define GEN_PASS_DEF_SORTNETTOGPU
#include "sortnet/Passes.h.inc"

namespace {

/// `checkCase` returns the top-level function that holds `op`, or the reason
/// `op` is not a case that the GPU lowering answers. The sizes are the three
/// whose winning mapping the trials of `docs/research-cuda.md` timed (design
/// decision D11, option B). Both orders and both signednesses of an integer key
/// are cases.
FailureOr<Operation *> checkCase(ApplyOp op) {
  const facets::ElementKind key(op);
  const int64_t keys = facets::width(op);
  if (keys != 16 && keys != 32 && keys != 64) {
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
  if (key.bits() != 32 && key.bits() != 64) {
    return op.emitOpError(
        "lowers keys of 32 or 64 bits alone: a warp shuffle carries no "
        "key of fewer than 32 bits, so a narrower key waits for a rule "
        "on how its neighbours share one shuffle");
  }
  if (key.bits() == 64 && keys != 64) {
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
  // The name of the holder becomes the name of the kernel, and the kernel
  // replaces the holder. A symbol of another kind, such as an inner module, can
  // hold more than the apply.
  Operation *holder = op;
  while (!isa<ModuleOp>(holder->getParentOp())) {
    holder = holder->getParentOp();
  }
  if (!isa<FunctionOpInterface>(holder)) {
    return op.emitOpError("lowers an apply of a function of the module alone");
  }
  return holder;
}

struct SortnetToGpu : public impl::SortnetToGpuBase<SortnetToGpu> {
  using SortnetToGpuBase::SortnetToGpuBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    SmallVector<ApplyOp> applies;
    module->walk([&](ApplyOp apply) { applies.push_back(apply); });
    if (applies.empty()) {
      return;
    }
    ApplyOp op = applies.front();
    if (applies.size() > 1) {
      op->emitError("lowers one sortnet.apply alone; this module holds " +
                    Twine(applies.size()) + " of them");
      return signalPassFailure();
    }
    const FailureOr<Operation *> holder = checkCase(op);
    if (failed(holder)) {
      return signalPassFailure();
    }
    // The kernel goes beside the function that held the apply, not inside the
    // function: the apply names what to sort, and the kernel is a symbol of the
    // module that a host launch calls.
    OpBuilder builder = OpBuilder::atBlockBegin(module.getBody());
    auto gpuModule =
        gpu::GPUModuleOp::create(builder, op.getLoc(), "sortnet_gpu");
    gpuKernel::lowerKernel(builder, gpuModule, op,
                           SymbolTable::getSymbolName(*holder).getValue());
    (*holder)->erase();
  }
};

} // namespace

} // namespace mlir::sortnet
