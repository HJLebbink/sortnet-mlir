//===- SortnetLowerCpuPass.cpp - The pass pipeline of a CPU listing -*- C++
//-*-===//
//
// The pass of Passes.td: `SortnetLowerCpu` runs the pass pipeline of design
// decision D14 for one CPU listing. `Targets.h` holds the register facts of
// every CPU feature set that the passes of that pipeline read.
//
//===----------------------------------------------------------------------===//

#include "sortnet/Passes.h"

#include "OrderGuard.h"
#include "Targets.h"

#include "mlir/Conversion/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/PassManager.h"

namespace mlir::sortnet {
#define GEN_PASS_DEF_SORTNETLOWERCPU
#include "sortnet/Passes.h.inc"
} // namespace mlir::sortnet

namespace mlir::sortnet {

namespace {

/// `addVectorLowering` puts the lowering of `sortnet.apply` first in
/// `pipeline`: `--sortnet-to-vector` of the register width and the workarounds
/// of `target`, beside the two answers the candidate gives.
void addVectorLowering(OpPassManager &pipeline,
                       const targets::CpuTarget &target,
                       SelectMaskSharing shareSelectMasks,
                       LoweringChoice lowering) {
  SortnetToVectorOptions options;
  options.registerBits = target.registerWidth;
  options.avx512Permute = target.permute;
  options.avx512HideMask = target.hideMask;
  options.shareSelectMasks = shareSelectMasks;
  options.lowering = lowering;
  pipeline.addPass(createSortnetToVector(std::move(options)));
}

/// `addOrder` puts the two passes of design decision D5 in `pipeline` when
/// `ordering` asks for an order, with the register counts of `target`: the pass
/// that gives every register of an array a read and a write of that register
/// alone, and the order pass. The machine answer runs neither pass, which
/// leaves the operations in the order that the lowering wrote them, for the
/// machine scheduler of `llc` to change.
void addOrder(OpPassManager &pipeline, const targets::CpuTarget &target,
              OrderingChoice ordering) {
  if (ordering == OrderingChoice::Machine) {
    return;
  }
  SortnetSplitRegisterMovesOptions moves;
  moves.registerBits = target.registerWidth;
  pipeline.addPass(createSortnetSplitRegisterMoves(std::move(moves)));
  SortnetOrderForRegistersOptions options;
  options.registers = target.vectorRegisters;
  options.maskRegisters = target.maskRegisters;
  options.registerBits = target.registerWidth;
  options.overlap = ordering == OrderingChoice::Overlap ? TieBreak::Schedule
                                                        : TieBreak::Trips;
  pipeline.addPass(createSortnetOrderForRegisters(std::move(options)));
}

/// `addLLVMConversion` puts the upstream passes that reach the LLVM dialect in
/// `pipeline`. `branches` tells whether the listing holds `scf` ops: the loop
/// of the multi form, which walks the arrays with an `scf.for`, or the `scf.if`
/// of an order guard (`OrderGuard.h`). The two passes to `cf` and to `llvm`
/// then sit before the `arith` conversion, which sees the index arithmetic that
/// a loop brings. A listing without `scf` ops leaves the two passes out of the
/// pipeline of the listing: adding `--convert-cf-to-llvm` there would make the
/// `llvm` dialect available to every pass of the pipeline and change their
/// checks of the input (see `sortnet-opt --verify-each`).
void addLLVMConversion(OpPassManager &pipeline, bool branches) {
  pipeline.addPass(createConvertVectorToLLVMPass());
  pipeline.addPass(createFinalizeMemRefToLLVMConversionPass());
  if (branches) {
    pipeline.addPass(createSCFToControlFlowPass());
    pipeline.addPass(createConvertControlFlowToLLVMPass());
  }
  pipeline.addPass(createArithToLLVMConversionPass());
  ConvertFuncToLLVMPassOptions toFunc;
  // The bare-pointer convention passes a `memref` argument as one pointer,
  // which `llc` turns into one pointer in `rdi` on x86-64 (design decision D6).
  toFunc.useBarePtrCallConv = true;
  pipeline.addPass(createConvertFuncToLLVMPass(std::move(toFunc)));
  pipeline.addPass(createReconcileUnrealizedCastsPass());
}

/// `addCallingConvention` puts the step that names the convention of the
/// listing in `pipeline`, for the feature sets whose listings follow a
/// convention that the target does not give them by itself (design decision
/// D6).
void addCallingConvention(OpPassManager &pipeline,
                          const targets::CpuTarget &target) {
  if (!target.listingConvention) {
    return;
  }
  SortnetSetCallingConventionOptions options;
  options.convention = *target.listingConvention;
  pipeline.addPass(createSortnetSetCallingConvention(std::move(options)));
}

struct SortnetLowerCpu : public impl::SortnetLowerCpuBase<SortnetLowerCpu> {
  using SortnetLowerCpuBase::SortnetLowerCpuBase;

  void runOnOperation() override {
    const targets::CpuTarget &target = targets::cpuTarget(featureSet);
    // The pipeline is rooted at the module the pass holds, which is the
    // operation the upstream conversion passes are anchored at too.
    OpPassManager pipeline(ModuleOp::getOperationName());
    // The walk reads the module before the pipeline runs, because the lowering
    // replaces every apply, and the branch passes depend on the guards. The
    // loop of the multi form is an op of `scf` already.
    bool branches = false;
    getOperation()->walk([&](Operation *op) {
      const auto apply = dyn_cast<ApplyOp>(op);
      branches |= isa_and_nonnull<scf::SCFDialect>(op->getDialect()) ||
                  (apply && orderguard::guards(apply, target.registerWidth));
    });
    addVectorLowering(pipeline, target, shareSelectMasks, lowering);
    addOrder(pipeline, target, ordering);
    addLLVMConversion(pipeline, branches);
    addCallingConvention(pipeline, target);
    if (failed(runPipeline(pipeline, getOperation()))) {
      signalPassFailure();
    }
  }
};

} // namespace

} // namespace mlir::sortnet
