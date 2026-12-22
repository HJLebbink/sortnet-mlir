//===- SortnetSetCallingConventionPass.cpp - Set the convention -*- C++ -*-===//
//
// The pass of Passes.td: `SortnetSetCallingConvention` puts the `CConv`
// attribute of the LLVM dialect on every `llvm.func` of the module, which is
// the attribute `mlir-translate --mlir-to-llvmir` prints before the result type
// of the `define` line, and the line `llc` reads the convention of a function
// from.
//
//===----------------------------------------------------------------------===//

#include "sortnet/Passes.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

namespace mlir::sortnet {
#define GEN_PASS_DEF_SORTNETSETCALLINGCONVENTION
#include "sortnet/Passes.h.inc"
} // namespace mlir::sortnet

namespace mlir::sortnet {

namespace {

struct SortnetSetCallingConvention
    : public impl::SortnetSetCallingConventionBase<
          SortnetSetCallingConvention> {
  using SortnetSetCallingConventionBase::SortnetSetCallingConventionBase;

  void runOnOperation() override {
    getOperation()->walk(
        [&](LLVM::LLVMFuncOp function) { function.setCConv(convention); });
  }
};

} // namespace

} // namespace mlir::sortnet
