//===- SortnetSetCallingConventionPass.cpp - Set the convention -*- C++ -*-===//
//
// The pass of Passes.td: `SortnetSetCallingConvention` puts the `CConv`
// attribute of the LLVM dialect on every `llvm.func` with a body and on every
// call of such a function. `mlir-translate --mlir-to-llvmir` prints the
// attribute in the `define` line and in the `call` line, where `llc` reads the
// convention.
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
    getOperation()->walk([&](LLVM::LLVMFuncOp function) {
      if (!function.isExternal()) {
        function.setCConv(convention);
      }
    });
    // LLVM leaves a call undefined whose convention differs from the convention
    // of the function, so each call follows the function that the call names.
    SymbolTableCollection symbols;
    getOperation()->walk([&](LLVM::CallOp call) {
      // A call through a pointer names no function.
      if (!call.getCalleeAttr()) {
        return;
      }
      auto function = symbols.lookupNearestSymbolFrom<LLVM::LLVMFuncOp>(
          call, call.getCalleeAttr());
      if (function && !function.isExternal()) {
        call.setCConv(convention);
      }
    });
  }
};

} // namespace

} // namespace mlir::sortnet
