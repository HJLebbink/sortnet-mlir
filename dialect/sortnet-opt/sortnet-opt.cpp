//===- sortnet-opt.cpp - The driver of the sortnet dialect --------*- C++
//-*-===//
//
// mlir-opt with the sortnet dialect and the sortnet passes added. The driver
// knows every upstream dialect and pass too, so one binary runs the whole
// lowering to the LLVM dialect.
//
//===----------------------------------------------------------------------===//

#include "mlir/IR/DialectRegistry.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

#include "sortnet/Passes.h"
#include "sortnet/Sortnet.h"

int main(int argc, char **argv) {
  mlir::registerAllPasses();
  mlir::sortnet::registerSortnetPasses();

  mlir::DialectRegistry registry;
  mlir::registerAllDialects(registry);
  mlir::registerAllExtensions(registry);
  registry.insert<mlir::sortnet::SortnetDialect>();

  return mlir::asMainReturnCode(mlir::MlirOptMain(
      argc, argv, "sortnet-opt: mlir-opt with the sortnet dialect\n",
      registry));
}
