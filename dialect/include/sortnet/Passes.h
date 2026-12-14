//===- Passes.h - The passes of the sortnet dialect ---------------*- C++
//-*-===//
//
// Declares the passes of Passes.td and the function that registers the passes.
//
//===----------------------------------------------------------------------===//

#ifndef SORTNET_PASSES_H
#define SORTNET_PASSES_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Pass/Pass.h"

#include "llvm/Support/ErrorHandling.h"

namespace mlir::sortnet {

/// `RegisterWidth` is a register width that the `register-bits` option of
/// `--sortnet-to-vector` names. The pass lowers a vector wider than one
/// register of that width one register at a time, keeping the table of the
/// array position each lane holds (design decision D5). `Whole` names no
/// register: the pass then lowers the vector at once and leaves the split of
/// the vector into registers to LLVM, which is the faster choice for the arrays
/// that the measured limits reject.
///
/// The option takes one of the four widths and nothing else, so a run cannot
/// lower at a width that no `llvm-mca` sweep ever measured.
enum class RegisterWidth {
  /// Lower the whole vector at once, naming no register.
  Whole,
  /// One register of 128 bits, which is the width SSE4.2, NEON and SVE2 have.
  Bits128,
  /// One register of 256 bits, which is the width AVX2 has.
  Bits256,
  /// One register of 512 bits, which is the width AVX-512 has.
  Bits512,
};

/// `bitsOf` returns the width of `width` in bits, which is 0 for `Whole`.
constexpr unsigned bitsOf(RegisterWidth width) {
  switch (width) {
  case RegisterWidth::Whole:
    return 0;
  case RegisterWidth::Bits128:
    return 128;
  case RegisterWidth::Bits256:
    return 256;
  case RegisterWidth::Bits512:
    return 512;
  }
  llvm_unreachable("a register width of the pass names no width");
}

#define GEN_PASS_DECL
#include "sortnet/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "sortnet/Passes.h.inc"

} // namespace mlir::sortnet

#endif // SORTNET_PASSES_H
