// The pipeline names the calling convention of a listing on the function, with the
// typed attribute of the LLVM dialect, for every x86 feature set: the line that opens
// the function of the LLVM IR holds `x86_64_sysvcc`, which is the convention that the
// Rust declaration of the listing reads (design decision D6). An Arm listing holds no
// attribute, because `llc` reads the convention of an AArch64 listing from the triple
// that the generator names for the listing.

// RUN: sortnet-opt %s "--sortnet-lower-cpu=feature-set=avx512 ordering=machine" | FileCheck %s --check-prefix=ATTRIBUTE
// RUN: sortnet-opt %s "--sortnet-lower-cpu=feature-set=avx512 ordering=machine" --sortnet-set-calling-convention=convention=x86_64_sysvcc | FileCheck %s --check-prefix=ATTRIBUTE
// RUN: sortnet-opt %s "--sortnet-lower-cpu=feature-set=avx512 ordering=machine" | mlir-translate --mlir-to-llvmir | FileCheck %s --check-prefix=SYSV
// RUN: sortnet-opt %s "--sortnet-lower-cpu=feature-set=avx512fp16 ordering=machine" | mlir-translate --mlir-to-llvmir | FileCheck %s --check-prefix=SYSV
// RUN: sortnet-opt %s "--sortnet-lower-cpu=feature-set=avx102 ordering=machine" | mlir-translate --mlir-to-llvmir | FileCheck %s --check-prefix=SYSV
// RUN: sortnet-opt %s "--sortnet-lower-cpu=feature-set=avx2 ordering=trips" | mlir-translate --mlir-to-llvmir | FileCheck %s --check-prefix=SYSV
// RUN: sortnet-opt %s "--sortnet-lower-cpu=feature-set=sse42 ordering=machine" | mlir-translate --mlir-to-llvmir | FileCheck %s --check-prefix=SYSV
// RUN: sortnet-opt %s "--sortnet-lower-cpu=feature-set=neon ordering=machine" | mlir-translate --mlir-to-llvmir | FileCheck %s --check-prefix=NOCC
// RUN: sortnet-opt %s "--sortnet-lower-cpu=feature-set=sve2 ordering=trips" | mlir-translate --mlir-to-llvmir | FileCheck %s --check-prefix=NOCC

// The attribute is the only place a module can name a convention, so the run that
// reaches the LLVM dialect holds the attribute on the function already. The second run
// names the `convention` option of the step beside the pipeline, which is the answer
// the table of the pipeline hands the step, so both runs leave the attribute of
// `x86_64_sysvcc` on the function.
// ATTRIBUTE-LABEL: llvm.func x86_64_sysvcc @sortnet_sort_u32_16_asc(%arg0: !llvm.ptr)

// SYSV-LABEL: define x86_64_sysvcc void @sortnet_sort_u32_16_asc(ptr %0) {

// NOCC-LABEL: define void @sortnet_sort_u32_16_asc(ptr %0) {
// NOCC-NOT:   x86_64_sysvcc

func.func @sortnet_sort_u32_16_asc(%values: memref<16xi32>) {
  %c0 = arith.constant 0 : index
  %keys = vector.load %values[%c0] : memref<16xi32>, vector<16xi32>
  vector.store %keys, %values[%c0] : memref<16xi32>, vector<16xi32>
  return
}
