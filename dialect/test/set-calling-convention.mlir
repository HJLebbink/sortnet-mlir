// The convention stands on every function with a body and on every call of such a
// function, because LLVM leaves a call undefined whose convention differs from the
// convention of the function. A declaration and a call through a pointer keep the C
// convention: the module does not hold the body of the function.

// RUN: sortnet-opt %s --sortnet-set-calling-convention=convention=x86_64_sysvcc | FileCheck %s
// RUN: sortnet-opt %s --sortnet-set-calling-convention=convention=x86_64_sysvcc | mlir-translate --mlir-to-llvmir | FileCheck %s --check-prefix=LLVM

// CHECK: llvm.func @elsewhere(!llvm.ptr)
// LLVM: declare void @elsewhere(ptr)
llvm.func @elsewhere(!llvm.ptr)

// CHECK: llvm.func x86_64_sysvcc @sort(
// LLVM: define x86_64_sysvcc void @sort(ptr
llvm.func @sort(%values: !llvm.ptr) {
  llvm.return
}

// CHECK: llvm.func x86_64_sysvcc @caller(
// CHECK: llvm.call x86_64_sysvcc @sort(
// CHECK: llvm.call @elsewhere(
// CHECK: llvm.call %{{.*}}(%{{.*}})
// LLVM: define x86_64_sysvcc void @caller(ptr
// LLVM: call x86_64_sysvcc void @sort(ptr
// LLVM: call void @elsewhere(ptr
// LLVM: call void %{{.*}}(ptr
llvm.func @caller(%values: !llvm.ptr, %function: !llvm.ptr) {
  llvm.call @sort(%values) : (!llvm.ptr) -> ()
  llvm.call @elsewhere(%values) : (!llvm.ptr) -> ()
  llvm.call %function(%values) : !llvm.ptr, (!llvm.ptr) -> ()
  llvm.return
}
