// The whole-vector lowering leaves the split of a vector into registers to LLVM.
// LLVM then keeps the maximum of a value with the same value, and can lose the flag
// `nnan` (docs/llvm-workarounds.md). So for x86 registers of 256 and 512 bits, a
// network of 64-bit floats with a position without a partner takes a compare and a
// select in every layer. Every other array takes `arith.minnumf` and
// `arith.maxnumf` with the flag.

// RUN: sortnet-opt %s --sortnet-to-vector=register-bits=256 --mlir-use-nameloc-as-prefix | FileCheck %s --check-prefixes=CHECK,SELECT
// RUN: sortnet-opt %s --sortnet-to-vector=register-bits=512 --mlir-use-nameloc-as-prefix | FileCheck %s --check-prefixes=CHECK,SELECT
// RUN: sortnet-opt %s --sortnet-to-vector=register-bits=128 --mlir-use-nameloc-as-prefix | FileCheck %s --check-prefixes=CHECK,FLAG

// CHECK-LABEL: func.func @doubles
// SELECT:      %[[LESS:.*]] = arith.cmpf olt, %arg0, %layer1_partner : vector<4xf64>
// SELECT-NEXT: arith.select %[[LESS]], %arg0, %layer1_partner : vector<4xi1>, vector<4xf64>
// SELECT-NEXT: %[[GREATER:.*]] = arith.cmpf ogt, %arg0, %layer1_partner : vector<4xf64>
// SELECT-NEXT: arith.select %[[GREATER]], %arg0, %layer1_partner : vector<4xi1>, vector<4xf64>
// SELECT-NOT:  numf
// FLAG:        arith.minnumf %arg0, %layer1_partner fastmath<nnan> : vector<4xf64>
// FLAG-NEXT:   arith.maxnumf %arg0, %layer1_partner fastmath<nnan> : vector<4xf64>
func.func @doubles(%values: vector<4xf64>) -> vector<4xf64> {
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,1),(2,3)], [(1,2)]>, order = ascending, signedness = signed} : vector<4xf64>
  return %sorted : vector<4xf64>
}

// CHECK-LABEL: func.func @paired_doubles
// CHECK:       arith.minnumf %arg0, %layer1_partner fastmath<nnan> : vector<4xf64>
// CHECK-NEXT:  arith.maxnumf %arg0, %layer1_partner fastmath<nnan> : vector<4xf64>
func.func @paired_doubles(%values: vector<4xf64>) -> vector<4xf64> {
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,1),(2,3)]>, order = ascending, signedness = signed} : vector<4xf64>
  return %sorted : vector<4xf64>
}

// CHECK-LABEL: func.func @split_doubles
// CHECK:       arith.minnumf %load_r0, {{.*}} fastmath<nnan>
// CHECK:       arith.maxnumf %load_r0, {{.*}} fastmath<nnan>
// CHECK-NOT:   arith.cmpf
func.func @split_doubles(%values: vector<64xf64>) -> vector<64xf64> {
  %sorted = sortnet.apply %values {network = #sortnet.network<64, [(0,8)]>, order = ascending, signedness = signed} : vector<64xf64>
  return %sorted : vector<64xf64>
}

// CHECK-LABEL: func.func @halves
// CHECK:       arith.minnumf %arg0, %layer1_partner fastmath<nnan> : vector<4xf16>
// CHECK-NEXT:  arith.maxnumf %arg0, %layer1_partner fastmath<nnan> : vector<4xf16>
func.func @halves(%values: vector<4xf16>) -> vector<4xf16> {
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,1),(2,3)], [(1,2)]>, order = ascending, signedness = signed} : vector<4xf16>
  return %sorted : vector<4xf16>
}
