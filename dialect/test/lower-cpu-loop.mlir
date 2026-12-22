// `--sortnet-lower-cpu` reads off the module whether a listing holds `scf` ops. The
// loop of the multi form of design decision D17 reaches the LLVM dialect through
// branches, and no option of the pass has to announce the loop.

// RUN: sortnet-opt %s "--sortnet-lower-cpu=feature-set=avx512 ordering=machine" | FileCheck %s

// CHECK-LABEL: llvm.func {{.*}}@sortnet_sort_u32_16_asc(%arg0: !llvm.ptr)
// CHECK:       llvm.return
// CHECK-LABEL: func.func @sortnet_sort_u32_16_asc_multi
// CHECK-NOT:   scf.for
// CHECK:       llvm.cond_br
func.func @sortnet_sort_u32_16_asc(%values: memref<16xi32>) {
  %c0 = arith.constant 0 : index
  %keys = vector.load %values[%c0] : memref<16xi32>, vector<16xi32>
  %low = vector.extract_strided_slice %keys {offsets = [0], sizes = [8], strides = [1]} : vector<16xi32> to vector<8xi32>
  %high = vector.extract_strided_slice %keys {offsets = [8], sizes = [8], strides = [1]} : vector<16xi32> to vector<8xi32>
  %min = arith.minsi %low, %high : vector<8xi32>
  %joined = vector.insert_strided_slice %min, %keys {offsets = [0], strides = [1]} : vector<8xi32> into vector<16xi32>
  vector.store %joined, %values[%c0] : memref<16xi32>, vector<16xi32>
  return
}

func.func @sortnet_sort_u32_16_asc_multi(%values: memref<?xi32>, %count: index) {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  scf.for %array = %c0 to %count step %c16 {
    %keys = vector.load %values[%array] : memref<?xi32>, vector<16xi32>
    %low = vector.extract_strided_slice %keys {offsets = [0], sizes = [8], strides = [1]} : vector<16xi32> to vector<8xi32>
    %high = vector.extract_strided_slice %keys {offsets = [8], sizes = [8], strides = [1]} : vector<16xi32> to vector<8xi32>
    %min = arith.minsi %low, %high : vector<8xi32>
    %joined = vector.insert_strided_slice %min, %keys {offsets = [0], strides = [1]} : vector<8xi32> into vector<16xi32>
    vector.store %joined, %values[%array] : memref<?xi32>, vector<16xi32>
  }
  return
}
