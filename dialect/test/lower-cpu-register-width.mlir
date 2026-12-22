// The row of the feature set in the table of `--sortnet-lower-cpu` holds the width of
// one register of that feature set, which the order pass of design decision D5 reads to
// tell how many registers one vector occupies. The four stores of the array of 16 values
// below are one store per register: four registers wide at SSE4.2 and NEON, two at AVX2,
// and one at AVX-512, where the array is one register and stays one store. The generator
// names the feature set alone, so the width that the listing splits at is the width of
// the row beside the width that the `llvm-mca` run of the same feature set models
// (design decision D22).

// RUN: sortnet-opt %s "--sortnet-lower-cpu=feature-set=avx512 ordering=trips" | FileCheck %s --check-prefix=ONE
// RUN: sortnet-opt %s "--sortnet-lower-cpu=feature-set=avx2 ordering=trips" | FileCheck %s --check-prefix=TWO
// RUN: sortnet-opt %s "--sortnet-lower-cpu=feature-set=sse42 ordering=trips" | FileCheck %s --check-prefix=FOUR
// RUN: sortnet-opt %s "--sortnet-lower-cpu=feature-set=neon ordering=trips" | FileCheck %s --check-prefix=FOUR

// ONE:       llvm.store %{{.*}}, %{{.*}} {alignment = 4 : i64} : vector<16xi32>, !llvm.ptr
// ONE-NOT:   vector<8xi32>, !llvm.ptr

// TWO:       llvm.store %{{.*}}, %{{.*}} {alignment = 4 : i64} : vector<8xi32>, !llvm.ptr
// TWO:       llvm.store %{{.*}}, %{{.*}} {alignment = 4 : i64} : vector<8xi32>, !llvm.ptr
// TWO-NOT:   vector<4xi32>, !llvm.ptr

// FOUR:      llvm.store %{{.*}}, %{{.*}} {alignment = 4 : i64} : vector<4xi32>, !llvm.ptr
// FOUR:      llvm.store %{{.*}}, %{{.*}} {alignment = 4 : i64} : vector<4xi32>, !llvm.ptr
// FOUR:      llvm.store %{{.*}}, %{{.*}} {alignment = 4 : i64} : vector<4xi32>, !llvm.ptr
// FOUR:      llvm.store %{{.*}}, %{{.*}} {alignment = 4 : i64} : vector<4xi32>, !llvm.ptr
// FOUR-NOT:  vector<8xi32>, !llvm.ptr
func.func @sortnet_sort_u32_16_desc(%values: memref<16xi32>) {
  %c0 = arith.constant 0 : index
  %keys = vector.load %values[%c0] : memref<16xi32>, vector<16xi32>
  %low = vector.extract_strided_slice %keys {offsets = [0], sizes = [8], strides = [1]} : vector<16xi32> to vector<8xi32>
  %high = vector.extract_strided_slice %keys {offsets = [8], sizes = [8], strides = [1]} : vector<16xi32> to vector<8xi32>
  %min = arith.minsi %low, %high : vector<8xi32>
  %max = arith.maxsi %low, %high : vector<8xi32>
  %joined_low = vector.insert_strided_slice %min, %keys {offsets = [0], strides = [1]} : vector<8xi32> into vector<16xi32>
  %joined = vector.insert_strided_slice %max, %joined_low {offsets = [8], strides = [1]} : vector<8xi32> into vector<16xi32>
  vector.store %joined, %values[%c0] : memref<16xi32>, vector<16xi32>
  return
}
