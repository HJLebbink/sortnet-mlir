// The `ordering` answer of `--sortnet-lower-cpu` says who puts the operations of a
// listing in order. `machine` runs no order pass of the dialect, leaving the order the
// lowering wrote to the machine scheduler of `llc`. `trips` and `overlap` both run two
// passes (design decision D5): `--sortnet-split-register-moves` rewrites the wide load and
// the wide store of the array into one access per register of the feature set, and the
// order pass then orders the operations. The tie break that `overlap` adds is the answer
// `schedule` of the `overlap` option of the order pass, pinned by
// `order-for-registers.mlir` at the register counts, where the count is a run argument and
// a tie of the trips exists to break.

// RUN: sortnet-opt %s "--sortnet-lower-cpu=feature-set=sse42 ordering=machine" | FileCheck %s --check-prefix=NOPASS
// RUN: sortnet-opt %s "--sortnet-lower-cpu=feature-set=sse42 ordering=trips" | FileCheck %s --check-prefix=PASS
// RUN: sortnet-opt %s "--sortnet-lower-cpu=feature-set=sse42 ordering=overlap" | FileCheck %s --check-prefix=PASS

// The machine answer holds no order pass: the array reaches `llc` as the one load and
// the one store that the lowering wrote, and the scheduler is left to split the accesses.
// NOPASS:       llvm.load %{{.*}} {alignment = 4 : i64} : !llvm.ptr -> vector<16xi32>
// NOPASS:       llvm.store %{{.*}}, %{{.*}} {alignment = 4 : i64} : vector<16xi32>, !llvm.ptr
// NOPASS-NOT:   vector<4xi32>, !llvm.ptr

// Both answers split the store one register at a time, which only the pass
// `--sortnet-split-register-moves` does.
// PASS:         llvm.store %{{.*}}, %{{.*}} {alignment = 4 : i64} : vector<4xi32>, !llvm.ptr
// PASS:         llvm.store %{{.*}}, %{{.*}} {alignment = 4 : i64} : vector<4xi32>, !llvm.ptr
// PASS:         llvm.store %{{.*}}, %{{.*}} {alignment = 4 : i64} : vector<4xi32>, !llvm.ptr
// PASS:         llvm.store %{{.*}}, %{{.*}} {alignment = 4 : i64} : vector<4xi32>, !llvm.ptr
// PASS-NOT:     vector<16xi32>, !llvm.ptr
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
