// `--sortnet-split-register-moves` gives every register of an array a read and a
// write that carry that register alone, where the code reads the array one register
// at a time. The tests guard two invariants. A wide load and a wide store become one
// load and one store per register. A masked read and a masked write become one read
// and one write per register, each with the mask of the register.

// RUN: sortnet-opt %s "--sortnet-split-register-moves=register-bits=128" | FileCheck %s

// CHECK-LABEL: func.func @a_wide_load_becomes_one_load_per_register
// CHECK-NOT:   vector<8xi32>
// CHECK:       %[[LOW:.*]] = vector.load %{{.*}} : memref<8xi32>, vector<4xi32>
// CHECK:       %[[HIGH:.*]] = vector.load %{{.*}} : memref<8xi32>, vector<4xi32>
// CHECK:       %[[MIN:.*]] = arith.minsi %[[LOW]], %[[HIGH]]
// CHECK:       vector.store %[[MIN]], %{{.*}} : memref<8xi32>, vector<4xi32>
// CHECK-NOT:   vector<8xi32>
// CHECK:       return
func.func @a_wide_load_becomes_one_load_per_register(%values: memref<8xi32>) {
  %c0 = arith.constant 0 : index
  %wide = vector.load %values[%c0] : memref<8xi32>, vector<8xi32>
  %low = vector.extract_strided_slice %wide {offsets = [0], sizes = [4], strides = [1]} : vector<8xi32> to vector<4xi32>
  %high = vector.extract_strided_slice %wide {offsets = [4], sizes = [4], strides = [1]} : vector<8xi32> to vector<4xi32>
  %min = arith.minsi %low, %high : vector<4xi32>
  %max = arith.maxsi %low, %high : vector<4xi32>
  %joined_low = vector.insert_strided_slice %min, %wide {offsets = [0], strides = [1]} : vector<4xi32> into vector<8xi32>
  %joined = vector.insert_strided_slice %max, %joined_low {offsets = [4], strides = [1]} : vector<4xi32> into vector<8xi32>
  vector.store %joined, %values[%c0] : memref<8xi32>, vector<8xi32>
  return
}

// CHECK-LABEL: func.func @a_masked_read_becomes_one_read_per_register
// CHECK-NOT:   vector<8xi32>
// CHECK:       %[[MASK:.*]] = arith.cmpi sgt
// CHECK:       vector.transfer_read %{{.*}}, %[[MASK]] {in_bounds = [true]} : memref<8xi32>, vector<4xi32>
// CHECK:       vector.transfer_write
// CHECK-SAME:  vector<4xi32>, memref<8xi32>
func.func @a_masked_read_becomes_one_read_per_register(%values: memref<8xi32>, %length: index) {
  %c0 = arith.constant 0 : index
  %pad = arith.constant -1 : i32
  %mask = vector.create_mask %length : vector<8xi1>
  %wide = vector.transfer_read %values[%c0], %pad, %mask {in_bounds = [true]} : memref<8xi32>, vector<8xi32>
  %low = vector.extract_strided_slice %wide {offsets = [0], sizes = [4], strides = [1]} : vector<8xi32> to vector<4xi32>
  %high = vector.extract_strided_slice %wide {offsets = [4], sizes = [4], strides = [1]} : vector<8xi32> to vector<4xi32>
  %min = arith.minsi %low, %high : vector<4xi32>
  %max = arith.maxsi %low, %high : vector<4xi32>
  %joined_low = vector.insert_strided_slice %min, %wide {offsets = [0], strides = [1]} : vector<4xi32> into vector<8xi32>
  %joined = vector.insert_strided_slice %max, %joined_low {offsets = [4], strides = [1]} : vector<4xi32> into vector<8xi32>
  vector.transfer_write %joined, %values[%c0], %mask {in_bounds = [true]} : vector<8xi32>, memref<8xi32>
  return
}
