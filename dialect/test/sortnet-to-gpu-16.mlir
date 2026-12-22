// An array of 16 keys is too small to fill the widest thread the measurement won with, so
// eight keys sit in one thread and two threads share an array. The lane of a thread has one
// bit, and that one bit is the mask that picks the register back at the end of a layer
// (design decision D11, option B). The network is the matrix construction of design decision D1
// over eight registers and two lanes, which `cargo xtask network matrix data/sort-008.txt
// --lanes 2` prints.

// RUN: sortnet-opt %s --sortnet-to-gpu --mlir-use-nameloc-as-prefix | FileCheck %s

#network16 = #sortnet.network<16, [(0,4),(1,5),(2,6),(3,7),(8,12),(9,13),(10,14),(11,15)], [(0,8),(1,9),(2,10),(3,11),(4,12),(5,13),(6,14),(7,15)], [(0,2),(1,3),(4,6),(5,7),(8,10),(9,11),(12,14),(13,15)], [(4,8),(5,9),(6,10),(7,11)], [(2,8),(3,9),(6,12),(7,13)], [(2,4),(3,5),(6,8),(7,9),(10,12),(11,13)], [(0,15),(1,14),(2,13),(3,12),(4,11),(5,10),(6,9),(7,8)], [(0,7),(1,6),(2,5),(3,4),(9,14),(8,15),(11,12),(10,13)], [(0,3),(1,2),(5,6),(4,7),(9,10),(8,11),(12,15),(13,14)], [(0,1),(2,3),(4,5),(6,7),(8,9),(10,11),(12,13),(14,15)]>

func.func @sort_u32_16_asc(%first: memref<16xi32>, %count: index, %stride: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %span = arith.muli %count, %stride : index
  %values = memref.reinterpret_cast %first to offset: [0], sizes: [%span], strides: [1] : memref<16xi32> to memref<?xi32>
  scf.for %array = %c0 to %count step %c1 {
    %offset = arith.muli %array, %stride : index
    %input = vector.load %values[%offset] : memref<?xi32>, vector<16xi32>
    %sorted = sortnet.apply %input {network = #network16, order = ascending, signedness = unsigned} : vector<16xi32>
    vector.store %sorted, %values[%offset] : memref<?xi32>, vector<16xi32>
  }
  return
}

// The lane of a thread is the low bit of the number of the thread, and the array of the
// thread is the rest of the number, which is one rule at every size: the mask of the and
// comes from the number of threads of one array, and so does the divisor.

// CHECK-LABEL:   gpu.func @sort_u32_16_asc(%arg0: memref<?xi32>, %arg1: i32) kernel
// CHECK:           %lane_mask = arith.constant 1 : i32
// CHECK:           %lane = arith.andi %thread, %lane_mask : i32
// CHECK:           %lane_bit = arith.andi %lane, %lane_bit_mask_1 : i32
// CHECK:           %is_upper = arith.cmpi ne, %lane_bit, %zero : i32
// CHECK-NOT:       %in_upper_half =
// CHECK:           %array = arith.divui %thread, %threads_per_array : i32

// The eight registers of a thread hold the strided positions of the array of the thread, and
// the step between two neighbouring registers is the number of threads of one array, so the
// last register starts at position 14 of the array.

// CHECK:           %key_r0 = memref.load %arg0
// CHECK:           %step_14 = arith.constant 14 : i32

// Layer 1 compares two registers of one thread, which costs a minimum and a maximum and no
// shuffle. Layer 7 is the first layer whose compares cross the two threads of the array, and
// layer 7 holds the first shuffle.

// CHECK:           %layer1_r0_min = arith.minui %key_r0, %key_r2 : i32
// CHECK:           %layer1_r0_max = arith.maxui %key_r0, %key_r2 : i32
// CHECK:           %layer7_r0_partner, %{{.*}} = gpu.shuffle xor %layer7_r0_send, %xor_1, %warp_threads : i32

// The last layer pairs the two threads of the array in every register, so each register ends
// with the value of the lane that owns the register, and goes back to the position the load
// read the register from.

// CHECK:           %layer10_r0 = arith.select %is_upper, %layer10_r0_max, %layer10_r0_min : i32
// CHECK:           memref.store %layer10_r0, %arg0
// CHECK:           memref.store %layer10_r7, %arg0
// CHECK:           gpu.return
// CHECK-NOT:       sortnet.apply
