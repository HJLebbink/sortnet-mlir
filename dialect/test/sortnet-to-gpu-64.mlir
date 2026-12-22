// An array of 64 keys fills the widest thread the measurement won with, so sixteen keys sit
// in one thread and four threads share an array. The lane of a thread has two bits, which is
// what lets a compare end on a split that is not the odd and the even one: positions 0 and 2
// sit two lanes apart, and the shuffle of the pair crosses two lanes. The keys here are signed
// and 64 bits wide and the order is descending, three things the layer plan answers and the
// kernel asks of `arith`: `arith.minsi` and `arith.maxsi` carry the signedness and the order,
// and the shuffle carries the width of the key. The layers are small on purpose, because the
// file checks the shape of the kernel, and the trials of `research/cuda/gpu1/` run the matrix
// construction of `cargo xtask network matrix data/sort-016.txt --lanes 4` over the size
// checked here.

// RUN: sortnet-opt %s --sortnet-to-gpu --mlir-use-nameloc-as-prefix | FileCheck %s

#network64 = #sortnet.network<64, [(0,4),(1,5),(2,10),(3,11)], [(0,5),(1,4),(2,9),(3,8)], [(0,2),(1,3),(4,6),(5,7)], [(0,1),(2,3),(4,5),(6,7)], [(0,3),(1,2),(4,7),(5,6)]>

func.func @sort_i64_64_desc(%first: memref<64xi64>, %count: index, %stride: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %span = arith.muli %count, %stride : index
  %values = memref.reinterpret_cast %first to offset: [0], sizes: [%span], strides: [1] : memref<64xi64> to memref<?xi64>
  scf.for %array = %c0 to %count step %c1 {
    %offset = arith.muli %array, %stride : index
    %input = vector.load %values[%offset] : memref<?xi64>, vector<64xi64>
    %sorted = sortnet.apply %input {network = #network64, order = descending, signedness = signed} : vector<64xi64>
    vector.store %sorted, %values[%offset] : memref<?xi64>, vector<64xi64>
  }
  return
}

// Four threads of one array: the mask of the and is three, and the two bits of the lane
// become two predicates, one per bit. The mask of the and equals the number of threads of an
// array minus one, because the threads of an array are neighbours in the warp.

// CHECK-LABEL:   gpu.func @sort_i64_64_desc(%arg0: memref<?xi64>, %arg1: i32) kernel
// CHECK:           %lane_mask = arith.constant 3 : i32
// CHECK:           %lane = arith.andi %thread, %lane_mask : i32
// CHECK:           %lane_bit = arith.andi %lane, %lane_bit_mask_1 : i32
// CHECK:           %is_upper = arith.cmpi ne, %lane_bit, %zero : i32
// CHECK:           %lane_bit_0 = arith.andi %lane, %lane_bit_mask_2 : i32
// CHECK:           %in_upper_half = arith.cmpi ne, %lane_bit_0, %zero : i32
// CHECK:           %array = arith.divui %thread, %threads_per_array : i32

// Sixteen registers of four threads: the step between two neighbouring registers is four,
// and the last register starts at position 60 of the array.

// CHECK:           %key_r0 = memref.load %arg0
// CHECK:           %step_4 = arith.constant 4 : i32
// CHECK:           %step_60 = arith.constant 60 : i32

// The descending order asks the other end of every pair for the other value, so the lower
// position keeps the maximum: layer 1 ends register 0 with the maximum of the two keys of the
// pair, and the select that picks the register back takes the maximum in the lanes of the
// pair.

// CHECK:           %layer1_r0_max = arith.maxsi %key_r0, %key_r1 : i64
// CHECK:           %layer1_r0 = arith.select %in_upper_half, %layer1_r0_max_1, %layer1_r0_max : i64

// Layer 3 compares positions 0 and 2, two lanes apart, so the shuffle that brings the partner
// key crosses two lanes and asks for the xor of the two lane numbers.

// CHECK:           %warp_threads = arith.constant 32 : i32
// CHECK:           %xor_2 = arith.constant 2 : i32
// CHECK:           %layer3_r0_partner, %{{.*}} = gpu.shuffle xor {{.*}}, %xor_2, %warp_threads : i64

// Each register goes back to the position the load read the register from, and the kernel ends
// with `gpu.return` outside the guard.

// CHECK:           memref.store {{.+}}, %arg0[%{{.*}}] : memref<?xi64>
// CHECK:           gpu.return
// CHECK-NOT:       sortnet.apply
