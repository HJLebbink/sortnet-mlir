// A signed key of 32 bits sorts with the signed instructions of `arith`, the
// instructions the CPU paths use for a signed key. The signedness comes from the apply
// and not from the type of the memory, so the module reads `i32` as the unsigned case
// reads `i32`, and only the two instructions of a compare differ. The network is the
// matrix construction over eight registers and two lanes, and one layer of the network
// compares positions 0 and 4, two registers of one thread.

// RUN: sortnet-opt %s --sortnet-to-gpu --mlir-use-nameloc-as-prefix | FileCheck %s

#network16 = #sortnet.network<16, [(0,4),(1,5),(2,6),(3,7),(8,12),(9,13),(10,14),(11,15)], [(0,8),(1,9),(2,10),(3,11),(4,12),(5,13),(6,14),(7,15)], [(0,2),(1,3),(4,6),(5,7),(8,10),(9,11),(12,14),(13,15)], [(4,8),(5,9),(6,10),(7,11)], [(2,8),(3,9),(6,12),(7,13)], [(2,4),(3,5),(6,8),(7,9),(10,12),(11,13)], [(0,15),(1,14),(2,13),(3,12),(4,11),(5,10),(6,9),(7,8)], [(0,7),(1,6),(2,5),(3,4),(9,14),(8,15),(11,12),(10,13)], [(0,3),(1,2),(5,6),(4,7),(9,10),(8,11),(12,15),(13,14)], [(0,1),(2,3),(4,5),(6,7),(8,9),(10,11),(12,13),(14,15)]>

func.func @sort_i32_16_asc(%first: memref<16xi32>, %count: index, %stride: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %span = arith.muli %count, %stride : index
  %values = memref.reinterpret_cast %first to offset: [0], sizes: [%span], strides: [1] : memref<16xi32> to memref<?xi32>
  scf.for %array = %c0 to %count step %c1 {
    %offset = arith.muli %array, %stride : index
    %input = vector.load %values[%offset] : memref<?xi32>, vector<16xi32>
    %sorted = sortnet.apply %input {network = #network16, order = ascending, signedness = signed} : vector<16xi32>
    vector.store %sorted, %values[%offset] : memref<?xi32>, vector<16xi32>
  }
  return
}

// CHECK-LABEL:   gpu.func @sort_i32_16_asc(%arg0: memref<?xi32>, %arg1: i32) kernel
// CHECK:           %layer1_r0_min = arith.minsi %key_r0, %key_r2 : i32
// CHECK:           %layer1_r0_max = arith.maxsi %key_r0, %key_r2 : i32
// CHECK-NOT:       arith.minui
// CHECK:           gpu.return
