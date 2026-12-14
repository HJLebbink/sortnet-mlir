// With `register-bits` set to a register width, the pass lowers an array wider
// than one register one register at a time and keeps the table of the array
// position that each lane of each register holds (design decision D5), so a
// register may hold the values of the register in any lane order between the
// layers. The checks cover the mask that two registers share and the shuffle back
// to natural order before the store. Two further checks cover the array of two
// registers of 64-bit values that takes the tracked lowering, and the array that
// fits in one register and keeps the whole-vector lowering.
//
// The networks hold 32 values of 64 bits, four registers of eight lanes, except
// for the last two functions: the array of eight values fills one register, and
// the array of 16 values fills two registers.

// RUN: sortnet-opt %s --sortnet-to-vector=register-bits=512 --mlir-use-nameloc-as-prefix | FileCheck %s

// A pair inside one register is the layer the pass already knew: a shuffle, a
// minimum, a maximum and a select. The register keeps the lane order of the
// register, so the pass shuffles nothing back before the store.

// CHECK-LABEL: func.func @pair_inside_one_register
// CHECK:       %layer1_r0_partner = vector.shuffle %load_r0, %load_r0 [1, 0, 3, 2, 5, 4, 7, 6] : vector<8xi64>, vector<8xi64>
// CHECK:       %layer1_r0_min = arith.minui %load_r0, %layer1_r0_partner : vector<8xi64>
// CHECK:       %layer1_r0_max = arith.maxui %load_r0, %layer1_r0_partner : vector<8xi64>
// CHECK:       %layer1_r0_keep_min = arith.constant dense<[true, false, true, false, true, false, true, false]> : vector<8xi1>
// CHECK:       %layer1_r0 = arith.select %layer1_r0_keep_min, %layer1_r0_min, %layer1_r0_max : vector<8xi1>, vector<8xi64>
// CHECK:       %join_r0_joined = vector.insert_strided_slice %layer1_r0, %arg0
// CHECK-NOT:   _natural = vector.shuffle
func.func @pair_inside_one_register(%values: vector<32xi64>) -> vector<32xi64> {
  %sorted = sortnet.apply %values {network = #sortnet.network<32, [(0,1),(2,3),(4,5),(6,7)]>, order = ascending, signedness = unsigned} : vector<32xi64>
  return %sorted : vector<32xi64>
}

// A layer whose every pair crosses from one register to one other register, with
// all eight lanes of both registers paired, needs no shuffle at all where both
// registers hold one lane order: the minimum of each pair goes to one register
// and the maximum to the other, so nothing stands between the two to select.

// CHECK-LABEL: func.func @layer_between_two_registers_of_the_same_lane_order
// CHECK:       %layer1_r0_min = arith.minui %load_r0, %load_r1 : vector<8xi64>
// CHECK:       %layer1_r0_max = arith.maxui %load_r0, %load_r1 : vector<8xi64>
// CHECK:       %join_r0_joined = vector.insert_strided_slice %layer1_r0_min, %arg0
// CHECK:       %join_r1_joined = vector.insert_strided_slice %layer1_r0_max, %join_r0_joined
// CHECK-NOT:   vector.shuffle
// CHECK-NOT:   arith.select
func.func @layer_between_two_registers_of_the_same_lane_order(%values: vector<32xi64>) -> vector<32xi64> {
  %sorted = sortnet.apply %values {network = #sortnet.network<32, [(0,8),(1,9),(2,10),(3,11),(4,12),(5,13),(6,14),(7,15)]>, order = ascending, signedness = unsigned} : vector<32xi64>
  return %sorted : vector<32xi64>
}

// When every pair of the layer crosses one lane further, one register needs a
// shuffle to gather the partner of each lane, and the plan chooses the register
// to shuffle. The minimum and the maximum follow, still with no select, and the
// lane table says which register ended out of order. The pass shuffles back only
// the register out of order.

// CHECK-LABEL: func.func @layer_between_two_registers_of_other_lane_orders
// CHECK:       %layer1_r0_partner = vector.shuffle %load_r0, %load_r0 [7, 0, 1, 2, 3, 4, 5, 6] : vector<8xi64>, vector<8xi64>
// CHECK:       %layer1_r0_min = arith.minui %layer1_r0_partner, %load_r1 : vector<8xi64>
// CHECK:       %layer1_r0_max = arith.maxui %layer1_r0_partner, %load_r1 : vector<8xi64>
// CHECK-NOT:   arith.select
// CHECK:       %join_r0_natural = vector.shuffle %layer1_r0_min, %layer1_r0_min [1, 2, 3, 4, 5, 6, 7, 0] : vector<8xi64>, vector<8xi64>
// CHECK:       %join_r1_joined = vector.insert_strided_slice %layer1_r0_max, %join_r0_joined
// CHECK-NOT:   %join_r1_natural
func.func @layer_between_two_registers_of_other_lane_orders(%values: vector<32xi64>) -> vector<32xi64> {
  %sorted = sortnet.apply %values {network = #sortnet.network<32, [(0,9),(1,10),(2,11),(3,12),(4,13),(5,14),(6,15),(7,8)]>, order = ascending, signedness = unsigned} : vector<32xi64>
  return %sorted : vector<32xi64>
}

// An inside layer of a register that the layer above left out of order reads the
// order of the register in the shuffle pattern and in the select mask, so the
// register keeps the order until the store.

// CHECK-LABEL: func.func @inside_layer_after_a_cross_register_layer
// CHECK:       %layer1_r0_partner = vector.shuffle %load_r0, %load_r0 [7, 0, 1, 2, 3, 4, 5, 6] : vector<8xi64>, vector<8xi64>
// CHECK:       %layer2_r0_partner = vector.shuffle %layer1_r0_min, %layer1_r0_min [7, 2, 1, 4, 3, 6, 5, 0] : vector<8xi64>, vector<8xi64>
// CHECK:       %layer2_r0_keep_min = arith.constant dense<[false, true, false, true, false, true, false, true]> : vector<8xi1>
// CHECK:       %layer2_r0 = arith.select %layer2_r0_keep_min, %layer2_r0_min, %layer2_r0_max : vector<8xi1>, vector<8xi64>
// CHECK:       %join_r0_natural = vector.shuffle %layer2_r0, %layer2_r0 [1, 2, 3, 4, 5, 6, 7, 0] : vector<8xi64>, vector<8xi64>
func.func @inside_layer_after_a_cross_register_layer(%values: vector<32xi64>) -> vector<32xi64> {
  %sorted = sortnet.apply %values {network = #sortnet.network<32, [(0,9),(1,10),(2,11),(3,12),(4,13),(5,14),(6,15),(7,8)], [(0,1),(2,3),(4,5),(6,7)]>, order = ascending, signedness = unsigned} : vector<32xi64>
  return %sorted : vector<32xi64>
}

// A register that meets another register without pairing lane for lane with the
// other keeps the rule of every register: the register gathers the partners of
// the lanes from the other register, takes a minimum and a maximum, and selects
// between the two. The two registers that share a pattern share one mask.

// CHECK-LABEL: func.func @register_that_meets_part_of_another_register
// CHECK:       %layer1_r0_partner = vector.shuffle %load_r0, %load_r2 [8, 9, 2, 3, 4, 5, 6, 7] : vector<8xi64>, vector<8xi64>
// CHECK:       %layer1_r0_keep_min = arith.constant dense<[true, true, false, false, false, false, false, false]> : vector<8xi1>
// CHECK:       %layer1_r0 = arith.select %layer1_r0_keep_min, %layer1_r0_min, %layer1_r0_max : vector<8xi1>, vector<8xi64>
// CHECK:       %layer1_r1_partner = vector.shuffle %load_r1, %load_r3 [8, 9, 2, 3, 4, 5, 6, 7] : vector<8xi64>, vector<8xi64>
// CHECK:       %layer1_r1 = arith.select %layer1_r0_keep_min, %layer1_r1_min, %layer1_r1_max : vector<8xi1>, vector<8xi64>
// CHECK:       %layer1_r2_partner = vector.shuffle %load_r0, %load_r2 [0, 1, 10, 11, 12, 13, 14, 15] : vector<8xi64>, vector<8xi64>
// CHECK:       %layer1_r3_partner = vector.shuffle %load_r1, %load_r3 [0, 1, 10, 11, 12, 13, 14, 15] : vector<8xi64>, vector<8xi64>
func.func @register_that_meets_part_of_another_register(%values: vector<32xi64>) -> vector<32xi64> {
  %sorted = sortnet.apply %values {network = #sortnet.network<32, [(0,16),(1,17),(8,24),(9,25)]>, order = ascending, signedness = unsigned} : vector<32xi64>
  return %sorted : vector<32xi64>
}

// The matrix network of four registers of eight values comes from
// data/sort-004.txt. The two-register layers leave some registers reversed. The
// plan inverts the select mask of the reversed registers in the inside layers after
// last two-register layer of each register, which puts every register back in
// natural order. Every register shares one mask in layer 13, and the join takes
// each register in the order the layers produced.

// CHECK-LABEL: func.func @matrix_network_of_four_registers
// CHECK-COUNT-4: vector.extract_strided_slice
// CHECK:       %layer13_r0_keep_min = arith.constant dense<[true, true, true, true, false, false, false, false]> : vector<8xi1>
// CHECK:       %layer13_r3 = arith.select %layer13_r0_keep_min, %layer13_r3_min, %layer13_r3_max : vector<8xi1>, vector<8xi64>
// CHECK-NOT:   _natural = vector.shuffle
// CHECK:       %join_r0_joined = vector.insert_strided_slice %layer15_r0, %arg0
// CHECK:       %join_r3_joined = vector.insert_strided_slice %layer15_r3, %join_r2_joined
func.func @matrix_network_of_four_registers(%values: vector<32xi64>) -> vector<32xi64> {
  %sorted = sortnet.apply %values {network = #sortnet.network<32, [(0,16),(1,17),(2,18),(3,19),(4,20),(5,21),(6,22),(7,23),(8,24),(9,25),(10,26),(11,27),(12,28),(13,29),(14,30),(15,31)], [(0,8),(1,9),(2,10),(3,11),(4,12),(5,13),(6,14),(7,15),(16,24),(17,25),(18,26),(19,27),(20,28),(21,29),(22,30),(23,31)], [(8,16),(9,17),(10,18),(11,19),(12,20),(13,21),(14,22),(15,23)], [(0,25),(1,24),(2,27),(3,26),(4,29),(5,28),(6,31),(7,30),(8,17),(9,16),(10,19),(11,18),(12,21),(13,20),(14,23),(15,22)], [(0,9),(1,8),(2,11),(3,10),(4,13),(5,12),(6,15),(7,14),(17,24),(16,25),(19,26),(18,27),(21,28),(20,29),(23,30),(22,31)], [(0,1),(2,3),(4,5),(6,7),(8,9),(10,11),(12,13),(14,15),(16,17),(18,19),(20,21),(22,23),(24,25),(26,27),(28,29),(30,31)], [(0,27),(1,26),(2,25),(3,24),(4,31),(5,30),(6,29),(7,28),(8,19),(9,18),(10,17),(11,16),(12,23),(13,22),(14,21),(15,20)], [(0,11),(1,10),(2,9),(3,8),(4,15),(5,14),(6,13),(7,12),(19,24),(18,25),(17,26),(16,27),(23,28),(22,29),(21,30),(20,31)], [(0,3),(1,2),(4,7),(5,6),(8,11),(9,10),(12,15),(13,14),(16,19),(17,18),(20,23),(21,22),(24,27),(25,26),(28,31),(29,30)], [(0,1),(2,3),(4,5),(6,7),(8,9),(10,11),(12,13),(14,15),(16,17),(18,19),(20,21),(22,23),(24,25),(26,27),(28,29),(30,31)], [(0,31),(1,30),(2,29),(3,28),(4,27),(5,26),(6,25),(7,24),(8,23),(9,22),(10,21),(11,20),(12,19),(13,18),(14,17),(15,16)], [(0,15),(1,14),(2,13),(3,12),(4,11),(5,10),(6,9),(7,8),(23,24),(22,25),(21,26),(20,27),(19,28),(18,29),(17,30),(16,31)], [(0,7),(1,6),(2,5),(3,4),(8,15),(9,14),(10,13),(11,12),(16,23),(17,22),(18,21),(19,20),(24,31),(25,30),(26,29),(27,28)], [(0,2),(1,3),(4,6),(5,7),(8,10),(9,11),(12,14),(13,15),(16,18),(17,19),(20,22),(21,23),(24,26),(25,27),(28,30),(29,31)], [(0,1),(2,3),(4,5),(6,7),(8,9),(10,11),(12,13),(14,15),(16,17),(18,19),(20,21),(22,23),(24,25),(26,27),(28,29),(30,31)]>, order = ascending, signedness = unsigned} : vector<32xi64>
  return %sorted : vector<32xi64>
}

// The pass lowers an array that fits in one register as one vector: one
// shuffle, a minimum, a maximum and a select over the whole array, with no split
// into registers and no join back.

// CHECK-LABEL: func.func @array_that_fits_in_one_register
// CHECK-NOT:   vector.extract_strided_slice
// CHECK:       %layer1_partner = vector.shuffle %arg0, %arg0 [1, 0, 3, 2, 5, 4, 7, 6] : vector<8xi64>, vector<8xi64>
// CHECK:       %layer1_min = arith.minui %arg0, %layer1_partner : vector<8xi64>
// CHECK:       %layer1_max = arith.maxui %arg0, %layer1_partner : vector<8xi64>
// CHECK:       %layer1 = arith.select %layer1_keep_min, %layer1_min, %layer1_max : vector<8xi1>, vector<8xi64>
// CHECK-NOT:   _joined
func.func @array_that_fits_in_one_register(%values: vector<8xi64>) -> vector<8xi64> {
  %sorted = sortnet.apply %values {network = #sortnet.network<8, [(0,1),(2,3),(4,5),(6,7)]>, order = ascending, signedness = unsigned} : vector<8xi64>
  return %sorted : vector<8xi64>
}

// An array of two registers gets the tracked lowering when the element is 64
// bits and the second register holds at least half a register of values. In
// `llvm-mca` the sorts of 12 and of 16 values of 64 bits are 3.8 to 5.7% faster
// than the whole-vector lowering. The first layer pairs every lane of the two
// registers one lane apart, so the lower register keeps that order and reads the
// order in the next shuffle of the register, and one shuffle returns the register
// to the natural order before the store. The upper register needs no shuffle: the
// layer writes the maximum of the register straight into the array.

// CHECK-LABEL: func.func @two_registers_of_sixty_four_bit_values
// CHECK:       %load_r0 = vector.extract_strided_slice %arg0 {offsets = [0], sizes = [8], strides = [1]} : vector<16xi64> to vector<8xi64>
// CHECK:       %load_r1 = vector.extract_strided_slice %arg0 {offsets = [8], sizes = [8], strides = [1]} : vector<16xi64> to vector<8xi64>
// CHECK:       %layer1_r0_partner = vector.shuffle %load_r0, %load_r0 [7, 0, 1, 2, 3, 4, 5, 6] : vector<8xi64>, vector<8xi64>
// CHECK:       %layer2_r0_partner = vector.shuffle %layer1_r0_min, %layer1_r0_min [7, 2, 1, 4, 3, 6, 5, 0] : vector<8xi64>, vector<8xi64>
// CHECK:       %join_r0_natural = vector.shuffle %layer2_r0, %layer2_r0 [1, 2, 3, 4, 5, 6, 7, 0] : vector<8xi64>, vector<8xi64>
// CHECK:       %join_r1_joined = vector.insert_strided_slice %layer1_r0_max, %join_r0_joined {offsets = [8], strides = [1]} : vector<8xi64> into vector<16xi64>
func.func @two_registers_of_sixty_four_bit_values(%values: vector<16xi64>) -> vector<16xi64> {
  %sorted = sortnet.apply %values {network = #sortnet.network<16, [(0,9),(1,10),(2,11),(3,12),(4,13),(5,14),(6,15),(7,8)], [(0,1),(2,3),(4,5),(6,7)]>, order = ascending, signedness = unsigned} : vector<16xi64>
  return %sorted : vector<16xi64>
}
