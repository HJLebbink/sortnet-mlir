// At `register-bits=128` the pass splits an array into registers only where
// `llvm-mca` models the split faster at the three 128-bit levels (design decision
// D5): from eight registers, for every element of at least 16 bits. Below eight
// the models of the three levels do not agree on a group, so the group keeps the
// whole-vector lowering, and with it the split that LLVM chooses on its own. The
// 64-bit exception of the 512-bit level, a second register that holds at least
// half a register, does not hold here. Each network holds one pair, from lane 0
// of the first register to lane 0 of the second, so a split array shows a layer
// per register (`layer1_r0`) and a whole array shows one layer (`layer1`).

// RUN: sortnet-opt %s --sortnet-to-vector=register-bits=128 --mlir-use-nameloc-as-prefix | FileCheck %s

// CHECK-LABEL: func.func @eight_registers_of_sixteen_bit_values_are_split
// CHECK:       %layer1_r0_min = arith.minui %load_r0, %layer1_r0_partner : vector<8xi16>
func.func @eight_registers_of_sixteen_bit_values_are_split(%values: vector<64xi16>) -> vector<64xi16> {
  %sorted = sortnet.apply %values {network = #sortnet.network<64, [(0,8)]>, order = ascending, signedness = unsigned} : vector<64xi16>
  return %sorted : vector<64xi16>
}

// CHECK-LABEL: func.func @four_registers_of_sixteen_bit_values_stay_whole
// CHECK-NOT:   _r0_
// CHECK:       %layer1_min = arith.minui %arg0, %layer1_partner : vector<32xi16>
func.func @four_registers_of_sixteen_bit_values_stay_whole(%values: vector<32xi16>) -> vector<32xi16> {
  %sorted = sortnet.apply %values {network = #sortnet.network<32, [(0,8)]>, order = ascending, signedness = unsigned} : vector<32xi16>
  return %sorted : vector<32xi16>
}

// CHECK-LABEL: func.func @eight_registers_of_thirty_two_bit_values_are_split
// CHECK:       %layer1_r0_min = arith.minui %load_r0, %layer1_r0_partner : vector<4xi32>
func.func @eight_registers_of_thirty_two_bit_values_are_split(%values: vector<32xi32>) -> vector<32xi32> {
  %sorted = sortnet.apply %values {network = #sortnet.network<32, [(0,4)]>, order = ascending, signedness = unsigned} : vector<32xi32>
  return %sorted : vector<32xi32>
}

// CHECK-LABEL: func.func @four_registers_of_thirty_two_bit_values_stay_whole
// CHECK-NOT:   _r0_
// CHECK:       %layer1_min = arith.minui %arg0, %layer1_partner : vector<16xi32>
func.func @four_registers_of_thirty_two_bit_values_stay_whole(%values: vector<16xi32>) -> vector<16xi32> {
  %sorted = sortnet.apply %values {network = #sortnet.network<16, [(0,4)]>, order = ascending, signedness = unsigned} : vector<16xi32>
  return %sorted : vector<16xi32>
}

// CHECK-LABEL: func.func @eight_registers_of_sixty_four_bit_values_are_split
// CHECK:       %layer1_r0_min = arith.minui %load_r0, %layer1_r0_partner : vector<2xi64>
func.func @eight_registers_of_sixty_four_bit_values_are_split(%values: vector<16xi64>) -> vector<16xi64> {
  %sorted = sortnet.apply %values {network = #sortnet.network<16, [(0,2)]>, order = ascending, signedness = unsigned} : vector<16xi64>
  return %sorted : vector<16xi64>
}

// An array of two 64-bit registers whose second holds at least half a register
// is split at 512 bits. At 128 bits that exception does not hold: `llvm-mca` on
// cortex-x925 models the sorts of 4 values up to 0.7% slower split.

// CHECK-LABEL: func.func @two_registers_of_sixty_four_bit_values_stay_whole
// CHECK-NOT:   _r0_
// CHECK:       %layer1_min = arith.minui %arg0, %layer1_partner : vector<4xi64>
func.func @two_registers_of_sixty_four_bit_values_stay_whole(%values: vector<4xi64>) -> vector<4xi64> {
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,2)]>, order = ascending, signedness = unsigned} : vector<4xi64>
  return %sorted : vector<4xi64>
}

// CHECK-LABEL: func.func @four_registers_of_sixty_four_bit_values_stay_whole
// CHECK-NOT:   _r0_
// CHECK:       %layer1_min = arith.minui %arg0, %layer1_partner : vector<8xi64>
func.func @four_registers_of_sixty_four_bit_values_stay_whole(%values: vector<8xi64>) -> vector<8xi64> {
  %sorted = sortnet.apply %values {network = #sortnet.network<8, [(0,2)]>, order = ascending, signedness = unsigned} : vector<8xi64>
  return %sorted : vector<8xi64>
}
