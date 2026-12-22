// At `register-bits=256` the pass splits an array into registers only where
// `llvm-mca` models the split faster at the AVX2 level (design decision D5): an
// element of 32 or 64 bits from eight registers, and an element of 16 bits from
// three registers up to sixteen. The pass lowers every other array whole, and LLVM
// chooses the split of the vector. Each network holds one pair, from lane 0 of the
// first register to lane 0 of the second, so a split array shows a layer per
// register (`layer1_r0`) and a whole array shows one layer (`layer1`).

// RUN: sortnet-opt %s --sortnet-to-vector=register-bits=256 --mlir-use-nameloc-as-prefix | FileCheck %s

// CHECK-LABEL: func.func @sixteen_registers_of_sixteen_bit_values_are_split
// CHECK:       %layer1_r0_min = arith.minui %load_r0, %layer1_r0_partner : vector<16xi16>
func.func @sixteen_registers_of_sixteen_bit_values_are_split(%values: vector<256xi16>) -> vector<256xi16> {
  %sorted = sortnet.apply %values {network = #sortnet.network<256, [(0,16)]>, order = ascending, signedness = unsigned} : vector<256xi16>
  return %sorted : vector<256xi16>
}

// CHECK-LABEL: func.func @thirty_two_registers_of_sixteen_bit_values_stay_whole
// CHECK-NOT:   _r0_
// CHECK:       %layer1_min = arith.minui %arg0, %layer1_partner : vector<512xi16>
func.func @thirty_two_registers_of_sixteen_bit_values_stay_whole(%values: vector<512xi16>) -> vector<512xi16> {
  %sorted = sortnet.apply %values {network = #sortnet.network<512, [(0,16)]>, order = ascending, signedness = unsigned} : vector<512xi16>
  return %sorted : vector<512xi16>
}

// CHECK-LABEL: func.func @four_registers_of_thirty_two_bit_values_stay_whole
// CHECK-NOT:   _r0_
// CHECK:       %layer1_min = arith.minui %arg0, %layer1_partner : vector<32xi32>
func.func @four_registers_of_thirty_two_bit_values_stay_whole(%values: vector<32xi32>) -> vector<32xi32> {
  %sorted = sortnet.apply %values {network = #sortnet.network<32, [(0,8)]>, order = ascending, signedness = unsigned} : vector<32xi32>
  return %sorted : vector<32xi32>
}

// CHECK-LABEL: func.func @eight_registers_of_thirty_two_bit_values_are_split
// CHECK:       %layer1_r0_min = arith.minui %load_r0, %layer1_r0_partner : vector<8xi32>
func.func @eight_registers_of_thirty_two_bit_values_are_split(%values: vector<64xi32>) -> vector<64xi32> {
  %sorted = sortnet.apply %values {network = #sortnet.network<64, [(0,8)]>, order = ascending, signedness = unsigned} : vector<64xi32>
  return %sorted : vector<64xi32>
}

// At `register-bits=512` an array of two 64-bit registers whose second holds
// at least half a register is split. At 256 bits that exception does not hold:
// four registers of 64-bit values stay whole.

// CHECK-LABEL: func.func @four_registers_of_sixty_four_bit_values_stay_whole
// CHECK-NOT:   _r0_
// CHECK:       %layer1_min = arith.minui %arg0, %layer1_partner : vector<16xi64>
func.func @four_registers_of_sixty_four_bit_values_stay_whole(%values: vector<16xi64>) -> vector<16xi64> {
  %sorted = sortnet.apply %values {network = #sortnet.network<16, [(0,4)]>, order = ascending, signedness = unsigned} : vector<16xi64>
  return %sorted : vector<16xi64>
}

// CHECK-LABEL: func.func @eight_registers_of_sixty_four_bit_values_are_split
// CHECK:       %layer1_r0_min = arith.minui %load_r0, %layer1_r0_partner : vector<4xi64>
func.func @eight_registers_of_sixty_four_bit_values_are_split(%values: vector<32xi64>) -> vector<32xi64> {
  %sorted = sortnet.apply %values {network = #sortnet.network<32, [(0,4)]>, order = ascending, signedness = unsigned} : vector<32xi64>
  return %sorted : vector<32xi64>
}
