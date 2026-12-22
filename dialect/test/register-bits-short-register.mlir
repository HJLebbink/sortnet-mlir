// With `register-bits` set, the pass lowers an array one register at a time
// (design decision D5). The last register holds fewer lanes when the width of
// the array is no multiple of the lanes of a register, and a layer may pair
// lanes of the short register with lanes of a whole register. The short
// register then gathers the partners with a shuffle whose pattern holds fewer
// lanes than the whole register holds. The AVX-512 permute of the option
// `avx512-permute` returns as many lanes as the permute reads, so such a gather
// keeps the `vector.shuffle`. The test guards one fact: the partners of a short
// register hold as many lanes as the short register, with one source register
// and with two source registers.
//
// The two arrays hold 36 values of 16 bits: one register of 32 lanes and one
// register of 4 lanes.

// RUN: sortnet-opt %s "--sortnet-to-vector=register-bits=512 avx512-permute=intrinsic lowering=tracked" --mlir-use-nameloc-as-prefix | FileCheck %s

// The four lanes of the short register pair with the last four lanes of the
// whole register, so the short register gathers every partner from the whole
// register: one shuffle of four lanes out of 32, and a minimum and a maximum of
// four lanes.

// CHECK-LABEL: func.func @short_register_gathers_from_one_whole_register
// CHECK:       %layer1_r1_partner = vector.shuffle %load_r0, %load_r0 [31, 30, 29, 28] : vector<32xi16>, vector<32xi16>
// CHECK:       %layer1_r1_min = arith.minui %load_r1, %layer1_r1_partner : vector<4xi16>
// CHECK:       %layer1_r1_max = arith.maxui %load_r1, %layer1_r1_partner : vector<4xi16>
func.func @short_register_gathers_from_one_whole_register(%values: vector<36xi16>) -> vector<36xi16> {
  %sorted = sortnet.apply %values {network = #sortnet.network<36, [(28,35),(29,34),(30,33),(31,32)]>, order = ascending, signedness = unsigned} : vector<36xi16>
  return %sorted : vector<36xi16>
}

// Two lanes of the short register pair with lanes of the whole register, and
// two lanes have no pair, so the short register gathers from both registers:
// one shuffle per source register, and a join whose two sources hold four
// lanes each.

// CHECK-LABEL: func.func @short_register_gathers_from_two_registers
// CHECK:       %layer1_r1_partner = vector.shuffle %{{.*}}, %{{.*}} [0, 1, 6, 7] : vector<4xi16>, vector<4xi16>
// CHECK:       %layer1_r1_min = arith.minui %load_r1, %layer1_r1_partner : vector<4xi16>
func.func @short_register_gathers_from_two_registers(%values: vector<36xi16>) -> vector<36xi16> {
  %sorted = sortnet.apply %values {network = #sortnet.network<36, [(30,33),(31,32)]>, order = ascending, signedness = unsigned} : vector<36xi16>
  return %sorted : vector<36xi16>
}
