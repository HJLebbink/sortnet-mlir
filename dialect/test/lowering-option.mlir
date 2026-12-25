// The `lowering` option of `--sortnet-to-vector` names the route of design
// decision D5 for an array of a run of a register width. `auto`, which every
// generated listing uses, leaves the choice to the measured limits of the pass.
// `tracked` takes the tracked rules whatever the limits say, and `whole` hands
// the array to the whole-vector lowering. The generator lowers both forced
// answers beside the automatic one where a limit is the only thing that keeps an
// array out of the tracked lowering, so the model of the feature set prices the
// pair that a limit today refuses.
//
// The first function holds an array of 8-bit values in four 512-bit registers,
// which the 8-bit limit lowers whole. The second holds an array of 64-bit values
// in four registers, which the limits lower with the tracked rules. The checks
// cover both answers of each option value. A run of no register width has no
// lane table to keep, so the run lowers whole whatever `lowering` says.

// RUN: sortnet-opt %s "--sortnet-to-vector=register-bits=512" --mlir-use-nameloc-as-prefix | FileCheck %s --check-prefix=AUTO
// RUN: sortnet-opt %s "--sortnet-to-vector=register-bits=512 lowering=tracked" --mlir-use-nameloc-as-prefix | FileCheck %s --check-prefix=TRACKED
// RUN: sortnet-opt %s "--sortnet-to-vector=register-bits=512 lowering=whole" --mlir-use-nameloc-as-prefix | FileCheck %s --check-prefix=WHOLE
// RUN: sortnet-opt %s "--sortnet-to-vector=lowering=tracked" --mlir-use-nameloc-as-prefix | FileCheck %s --check-prefix=NOWIDTH

// The 8-bit limit keeps the array out of the tracked lowering: the pass lowers
// the array as one vector of 256 bytes, with no register load and no join.

// AUTO-LABEL: func.func @array_of_eight_bit_values_in_four_registers
// AUTO-NOT: vector.extract_strided_slice
// AUTO: %layer1_min = arith.minui %arg0, %layer1_partner : vector<256xi8>
// AUTO-NOT: _r0_

// TRACKED-LABEL: func.func @array_of_eight_bit_values_in_four_registers
// TRACKED: %load_r0 = vector.extract_strided_slice %arg0 {offsets = [0], sizes = [64], strides = [1]} : vector<256xi8> to vector<64xi8>
// TRACKED: %layer1_r0_min = arith.minui %load_r0, %layer1_r0_partner : vector<64xi8>
// TRACKED: %join_r0_joined = vector.insert_strided_slice

// WHOLE-LABEL: func.func @array_of_eight_bit_values_in_four_registers
// WHOLE-NOT: vector.extract_strided_slice
// WHOLE: %layer1_min = arith.minui %arg0, %layer1_partner : vector<256xi8>
// WHOLE-NOT: _r0_
func.func @array_of_eight_bit_values_in_four_registers(%values: vector<256xi8>) -> vector<256xi8> {
  %sorted = sortnet.apply %values {network = #sortnet.network<256, [(0,1),(64,65),(128,129),(192,193)]>, order = ascending, signedness = unsigned} : vector<256xi8>
  return %sorted : vector<256xi8>
}

// The limits hand the array of 64-bit values to the tracked lowering, and
// `lowering=whole` takes the array back: the shuffle then reads the whole vector
// of 32 values, which is the split LLVM chooses.

// AUTO-LABEL: func.func @array_of_sixty_four_bit_values_in_four_registers
// AUTO: %load_r0 = vector.extract_strided_slice %arg0 {offsets = [0], sizes = [8], strides = [1]} : vector<32xi64> to vector<8xi64>
// AUTO: %layer1_r0_min = arith.minui %load_r0, %layer1_r0_partner : vector<8xi64>

// WHOLE-LABEL: func.func @array_of_sixty_four_bit_values_in_four_registers
// WHOLE-NOT: vector.extract_strided_slice
// WHOLE: %layer1_min = arith.minui %arg0, %layer1_partner : vector<32xi64>
// WHOLE-NOT: _r0_

// NOWIDTH-LABEL: func.func @array_of_sixty_four_bit_values_in_four_registers
// NOWIDTH-NOT: vector.extract_strided_slice
// NOWIDTH: %layer1_min = arith.minui %arg0, %layer1_partner : vector<32xi64>
// NOWIDTH-NOT: _r0_
func.func @array_of_sixty_four_bit_values_in_four_registers(%values: vector<32xi64>) -> vector<32xi64> {
  %sorted = sortnet.apply %values {network = #sortnet.network<32, [(0,1),(8,9),(16,17),(24,25)]>, order = ascending, signedness = unsigned} : vector<32xi64>
  return %sorted : vector<32xi64>
}
