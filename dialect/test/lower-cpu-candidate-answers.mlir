// The two answers a candidate gives ride on the pipeline run and reach the lowering pass:
// `share-select-masks` lets a layer whose pairs leave a position alone take the bit of
// that position from a mask the run already writes, and `lowering` names the route of
// design decision D5 that the pass takes for every array of the run. The pipeline holds
// no default for either answer, so a run that leaves an answer out lowers exactly as the
// pass does without the option.

// RUN: sortnet-opt %s "--sortnet-lower-cpu=feature-set=avx512 ordering=machine" | FileCheck %s --check-prefix=OWNMASK --check-prefix=AUTO
// RUN: sortnet-opt %s "--sortnet-lower-cpu=feature-set=avx512 ordering=machine share-select-masks=shared" | FileCheck %s --check-prefix=SHAREDMASK
// RUN: sortnet-opt %s "--sortnet-lower-cpu=feature-set=avx512 ordering=machine lowering=tracked" | FileCheck %s --check-prefix=TRACKED
// RUN: sortnet-opt %s "--sortnet-lower-cpu=feature-set=avx512 ordering=machine lowering=whole" | FileCheck %s --check-prefix=AUTO

// Without the sharing answer every layer writes the mask of the pairs of the layer, and
// the free bits of the last layer stay false: the two selects read two mask registers.
// OWNMASK-LABEL: llvm.func x86_64_sysvcc @a_layer_with_a_free_bit_shares_a_written_mask
// OWNMASK:       llvm.mlir.constant(dense<[false, true, false, false]> : vector<4xi1>)
// OWNMASK:       llvm.mlir.constant(dense<[true, true, false, false]> : vector<4xi1>)

// With the sharing answer the last layer takes bits from the mask the first layer wrote,
// so the module holds one mask constant alone.
// SHAREDMASK-LABEL: llvm.func x86_64_sysvcc @a_layer_with_a_free_bit_shares_a_written_mask
// SHAREDMASK-NOT:   llvm.mlir.constant(dense<[false, true, false, false]> : vector<4xi1>)
// SHAREDMASK:       llvm.mlir.constant(dense<[true, true, false, false]> : vector<4xi1>)
// SHAREDMASK-NOT:   llvm.mlir.constant(dense<[false, true, false, false]> : vector<4xi1>)

// The limits of the pass keep an array of 8-bit values in four 512-bit registers out
// of the tracked lowering, so both the automatic answer and the forced whole answer
// lower the array as one vector of 256 bytes.
// AUTO-LABEL: llvm.func x86_64_sysvcc @array_of_eight_bit_values_in_four_registers
// AUTO:       vector<256xi8>
// AUTO-NOT:   vector<64xi8>

// The forced tracked answer splits the array one register at a time, whatever the limits
// say, and one register of an 8-bit value at 512 bits holds 64 values.
// TRACKED-LABEL: llvm.func x86_64_sysvcc @array_of_eight_bit_values_in_four_registers
// TRACKED:       vector<64xi8>
func.func @a_layer_with_a_free_bit_shares_a_written_mask(%values: vector<4xi32>) -> vector<4xi32> {
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,2),(1,3)], [(1,2)]>, order = ascending, signedness = signed} : vector<4xi32>
  return %sorted : vector<4xi32>
}

func.func @array_of_eight_bit_values_in_four_registers(%values: vector<256xi8>) -> vector<256xi8> {
  %sorted = sortnet.apply %values {network = #sortnet.network<256, [(0,1),(64,65),(128,129),(192,193)]>, order = ascending, signedness = unsigned} : vector<256xi8>
  return %sorted : vector<256xi8>
}
