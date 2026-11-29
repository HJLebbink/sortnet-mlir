// The pass turns each layer into a shuffle, a minimum, a maximum and a
// select. The select keeps the minimum at the lower position of each pair for
// an ascending order, and at the upper position for a descending one. The
// signedness picks the signed or the unsigned minimum and maximum. A network
// without layers leaves its input as it is.

// RUN: sortnet-opt %s --sortnet-to-vector | FileCheck %s

// CHECK-LABEL: func.func @ascending_signed
// CHECK:      %[[MASK1:.*]] = arith.constant dense<[true, true, false, false]> : vector<4xi1>
// CHECK:      %[[PARTNER1:.*]] = vector.shuffle %[[IN:.*]], %[[IN]] [2, 3, 0, 1]
// CHECK:      %[[MIN1:.*]] = arith.minsi %[[IN]], %[[PARTNER1]]
// CHECK:      %[[MAX1:.*]] = arith.maxsi %[[IN]], %[[PARTNER1]]
// CHECK:      %[[LAYER1:.*]] = arith.select %[[MASK1]], %[[MIN1]], %[[MAX1]]
// CHECK:      arith.constant dense<[true, false, true, false]>
// CHECK:      vector.shuffle %[[LAYER1]], %[[LAYER1]] [1, 0, 3, 2]
// CHECK:      arith.constant dense<[false, true, false, false]>
// CHECK:      vector.shuffle %{{.*}}, %{{.*}} [0, 2, 1, 3]
// CHECK-NOT:  sortnet.apply
func.func @ascending_signed(%values: vector<4xi32>) -> vector<4xi32> {
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>, order = ascending, signedness = signed} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// CHECK-LABEL: func.func @descending_unsigned
// CHECK:      arith.constant dense<[false, false, true, true]> : vector<4xi1>
// CHECK:      arith.minui
// CHECK:      arith.maxui
// CHECK:      arith.constant dense<[false, true, false, true]> : vector<4xi1>
// CHECK:      arith.constant dense<[false, false, true, false]> : vector<4xi1>
// CHECK-NOT:  arith.minsi
func.func @descending_unsigned(%values: vector<4xi8>) -> vector<4xi8> {
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>, order = descending, signedness = unsigned} : vector<4xi8>
  return %sorted : vector<4xi8>
}

// CHECK-LABEL: func.func @no_layers
// CHECK-SAME:  (%[[IN:.*]]: vector<1xi64>)
// CHECK-NEXT:  return %[[IN]] : vector<1xi64>
func.func @no_layers(%values: vector<1xi64>) -> vector<1xi64> {
  %sorted = sortnet.apply %values {network = #sortnet.network<1>, order = ascending, signedness = signed} : vector<1xi64>
  return %sorted : vector<1xi64>
}

// With avx512-permute, a layer of 16-bit values in one 256-bit register that
// moves a value between the register's halves calls the AVX-512 permute; a
// vector shorter than the register is widened for it and narrowed after. A
// layer that stays within the halves, or that moves whole doublewords, keeps
// its vector.shuffle.

// RUN: sortnet-opt %s --sortnet-to-vector=avx512-permute=true | FileCheck %s --check-prefix=PERMUTE

// PERMUTE-LABEL: func.func @avx512_permute
// PERMUTE:       %[[INDEX:.*]] = arith.constant dense<[9, 1, 2, 3, 4, 5, 6, 7, 8, 0, 10, 11, 12, 13, 14, 15]> : vector<16xi16>
// PERMUTE:       %[[WIDE:.*]] = vector.shuffle %[[IN:.*]], %[[IN]] [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, -1, -1, -1, -1, -1, -1]
// PERMUTE:       %[[PERMUTED:.*]] = llvm.call_intrinsic "llvm.x86.avx512.permvar.hi.256"(%[[WIDE]], %[[INDEX]])
// PERMUTE:       %[[PARTNER:.*]] = vector.shuffle %[[PERMUTED]], %[[PERMUTED]] [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] :
// PERMUTE:       arith.minsi %[[IN]], %[[PARTNER]] : vector<10xi16>
// PERMUTE:       vector.shuffle %{{.*}}, %{{.*}} [1, 0, 2, 3, 4, 5, 6, 7, 8, 9] : vector<10xi16>
// PERMUTE-NOT:   llvm.call_intrinsic
func.func @avx512_permute(%values: vector<10xi16>) -> vector<10xi16> {
  %sorted = sortnet.apply %values {network = #sortnet.network<10, [(0,9)], [(0,1)]>, order = ascending, signedness = signed} : vector<10xi16>
  return %sorted : vector<10xi16>
}

// A layer of 16-bit values in a 512-bit register that moves single words
// between the register's 128-bit lanes calls the byte permute, whose index
// takes the two bytes of a word together: LLVM lowers that shuffle to one
// `vpermw` of two micro-operations, and the one of port 0 there is the port the
// minimum and the maximum of the layer are already waiting for. A layer that
// moves whole doublewords keeps its vector.shuffle, because LLVM lowers it with
// one instruction of a single micro-operation. Here 20 values fill part of a
// 512-bit register: layer 1 exchanges the words 0 and 10, and layer 2 the
// doublewords 2 and 6.

// PERMUTE-LABEL: func.func @avx512_permute_words
// PERMUTE:       %[[INDEX:.*]] = arith.constant dense<[20, 21, 2, 3
// PERMUTE-SAME:  , 0, 1, 22, 23
// PERMUTE:       %[[WIDE:.*]] = vector.shuffle %[[IN:.*]], %[[IN]] [0, 1, 2, 3
// PERMUTE:       %[[BYTES:.*]] = vector.bitcast %[[WIDE]] : vector<32xi16> to vector<64xi8>
// PERMUTE:       %[[PERMUTED:.*]] = llvm.call_intrinsic "llvm.x86.avx512.permvar.qi.512"(%[[BYTES]], %[[INDEX]])
// PERMUTE:       %[[WORDS:.*]] = vector.bitcast %[[PERMUTED]] : vector<64xi8> to vector<32xi16>
// PERMUTE:       %[[PARTNER:.*]] = vector.shuffle %[[WORDS]], %[[WORDS]] [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
// PERMUTE:       arith.minsi %[[IN]], %[[PARTNER]] : vector<20xi16>
// PERMUTE:       vector.shuffle %{{.*}}, %{{.*}} [0, 1, 2, 3, 12, 13, 6, 7
// PERMUTE-NOT:   llvm.call_intrinsic
func.func @avx512_permute_words(%values: vector<20xi16>) -> vector<20xi16> {
  %sorted = sortnet.apply %values {network = #sortnet.network<20, [(0,10)], [(4,12),(5,13)]>, order = ascending, signedness = signed} : vector<20xi16>
  return %sorted : vector<20xi16>
}

// With avx512-hide-mask, the mask of a 512-bit register that keeps the
// minimum in one 256-bit half and the maximum in the other passes through an
// empty inline assembly statement. The hidden mask is true in the high half,
// so where the low half keeps the minimum, the select keeps the maximum where
// the mask is true. Here 20 64-bit values fill two registers and part of a
// third. Layer 1 splits the first register into halves and the second one
// not; the third register is partly filled, so it keeps its constant mask.
// Layer 2 splits no register, so it keeps its constant mask.

// RUN: sortnet-opt %s --sortnet-to-vector=avx512-hide-mask=true | FileCheck %s --check-prefix=HIDE

// HIDE-LABEL: func.func @avx512_hide_mask
// HIDE:       %[[KEEP:.*]] = arith.constant dense<[false, false, false, false, true, true, true, true, false, true, false, true, false, true, false, true, false, false, true, true]> : vector<20xi1>
// HIDE:       %[[HALF:.*]] = arith.constant dense<[false, false, false, false, true, true, true, true]> : vector<8xi1>
// HIDE:       %[[HIDDEN:.*]] = llvm.inline_asm "", "=k,0" %[[HALF]] : (vector<8xi1>) -> vector<8xi1>
// HIDE:       %[[WIDE:.*]] = vector.shuffle %[[HIDDEN]], %[[HIDDEN]] [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3] : vector<8xi1>, vector<8xi1>
// HIDE:       %[[MASK:.*]] = vector.shuffle %[[KEEP]], %[[WIDE]] [20, 21, 22, 23, 24, 25, 26, 27, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19] : vector<20xi1>, vector<20xi1>
// HIDE:       %[[MIN:.*]] = arith.minui
// HIDE:       %[[MAX:.*]] = arith.maxui
// HIDE:       arith.select %[[MASK]], %[[MAX]], %[[MIN]]
// HIDE:       arith.constant dense<[true, false, false
// HIDE-NOT:   llvm.inline_asm
// HIDE:       return
func.func @avx512_hide_mask(%values: vector<20xi64>) -> vector<20xi64> {
  %sorted = sortnet.apply %values {network = #sortnet.network<20, [(0,4),(1,5),(2,6),(3,7),(8,9),(10,11),(12,13),(14,15),(16,18),(17,19)], [(0,1)]>, order = ascending, signedness = unsigned} : vector<20xi64>
  return %sorted : vector<20xi64>
}

// A written select mask costs an operation of its own only where the CPU keeps
// it in a mask register of its own, which is the 512-bit register that
// `register-bits` names. There `share-select-masks` lets the layer whose pairs
// leave a position alone take the bit of that position from a mask the run has
// already written, which is sound because no pair decides that position, so
// either bit gives the same value, and both layers then read one mask register.
// A written mask is taken only where it holds the bit the pairs do decide, so a
// layer whose bits conflict with every written mask keeps the constant its pairs
// say. Without the option, every layer keeps the constant of its own pairs.

// RUN: sortnet-opt %s "--sortnet-to-vector=register-bits=512 share-select-masks=true" | FileCheck %s --check-prefix=SHARE
// RUN: sortnet-opt %s --sortnet-to-vector=register-bits=512 | FileCheck %s --check-prefix=PLAIN

// The last layer of this network compares one pair, so two of its four bits are
// free. Both layers end on the same constant, which is what the one mask
// register of the two layers is built from.
// SHARE-LABEL: func.func @a_layer_with_a_free_bit_shares_a_written_mask
// SHARE:      %[[FIRST:.*]] = arith.constant dense<[true, true, false, false]> : vector<4xi1>
// SHARE:      arith.select %[[FIRST]], %{{.*}}, %{{.*}}
// SHARE:      %[[SECOND:.*]] = arith.constant dense<[true, true, false, false]> : vector<4xi1>
// SHARE:      arith.select %[[SECOND]], %{{.*}}, %{{.*}}
// SHARE-NOT:  arith.constant
// Without the option the free bits of the last layer stay false, so the two
// layers read two mask registers.
// PLAIN-LABEL: func.func @a_layer_with_a_free_bit_shares_a_written_mask
// PLAIN:      %[[FIRST:.*]] = arith.constant dense<[true, true, false, false]> : vector<4xi1>
// PLAIN:      arith.select %[[FIRST]], %{{.*}}, %{{.*}}
// PLAIN:      %[[SECOND:.*]] = arith.constant dense<[false, true, false, false]> : vector<4xi1>
// PLAIN:      arith.select %[[SECOND]], %{{.*}}, %{{.*}}
// PLAIN-NOT:  arith.constant
func.func @a_layer_with_a_free_bit_shares_a_written_mask(%values: vector<4xi32>) -> vector<4xi32> {
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,2),(1,3)], [(1,2)]>, order = ascending, signedness = signed} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// The last layer here compares the pair that the first layer compares at the
// other half of the register, so its own bit at position 1 is false where every
// written mask holds true. Nothing can be borrowed, and the layer writes the
// constant of its own pairs.
// SHARE-LABEL: func.func @a_layer_whose_bits_conflict_keeps_its_own_mask
// SHARE:      %[[FIRST:.*]] = arith.constant dense<[true, true, false, false]> : vector<4xi1>
// SHARE:      arith.select %[[FIRST]], %{{.*}}, %{{.*}}
// SHARE:      %[[OWN:.*]] = arith.constant dense<[true, false, false, false]> : vector<4xi1>
// SHARE:      arith.select %[[OWN]], %{{.*}}, %{{.*}}
// SHARE-NOT:  arith.constant
// PLAIN-LABEL: func.func @a_layer_whose_bits_conflict_keeps_its_own_mask
// PLAIN:      %[[FIRST:.*]] = arith.constant dense<[true, true, false, false]> : vector<4xi1>
// PLAIN:      arith.select %[[FIRST]], %{{.*}}, %{{.*}}
// PLAIN:      %[[OWN:.*]] = arith.constant dense<[true, false, false, false]> : vector<4xi1>
// PLAIN:      arith.select %[[OWN]], %{{.*}}, %{{.*}}
// PLAIN-NOT:  arith.constant
func.func @a_layer_whose_bits_conflict_keeps_its_own_mask(%values: vector<4xi32>) -> vector<4xi32> {
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1)]>, order = ascending, signedness = signed} : vector<4xi32>
  return %sorted : vector<4xi32>
}
