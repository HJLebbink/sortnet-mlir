// The pass turns each layer into a shuffle, a minimum, a maximum and a
// select. The select keeps the minimum at the lower position of each pair for
// an ascending order, and at the upper position for a descending order. The
// signedness picks the signed or the unsigned minimum and maximum. A network
// without layers leaves the input of the apply unchanged.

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
// moves a value between the halves of the register calls the AVX-512 permute;
// the pass widens a vector shorter than the register for the permute and narrows
// the vector after. A layer that stays within the halves, or that moves whole
// doublewords, keeps the vector.shuffle.

// RUN: sortnet-opt %s --sortnet-to-vector=avx512-permute=intrinsic | FileCheck %s --check-prefix=PERMUTE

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
// between the 128-bit lanes of the register calls the byte permute, whose index
// takes the two bytes of a word together: LLVM lowers that shuffle to one
// `vpermw` of two micro-operations, and one micro-operation of the two waits on
// port 0, the port where the minimum and the maximum of the layer already wait.
// A layer that moves whole doublewords keeps the vector.shuffle, because LLVM
// lowers the shuffle with one instruction of a single micro-operation. Here 20
// values fill part of a 512-bit register: layer 1 exchanges the words 0 and 10,
// and layer 2 the doublewords 2 and 6.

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
// third. Layer 1 splits the first register into halves and the second register
// not; the third register is partly filled, so the third register keeps a
// constant mask. Layer 2 splits no register, so every register of layer 2 keeps a
// constant mask.

// RUN: sortnet-opt %s --sortnet-to-vector=avx512-hide-mask=hidden | FileCheck %s --check-prefix=HIDE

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

// A written select mask costs one extra instruction only where the CPU keeps the
// mask in one mask register, which is the 512-bit register that `register-bits`
// names. There `share-select-masks` lets a layer whose pairs leave a position
// alone take the bit of that position from a mask the run has already written.
// The sharing is sound because no pair decides that position, so either bit gives
// one value, and both layers read one mask register. The pass takes a written
// mask only where the written mask holds the bit the pairs do decide, so a layer
// whose bits conflict with every written mask keeps the constant the pairs of the
// layer ask for. Without the option, every layer keeps the constant of the pairs
// of the layer.

// RUN: sortnet-opt %s "--sortnet-to-vector=register-bits=512 share-select-masks=shared" | FileCheck %s --check-prefix=SHARE
// RUN: sortnet-opt %s --sortnet-to-vector=register-bits=512 | FileCheck %s --check-prefix=PLAIN

// The last layer of the network compares one pair, so two bits of the four bits
// of the mask are free. Both layers end on one constant, and the two layers read
// one mask register built from that constant.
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

// The last layer compares the pair that the first layer compares at the other
// half of the register, so the bit at position 1 of the last layer is false where
// every written mask holds true. The pass can borrow nothing, and the layer
// writes the constant of the pairs of the layer.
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
