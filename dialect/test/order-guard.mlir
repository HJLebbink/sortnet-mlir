// The hint `expect = sorted` of `sortnet.apply` puts a read of the order of the
// keys before the network, at 512 bits and for keys that fill at most two
// registers: one shift of the keys by a lane, one compare with the next key, one
// test over all lanes, and an `scf.if` that returns the input unchanged when the
// keys stand in order. The test guards five facts: the guard of one register, the
// repeat of the last key in the empty lanes of a register that the keys fill in
// part, the compare of a descending sort of signed keys, the carried vector that
// the guard returns beside the keys, and the arrays that keep no guard: three
// registers of keys, an apply without the hint, and a run at 256 bits.

// RUN: sortnet-opt %s --sortnet-to-vector=register-bits=512 --mlir-use-nameloc-as-prefix | FileCheck %s
// RUN: sortnet-opt %s --sortnet-to-vector=register-bits=256 --mlir-use-nameloc-as-prefix | FileCheck %s --check-prefix=NARROW
// RUN: sortnet-opt %s "%lower-cpu-avx512" | mlir-translate --mlir-to-llvmir | %llc-avx512 | FileCheck %s --check-prefix=ASM

#network16 = #sortnet.network<16, [(0,1),(2,3),(4,5),(6,7),(8,9),(10,11),(12,13),(14,15)]>
#network10 = #sortnet.network<10, [(0,1),(2,3),(4,5),(6,7),(8,9)]>
#network48 = #sortnet.network<48, [(0,1)]>

// One register of keys: the keys shifted down by one lane, with the last key
// repeated, compare as at most the next key, and the guard keeps the input when
// every lane holds.
// CHECK-LABEL: func.func @one_register
// CHECK:       %order_next = vector.shuffle [[KEYS:%[0-9a-z_]+]], [[KEYS]] [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15] : vector<16xi32>, vector<16xi32>
// CHECK:       %order_pairs = arith.cmpi ule, [[KEYS]], %order_next : vector<16xi32>
// CHECK:       %order_all = vector.reduction <and>, %order_pairs : vector<16xi1> into i1
// CHECK:       %order_guard = scf.if %order_all -> (vector<16xi32>) {
// CHECK-NEXT:    scf.yield [[KEYS]] : vector<16xi32>
// CHECK-NEXT:  } else {
// CHECK:         arith.minui
// CHECK:         scf.yield
// CHECK:       vector.store %order_guard
// NARROW-LABEL: func.func @one_register
// NARROW-NOT:   scf.if
// NARROW:       vector.store
// ASM-LABEL:   one_register:
// ASM:         vpcmpleud
// ASM:         kortestw
func.func @one_register(%values: memref<16xi32>) {
  %c0 = arith.constant 0 : index
  %keys = vector.load %values[%c0] : memref<16xi32>, vector<16xi32>
  %sorted = sortnet.apply %keys {network = #network16, order = ascending, signedness = unsigned, expect = sorted} : vector<16xi32>
  vector.store %sorted, %values[%c0] : memref<16xi32>, vector<16xi32>
  return
}

// Keys that fill a register in part read as a whole register, with the last key
// repeated in the empty lanes, and the compare of a descending sort of signed
// keys is at least the next key.
// CHECK-LABEL: func.func @part_register_descending
// CHECK:       %order_keys = vector.shuffle [[PART:%[0-9a-z_]+]], [[PART]] [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 9, 9, 9, 9] : vector<10xi32>, vector<10xi32>
// CHECK:       %order_next = vector.shuffle [[PART]], [[PART]] [1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 9, 9, 9, 9, 9] : vector<10xi32>, vector<10xi32>
// CHECK:       %order_pairs = arith.cmpi sge, %order_keys, %order_next : vector<16xi32>
// CHECK:       %order_all = vector.reduction <and>, %order_pairs : vector<16xi1> into i1
// CHECK:       scf.if
func.func @part_register_descending(%values: memref<10xi32>) {
  %c0 = arith.constant 0 : index
  %keys = vector.load %values[%c0] : memref<10xi32>, vector<10xi32>
  %sorted = sortnet.apply %keys {network = #network10, order = descending, signedness = signed, expect = sorted} : vector<10xi32>
  vector.store %sorted, %values[%c0] : memref<10xi32>, vector<10xi32>
  return
}

// A carried vector leaves the guard beside the keys, unchanged when the keys
// stand in order.
// CHECK-LABEL: func.func @carried
// CHECK:       %order_guard:2 = scf.if %order_all -> (vector<16xi32>, vector<16xi16>) {
// CHECK-NEXT:    scf.yield %{{[0-9]+}}, %{{[0-9]+}} : vector<16xi32>, vector<16xi16>
func.func @carried(%values: memref<16xi32>, %items: memref<16xi16>) {
  %c0 = arith.constant 0 : index
  %keys = vector.load %values[%c0] : memref<16xi32>, vector<16xi32>
  %payload = vector.load %items[%c0] : memref<16xi16>, vector<16xi16>
  %sorted, %carried = sortnet.apply %keys, %payload {network = #network16, order = ascending, signedness = unsigned, expect = sorted} : vector<16xi32>, vector<16xi16>
  vector.store %sorted, %values[%c0] : memref<16xi32>, vector<16xi32>
  vector.store %carried, %items[%c0] : memref<16xi16>, vector<16xi16>
  return
}

// Three registers of keys keep no guard: the drop-in sort reads the order of
// such a slice before the listing runs.
// CHECK-LABEL: func.func @three_registers
// CHECK-NOT:   scf.if
// CHECK:       vector.store
func.func @three_registers(%values: memref<48xi32>) {
  %c0 = arith.constant 0 : index
  %keys = vector.load %values[%c0] : memref<48xi32>, vector<48xi32>
  %sorted = sortnet.apply %keys {network = #network48, order = ascending, signedness = unsigned, expect = sorted} : vector<48xi32>
  vector.store %sorted, %values[%c0] : memref<48xi32>, vector<48xi32>
  return
}

// An apply without the hint keeps no guard.
// CHECK-LABEL: func.func @no_hint
// CHECK-NOT:   scf.if
// CHECK:       vector.store
func.func @no_hint(%values: memref<16xi32>) {
  %c0 = arith.constant 0 : index
  %keys = vector.load %values[%c0] : memref<16xi32>, vector<16xi32>
  %sorted = sortnet.apply %keys {network = #network16, order = ascending, signedness = unsigned} : vector<16xi32>
  vector.store %sorted, %values[%c0] : memref<16xi32>, vector<16xi32>
  return
}
