// The file holds the hand-written syntax of the dialect in one place. Every
// lowering of the project builds the ops, and `docs/mlir-manual.md` quotes
// the lines below: the test
// `the_manual_quotes_the_mlir_of_the_test_file_each_block_names` of
// `xtask/src/manual.rs` fails when a quoted block stops matching the file.
// Each function holds one
// form, and `sortnet-opt` reads the form and prints the form with no pass
// between the two, so the printed text is the text of the op.

// RUN: sortnet-opt %s | FileCheck %s

// A network prints once as an alias named after the input count of the network,
// and every use names the alias (`docs/code-style.md` section 2). The layers
// print in the text format of `data/`, one bracketed list of pairs per layer.

// CHECK-DAG: #network4 = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>

// CHECK-LABEL: func.func @an_aliased_network
// CHECK:       sortnet.apply %arg0 {network = #network4, order = ascending, signedness = signed} : vector<4xi32>
#network4 = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>

func.func @an_aliased_network(%values: vector<4xi32>) -> vector<4xi32> {
  %sorted = sortnet.apply %values {network = #network4, order = ascending, signedness = signed} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// The function holds one compare-exchange layer of an ascending sort of signed
// integers, written by hand. The listing names the partner of every position,
// the two extremes, and the select that keeps the minimum where the mask is
// true. The minimum and the maximum both read the vector and the partner of the
// vector, so a position without a partner keeps the value already there.

// CHECK-LABEL: func.func @one_layer_of_signed_values
// CHECK:       %[[IN:.*]]: vector<4xi32>
// CHECK:       %[[PARTNER:.*]] = vector.shuffle %[[IN]], %[[IN]] [2, 3, 0, 1] : vector<4xi32>, vector<4xi32>
// CHECK:       %[[LOWER:.*]] = arith.minsi %[[IN]], %[[PARTNER]] : vector<4xi32>
// CHECK:       %[[UPPER:.*]] = arith.maxsi %[[IN]], %[[PARTNER]] : vector<4xi32>
// CHECK:       %[[MASK:.*]] = arith.constant dense<[true, true, false, false]> : vector<4xi1>
// CHECK:       arith.select %[[MASK]], %[[LOWER]], %[[UPPER]] : vector<4xi1>, vector<4xi32>
func.func @one_layer_of_signed_values(%values: vector<4xi32>) -> vector<4xi32> {
  %partner = vector.shuffle %values, %values [2, 3, 0, 1] : vector<4xi32>, vector<4xi32>
  %lower = arith.minsi %values, %partner : vector<4xi32>
  %upper = arith.maxsi %values, %partner : vector<4xi32>
  %keep_min = arith.constant dense<[true, true, false, false]> : vector<4xi1>
  %sorted = arith.select %keep_min, %lower, %upper : vector<4xi1>, vector<4xi32>
  return %sorted : vector<4xi32>
}

// One layer of unsigned values takes the unsigned extremes. The
// signedness of the `sortnet.apply` a pass lowers picks the pair, and no other
// rule picks the pair.

// CHECK-LABEL: func.func @one_layer_of_unsigned_values
// CHECK:       %[[LOWER:.*]] = arith.minui %arg0, %arg1 : vector<4xi8>
// CHECK:       %[[UPPER:.*]] = arith.maxui %arg0, %arg1 : vector<4xi8>
// CHECK:       arith.select {{.*}}, %[[LOWER]], %[[UPPER]] : vector<4xi1>, vector<4xi8>
func.func @one_layer_of_unsigned_values(%values: vector<4xi8>, %partner: vector<4xi8>) -> vector<4xi8> {
  %lower = arith.minui %values, %partner : vector<4xi8>
  %upper = arith.maxui %values, %partner : vector<4xi8>
  %keep_min = arith.constant dense<[true, false, true, false]> : vector<4xi1>
  %sorted = arith.select %keep_min, %lower, %upper : vector<4xi1>, vector<4xi8>
  return %sorted : vector<4xi8>
}

// A key-value layer asks which lanes took a new key and moves the carried
// vector under that answer. The compare reads the key type alone, never the
// type of the carried values, which no op compares (design decision D18).

// CHECK-LABEL: func.func @which_lanes_changed
// CHECK:       %[[MOVED:.*]] = arith.cmpi ne, %arg1, %arg0 : vector<4xi32>
// CHECK:       arith.select %[[MOVED]], %arg3, %arg2 : vector<4xi1>, vector<4xi16>
func.func @which_lanes_changed(%values: vector<4xi32>, %sorted: vector<4xi32>, %carried: vector<4xi16>, %carried_partner: vector<4xi16>) -> vector<4xi16> {
  %moved = arith.cmpi ne, %sorted, %values : vector<4xi32>
  %moved_carried = arith.select %moved, %carried_partner, %carried : vector<4xi1>, vector<4xi16>
  return %moved_carried : vector<4xi16>
}

// A float sort compares the bits of each value as a signed integer key (design
// decision D3), so the layer opens with a bitcast to the integer vector of equal
// width and closes with a bitcast back to the float vector.

// CHECK-LABEL: func.func @the_bits_of_a_float_vector
// CHECK:       %[[BITS:.*]] = arith.bitcast %arg0 : vector<4xf32> to vector<4xi32>
// CHECK:       arith.bitcast %arg1 : vector<4xi32> to vector<4xf32>
func.func @the_bits_of_a_float_vector(%values: vector<4xf32>, %keys: vector<4xi32>) -> vector<4xf32> {
  %bits = arith.bitcast %values : vector<4xf32> to vector<4xi32>
  %sorted = arith.bitcast %keys : vector<4xi32> to vector<4xf32>
  return %sorted : vector<4xf32>
}

// The AVX-512 byte permute takes the register and the index as one integer
// vector, so a layer of 16-bit values reaches the permute through a bitcast to
// bytes and comes back through a second bitcast. `vector.bitcast` converts a
// vector in both directions.

// CHECK-LABEL: func.func @the_bytes_of_a_vector_of_words
// CHECK:       %[[BYTES:.*]] = vector.bitcast %arg0 : vector<8xi16> to vector<16xi8>
// CHECK:       vector.bitcast %arg1 : vector<16xi8> to vector<8xi16>
func.func @the_bytes_of_a_vector_of_words(%words: vector<8xi16>, %bytes: vector<16xi8>) -> vector<8xi16> {
  %as_bytes = vector.bitcast %words : vector<8xi16> to vector<16xi8>
  %as_words = vector.bitcast %bytes : vector<16xi8> to vector<8xi16>
  return %as_words : vector<8xi16>
}

// A register of the tracked lowering of design decision D5 is part of a wider
// vector. The pass takes a register out with a strided slice and writes one
// back with the matching insert, both at offset zero and with a stride of one.
// The lists of one op stand in one attribute dict after the operands, and an
// insert names no size: the size of the inserted vector is the size of the slice.

// CHECK-LABEL: func.func @one_register_of_a_wide_vector
// CHECK:       %[[REGISTER:.*]] = vector.extract_strided_slice %arg0 {offsets = [0], sizes = [8], strides = [1]} : vector<32xi32> to vector<8xi32>
// CHECK:       vector.insert_strided_slice %arg1, %arg0 {offsets = [0], strides = [1]} : vector<8xi32> into vector<32xi32>
func.func @one_register_of_a_wide_vector(%wide: vector<32xi32>, %lower: vector<8xi32>) -> vector<32xi32> {
  %register0 = vector.extract_strided_slice %wide {offsets = [0], sizes = [8], strides = [1]} : vector<32xi32> to vector<8xi32>
  %joined = vector.insert_strided_slice %lower, %wide {offsets = [0], strides = [1]} : vector<8xi32> into vector<32xi32>
  return %joined : vector<32xi32>
}

// The lane of a register is an `index`, and a vector of lanes holds `i32`, so a
// GPU lowering casts in both directions. The pair of types after the colon names
// the type the op reads and the type the op writes.

// CHECK-LABEL: func.func @an_index_and_a_32_bit_integer
// CHECK:       %[[POSITION:.*]] = arith.index_cast %arg0 : index to i32
// CHECK:       arith.index_cast %arg1 : i32 to index
func.func @an_index_and_a_32_bit_integer(%lane: index, %count: i32) -> i32 {
  %position = arith.index_cast %lane : index to i32
  %offset = arith.index_cast %count : i32 to index
  return %position : i32
}

// An aligned array starts at a 64-byte boundary (design decision D6), so the
// generator names that alignment on every move of a whole array. The number is a
// promise: a move that runs on a lesser-aligned array is wrong, and no verifier
// check finds the mistake.

// CHECK-LABEL: func.func @one_aligned_array
// CHECK:       %[[INPUT:.*]] = vector.load %arg0[%c0] {alignment = 64 : i64} : memref<16xi32>, vector<16xi32>
// CHECK:       vector.store %[[INPUT]], %arg0[%c0] {alignment = 64 : i64} : memref<16xi32>, vector<16xi32>
func.func @one_aligned_array(%values: memref<16xi32>) {
  %c0 = arith.constant 0 : index
  %input = vector.load %values[%c0] {alignment = 64} : memref<16xi32>, vector<16xi32>
  vector.store %input, %values[%c0] {alignment = 64} : memref<16xi32>, vector<16xi32>
  return
}

// The `avx512-permute` option calls the AVX-512 byte permute. The register
// and the index arrive as one integer vector of one type, which is why a
// layer of 16-bit values reaches the statement through a bitcast to bytes.

// CHECK-LABEL: func.func @an_avx512_permute_intrinsic
// CHECK:       %[[PERMUTED:.*]] = llvm.call_intrinsic "llvm.x86.avx512.permvar.qi.512"(%arg0, %arg1) : (vector<64xi8>, vector<64xi8>) -> vector<64xi8>
func.func @an_avx512_permute_intrinsic(%register: vector<64xi8>, %index: vector<64xi8>) -> vector<64xi8> {
  %permuted = llvm.call_intrinsic "llvm.x86.avx512.permvar.qi.512"(%register, %index) : (vector<64xi8>, vector<64xi8>) -> vector<64xi8>
  return %permuted : vector<64xi8>
}

// The `avx512-hide-mask` workaround reads a half-register mask through an empty
// inline assembly statement. The constraint `=k,0` says that the result goes in
// a mask register and that the operand shares that register with result number
// zero. The statement is empty and holds no side effect, so the statement
// changes nothing but the value LLVM believes the mask has.

// CHECK-LABEL: func.func @a_mask_read_through_an_empty_statement
// CHECK:       %[[HIDDEN:.*]] = llvm.inline_asm "", "=k,0" %arg0 : (vector<8xi1>) -> vector<8xi1>
func.func @a_mask_read_through_an_empty_statement(%half: vector<8xi1>) -> vector<8xi1> {
  %hidden = llvm.inline_asm "", "=k,0" %half : (vector<8xi1>) -> vector<8xi1>
  return %hidden : vector<8xi1>
}
