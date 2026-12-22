// An apply that carries a payload moves the carried vector beside the keys of
// every layer. Three ops per layer follow the key ops of that layer. The first
// is a compare that says which lane took a new key. The second shuffles the
// carried vector with the pattern of the keys. The third selects between the two
// on the mask of the compare. Where a layer pairs two registers, one compare
// serves both positions of the pair, and the two blends that read the compare
// are inverses. The checks guard the promise of the op: the carried value at a
// position entered beside the key now standing at that position. One
// decision taken from the keys covers both positions of a pair, so a pair of
// equal keys moves nothing and keeps both carried values of the pair. A lowering
// that asked each position separately would compare the keys with `sgt` at one
// position and `sle` at the other, which no check accepts (design decision D18).
//
// The carried vector may hold any integer type at any width. The checks
// therefore pair several carried types with the key types: the width of the
// keys, `u32` under `u64` keys, and `u16` and `u8` under narrower keys. No op
// compares the payload, so every `arith.cmpi` reads the key type and never the
// carried type.
//
// An apply that carries no payload builds nothing beside the keys: the last
// function of the first block holds the keys alone, and one layer of the listing
// holds no compare and no carried value.

// RUN: sortnet-opt %s --sortnet-to-vector --mlir-use-nameloc-as-prefix | FileCheck %s

// The first checks hold one register of keys and one register of the carried
// vector. The carried shuffle reads the index pattern of the key shuffle of one
// layer, and the select after the shuffle moves the carried vector under the
// mask of the keys that changed. A descending sort takes the mask of the keys
// that changed too, because the mask does not depend on the order.

// CHECK-LABEL: func.func @u32_keys_with_a_u16_carried
// CHECK:       %[[IN:.*]]: vector<4xi32>, %[[CAR:.*]]: vector<4xi16>
// CHECK:       %[[PARTNER1:.*]] = vector.shuffle %[[IN]], %[[IN]] [2, 3, 0, 1] : vector<4xi32>, vector<4xi32>
// CHECK:       %[[MIN1:.*]] = arith.minui %[[IN]], %[[PARTNER1]] : vector<4xi32>
// CHECK:       %[[MAX1:.*]] = arith.maxui %[[IN]], %[[PARTNER1]] : vector<4xi32>
// CHECK:       %[[LAYER1:.*]] = arith.select {{.*}}, %[[MIN1]], %[[MAX1]] : vector<4xi1>, vector<4xi32>
// CHECK:       %[[MOVED1:.*]] = arith.cmpi ne, %[[LAYER1]], %[[IN]] : vector<4xi32>
// CHECK:       %[[CPART1:.*]] = vector.shuffle %[[CAR]], %[[CAR]] [2, 3, 0, 1] : vector<4xi16>, vector<4xi16>
// CHECK:       %[[CARR1:.*]] = arith.select %[[MOVED1]], %[[CPART1]], %[[CAR]] : vector<4xi1>, vector<4xi16>
// In the next layer the carried shuffle takes the pattern of the key shuffle of
// the next layer, and the select reads the carried vector of the layer before.
// CHECK:       vector.shuffle %[[LAYER1]], %[[LAYER1]] [1, 0, 3, 2] : vector<4xi32>, vector<4xi32>
// CHECK:       %[[MOVED2:.*]] = arith.cmpi ne, %{{.*}}, %[[LAYER1]] : vector<4xi32>
// CHECK:       %[[CPART2:.*]] = vector.shuffle %[[CARR1]], %[[CARR1]] [1, 0, 3, 2] : vector<4xi16>, vector<4xi16>
// CHECK:       arith.select %[[MOVED2]], %[[CPART2]], %[[CARR1]] : vector<4xi1>, vector<4xi16>
func.func @u32_keys_with_a_u16_carried(%keys: vector<4xi32>, %index: vector<4xi16>)
    -> (vector<4xi32>, vector<4xi16>) {
  %sorted, %carried = sortnet.apply %keys, %index {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>, order = ascending, signedness = unsigned} : vector<4xi32>, vector<4xi16>
  return %sorted, %carried : vector<4xi32>, vector<4xi16>
}

// A carried vector of bytes takes the shuffle pattern of the keys of the layer,
// whatever register the two end up in. The signedness of the op chooses the
// integer minimum and maximum of the keys and says nothing about the carried
// values, which no op compares.

// CHECK-LABEL: func.func @u16_keys_with_a_u8_carried_descending
// CHECK:       %[[IN:.*]]: vector<4xi16>, %[[CAR:.*]]: vector<4xi8>
// CHECK:       %[[MIN1:.*]] = arith.minsi
// CHECK:       %[[MAX1:.*]] = arith.maxsi
// CHECK:       %[[LAYER1:.*]] = arith.select {{.*}}, %[[MIN1]], %[[MAX1]] : vector<4xi1>, vector<4xi16>
// CHECK:       %[[MOVED1:.*]] = arith.cmpi ne, %[[LAYER1]], %[[IN]] : vector<4xi16>
// CHECK:       %[[CPART1:.*]] = vector.shuffle %[[CAR]], %[[CAR]] [2, 3, 0, 1] : vector<4xi8>, vector<4xi8>
// CHECK:       %[[CARR1:.*]] = arith.select %[[MOVED1]], %[[CPART1]], %[[CAR]] : vector<4xi1>, vector<4xi8>
// CHECK-NOT:   arith.cmpi ne, %{{.*}}, %{{.*}} : vector<4xi8>
func.func @u16_keys_with_a_u8_carried_descending(%keys: vector<4xi16>, %index: vector<4xi8>)
    -> (vector<4xi16>, vector<4xi8>) {
  %sorted, %carried = sortnet.apply %keys, %index {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>, order = descending, signedness = signed} : vector<4xi16>, vector<4xi8>
  return %sorted, %carried : vector<4xi16>, vector<4xi8>
}

// The network of the first two functions returns with the keys alone. A layer of
// the keys keeps a shuffle, a minimum, a maximum and a select, and holds no
// compare and no carried value: the payload of a neighbouring apply adds nothing
// to the apply without a payload.

// CHECK-LABEL: func.func @the_same_network_without_a_payload
// CHECK:       %[[PARTNER1:.*]] = vector.shuffle %[[IN:.*]], %[[IN]] [2, 3, 0, 1] : vector<4xi32>, vector<4xi32>
// CHECK:       %[[MIN1:.*]] = arith.minui %[[IN]], %[[PARTNER1]] : vector<4xi32>
// CHECK:       %[[MAX1:.*]] = arith.maxui %[[IN]], %[[PARTNER1]] : vector<4xi32>
// CHECK:       %[[LAYER1:.*]] = arith.select {{.*}}, %[[MIN1]], %[[MAX1]] : vector<4xi1>, vector<4xi32>
// CHECK:       return %[[LAYER3:.*]] : vector<4xi32>
// CHECK-NOT:   arith.cmpi
// CHECK-NOT:   _carried
// CHECK:       }
func.func @the_same_network_without_a_payload(%values: vector<4xi32>) -> vector<4xi32> {
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>, order = ascending, signedness = unsigned} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// With `register-bits=512` the pass lowers an array of four registers of 64-bit
// values one register at a time (design decision D5), and the carried vector
// follows: the carried register of a register holds the payload that entered
// beside the keys of that register, whatever the width of a carried value, so the
// rules of that lowering decide the carried vector with the keys.

// RUN: sortnet-opt %s --sortnet-to-vector=register-bits=512 --mlir-use-nameloc-as-prefix | FileCheck %s --check-prefix=REGISTER

// A layer inside one register shuffles the carried register with the pattern of
// the keys. The select that moves the carried register reads the compare of the
// keys of the register against the keys before the layer.

// REGISTER-LABEL: func.func @a_layer_inside_one_register
// REGISTER:       %[[KEEP:.*]] = arith.constant dense<[true, false, true, false, true, false, true, false]> : vector<8xi1>
// REGISTER:       %[[PARTNER:.*]] = vector.shuffle %[[R0:.*]], %[[R0]] [1, 0, 3, 2, 5, 4, 7, 6] : vector<8xi64>, vector<8xi64>
// REGISTER:       %[[MIN:.*]] = arith.minui %[[R0]], %[[PARTNER]] : vector<8xi64>
// REGISTER:       %[[MAX:.*]] = arith.maxui %[[R0]], %[[PARTNER]] : vector<8xi64>
// REGISTER:       %[[LAYER:.*]] = arith.select %[[KEEP]], %[[MIN]], %[[MAX]] : vector<8xi1>, vector<8xi64>
// REGISTER:       %[[CPART:.*]] = vector.shuffle %[[CR0:.*]], %[[CR0]] [1, 0, 3, 2, 5, 4, 7, 6] : vector<8xi32>, vector<8xi32>
// REGISTER:       %[[MOVED:.*]] = arith.cmpi ne, %[[LAYER]], %[[R0]] : vector<8xi64>
// REGISTER:       arith.select %[[MOVED]], %[[CPART]], %[[CR0]] : vector<8xi1>, vector<8xi32>
func.func @a_layer_inside_one_register(%keys: vector<32xi64>, %index: vector<32xi32>)
    -> (vector<32xi64>, vector<32xi32>) {
  %sorted, %carried = sortnet.apply %keys, %index {network = #sortnet.network<32, [(0,1),(2,3),(4,5),(6,7),(8,9),(10,11),(12,13),(14,15)]>, order = ascending, signedness = unsigned} : vector<32xi64>, vector<32xi32>
  return %sorted, %carried : vector<32xi64>, vector<32xi32>
}

// A layer that pairs each lane of one register with a lane of one other register
// needs no key shuffle where both registers hold one lane order, and needs no
// carried shuffle either. One compare of the two keys of a pair says which side
// holds the smaller key. The register that kept the minimum takes the carried
// values of that side, and the other register takes the carried values of the
// other side, so the two blends are inverses. The two positions of a pair always
// take opposite sides, which keeps both carried values of a pair of equal keys. A
// descending sort reads the opposite direction of the compare.

// REGISTER-LABEL: func.func @a_layer_between_two_registers
// REGISTER:       %[[MIN:.*]] = arith.minui %[[R0:.*]], %[[R1:.*]] : vector<8xi64>
// REGISTER:       %[[MAX:.*]] = arith.maxui %[[R0]], %[[R1]] : vector<8xi64>
// REGISTER:       %[[WON:.*]] = arith.cmpi ult, %[[R0]], %[[R1]] : vector<8xi64>
// REGISTER:       %[[CLOW:.*]] = arith.select %[[WON]], %[[CR0:.*]], %[[CR1:.*]] : vector<8xi1>, vector<8xi64>
// REGISTER:       arith.select %[[WON]], %[[CR1]], %[[CR0]] : vector<8xi1>, vector<8xi64>
// REGISTER-NOT:   arith.cmpi
func.func @a_layer_between_two_registers(%keys: vector<32xi64>, %value: vector<32xi64>)
    -> (vector<32xi64>, vector<32xi64>) {
  %sorted, %carried = sortnet.apply %keys, %value {network = #sortnet.network<32, [(0,8),(1,9),(2,10),(3,11),(4,12),(5,13),(6,14),(7,15)]>, order = ascending, signedness = unsigned} : vector<32xi64>, vector<32xi64>
  return %sorted, %carried : vector<32xi64>, vector<32xi64>
}

// REGISTER-LABEL: func.func @a_layer_between_two_registers_descending
// REGISTER:       %[[MAX:.*]] = arith.maxui %[[R0:.*]], %[[R1:.*]] : vector<8xi64>
// REGISTER:       %[[WON:.*]] = arith.cmpi ugt, %[[R0]], %[[R1]] : vector<8xi64>
// REGISTER:       arith.select %[[WON]], %[[CR0:.*]], %[[CR1:.*]] : vector<8xi1>, vector<8xi32>
func.func @a_layer_between_two_registers_descending(
        %keys: vector<32xi64>, %index: vector<32xi32>)
    -> (vector<32xi64>, vector<32xi32>) {
  %sorted, %carried = sortnet.apply %keys, %index {network = #sortnet.network<32, [(0,8),(1,9),(2,10),(3,11),(4,12),(5,13),(6,14),(7,15)]>, order = descending, signedness = unsigned} : vector<32xi64>, vector<32xi32>
  return %sorted, %carried : vector<32xi64>, vector<32xi32>
}

// A register that meets two registers in one layer gathers the partner of each
// lane of the register. The register of the carried vector gathers with the
// patterns of the keys: one shuffle per register the partners come from, joined
// into one vector of the carried type, and one select on the compare that says
// which lane took a new key.

// REGISTER-LABEL: func.func @a_layer_that_gathers_its_partners
// REGISTER:       %[[PART:.*]] = vector.shuffle %[[R0:.*]], %[[R1:.*]] [8, 9, 3, 2, 5, 4, 7, 6] : vector<8xi64>, vector<8xi64>
// REGISTER:       %[[MIN:.*]] = arith.minsi %[[R0]], %[[PART]] : vector<8xi64>
// REGISTER:       %[[MAX:.*]] = arith.maxsi %[[R0]], %[[PART]] : vector<8xi64>
// REGISTER:       %[[LAYER:.*]] = arith.select {{.*}}, %[[MIN]], %[[MAX]] : vector<8xi1>, vector<8xi64>
// REGISTER:       %[[CPART:.*]] = vector.shuffle %[[CR0:.*]], %[[CR1:.*]] [8, 9, 3, 2, 5, 4, 7, 6] : vector<8xi8>, vector<8xi8>
// REGISTER:       %[[MOVED:.*]] = arith.cmpi ne, %[[LAYER]], %[[R0]] : vector<8xi64>
// REGISTER:       arith.select %[[MOVED]], %[[CPART]], %[[CR0]] : vector<8xi1>, vector<8xi8>
func.func @a_layer_that_gathers_its_partners(%keys: vector<32xi64>, %index: vector<32xi8>)
    -> (vector<32xi64>, vector<32xi8>) {
  %sorted, %carried = sortnet.apply %keys, %index {network = #sortnet.network<32, [(0,8),(1,9),(2,3),(4,5),(6,7),(10,11),(12,13),(14,15)]>, order = descending, signedness = signed} : vector<32xi64>, vector<32xi8>
  return %sorted, %carried : vector<32xi64>, vector<32xi8>
}

// Where the plan cannot bring a register back to the natural order, the store
// shuffles the register once. The carried register of that layer takes a shuffle
// with the pattern of the keys, so keys and carried values reach the caller in
// the pairing the two held at the start.

// REGISTER-LABEL: func.func @a_carried_register_the_store_shuffle_back
// REGISTER:       %[[PARTNER:.*]] = vector.shuffle %[[R0:.*]], %[[R0]] [7, 0, 1, 2, 3, 4, 5, 6] : vector<8xi64>, vector<8xi64>
// REGISTER:       %[[CPART:.*]] = vector.shuffle %[[CR0:.*]], %[[CR0]] [7, 0, 1, 2, 3, 4, 5, 6] : vector<8xi16>, vector<8xi16>
// REGISTER:       %[[NATURAL:.*]] = vector.shuffle %{{.*}}, %{{.*}} [1, 2, 3, 4, 5, 6, 7, 0] : vector<8xi64>, vector<8xi64>
// REGISTER:       %[[CNATURAL:.*]] = vector.shuffle %{{.*}}, %{{.*}} [1, 2, 3, 4, 5, 6, 7, 0] : vector<8xi16>, vector<8xi16>
// REGISTER:       vector.insert_strided_slice %[[CNATURAL]], {{.*}} : vector<8xi16> into vector<32xi16>
func.func @a_carried_register_the_store_shuffle_back(%keys: vector<32xi64>, %index: vector<32xi16>)
    -> (vector<32xi64>, vector<32xi16>) {
  %sorted, %carried = sortnet.apply %keys, %index {network = #sortnet.network<32, [(0,9),(1,10),(2,11),(3,12),(4,13),(5,14),(6,15),(7,8)]>, order = ascending, signedness = unsigned} : vector<32xi64>, vector<32xi16>
  return %sorted, %carried : vector<32xi64>, vector<32xi16>
}

// The whole matrix network of four registers of eight values, from
// data/sort-004.txt, carries the values beside the keys. Every layer moves the
// carried vector, and the plan still brings every register back to the natural
// order, so the store holds no shuffle of either vector.

// REGISTER-LABEL: func.func @a_matrix_network_with_its_values_carried
// REGISTER:       %load_r0_carried = vector.extract_strided_slice %arg1
// REGISTER:       arith.cmpi ne
// REGISTER:       arith.select {{.*}}, {{.*}}, {{.*}} : vector<8xi1>, vector<8xi64>
// REGISTER-NOT:   _natural = vector.shuffle
// REGISTER:       return
func.func @a_matrix_network_with_its_values_carried(%keys: vector<32xi64>, %value: vector<32xi64>)
    -> (vector<32xi64>, vector<32xi64>) {
  %sorted, %carried = sortnet.apply %keys, %value {network = #sortnet.network<32, [(0,16),(1,17),(2,18),(3,19),(4,20),(5,21),(6,22),(7,23),(8,24),(9,25),(10,26),(11,27),(12,28),(13,29),(14,30),(15,31)], [(0,8),(1,9),(2,10),(3,11),(4,12),(5,13),(6,14),(7,15),(16,24),(17,25),(18,26),(19,27),(20,28),(21,29),(22,30),(23,31)], [(8,16),(9,17),(10,18),(11,19),(12,20),(13,21),(14,22),(15,23)], [(0,25),(1,24),(2,27),(3,26),(4,29),(5,28),(6,31),(7,30),(8,17),(9,16),(10,19),(11,18),(12,21),(13,20),(14,23),(15,22)], [(0,9),(1,8),(2,11),(3,10),(4,13),(5,12),(6,15),(7,14),(17,24),(16,25),(19,26),(18,27),(21,28),(20,29),(23,30),(22,31)], [(0,1),(2,3),(4,5),(6,7),(8,9),(10,11),(12,13),(14,15),(16,17),(18,19),(20,21),(22,23),(24,25),(26,27),(28,29),(30,31)], [(0,27),(1,26),(2,25),(3,24),(4,31),(5,30),(6,29),(7,28),(8,19),(9,18),(10,17),(11,16),(12,23),(13,22),(14,21),(15,20)], [(0,11),(1,10),(2,9),(3,8),(4,15),(5,14),(6,13),(7,12),(19,24),(18,25),(17,26),(16,27),(23,28),(22,29),(21,30),(20,31)], [(0,3),(1,2),(4,7),(5,6),(8,11),(9,10),(12,15),(13,14),(16,19),(17,18),(20,23),(21,22),(24,27),(25,26),(28,31),(29,30)], [(0,1),(2,3),(4,5),(6,7),(8,9),(10,11),(12,13),(14,15),(16,17),(18,19),(20,21),(22,23),(24,25),(26,27),(28,29),(30,31)], [(0,31),(1,30),(2,29),(3,28),(4,27),(5,26),(6,25),(7,24),(8,23),(9,22),(10,21),(11,20),(12,19),(13,18),(14,17),(15,16)], [(0,15),(1,14),(2,13),(3,12),(4,11),(5,10),(6,9),(7,8),(23,24),(22,25),(21,26),(20,27),(19,28),(18,29),(17,30),(16,31)], [(0,7),(1,6),(2,5),(3,4),(8,15),(9,14),(10,13),(11,12),(16,23),(17,22),(18,21),(19,20),(24,31),(25,30),(26,29),(27,28)], [(0,2),(1,3),(4,6),(5,7),(8,10),(9,11),(12,14),(13,15),(16,18),(17,19),(20,22),(21,23),(24,26),(25,27),(28,30),(29,31)], [(0,1),(2,3),(4,5),(6,7),(8,9),(10,11),(12,13),(14,15),(16,17),(18,19),(20,21),(22,23),(24,25),(26,27),(28,29),(30,31)]>, order = ascending, signedness = unsigned} : vector<32xi64>, vector<32xi64>
  return %sorted, %carried : vector<32xi64>, vector<32xi64>
}
