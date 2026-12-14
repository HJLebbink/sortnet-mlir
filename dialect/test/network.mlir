// The network attribute prints once, as an alias named after the input count of
// the network, with the layers of the network in the text format of data/. The op
// prints the network, order and signedness attributes as `name = value`. Reprinting
// the printed text gives the text unchanged.

// RUN: sortnet-opt %s | FileCheck %s
// RUN: sortnet-opt %s | sortnet-opt | FileCheck %s

// CHECK-DAG: #network1 = #sortnet.network<1>
// CHECK-DAG: #network4 = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>
// CHECK-DAG: #network8 = #sortnet.network<8, [(0,1),(2,3),(4,5),(6,7)], [(1,2),(0,3),(5,6),(4,7)], [(2,3),(6,7)], [(3,6),(2,7)], keeps=[6,7], upper_only=[1,3]>

// CHECK-LABEL: func.func @ascending_signed
// CHECK: %sorted = sortnet.apply %{{.*}} {network = #network4, order = ascending, signedness = signed} : vector<4xi32>
func.func @ascending_signed(%values: vector<4xi32>) -> vector<4xi32> {
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>, order = ascending, signedness = signed} : vector<4xi32>
  return %sorted : vector<4xi32>
}

// CHECK-LABEL: func.func @descending_unsigned
// CHECK: sortnet.apply %{{.*}} {network = #network4, order = descending, signedness = unsigned} : vector<4xi8>
func.func @descending_unsigned(%values: vector<4xi8>) -> vector<4xi8> {
  %sorted = sortnet.apply %values {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>, order = descending, signedness = unsigned} : vector<4xi8>
  return %sorted : vector<4xi8>
}

// CHECK-LABEL: func.func @no_layers
// CHECK: sortnet.apply %{{.*}} {network = #network1, order = ascending, signedness = signed} : vector<1xi64>
func.func @no_layers(%values: vector<1xi64>) -> vector<1xi64> {
  %sorted = sortnet.apply %values {network = #sortnet.network<1>, order = ascending, signedness = signed} : vector<1xi64>
  return %sorted : vector<1xi64>
}

// A key-value sort names the keys and a payload, and the reordered payload is the
// second result. The type list after the colon names the two operands, and each
// result takes the type of the value the result reorders. The payload may hold a
// narrower value than the keys, which is the argsort: the payload holds the
// positions. A payload of the width of the keys is the other form the exported
// functions take (design decision D18).

// CHECK-LABEL: func.func @carried_positions
// CHECK: %sorted, %carried = sortnet.apply %{{.*}}, %{{.*}} {network = #network4, order = ascending, signedness = unsigned} : vector<4xi32>, vector<4xi8>
func.func @carried_positions(%keys: vector<4xi32>, %index: vector<4xi8>)
    -> (vector<4xi32>, vector<4xi8>) {
  %sorted, %carried = sortnet.apply %keys, %index {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>, order = ascending, signedness = unsigned} : vector<4xi32>, vector<4xi8>
  return %sorted, %carried : vector<4xi32>, vector<4xi8>
}

// CHECK-LABEL: func.func @carried_of_the_key_width
// CHECK: %sorted, %carried = sortnet.apply %{{.*}}, %{{.*}} {network = #network4, order = descending, signedness = signed} : vector<4xi16>, vector<4xi16>
func.func @carried_of_the_key_width(%keys: vector<4xi16>, %value: vector<4xi16>)
    -> (vector<4xi16>, vector<4xi16>) {
  %sorted, %carried = sortnet.apply %keys, %value {network = #sortnet.network<4, [(0,2),(1,3)], [(0,1),(2,3)], [(1,2)]>, order = descending, signedness = signed} : vector<4xi16>, vector<4xi16>
  return %sorted, %carried : vector<4xi16>, vector<4xi16>
}

// A selection says which positions the caller reads, and which layers need only
// one position of each pair of the layer. The two largest of eight values are the
// last two positions, and the second and fourth layers deliver only what the
// compares of the layers leave at the upper position of a pair. The text carries
// both lists and round trips. `cargo xtask network select` builds the network
// through `SortingNetwork::selection`, which proves every merge round.

// CHECK-LABEL: func.func @the_two_largest_of_eight
// CHECK: sortnet.apply %{{.*}} {network = #network8, order = ascending, signedness = unsigned} : vector<8xi32>
func.func @the_two_largest_of_eight(%values: vector<8xi32>) -> vector<8xi32> {
  %selected = sortnet.apply %values {network = #sortnet.network<8, [(0,1),(2,3),(4,5),(6,7)], [(1,2),(0,3),(5,6),(4,7)], [(2,3),(6,7)], [(3,6),(2,7)], keeps=[6,7], upper_only=[1,3]>, order = ascending, signedness = unsigned} : vector<8xi32>
  return %selected : vector<8xi32>
}
