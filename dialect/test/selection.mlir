// A network that names kept positions is a selection: the caller stores the kept
// positions alone, and the pass takes a short path wherever the network allows
// the short path (design decision D26). A layer of `upper_only` or `lower_only`
// needs one position of each pair of the layer, so the layer costs a shuffle and
// one compare instead of a shuffle, a minimum, a maximum and a select. A
// register that holds no kept position gets no shuffle back to the natural
// order, because the caller reads no value of the register.
//
// The two networks are one selection mirrored: the first keeps the two largest
// of 32 values and the second keeps the two smallest, which is the first with
// every position turned around. `cargo xtask network select` builds both
// networks through `SortingNetwork::selection`, which proves every merge round
// the builder appends; the pass does not repeat the proof. What the pass reads is
// the kept positions and the two lists of layers, and the attribute checks the
// two lists against the layers of the attribute (`invalid.mlir`).
//
// The two networks hold 32 values of 64 bits, four registers of eight lanes, so
// the pass takes the register-by-register path of `register-bits-tracked.mlir`.

// RUN: sortnet-opt %s --sortnet-to-vector=register-bits=512 --mlir-use-nameloc-as-prefix | FileCheck %s

// The four layers of `upper_only` bring the partner of each lane into the lane
// and take the maximum of the two: no minimum, no select, and no mask constant.
// An unpaired lane takes the maximum of the lane with the lane, which leaves the
// value the lane already held. A lane whose pair spans two registers holds the
// maximum once the other register holds the maximum too. The layers outside the
// two lists are read on both sides of each pair and keep the full four
// instructions.
//
// Only the last register holds a kept position, so the pass shuffles no register
// back to the natural order before the store. The other three registers go to
// the store in the layout the layers of `upper_only` produced.

// CHECK-LABEL: func.func @the_two_largest_of_thirty_two
// CHECK:       %layer1_r3 = arith.select %layer1_r0_keep_min, %layer1_r3_min, %layer1_r3_max : vector<8xi1>, vector<8xi64>
// CHECK:       %layer2_r3_partner = vector.shuffle %layer1_r3, %layer1_r3 [3, 2, 1, 0, 7, 6, 5, 4] : vector<8xi64>, vector<8xi64>
// CHECK:       %layer2_r3_max = arith.maxui %layer1_r3, %layer2_r3_partner : vector<8xi64>
// CHECK-NOT:   %layer2_r3_min
// CHECK:       %layer4_r3_max = arith.maxui %layer3_r3, %layer4_r3_partner : vector<8xi64>
// CHECK-NOT:   %layer4_r3_min
// CHECK:       %layer6_r3_max = arith.maxui %layer5_r3, %layer6_r3_partner : vector<8xi64>
// CHECK-NOT:   %layer6_r3_min
// CHECK:       %layer8_r3_max = arith.maxui %layer7_r3, %layer8_r3_partner : vector<8xi64>
// CHECK-NOT:   %layer8_r3_min
// CHECK:       %join_r0_joined = vector.insert_strided_slice %layer6_r0_max, %arg0 {offsets = [0], strides = [1]} : vector<8xi64> into vector<32xi64>
// CHECK:       %join_r3_joined = vector.insert_strided_slice %layer8_r3_max, %join_r2_joined {offsets = [24], strides = [1]} : vector<8xi64> into vector<32xi64>
// CHECK-NOT:   _natural = vector.shuffle
func.func @the_two_largest_of_thirty_two(%values: vector<32xi64>) -> vector<32xi64> {
  %selected = sortnet.apply %values {network = #sortnet.network<32, [(0,1),(2,3),(4,5),(6,7),(8,9),(10,11),(12,13),(14,15),(16,17),(18,19),(20,21),(22,23),(24,25),(26,27),(28,29),(30,31)], [(1,2),(0,3),(5,6),(4,7),(9,10),(8,11),(13,14),(12,15),(17,18),(16,19),(21,22),(20,23),(25,26),(24,27),(29,30),(28,31)], [(2,3),(6,7),(10,11),(14,15),(18,19),(22,23),(26,27),(30,31)], [(3,6),(2,7),(11,14),(10,15),(19,22),(18,23),(27,30),(26,31)], [(6,7),(14,15),(22,23),(30,31)], [(7,14),(6,15),(23,30),(22,31)], [(14,15),(30,31)], [(15,30),(14,31)], keeps=[30,31], upper_only=[1,3,5,7]>, order = ascending, signedness = unsigned} : vector<32xi64>
  return %selected : vector<32xi64>
}

// The mirrored network keeps the two smallest of 32 values, in a descending
// order. The mirrored network names the layers that need one side only in
// `lower_only`: the rest of the network reads the lower position of each pair,
// and a descending order sends the larger value to the lower position, so the
// layers of `lower_only` take the maximum as well. Under an ascending order the
// list would ask for the minimum.
//
// The kept positions of the mirrored network lie in the first register alone.

// CHECK-LABEL: func.func @the_two_smallest_of_thirty_two
// CHECK:       %layer2_r0_partner = vector.shuffle %layer1_r0, %layer1_r0 [3, 2, 1, 0, 7, 6, 5, 4] : vector<8xi64>, vector<8xi64>
// CHECK:       %layer2_r0_max = arith.maxui %layer1_r0, %layer2_r0_partner : vector<8xi64>
// CHECK-NOT:   %layer2_r0_min
// CHECK:       %layer4_r0_max = arith.maxui %layer3_r0, %layer4_r0_partner : vector<8xi64>
// CHECK-NOT:   %layer4_r0_min
// CHECK:       %layer8_r0_max = arith.maxui %layer7_r0, %layer8_r0_partner : vector<8xi64>
// CHECK-NOT:   %layer8_r0_min
// CHECK:       %join_r0_joined = vector.insert_strided_slice %layer8_r0_max, %arg0 {offsets = [0], strides = [1]} : vector<8xi64> into vector<32xi64>
// CHECK:       %join_r3_joined = vector.insert_strided_slice %layer6_r3_max, %join_r2_joined {offsets = [24], strides = [1]} : vector<8xi64> into vector<32xi64>
// CHECK-NOT:   _natural = vector.shuffle
func.func @the_two_smallest_of_thirty_two(%values: vector<32xi64>) -> vector<32xi64> {
  %selected = sortnet.apply %values {network = #sortnet.network<32, [(30,31),(28,29),(26,27),(24,25),(22,23),(20,21),(18,19),(16,17),(14,15),(12,13),(10,11),(8,9),(6,7),(4,5),(2,3),(0,1)], [(29,30),(28,31),(25,26),(24,27),(21,22),(20,23),(17,18),(16,19),(13,14),(12,15),(9,10),(8,11),(5,6),(4,7),(1,2),(0,3)], [(28,29),(24,25),(20,21),(16,17),(12,13),(8,9),(4,5),(0,1)], [(25,28),(24,29),(17,20),(16,21),(9,12),(8,13),(1,4),(0,5)], [(24,25),(16,17),(8,9),(0,1)], [(17,24),(16,25),(1,8),(0,9)], [(16,17),(0,1)], [(1,16),(0,17)], keeps=[0,1], lower_only=[1,3,5,7]>, order = descending, signedness = unsigned} : vector<32xi64>
  return %selected : vector<32xi64>
}
