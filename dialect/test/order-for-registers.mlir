// `--sortnet-order-for-registers` puts the ops of a block in the order with the fewest
// memory trips that the search of the pass finds: the stores of a value that leaves the
// registers and the loads that bring the value back. The tests guard the following
// invariants. With three registers, two pairs of loaded values take turns, and a store
// runs as soon as the stored value is ready, so no value leaves the registers. With six
// registers the block makes no trip, and the pass keeps the order of the block. A load of
// a place stays after the store to that place that comes before the load. An op that
// frees a memref value stays after every load and every store through the memref value.
// With the option `overlap`, two independent chains of compares take turns while the
// registers hold the values of both chains, and one chain after the other where taking
// turns would add a trip. Every block of the tests reads and writes one register per
// move, which is what `--sortnet-split-register-moves` makes of a wide move
// (`split-register-moves.mlir`).

// RUN: sortnet-opt %s "--sortnet-order-for-registers=registers=3 register-bits=128" | FileCheck %s
// RUN: sortnet-opt %s "--sortnet-order-for-registers=registers=6 register-bits=128" | FileCheck %s --check-prefix=ROOMY
// RUN: sortnet-opt %s "--sortnet-order-for-registers=registers=8 register-bits=128 overlap=schedule" | FileCheck %s --check-prefix=TIGHT
// RUN: sortnet-opt %s "--sortnet-order-for-registers=registers=12 register-bits=128 overlap=schedule" | FileCheck %s --check-prefix=BOTH

// CHECK-LABEL: func.func @two_pairs_take_turns
// CHECK:       %[[FIRST:.*]] = vector.load %{{.*}} : memref<16xi32>, vector<4xi32>
// CHECK:       %[[SECOND:.*]] = vector.load %{{.*}} : memref<16xi32>, vector<4xi32>
// CHECK:       arith.minsi %[[FIRST]], %[[SECOND]]
// CHECK:       vector.store
// CHECK:       arith.maxsi %[[FIRST]], %[[SECOND]]
// CHECK:       vector.store
// CHECK:       %[[THIRD:.*]] = vector.load %{{.*}} : memref<16xi32>, vector<4xi32>
// CHECK:       %[[FOURTH:.*]] = vector.load %{{.*}} : memref<16xi32>, vector<4xi32>
// CHECK:       arith.minsi %[[THIRD]], %[[FOURTH]]

// ROOMY-LABEL: func.func @two_pairs_take_turns
// ROOMY:       vector.load
// ROOMY:       vector.load
// ROOMY:       vector.load
// ROOMY:       vector.load
// ROOMY:       arith.minsi
// ROOMY-NEXT:  arith.maxsi
// ROOMY-NEXT:  arith.minsi
func.func @two_pairs_take_turns(%values: memref<16xi32>) {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %c12 = arith.constant 12 : index
  %first = vector.load %values[%c0] : memref<16xi32>, vector<4xi32>
  %second = vector.load %values[%c4] : memref<16xi32>, vector<4xi32>
  %third = vector.load %values[%c8] : memref<16xi32>, vector<4xi32>
  %fourth = vector.load %values[%c12] : memref<16xi32>, vector<4xi32>
  %low_a = arith.minsi %first, %second : vector<4xi32>
  %high_a = arith.maxsi %first, %second : vector<4xi32>
  %low_b = arith.minsi %third, %fourth : vector<4xi32>
  %high_b = arith.maxsi %third, %fourth : vector<4xi32>
  vector.store %low_a, %values[%c0] : memref<16xi32>, vector<4xi32>
  vector.store %high_a, %values[%c4] : memref<16xi32>, vector<4xi32>
  vector.store %low_b, %values[%c8] : memref<16xi32>, vector<4xi32>
  vector.store %high_b, %values[%c12] : memref<16xi32>, vector<4xi32>
  return
}

// CHECK-LABEL: func.func @a_load_stays_after_the_store_to_its_place
// CHECK:       vector.store %{{.*}}, %{{.*}}[%[[AT:.*]]] : memref<12xi32>, vector<4xi32>
// CHECK:       vector.load %{{.*}}[%[[AT]]] : memref<12xi32>, vector<4xi32>
func.func @a_load_stays_after_the_store_to_its_place(%values: memref<12xi32>) {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %first = vector.load %values[%c0] : memref<12xi32>, vector<4xi32>
  %second = vector.load %values[%c4] : memref<12xi32>, vector<4xi32>
  %low = arith.minsi %first, %second : vector<4xi32>
  %high = arith.maxsi %first, %second : vector<4xi32>
  vector.store %low, %values[%c0] : memref<12xi32>, vector<4xi32>
  vector.store %high, %values[%c4] : memref<12xi32>, vector<4xi32>
  %again = vector.load %values[%c0] : memref<12xi32>, vector<4xi32>
  %twice = arith.addi %again, %again : vector<4xi32>
  vector.store %twice, %values[%c8] : memref<12xi32>, vector<4xi32>
  return
}

// Each of the two chains reads the value written by the previous step of the chain, so
// the chains wait on nothing but themselves. Eight registers hold neither the ten loaded
// values nor the two values on the chains at once, so taking turns costs a trip there;
// twelve registers hold both, so taking turns costs nothing and fills the wait of each
// chain with a step of the other.
//
// TIGHT-LABEL: func.func @two_chains_take_turns_when_the_registers_hold_both
// TIGHT:       %[[LOWER_A:.*]] = arith.minsi
// TIGHT:       %[[UPPER_A:.*]] = arith.maxsi %[[LOWER_A]],
// TIGHT:       %[[NEXT_A:.*]] = arith.minsi %[[UPPER_A]],
// TIGHT:       %[[LAST_A:.*]] = arith.maxsi %[[NEXT_A]],
// TIGHT:       vector.store %[[LAST_A]],
// TIGHT:       %[[LOWER_B:.*]] = arith.minsi
// TIGHT:       %[[UPPER_B:.*]] = arith.maxsi %[[LOWER_B]],
// TIGHT:       %[[NEXT_B:.*]] = arith.minsi %[[UPPER_B]],
// TIGHT:       %[[LAST_B:.*]] = arith.maxsi %[[NEXT_B]],
// TIGHT:       vector.store %[[LAST_B]],
//
// BOTH-LABEL: func.func @two_chains_take_turns_when_the_registers_hold_both
// BOTH:       %[[LOWER_A:.*]] = arith.minsi
// BOTH-NEXT:  %[[LOWER_B:.*]] = arith.minsi
// BOTH-NEXT:  %[[UPPER_A:.*]] = arith.maxsi %[[LOWER_A]],
// BOTH-NEXT:  %[[UPPER_B:.*]] = arith.maxsi %[[LOWER_B]],
// BOTH-NEXT:  %[[NEXT_A:.*]] = arith.minsi %[[UPPER_A]],
// BOTH-NEXT:  %[[NEXT_B:.*]] = arith.minsi %[[UPPER_B]],
// BOTH-NEXT:  %[[LAST_A:.*]] = arith.maxsi %[[NEXT_A]],
// BOTH-NEXT:  %[[LAST_B:.*]] = arith.maxsi %[[NEXT_B]],
func.func @two_chains_take_turns_when_the_registers_hold_both(%values: memref<48xi32>) {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %c12 = arith.constant 12 : index
  %c16 = arith.constant 16 : index
  %c20 = arith.constant 20 : index
  %c24 = arith.constant 24 : index
  %c28 = arith.constant 28 : index
  %c32 = arith.constant 32 : index
  %c36 = arith.constant 36 : index
  %c40 = arith.constant 40 : index
  %c44 = arith.constant 44 : index
  %first_a = vector.load %values[%c0] : memref<48xi32>, vector<4xi32>
  %second_a = vector.load %values[%c4] : memref<48xi32>, vector<4xi32>
  %third_a = vector.load %values[%c8] : memref<48xi32>, vector<4xi32>
  %fourth_a = vector.load %values[%c12] : memref<48xi32>, vector<4xi32>
  %fifth_a = vector.load %values[%c16] : memref<48xi32>, vector<4xi32>
  %first_b = vector.load %values[%c20] : memref<48xi32>, vector<4xi32>
  %second_b = vector.load %values[%c24] : memref<48xi32>, vector<4xi32>
  %third_b = vector.load %values[%c28] : memref<48xi32>, vector<4xi32>
  %fourth_b = vector.load %values[%c32] : memref<48xi32>, vector<4xi32>
  %fifth_b = vector.load %values[%c36] : memref<48xi32>, vector<4xi32>
  %lower_a = arith.minsi %first_a, %second_a : vector<4xi32>
  %lower_b = arith.minsi %first_b, %second_b : vector<4xi32>
  %upper_a = arith.maxsi %lower_a, %third_a : vector<4xi32>
  %upper_b = arith.maxsi %lower_b, %third_b : vector<4xi32>
  %next_a = arith.minsi %upper_a, %fourth_a : vector<4xi32>
  %next_b = arith.minsi %upper_b, %fourth_b : vector<4xi32>
  %last_a = arith.maxsi %next_a, %fifth_a : vector<4xi32>
  %last_b = arith.maxsi %next_b, %fifth_b : vector<4xi32>
  vector.store %last_a, %values[%c40] : memref<48xi32>, vector<4xi32>
  vector.store %last_b, %values[%c44] : memref<48xi32>, vector<4xi32>
  return
}

// An op that frees a memref value waits for every load and every store through
// the memref value. The block holds the two pairs of the first test, which the
// pass reorders with three registers, and no move of the array stands behind
// the release.
//
// CHECK-LABEL: func.func @a_release_stays_after_the_moves_of_the_array
// CHECK:       memref.dealloc
// CHECK-NOT:   vector.load
// CHECK-NOT:   vector.store
// CHECK:       return
func.func @a_release_stays_after_the_moves_of_the_array(%values: memref<16xi32>) {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %c12 = arith.constant 12 : index
  %first = vector.load %values[%c0] : memref<16xi32>, vector<4xi32>
  %second = vector.load %values[%c4] : memref<16xi32>, vector<4xi32>
  %third = vector.load %values[%c8] : memref<16xi32>, vector<4xi32>
  %fourth = vector.load %values[%c12] : memref<16xi32>, vector<4xi32>
  %low_a = arith.minsi %first, %second : vector<4xi32>
  %high_a = arith.maxsi %first, %second : vector<4xi32>
  %low_b = arith.minsi %third, %fourth : vector<4xi32>
  %high_b = arith.maxsi %third, %fourth : vector<4xi32>
  vector.store %low_a, %values[%c0] : memref<16xi32>, vector<4xi32>
  vector.store %high_a, %values[%c4] : memref<16xi32>, vector<4xi32>
  vector.store %low_b, %values[%c8] : memref<16xi32>, vector<4xi32>
  vector.store %high_b, %values[%c12] : memref<16xi32>, vector<4xi32>
  memref.dealloc %values : memref<16xi32>
  return
}

// A move through a view of an array is a move of the array: the load at the end
// reads what the stores through the cast wrote, and the last store waits for the
// stores through the cast. The block holds the two pairs of the first test, which
// the pass reorders with three registers.
//
// CHECK-LABEL: func.func @a_view_is_the_array_of_the_view
// CHECK-SAME:    %[[ARRAY:.*]]: memref<16xi32>
// CHECK:       %[[VIEW:.*]] = memref.cast %[[ARRAY]]
// CHECK-COUNT-4: vector.store %{{.*}}, %[[VIEW]]
// CHECK:       %[[AGAIN:.*]] = vector.load %[[ARRAY]]
// CHECK-NEXT:  vector.store %[[AGAIN]], %[[ARRAY]]
func.func @a_view_is_the_array_of_the_view(%values: memref<16xi32>) {
  %c0 = arith.constant 0 : index
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %c12 = arith.constant 12 : index
  %view = memref.cast %values : memref<16xi32> to memref<?xi32>
  %first = vector.load %values[%c0] : memref<16xi32>, vector<4xi32>
  %second = vector.load %values[%c4] : memref<16xi32>, vector<4xi32>
  %third = vector.load %values[%c8] : memref<16xi32>, vector<4xi32>
  %fourth = vector.load %values[%c12] : memref<16xi32>, vector<4xi32>
  %low_a = arith.minsi %first, %second : vector<4xi32>
  %high_a = arith.maxsi %first, %second : vector<4xi32>
  %low_b = arith.minsi %third, %fourth : vector<4xi32>
  %high_b = arith.maxsi %third, %fourth : vector<4xi32>
  vector.store %low_a, %view[%c0] : memref<?xi32>, vector<4xi32>
  vector.store %high_a, %view[%c4] : memref<?xi32>, vector<4xi32>
  vector.store %low_b, %view[%c8] : memref<?xi32>, vector<4xi32>
  vector.store %high_b, %view[%c12] : memref<?xi32>, vector<4xi32>
  %again = vector.load %values[%c0] : memref<16xi32>, vector<4xi32>
  vector.store %again, %values[%c12] : memref<16xi32>, vector<4xi32>
  return
}
