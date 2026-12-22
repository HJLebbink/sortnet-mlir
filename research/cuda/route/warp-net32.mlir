// warp-net32.mlir sorts an array of 32 unsigned 32-bit values with the network
// of `data/sort-032.txt`: 14 layers, 185 compare-exchanges, one key per lane of
// one warp. The kernel is the mapping A trial of `docs/research-cuda.md`, the
// mapping that puts one key in one thread.
//
// One layer is three steps, and every lane of the warp runs the three steps:
//
// 1. Read the partner of the lane from the table `partners`. Layer `L` starts at
//    element `L * 32`. An idle lane names the lane as the partner, so the layer
//    leaves the idle lane alone.
// 2. Fetch the value of the partner with `gpu.shuffle idx`. A shuffle reads the
//    values the lanes hold before the layer, so the two lanes of a pair each see
//    the old value of the other lane.
// 3. Take the minimum and the maximum of the value of the lane and the value of
//    the partner, and keep the minimum in the lower position of the pair. The
//    lower position of the pair is the lane with the smaller number. The select
//    mask of the CPU lowering is then the comparison `lane < partner_lane`,
//    which needs no separate table.
//
// The layers appear in the order of the data file, one block each, and the value
// of a lane stays in a register through all 14 layers. The host passes the
// partner table: the permutation of the layer expansion of design decision D5,
// written one row per layer.

gpu.module @route {
  gpu.func @net32(%input: memref<?xi32>, %output: memref<?xi32>,
                  %partners: memref<?xi32>) kernel {
    %c0 = arith.constant 0 : index
    %c32_bits = arith.constant 32 : i32
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    %c96 = arith.constant 96 : index
    %c128 = arith.constant 128 : index
    %c160 = arith.constant 160 : index
    %c192 = arith.constant 192 : index
    %c224 = arith.constant 224 : index
    %c256 = arith.constant 256 : index
    %c288 = arith.constant 288 : index
    %c320 = arith.constant 320 : index
    %c352 = arith.constant 352 : index
    %c384 = arith.constant 384 : index
    %c416 = arith.constant 416 : index
    %lane = gpu.thread_id x
    %lane_bits = arith.index_cast %lane : index to i32
    %array = gpu.block_id x
    %array_bits = arith.index_cast %array : index to i32

    // One key per lane: lane `i` loads position `i` of the array of block
    // `blockIdx.x`, which starts at `blockIdx.x * 32`.
    %element = arith.muli %array_bits, %c32_bits : i32
    %index = arith.addi %element, %lane_bits : i32
    %element_pos = arith.index_cast %index : i32 to index
    %value_0 = memref.load %input[%element_pos] : memref<?xi32>

    // Layer 1: the pairs of neighbouring lanes, (0,1),(2,3), and so on.
    %slot_1 = arith.addi %lane, %c0 : index
    %partner_lane_1 = memref.load %partners[%slot_1] : memref<?xi32>
    %fetched_1, %partner_is_valid_1 = gpu.shuffle idx %value_0, %partner_lane_1, %c32_bits : i32
    %lower_1 = arith.minui %value_0, %fetched_1 : i32
    %upper_1 = arith.maxui %value_0, %fetched_1 : i32
    %is_lower_1 = arith.cmpi slt, %lane_bits, %partner_lane_1 : i32
    %value_1 = arith.select %is_lower_1, %lower_1, %upper_1 : i32

    // Layer 2: distance 2, (0,2),(1,3),(4,6),(5,7), and so on.
    %slot_2 = arith.addi %lane, %c32 : index
    %partner_lane_2 = memref.load %partners[%slot_2] : memref<?xi32>
    %fetched_2, %partner_is_valid_2 = gpu.shuffle idx %value_1, %partner_lane_2, %c32_bits : i32
    %lower_2 = arith.minui %value_1, %fetched_2 : i32
    %upper_2 = arith.maxui %value_1, %fetched_2 : i32
    %is_lower_2 = arith.cmpi slt, %lane_bits, %partner_lane_2 : i32
    %value_2 = arith.select %is_lower_2, %lower_2, %upper_2 : i32

    // Layer 3: distance 4 within each block of eight lanes.
    %slot_3 = arith.addi %lane, %c64 : index
    %partner_lane_3 = memref.load %partners[%slot_3] : memref<?xi32>
    %fetched_3, %partner_is_valid_3 = gpu.shuffle idx %value_2, %partner_lane_3, %c32_bits : i32
    %lower_3 = arith.minui %value_2, %fetched_3 : i32
    %upper_3 = arith.maxui %value_2, %fetched_3 : i32
    %is_lower_3 = arith.cmpi slt, %lane_bits, %partner_lane_3 : i32
    %value_3 = arith.select %is_lower_3, %lower_3, %upper_3 : i32

    // Layer 4: distance 8.
    %slot_4 = arith.addi %lane, %c96 : index
    %partner_lane_4 = memref.load %partners[%slot_4] : memref<?xi32>
    %fetched_4, %partner_is_valid_4 = gpu.shuffle idx %value_3, %partner_lane_4, %c32_bits : i32
    %lower_4 = arith.minui %value_3, %fetched_4 : i32
    %upper_4 = arith.maxui %value_3, %fetched_4 : i32
    %is_lower_4 = arith.cmpi slt, %lane_bits, %partner_lane_4 : i32
    %value_4 = arith.select %is_lower_4, %lower_4, %upper_4 : i32

    // Layer 5: the first layer whose partners cross the halves of the warp.
    %slot_5 = arith.addi %lane, %c128 : index
    %partner_lane_5 = memref.load %partners[%slot_5] : memref<?xi32>
    %fetched_5, %partner_is_valid_5 = gpu.shuffle idx %value_4, %partner_lane_5, %c32_bits : i32
    %lower_5 = arith.minui %value_4, %fetched_5 : i32
    %upper_5 = arith.maxui %value_4, %fetched_5 : i32
    %is_lower_5 = arith.cmpi slt, %lane_bits, %partner_lane_5 : i32
    %value_5 = arith.select %is_lower_5, %lower_5, %upper_5 : i32

    // Layer 6: 14 pairs.
    %slot_6 = arith.addi %lane, %c160 : index
    %partner_lane_6 = memref.load %partners[%slot_6] : memref<?xi32>
    %fetched_6, %partner_is_valid_6 = gpu.shuffle idx %value_5, %partner_lane_6, %c32_bits : i32
    %lower_6 = arith.minui %value_5, %fetched_6 : i32
    %upper_6 = arith.maxui %value_5, %fetched_6 : i32
    %is_lower_6 = arith.cmpi slt, %lane_bits, %partner_lane_6 : i32
    %value_6 = arith.select %is_lower_6, %lower_6, %upper_6 : i32

    // Layer 7: 12 pairs.
    %slot_7 = arith.addi %lane, %c192 : index
    %partner_lane_7 = memref.load %partners[%slot_7] : memref<?xi32>
    %fetched_7, %partner_is_valid_7 = gpu.shuffle idx %value_6, %partner_lane_7, %c32_bits : i32
    %lower_7 = arith.minui %value_6, %fetched_7 : i32
    %upper_7 = arith.maxui %value_6, %fetched_7 : i32
    %is_lower_7 = arith.cmpi slt, %lane_bits, %partner_lane_7 : i32
    %value_7 = arith.select %is_lower_7, %lower_7, %upper_7 : i32

    // Layer 8: 12 pairs.
    %slot_8 = arith.addi %lane, %c224 : index
    %partner_lane_8 = memref.load %partners[%slot_8] : memref<?xi32>
    %fetched_8, %partner_is_valid_8 = gpu.shuffle idx %value_7, %partner_lane_8, %c32_bits : i32
    %lower_8 = arith.minui %value_7, %fetched_8 : i32
    %upper_8 = arith.maxui %value_7, %fetched_8 : i32
    %is_lower_8 = arith.cmpi slt, %lane_bits, %partner_lane_8 : i32
    %value_8 = arith.select %is_lower_8, %lower_8, %upper_8 : i32

    // Layer 9: 12 pairs.
    %slot_9 = arith.addi %lane, %c256 : index
    %partner_lane_9 = memref.load %partners[%slot_9] : memref<?xi32>
    %fetched_9, %partner_is_valid_9 = gpu.shuffle idx %value_8, %partner_lane_9, %c32_bits : i32
    %lower_9 = arith.minui %value_8, %fetched_9 : i32
    %upper_9 = arith.maxui %value_8, %fetched_9 : i32
    %is_lower_9 = arith.cmpi slt, %lane_bits, %partner_lane_9 : i32
    %value_9 = arith.select %is_lower_9, %lower_9, %upper_9 : i32

    // Layer 10: 10 pairs.
    %slot_10 = arith.addi %lane, %c288 : index
    %partner_lane_10 = memref.load %partners[%slot_10] : memref<?xi32>
    %fetched_10, %partner_is_valid_10 = gpu.shuffle idx %value_9, %partner_lane_10, %c32_bits : i32
    %lower_10 = arith.minui %value_9, %fetched_10 : i32
    %upper_10 = arith.maxui %value_9, %fetched_10 : i32
    %is_lower_10 = arith.cmpi slt, %lane_bits, %partner_lane_10 : i32
    %value_10 = arith.select %is_lower_10, %lower_10, %upper_10 : i32

    // Layer 11: 10 pairs.
    %slot_11 = arith.addi %lane, %c320 : index
    %partner_lane_11 = memref.load %partners[%slot_11] : memref<?xi32>
    %fetched_11, %partner_is_valid_11 = gpu.shuffle idx %value_10, %partner_lane_11, %c32_bits : i32
    %lower_11 = arith.minui %value_10, %fetched_11 : i32
    %upper_11 = arith.maxui %value_10, %fetched_11 : i32
    %is_lower_11 = arith.cmpi slt, %lane_bits, %partner_lane_11 : i32
    %value_11 = arith.select %is_lower_11, %lower_11, %upper_11 : i32

    // Layer 12: 10 pairs.
    %slot_12 = arith.addi %lane, %c352 : index
    %partner_lane_12 = memref.load %partners[%slot_12] : memref<?xi32>
    %fetched_12, %partner_is_valid_12 = gpu.shuffle idx %value_11, %partner_lane_12, %c32_bits : i32
    %lower_12 = arith.minui %value_11, %fetched_12 : i32
    %upper_12 = arith.maxui %value_11, %fetched_12 : i32
    %is_lower_12 = arith.cmpi slt, %lane_bits, %partner_lane_12 : i32
    %value_12 = arith.select %is_lower_12, %lower_12, %upper_12 : i32

    // Layer 13: 12 pairs.
    %slot_13 = arith.addi %lane, %c384 : index
    %partner_lane_13 = memref.load %partners[%slot_13] : memref<?xi32>
    %fetched_13, %partner_is_valid_13 = gpu.shuffle idx %value_12, %partner_lane_13, %c32_bits : i32
    %lower_13 = arith.minui %value_12, %fetched_13 : i32
    %upper_13 = arith.maxui %value_12, %fetched_13 : i32
    %is_lower_13 = arith.cmpi slt, %lane_bits, %partner_lane_13 : i32
    %value_13 = arith.select %is_lower_13, %lower_13, %upper_13 : i32

    // Layer 14: 13 pairs of neighbouring lanes.
    %slot_14 = arith.addi %lane, %c416 : index
    %partner_lane_14 = memref.load %partners[%slot_14] : memref<?xi32>
    %fetched_14, %partner_is_valid_14 = gpu.shuffle idx %value_13, %partner_lane_14, %c32_bits : i32
    %lower_14 = arith.minui %value_13, %fetched_14 : i32
    %upper_14 = arith.maxui %value_13, %fetched_14 : i32
    %is_lower_14 = arith.cmpi slt, %lane_bits, %partner_lane_14 : i32
    %sorted = arith.select %is_lower_14, %lower_14, %upper_14 : i32

    memref.store %sorted, %output[%element_pos] : memref<?xi32>
    gpu.return
  }
}
