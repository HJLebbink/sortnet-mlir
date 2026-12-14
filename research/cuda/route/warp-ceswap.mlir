// warp-ceswap.mlir is the smallest kernel that shows the whole route from the
// `gpu` dialect to a cubin that runs. One warp of 32 threads sorts one array of
// 32 unsigned 32-bit values with one compare-exchange layer. Lane `i` and lane
// `i xor 1` exchange the two values of the pair. The lower lane of each pair
// keeps the minimum, and the higher lane keeps the maximum. Layer 1 of
// `data/sort-032.txt` holds exactly the compare-exchanges of the kernel.
//
// The block reads the input slice of the block and writes the matching output
// slice. `blockIdx.x` picks the array, so a launch of `n` blocks sorts `n`
// arrays side by side.
//
// The two memref arguments of the kernel are one memref descriptor each.
// `--convert-gpu-to-nvvm` unpacks a memref argument into five kernel
// parameters: the base pointer, the aligned pointer, the offset, the size and
// the stride. The host passes the ten parameters one by one. The extent is
// unknown because one launch covers `n` arrays of 32 values.

gpu.module @route {
  gpu.func @ceswap(%input: memref<?xi32>, %output: memref<?xi32>) kernel {
    %c0_bits = arith.constant 0 : i32
    %c1_bits = arith.constant 1 : i32
    %c32_bits = arith.constant 32 : i32
    %lane = gpu.thread_id x
    %lane_bits = arith.index_cast %lane : index to i32
    %array = gpu.block_id x
    %array_bits = arith.index_cast %array : index to i32

    // One value per lane: lane `i` reads the element at position `i`, and the
    // block's array starts at `blockIdx.x * 32`.
    %element = arith.muli %array_bits, %c32_bits : i32
    %index = arith.addi %element, %lane_bits : i32
    %element_pos = arith.index_cast %index : i32 to index
    %value = memref.load %input[%element_pos] : memref<?xi32>

    // The partner of lane `i` is lane `i xor 1`, so both lanes of a pair hold
    // both values after the shuffle.
    %partner_value, %partner_is_valid = gpu.shuffle xor %value, %c1_bits, %c32_bits : i32
    %lower_half = arith.minui %value, %partner_value : i32
    %upper_half = arith.maxui %value, %partner_value : i32

    // The even lane of a pair is the lower position of the pair, so the even
    // lane keeps the minimum.
    %lane_is_even = arith.andi %lane_bits, %c1_bits : i32
    %keep_lower = arith.cmpi eq, %lane_is_even, %c0_bits : i32
    %sorted = arith.select %keep_lower, %lower_half, %upper_half : i32

    memref.store %sorted, %output[%element_pos] : memref<?xi32>
    gpu.return
  }
}
