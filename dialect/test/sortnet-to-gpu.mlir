// The GPU pass turns one apply of 32 `u32` keys into a kernel that sorts many arrays in one
// launch. Two threads of a warp hold one array, each in sixteen registers, so position
// `r * 2 + lane` is register `r` of thread `lane`, and one warp holds sixteen arrays (design
// decision D11, option B). A compare whose two positions lie in one thread costs a minimum
// and a maximum and no shuffle; a compare that crosses the two threads of one array costs
// one `gpu.shuffle xor` by 1 for both ends of the compare. Where the two threads end a layer
// with different values for one register, the number of the lane picks which value the
// register takes. The function that held the apply is the spec of the kernel, so the pass
// erases the function. The network is the matrix construction of design decision D1 over two
// lanes, which `cargo xtask network matrix data/sort-016.txt --lanes 2` prints. The sizes,
// the signednesses and the key widths beside the case here have a file each:
// `sortnet-to-gpu-16.mlir`, `sortnet-to-gpu-64.mlir` and `sortnet-to-gpu-signed.mlir`.

// RUN: sortnet-opt %s --sortnet-to-gpu --mlir-use-nameloc-as-prefix | FileCheck %s

#network32 = #sortnet.network<32, [(0,10),(1,11),(2,8),(3,9),(4,24),(5,25),(6,26),(7,27),(12,14),(13,15),(16,18),(17,19),(20,30),(21,31),(22,28),(23,29)], [(0,4),(1,5),(2,20),(3,21),(6,12),(7,13),(8,14),(9,15),(10,28),(11,29),(16,22),(17,23),(18,24),(19,25),(26,30),(27,31)], [(0,16),(1,17),(2,6),(3,7),(4,22),(5,23),(8,26),(9,27),(10,18),(11,19),(12,20),(13,21),(14,30),(15,31),(24,28),(25,29)], [(0,2),(1,3),(4,8),(5,9),(6,16),(7,17),(10,12),(11,13),(14,24),(15,25),(18,20),(19,21),(22,26),(23,27),(28,30),(29,31)], [(2,6),(3,7),(4,10),(5,11),(8,16),(9,17),(12,18),(13,19),(14,22),(15,23),(20,26),(21,27),(24,28),(25,29)], [(2,4),(3,5),(6,10),(7,11),(8,22),(9,23),(12,16),(13,17),(14,18),(15,19),(20,24),(21,25),(26,28),(27,29)], [(4,6),(5,7),(8,10),(9,11),(12,14),(13,15),(16,18),(17,19),(20,22),(21,23),(24,26),(25,27)], [(8,12),(9,13),(10,14),(11,15),(16,20),(17,21),(18,22),(19,23)], [(6,8),(7,9),(10,12),(11,13),(14,16),(15,17),(18,20),(19,21),(22,24),(23,25)], [(0,31),(1,30),(2,29),(3,28),(4,27),(5,26),(6,25),(7,24),(8,23),(9,22),(10,21),(11,20),(12,19),(13,18),(14,17),(15,16)], [(0,15),(1,14),(2,13),(3,12),(4,11),(5,10),(6,9),(7,8),(17,30),(16,31),(19,28),(18,29),(21,26),(20,27),(23,24),(22,25)], [(0,7),(1,6),(2,5),(3,4),(9,14),(8,15),(11,12),(10,13),(17,22),(16,23),(19,20),(18,21),(24,31),(25,30),(26,29),(27,28)], [(0,3),(1,2),(5,6),(4,7),(9,10),(8,11),(12,15),(13,14),(17,18),(16,19),(20,23),(21,22),(24,27),(25,26),(29,30),(28,31)], [(0,1),(2,3),(4,5),(6,7),(8,9),(10,11),(12,13),(14,15),(16,17),(18,19),(20,21),(22,23),(24,25),(26,27),(28,29),(30,31)]>

func.func @sort_u32_32_asc(%first: memref<32xi32>, %count: index, %stride: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %span = arith.muli %count, %stride : index
  %values = memref.reinterpret_cast %first to offset: [0], sizes: [%span], strides: [1] : memref<32xi32> to memref<?xi32>
  scf.for %array = %c0 to %count step %c1 {
    %offset = arith.muli %array, %stride : index
    %input = vector.load %values[%offset] : memref<?xi32>, vector<32xi32>
    %sorted = sortnet.apply %input {network = #network32, order = ascending, signedness = unsigned} : vector<32xi32>
    vector.store %sorted, %values[%offset] : memref<?xi32>, vector<32xi32>
  }
  return
}

// The kernel takes the batch and the number of arrays in the batch, and reads the size of a
// block from the launch rather than assuming a size. Two threads share an array, so the lane
// of a thread is the low bit of the number of the thread, and the array of the thread is the
// rest of the number. The guard below skips a thread whose array lies past the end of the
// batch, and the kernel holds no barrier that a skipped thread would reach.

// CHECK-LABEL:   gpu.module @sortnet_gpu
// CHECK:           gpu.func @sort_u32_32_asc(%arg0: memref<?xi32>, %arg1: i32) kernel
// CHECK:           gpu.block_dim x
// CHECK:           gpu.block_id x
// CHECK:           %block_start = arith.muli
// CHECK:           gpu.thread_id x
// CHECK:           %thread = arith.addi %block_start
// CHECK:           %lane_mask = arith.constant 1 : i32
// CHECK:           %lane = arith.andi %thread, %lane_mask : i32
// CHECK:           %lane_bit = arith.andi %lane, %lane_bit_mask_1 : i32
// CHECK:           %is_upper = arith.cmpi ne, %lane_bit, %zero : i32
// CHECK:           %array = arith.divui %thread, %threads_per_array : i32
// CHECK:           %{{.*}} = arith.cmpi ult, %array, %arg1 : i32
// CHECK:           scf.if

// The sixteen registers of a thread hold the strided positions of the array of the thread,
// the layout of the matrix construction of design decision D1: one column of the matrix per
// thread.

// CHECK:           %base = arith.muli %array
// CHECK:           %start = arith.addi %base, %lane
// CHECK:           %key_r0 = memref.load %arg0
// CHECK:           %key_r15 = memref.load %arg0

// Layer 1 pairs every register with a register of the owning thread, five columns away. Both
// threads of the array want one minimum and one maximum of the two keys, so one pair of
// instructions serves the two threads and the layer holds no shuffle at all.

// CHECK:           %layer1_r0_min = arith.minui %key_r0, %key_r5 : i32
// CHECK:           %layer1_r0_max = arith.maxui %key_r0, %key_r5 : i32
// CHECK-NOT:       gpu.shuffle

// Layer 10 is the first layer whose compares cross the two threads of the array. One shuffle
// carries a key across for both ends of the compare, because the lower thread sends the key
// of the even position and the upper thread sends the key of the odd position, which is the
// key the other thread has to write. Each end then takes the minimum or the maximum of the
// key already there and the key that arrived.

// CHECK:           %layer10_r0_send = arith.select %is_upper, %layer4_r14_max, %layer4_r0_min : i32
// CHECK:           %warp_threads = arith.constant 32 : i32
// CHECK:           %layer10_r0_partner, %{{.*}} = gpu.shuffle xor %layer10_r0_send, %xor_1, %warp_threads : i32
// CHECK:           %layer10_r0_min = arith.minui %layer4_r0_min, %layer10_r0_partner : i32
// CHECK:           %layer10_r0_max = arith.maxui %layer4_r14_max, %layer10_r0_partner : i32

// The two threads of the array end layer 10 with different values for register 0, so the
// number of the lane picks which value the register takes.

// CHECK:           %layer10_r0 = arith.select %is_upper

// Every register goes back to the position the load read the register from, and the kernel
// ends with `gpu.return` outside the guard, which is what `--convert-gpu-to-nvvm` expects.
// The pass erases the function that held the apply: the module keeps only the kernel.

// CHECK:           memref.store %layer14_r0, %arg0
// CHECK:           memref.store %layer14_r15, %arg0
// CHECK:           gpu.return
// CHECK-NOT:       sortnet.apply
// CHECK-NOT:       func.func

// The kernel reaches NVVM, where the route to a cubin takes over
// (`docs/research-cuda-route.md`): the thread number comes from the launch, and the shuffles
// are warp shuffles.

// RUN: sortnet-opt %s --sortnet-to-gpu | mlir-opt --convert-gpu-to-nvvm | FileCheck %s --check-prefix=NVVM

// NVVM-LABEL: llvm.func @sort_u32_32_asc
// NVVM:       {gpu.kernel, nvvm.kernel}
// NVVM:       nvvm.read.ptx.sreg.tid.x
// NVVM:       nvvm.shfl.sync
// NVVM:       llvm.return
