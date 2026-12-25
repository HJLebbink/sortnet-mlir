// The 16-input network of data/sort-016.txt, applied by sortnet.apply and lowered
// with the pass pipeline of the AVX-512 feature set, gives the AVX-512 code: per
// layer one permute, one minimum, one mask move and
// one masked maximum, plus an aligned load and an aligned store. The array arrives
// in `rdi`, which is where the System V convention that the pipeline names on the
// function passes the array (design decision D6).

// RUN: sortnet-opt %s "%lower-cpu-avx512" | mlir-translate --mlir-to-llvmir | %llc-avx512 | FileCheck %s
// RUN: sortnet-opt %s "%lower-cpu-avx512" | mlir-translate --mlir-to-llvmir | %llc-avx512 | FileCheck %s --check-prefix=MIN
// RUN: sortnet-opt %s "%lower-cpu-avx512" | mlir-translate --mlir-to-llvmir | %llc-avx512 | FileCheck %s --check-prefix=MAX
// RUN: sortnet-opt %s "%lower-cpu-avx512" | mlir-translate --mlir-to-llvmir | %llc-avx512 | FileCheck %s --check-prefix=MASK

// CHECK-LABEL: sortnet_sort_i32_16_asc:
// CHECK:       vmovdqa64 zmm{{[0-9]+}}, zmmword ptr [rdi]
// CHECK-COUNT-9: {{vperm[dq]}}
// CHECK-NOT:   {{vperm[dq]}}
// CHECK:       vmovdqa64 zmmword ptr [rdi], zmm{{[0-9]+}}
// CHECK-NEXT:  vzeroupper
// CHECK-NEXT:  ret

// MIN-COUNT-9: vpminsd
// MIN-NOT:     vpminsd
// MAX-COUNT-9: vpmaxsd
// MAX-NOT:     vpmaxsd
// MASK-COUNT-9: kmovd
// MASK-NOT:    kmovd

func.func @sortnet_sort_i32_16_asc(%values: memref<16xi32>) {
  %c0 = arith.constant 0 : index
  %input = vector.load %values[%c0] {alignment = 64} : memref<16xi32>, vector<16xi32>
  %sorted = sortnet.apply %input {network = #sortnet.network<16, [(0,5),(1,4),(2,12),(3,13),(6,7),(8,9),(10,15),(11,14)], [(0,2),(1,10),(3,6),(4,7),(5,14),(8,11),(9,12),(13,15)], [(0,8),(1,3),(2,11),(4,13),(5,9),(6,10),(7,15),(12,14)], [(0,1),(2,4),(3,8),(5,6),(7,12),(9,10),(11,13),(14,15)], [(1,3),(2,5),(4,8),(6,9),(7,11),(10,13),(12,14)], [(1,2),(3,5),(4,11),(6,8),(7,9),(10,12),(13,14)], [(2,3),(4,5),(6,7),(8,9),(10,11),(12,13)], [(4,6),(5,7),(8,10),(9,11)], [(3,4),(5,6),(7,8),(9,10),(11,12)]>, order = ascending, signedness = signed} : vector<16xi32>
  vector.store %sorted, %values[%c0] {alignment = 64} : memref<16xi32>, vector<16xi32>
  return
}
