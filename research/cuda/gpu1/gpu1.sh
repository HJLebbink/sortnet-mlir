#!/usr/bin/env bash
# gpu1.sh takes the kernel of the pass --sortnet-to-gpu to an NVIDIA GeForce GTX
# 1630 and compares the kernel with the hand-written kernel of one case.
#
#   research/cuda/gpu1/gpu1.sh                      # the 32-key u32 case
#   research/cuda/gpu1/gpu1.sh u32_64_asc            # one case
#   research/cuda/gpu1/gpu1.sh --all                 # every case
#   research/cuda/gpu1/gpu1.sh --all --compare       # and the hand-written kernel of each
#   research/cuda/gpu1/gpu1.sh u32_32_asc --no-time  # the check only
#   research/cuda/gpu1/gpu1.sh --help                # every option
#
# A case names the key, the keys of one array and the order. The threads of one array and the
# keys of one thread follow from the size, the way the pass derives the two: sixteen keys per
# thread from 32 keys up, and half the array below that.
#
# The steps:
#
#   1. sortnet-opt --sortnet-to-gpu          the apply to a gpu.func kernel
#   2. to_cubin of options.sh                the kernel to NVVM, LLVM IR, PTX and a cubin
#   3. nvcc gpu1.cu                          the host that loads the cubin
#   4. gpu1                                  the four patterns, then the timing
#   5. cuobjdump -sass                       the SASS instructions of the cubin
#
# Step 2 adds two control-flow passes because the kernel holds one `scf.if`, the guard that
# skips a thread whose array lies past the end of the batch. mlir-translate stops at
# `scf.if`, and at the `cf.cond_br` that stands in place of the guard, so the two become llvm
# ops in one pass pipeline.
#
# Step 4 runs the harness of research/cuda/common.cuh with the default counts of the harness.
#
# --compare builds the hand-written mapping B kernel of one shape with
# research/cuda/build.ps1 and runs that kernel through one harness in one run, so the two
# rows of a pair come from one process on one GPU. net.cuh compares two keys with `<` and
# map_b.cu instantiates only the unsigned widths, so a signed or a descending case has no
# hand-written kernel beside the case, and the run says so.
#
# Every artifact goes to the build folder, which git ignores:
# target/research-gpu1 in the cargo target folder of the repository.

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
build="$repo/target/research-gpu1"
# shellcheck source=../options.sh
source "$here/../options.sh"

usage() {
  cat <<'USAGE'
usage: gpu1.sh [<case> | --all ...] [<option> ...]

  <case>             one case, such as u32_32_asc
  --all              every case
  --compare          also run the hand-written kernel of the same shape
  --no-time          the check only, no timing
  --arch <sm>        the CUDA architecture, sm_75 by default
  --check-arrays <n> arrays the check runs on, 1000000 by default
  --seed <n>         the seed of the arrays, which the program fixes by default
  --llvm-root <f>    the LLVM toolchain folder that cargo xtask toolchain
                     would otherwise pick
  --cuda-home <f>    one CUDA toolkit folder, which wins over the search
  --dialect <f>      the folder that holds the dialect's sortnet-opt, which is
                     the build folder of this workspace by default
  --help             this text
USAGE
}

check_arrays="1000000"
compare=0
harness=()
# The dialect build folder of the workspace, which is where cargo xtask builds the dialect
# that holds sortnet-opt (xtask/src/dialect.rs names the folder after the workspace folder).
dialect="$repo/target/dialect-$(basename "$repo")"
variable_of+=([--check-arrays]=check_arrays [--dialect]=dialect)

# The cases of the pass, in the order the report reads.
all_cases=({u32,i32}_{16,32,64}_asc {u32,i32}_{16,32,64}_desc {u64,i64}_64_asc
  {u64,i64}_64_desc)
cases=(u32_32_asc)

while [ "$#" -gt 0 ]; do
  case "$1" in
  --help)
    usage
    exit 0
    ;;
  --compare) compare=1 ;;
  --no-time) harness=(--reps=1 --warmup=0 --batches=1) ;;
  --all) cases=("${all_cases[@]}") ;;
  *)
    if [[ " ${all_cases[*]} " == *" $1 "* ]]; then
      cases=("$1")
    else
      value_option "$@"
      shift
    fi
    ;;
  esac
  shift
done
# The script holds no copy of the seed that the program fixes.
if [ -n "$seed" ]; then
  harness+=("--seed=$seed")
fi

mkdir -p "$build"

sortnet_opt="$dialect/bin/sortnet-opt.exe"
if [ ! -x "$sortnet_opt" ]; then
  echo "no sortnet-opt in $dialect/bin (run cargo xtask test-mlir)" >&2
  exit 1
fi
llvm_tools
cuda_tools ptxas nvcc

# write_input prints the module the pass reads: one function $1 of one apply over $2 keys of
# the element $3 in the order $4 with the signedness $5, batch shaped so that the pass has a
# name to give the kernel. The network is the matrix construction of design decision D1 over
# the $6 threads of one array, which cargo xtask prints, so the layers live in data/ only. The
# pass reads the signedness from the apply, not from the type of the memory.
write_input() {
  local kernel="$1" keys="$2" element="$3" order="$4" signedness="$5" lanes="$6"
  local sorter layers
  sorter="$(printf 'data/sort-%03d.txt' $((keys / lanes)))"
  layers="$(cd "$repo" && cargo xtask network matrix "$sorter" --lanes "$lanes" |
    sed 's/#.*//; s/[ \t\r]//g; /^$/d' | paste -sd,)"
  cat <<MLIR
module {
  func.func @${kernel}(%first: memref<${keys}x${element}>, %count: index, %stride: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %span = arith.muli %count, %stride : index
    %values = memref.reinterpret_cast %first to offset: [0], sizes: [%span], strides: [1] :
      memref<${keys}x${element}> to memref<?x${element}>
    scf.for %array = %c0 to %count step %c1 {
      %offset = arith.muli %array, %stride : index
      %input = vector.load %values[%offset] : memref<?x${element}>, vector<${keys}x${element}>
      %sorted = sortnet.apply %input {network = #sortnet.network<${keys}, $layers>,
        order = ${order}, signedness = ${signedness}} : vector<${keys}x${element}>
      vector.store %sorted, %values[%offset] : memref<?x${element}>, vector<${keys}x${element}>
    }
    return
  }
}
MLIR
}

# gpu_idle prints what the card is doing just before a run, so that a row comes with the
# evidence that no other process held the card.
gpu_idle() {
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader ||
    echo "   gpu: nvidia-smi answered nothing"
}

# build_host compiles gpu1.cu with nvcc into gpu1_$1.exe, with the -D flags in the other
# arguments. The build keeps an exe newer than the two sources and the script, because the
# cases differ only in the -D flags.
build_host() {
  local name="gpu1_$1"
  shift
  if [ "$build/$name.exe" -nt "$here/gpu1.cu" ] && [ "$build/$name.exe" -nt "$here/gpu1.sh" ] &&
    [ "$build/$name.exe" -nt "$here/../common.cuh" ]; then
    return 0
  fi
  in_msvc "nvcc_$name" "\"$(cygpath -w "$cuda/bin/nvcc.exe")\" -arch=compute_75 -code=sm_75 \
-O3 -std=c++17 --resource-usage -Xcompiler=/Zc:preprocessor,/utf-8 -DNOMINMAX \
-I\"$(cygpath -w "$repo/research/cuda")\" -I\"$(cygpath -w "$cuda/include/cccl")\" $* \
-o $name.exe \"$(cygpath -w "$here/gpu1.cu")\""
  grep -E "Used [0-9]+ registers|register allocation table" "$build/nvcc_$name.log" |
    head -4 || true
}

# run_case lowers one case, checks the kernel over the four patterns, times the kernel, and
# times the hand-written kernel of one shape beside the kernel when --compare asks for one.
run_case() {
  local name="$1" key keys direction
  IFS=_ read -r key keys direction <<<"$name"
  local bits="${key#?}" signed=0 signedness=unsigned descending=0 order=ascending
  if [ "${key%%[0-9]*}" = i ]; then
    signed=1 signedness=signed
  fi
  if [ "$direction" = desc ]; then
    descending=1 order=descending
  fi
  local keys_per_thread=$((keys < 32 ? keys / 2 : 16))
  local lanes=$((keys / keys_per_thread))
  # The pass names the kernel after the function that held the apply.
  local kernel="sort_$name"

  echo "================ case $name: $keys keys of $key, $order, $keys_per_thread keys" \
    "per thread on $lanes threads"
  echo "-- sortnet-opt --sortnet-to-gpu"
  write_input "$kernel" "$keys" "i$bits" "$order" "$signedness" "$lanes" >"$build/input_$name.mlir"
  "$sortnet_opt" "$build/input_$name.mlir" --sortnet-to-gpu >"$build/kernel_$name.mlir"
  echo "   kernel: $(grep -c "gpu.shuffle xor" "$build/kernel_$name.mlir" || true) warp" \
    "shuffles, one for each compare that crosses"
  to_cubin "$build/kernel_$name.mlir" "$name" --convert-scf-to-cf --convert-cf-to-llvm

  echo "-- nvcc gpu1.cu"
  build_host "$name" "-DSORTNET_KEYS=$keys" "-DSORTNET_LANES=$lanes" "-DSORTNET_BITS=$bits" \
    "-DSORTNET_SIGNED=$signed" "-DSORTNET_DESCENDING=$descending"

  echo "-- the four patterns, then the timing"
  gpu_idle
  "$build/gpu1_$name.exe" --cubin="$build/$name.cubin" --kernel="$kernel" \
    --check-arrays="$check_arrays" "${harness[@]}"

  echo "-- cuobjdump -sass of the generated kernel"
  sass_counts "$build/$name.cubin" "block between shuffles"

  if [ "$compare" = 0 ]; then
    return
  fi
  if [ "$signed$descending" != 00 ]; then
    echo "== no hand-written kernel of a signed or a descending case"
    return
  fi
  local config="net_${keys}_k${keys_per_thread}"
  echo "== the hand-written kernel of the same case: $config at $bits bits"
  # Without -Run build.ps1 only builds, so that the width of the case here is the width that
  # runs.
  powershell -NoProfile -ExecutionPolicy Bypass -File \
    "$(cygpath -w "$repo/research/cuda/build.ps1")" \
    -Only "$config" -OutDir "$(cygpath -w "$build")" -Arch "${arch#sm_}" \
    -CudaRoot "$(cygpath -w "$cuda")"
  gpu_idle
  "$build/b_$config.exe" --widths="$bits"
  echo "-- cuobjdump -sass of the hand-written kernel"
  sass_counts "$build/b_$config.exe" "block between shuffles"
}

for name in "${cases[@]}"; do
  run_case "$name"
done

echo "artifacts in $build"
