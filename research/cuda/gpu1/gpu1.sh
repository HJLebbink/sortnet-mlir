#!/usr/bin/env bash
# gpu1.sh takes the kernel of the pass --sortnet-to-gpu to an NVIDIA GeForce GTX
# 1630 and compares the kernel with the hand-written kernel of one case.
#
#   research/cuda/gpu1/gpu1.sh                      # the 32-key u32 case
#   research/cuda/gpu1/gpu1.sh u32_64_asc            # one case of the table below
#   research/cuda/gpu1/gpu1.sh --all                 # every case of the table
#   research/cuda/gpu1/gpu1.sh --all --compare       # and the hand-written kernel of each
#   research/cuda/gpu1/gpu1.sh u32_32_asc --no-time  # the check only
#   research/cuda/gpu1/gpu1.sh --help                # every option
#
# The command line names everything a run needs: the architecture, the arrays of the check,
# the LLVM toolchain, the CUDA toolkit and the dialect build folder. --help lists every
# option with the default of the option.
#
# A case names the keys of one array, the key, the signedness of the key and the order. The
# threads of one array and the keys of one thread follow from the size, the way the pass
# derives the two: sixteen keys per thread from 32 keys up, and half the array below that.
#
# The table names a hand-written kernel of one shape, when the trials of
# research/cuda/build.ps1 hold such a kernel. The mapping B row of a size is that kernel
# while the keys are unsigned, ascending and of the width that the row was built for. net.cuh
# compares two keys with `<` and map_b.cu instantiates only the unsigned widths, so a signed
# or a descending case has no hand-written kernel beside the case, and the run says so.
#
# The lowering steps are the steps of research/cuda/route/route.sh, in that order:
#
#   1. sortnet-opt --sortnet-to-gpu          the apply to a gpu.func kernel
#   2. mlir-opt --convert-gpu-to-nvvm        the gpu dialect to NVVM, and the control flow
#                                            to branches the LLVM dialect knows
#   3. unwrap the gpu.module                 (the note in route.sh says why)
#   4. mlir-translate --mlir-to-llvmir       the LLVM dialect to LLVM IR
#   5. llc -mtriple=nvptx64-nvidia-cuda      LLVM IR to PTX for sm_75
#   6. ptxas -arch=sm_75                     PTX to a cubin
#   7. nvcc gpu1.cu                          the host that loads the cubin
#   8. gpu1                                  the four patterns, then the timing
#
# Step 2 adds the two control-flow steps because the kernel holds one `scf.if`, the guard
# that skips a thread whose array lies past the end of the batch. mlir-translate stops at
# `scf.if`, and at the `cf.cond_br` that stands in place of the guard, so the two become llvm
# ops in one pass pipeline.
#
# Step 8 runs the harness of research/cuda/common.cuh: the harness checks random, all-equal,
# sorted and reversed input against std::sort, and only then times. The check runs on the
# array count of --check-arrays, one million by default. The timing uses the default counts
# of the harness: 20 repetitions after 5 warmups, 3 batches, the shortest kept, and one
# array count that fills the byte budget, which is 1 048 576 arrays of 32 keys of 32 bits at
# the default 128 MiB.
#
# --compare builds the hand-written mapping B kernel of one shape with
# research/cuda/build.ps1 and runs that kernel through one harness in one run, so the two
# rows of a pair come from one process on one GPU.
#
# Every artifact goes to the build folder, never into the worktree:
# C:/Temp/sort-network-mlir/research-gpu1.

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
build="C:/Temp/sort-network-mlir/research-gpu1"
# shellcheck source=../options.sh
source "$here/../options.sh"

# usage prints what the script takes.
usage() {
  echo "usage: gpu1.sh [<case> | --all ...] [<option> ...]"
  echo
  echo "  <case>             one case of the table, such as u32_32_asc"
  echo "  --all              every case of the table"
  echo "  --compare          also run the hand-written kernel of the same shape"
  echo "  --no-time          the check only, no timing"
  echo "  --arch <sm>        the CUDA architecture, sm_75 by default"
  echo "  --check-arrays <n> arrays the check runs on, 1000000 by default"
  echo "  --seed <n>         the seed of the arrays, which the program fixes by default"
  echo "  --llvm-root <f>   the LLVM toolchain folder that cargo xtask toolchain"
  echo "                     would otherwise pick"
  echo "  --cuda-home <f>    one CUDA toolkit folder, which wins over the search"
  echo "  --dialect <f>      the folder that holds the dialect's sortnet-opt, which is"
  echo "                     the build folder of this workspace by default"
  echo "  --help             this text"
}

arch="sm_75"
check_arrays="1000000"
# The seed the run names. The value stays empty when the run keeps the seed the program fixes,
# so that the script holds no second copy of that number.
seed=""
compare=0
time_it=1
llvm_root=""
cuda_home=""
# The dialect build folder of the workspace, which is where cargo xtask builds the dialect
# that holds sortnet-opt (xtask/src/dialect.rs names the folder after the workspace folder).
dialect="C:/Temp/sort-network-mlir/dialect-$(basename "$repo")"
cases=(u32_32_asc)

# case_params prints the row of one case, as seven words:
#   <keys> <column sorter> <key> <signedness> <order> <hand-written kernel> <width of the key>
# The column sorter is the file of data/ whose network the matrix construction of design
# decision D1 repeats over the threads of one array, which is how build.ps1 names the file.
case_params() {
  case "$1" in
  u32_16_asc) echo "16 sort-008 u32 unsigned ascending net_16_k8 32" ;;
  u32_32_asc) echo "32 sort-016 u32 unsigned ascending net_32_k16 32" ;;
  u32_64_asc) echo "64 sort-016 u32 unsigned ascending net_64_k16 32" ;;
  u32_16_desc) echo "16 sort-008 u32 unsigned descending none 0" ;;
  u32_32_desc) echo "32 sort-016 u32 unsigned descending none 0" ;;
  u32_64_desc) echo "64 sort-016 u32 unsigned descending none 0" ;;
  i32_16_asc) echo "16 sort-008 i32 signed ascending none 0" ;;
  i32_32_asc) echo "32 sort-016 i32 signed ascending none 0" ;;
  i32_64_asc) echo "64 sort-016 i32 signed ascending none 0" ;;
  i32_16_desc) echo "16 sort-008 i32 signed descending none 0" ;;
  i32_32_desc) echo "32 sort-016 i32 signed descending none 0" ;;
  i32_64_desc) echo "64 sort-016 i32 signed descending none 0" ;;
  u64_64_asc) echo "64 sort-016 u64 unsigned ascending net_64_k16 64" ;;
  u64_64_desc) echo "64 sort-016 u64 unsigned descending none 0" ;;
  i64_64_asc) echo "64 sort-016 i64 signed ascending none 0" ;;
  i64_64_desc) echo "64 sort-016 i64 signed descending none 0" ;;
  *)
    echo "unknown case '$1'" >&2
    return 1
    ;;
  esac
}

# all_cases lists the table in the order the report reads.
all_cases() {
  echo u32_16_asc u32_32_asc u32_64_asc i32_16_asc i32_32_asc i32_64_asc u32_16_desc \
    u32_32_desc u32_64_desc i32_16_desc i32_32_desc i32_64_desc u64_64_asc i64_64_asc \
    u64_64_desc i64_64_desc
}

while [ "$#" -gt 0 ]; do
  case "$1" in
  --help)
    usage
    exit 0
    ;;
  --compare) compare=1 ;;
  --no-time) time_it=0 ;;
  --all) cases=($(all_cases)) ;;
  --check-arrays)
    need_value "$@"
    check_arrays="$2"
    shift
    ;;
  --dialect)
    need_value "$@"
    dialect="$2"
    shift
    ;;
  *)
    if shared_option "$@"; then
      shift
    elif case_params "$1" >/dev/null 2>&1; then
      cases=("$1")
    else
      echo "unknown argument '$1'" >&2
      usage >&2
      exit 2
    fi
    ;;
  esac
  shift
done

# The option of the program that names the seed, which is empty when the run names none.
seed_args=()
if [ -n "$seed" ]; then
  seed_args=("--seed=$seed")
fi

mkdir -p "$build"

# The dialect build holds sortnet-opt, which is the only tool here that knows the sortnet
# dialect. --dialect names that folder.
sortnet_opt="$dialect/bin/sortnet-opt.exe"
if [ ! -x "$sortnet_opt" ]; then
  echo "no sortnet-opt in $dialect/bin (run cargo xtask test-mlir)" >&2
  exit 1
fi

llvm_tools
cuda_tools ptxas nvcc
ptxas="$cuda/bin/ptxas.exe"
nvcc="$cuda/bin/nvcc.exe"
cuobjdump="$cuda/bin/cuobjdump.exe"

# write_input writes the module the pass reads: one function of one apply, batch shaped so
# that the pass has a name to give the kernel, and prints the path of the module. The network
# is the matrix construction of design decision D1 over the threads of one array, which cargo
# xtask prints, so the layers live in data/ only. The element type is the storage of the key:
# the pass reads the signedness from the apply, not from the type of the memory.
write_input() {
  local name="$1" keys="$2" base="$3" element="$4" order="$5" signedness="$6" lanes="$7"
  local matrix="$build/matrix_${base}_${lanes}.txt"
  (cd "$repo" && cargo xtask network matrix "data/$base.txt" --lanes "$lanes") \
    >"$matrix" 2>"$build/matrix.log" || {
    echo "cargo xtask network matrix failed, see $build/matrix.log" >&2
    return 1
  }
  local layers
  layers="$(awk '
    BEGIN { ORS = "" }
    {
      text = $0
      sub(/#.*/, "", text)
      gsub(/[ \t]/, "", text)
      if (text == "") next
      if (seen) printf ", "
      printf "%s", text
      seen = 1
    }' "$matrix")"
  if [ -z "$layers" ]; then
    echo "cargo xtask network matrix returned no layers" >&2
    return 1
  fi
  local input="$build/input_$name.mlir"
  cat >"$input" <<MLIR
module {
  func.func @${kernel_name}(%first: memref<${keys}x${element}>, %count: index, %stride: index) {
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
  echo "$input"
}

# gpu_idle prints what the card is doing just before a run, so that a row comes with the
# evidence that no other process held the card.
gpu_idle() {
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader ||
    echo "   gpu: nvidia-smi answered nothing"
}

# build_host compiles gpu1.cu with nvcc for one case, whose -D flags come in the arguments.
# The compiler runs from a batch file that cmd starts, for the two reasons route.sh gives:
# nested quotes through cmd keep the backslashes of the quotes, and bash rewrites an argument
# such as /O2 into a path. The build keeps an exe newer than the source and the script,
# because the cases of the table differ only in the -D flags.
build_host() {
  local exe="$1"
  shift
  if [ -f "$exe" ] && [ "$exe" -nt "$here/gpu1.cu" ] && [ "$exe" -nt "$here/gpu1.sh" ]; then
    return 0
  fi
  local cuda_include cccl repo_unix outdir
  cuda_include="$(cygpath -w "$cuda/include")"
  cccl="$(cygpath -w "$cuda/include/cccl")"
  repo_unix="$(cygpath -w "$repo")"
  outdir="$(cygpath -w "$build")"
  local source
  source="$(cygpath -w "$here/gpu1.cu")"
  local bat
  bat="$build/nvcc_$(basename "$exe" .exe).bat"
  {
    echo "@echo off"
    echo "cd /d \"$outdir\""
    echo "call \"$(vcvars64)\" >nul"
    echo "set TEMP=$(cygpath -w "$build")"
    echo "set TMP=$(cygpath -w "$build")"
    echo "\"$(cygpath -w "$nvcc")\" -arch=compute_75 -code=sm_75 -O3 -std=c++17 \
--resource-usage -Xcompiler=/Zc:preprocessor,/utf-8 \
-I\"$repo_unix/research/cuda\" -I\"$outdir\" -I\"$cccl\" \
$* \
-o \"$outdir/$(basename "$exe")\" \"$source\""
  } >"$bat"
  cmd //c "$(cygpath -w "$bat")" >"$build/nvcc_$(basename "$exe" .exe).log" 2>&1 || {
    echo "   nvcc failed, see $build/nvcc_$(basename "$exe" .exe).log" >&2
    tail -30 "$build/nvcc_$(basename "$exe" .exe).log" >&2
    return 1
  }
  grep -E "Used [0-9]+ registers|register allocation table" \
    "$build/nvcc_$(basename "$exe" .exe).log" | head -4 || true
}

# run_case lowers one case, checks the kernel over the four patterns, times the kernel, and
# times the hand-written kernel of one shape beside the kernel when --compare asks for one.
run_case() {
  local name="$1"
  local keys base key signedness order ref ref_widths
  read -r keys base key signedness order ref ref_widths <<<"$(case_params "$name")"
  local element=i32
  local bits=32
  if [ "$key" = u64 ] || [ "$key" = i64 ]; then
    element=i64
    bits=64
  fi
  local signed=0
  if [ "$signedness" = signed ]; then
    signed=1
  fi
  local descending=0
  local order_word=ascending
  if [ "$order" = descending ]; then
    descending=1
    order_word=descending
  fi
  # The geometry the pass derives from the size, which the host derives again: sixteen keys
  # per thread from 32 keys up, and half the array below that.
  local keys_per_thread=16
  if [ "$keys" -lt 32 ]; then
    keys_per_thread=$((keys / 2))
  fi
  local lanes=$((keys / keys_per_thread))
  # The pass names the kernel after the function that held the apply, which is the single
  # function write_input writes.
  local kernel_name="sort_${key}_${keys}_$(
    if [ "$descending" = 1 ]; then
      echo desc
    else
      echo asc
    fi
  )"

  echo "================ case $name: $keys keys of $key, $order, $keys_per_thread keys" \
    "per thread on $lanes threads"
  echo "-- 1. sortnet-opt --sortnet-to-gpu"
  local input
  input="$(write_input "$name" "$keys" "$base" "$element" "$order_word" "$signedness" \
    "$lanes")"
  "$sortnet_opt" "$input" --sortnet-to-gpu >"$build/kernel_$name.mlir"
  local shuffles
  shuffles="$(grep -c "gpu.shuffle xor" "$build/kernel_$name.mlir" || true)"
  echo "   kernel: $shuffles warp shuffles, one for each compare that crosses"

  echo "-- 2. mlir-opt --convert-gpu-to-nvvm --convert-scf-to-cf --convert-cf-to-llvm"
  "$mlir_opt" "$build/kernel_$name.mlir" --convert-gpu-to-nvvm --convert-scf-to-cf \
    --convert-cf-to-llvm >"$build/nvvm_$name.mlir"

  echo "-- 3. unwrap the gpu.module"
  unwrap_gpu_module <"$build/nvvm_$name.mlir" >"$build/flat_$name.mlir"

  echo "-- 4. mlir-translate --mlir-to-llvmir"
  "$mlir_translate" "$build/flat_$name.mlir" --mlir-to-llvmir -o "$build/kernel_$name.ll"

  echo "-- 5. llc -mtriple=nvptx64-nvidia-cuda -mcpu=$arch"
  "$llc" -O3 -mtriple=nvptx64-nvidia-cuda "-mcpu=$arch" "$build/kernel_$name.ll" \
    -o "$build/kernel_$name.ptx"

  echo "-- 6. ptxas -arch=$arch"
  "$ptxas" "-arch=$arch" -O3 --verbose "$build/kernel_$name.ptx" \
    -o "$build/gpu1_$name.cubin" 2>&1 |
    grep -E "regist|shared|bytes" | head -6
  ls -l "$build/gpu1_$name.cubin" | awk '{ print "   cubin " $5 " bytes" }'

  echo "-- 7. nvcc gpu1.cu"
  build_host "$build/gpu1_$name.exe" \
    "-DSORTNET_KEYS=$keys" "-DSORTNET_LANES=$lanes" "-DSORTNET_BITS=$bits" \
    "-DSORTNET_SIGNED=$signed" "-DSORTNET_DESCENDING=$descending"

  echo "-- 8. the four patterns, then the timing"
  gpu_idle
  # The host loads the cubin by name, which the driver API needs and the runtime does not,
  # so the script names the image and the kernel inside the image on the program's command
  # line.
  if [ "$time_it" = 1 ]; then
    "$build/gpu1_$name.exe" --cubin="$build/gpu1_$name.cubin" --kernel="$kernel_name" \
      --check-arrays="$check_arrays" "${seed_args[@]}"
  else
    "$build/gpu1_$name.exe" --cubin="$build/gpu1_$name.cubin" --kernel="$kernel_name" \
      --check-arrays="$check_arrays" "${seed_args[@]}" --reps=1 --warmup=0 --batches=1
  fi

  echo "-- cuobjdump -sass of the generated kernel"
  sass_counts "$build/gpu1_$name.cubin" "block between shuffles"

  if [ "$compare" = 1 ]; then
    if [ "$ref" = none ]; then
      echo "== no hand-written kernel of this case: net.cuh compares two keys with \`<\`," \
        "always to the lower position, and map_b.cu instantiates only the unsigned widths, so" \
        "research/cuda/build.ps1 builds no signed and no descending row"
    else
      echo "== the hand-written kernel of the same case: $ref at $ref_widths bits"
      # build.ps1 writes the compare list of the row from the matrix construction and builds
      # map_b.cu against the list, which is the kernel the pass has to match. Without -Run
      # build.ps1 only builds, so that the width of the case here is the width that runs.
      powershell -NoProfile -ExecutionPolicy Bypass -File \
        "$(cygpath -w "$repo/research/cuda/build.ps1")" \
        -Only "$ref" -OutDir "$(cygpath -w "$build")" -Arch "${arch#sm_}"
      gpu_idle
      "$build/b_$ref.exe" --widths="$ref_widths"
      echo "-- cuobjdump -sass of the hand-written kernel"
      sass_counts "$build/b_$ref.exe" "block between shuffles"
    fi
  fi
}

for name in "${cases[@]}"; do
  run_case "$name"
done

echo "artifacts in $build"
