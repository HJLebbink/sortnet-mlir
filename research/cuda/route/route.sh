#!/usr/bin/env bash
# route.sh builds a hand-written GPU kernel with the tools the project already
# uses. route.sh runs the kernel on an NVIDIA GeForce GTX 1630. One case at a time:
#
#   research/cuda/route/route.sh                      # both kernels
#   research/cuda/route/route.sh ceswap               # one compare-exchange layer
#   research/cuda/route/route.sh net32                # the network of data/sort-032.txt
#   research/cuda/route/route.sh --arrays 4000 --seed 999331 net32
#   research/cuda/route/route.sh --help               # every option
#
# The arrays, the seed, the architecture, the LLVM toolchain and the CUDA toolkit all
# come from the command line, and each has the default named by --help.
#
# The steps, in order, are the ones the route needs:
#
#   1. mlir-opt --convert-gpu-to-nvvm        the gpu dialect kernel to NVVM
#   2. unwrap the gpu.module                 (see the note below)
#   3. mlir-translate --mlir-to-llvmir       the LLVM dialect to LLVM IR
#   4. llc -mtriple=nvptx64-nvidia-cuda      LLVM IR to PTX for sm_75
#   5. ptxas -arch=sm_75                     PTX to a cubin, which proves the PTX
#   6. cl                                     build host.cpp, the CUDA driver host
#   7. host <cubin> <kernel> <mode>           run the kernel and compare with the CPU
#   8. cuobjdump -sass                        the SASS instructions of the cubin
#
# Step 2 is needed because mlir-translate leaves the operations of a gpu.module
# alone: mlir-translate reports success and writes an LLVM module without the
# kernel. unwrap_gpu_module moves the kernel to the top of the module, where
# mlir-translate does see the kernel. The alternative that stays inside MLIR is
# --gpu-module-to-binary, which runs a separate NVPTX back end and hides the PTX.
#
# Every artifact goes to the build folder, which git ignores:
# target/cuda-route in the cargo target folder of the repository.

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
build="$repo/target/cuda-route"
# shellcheck source=../options.sh
source "$here/../options.sh"

# usage prints what the script takes.
usage() {
  echo "usage: route.sh [<case>] [<option> ...]"
  echo
  echo "  <case>            all (the default), ceswap or net32"
  echo "  --arrays <n>      arrays per kernel, 1000 by default"
  echo "  --seed <n>        the seed of the random input, 12345 by default"
  echo "  --arch <sm>       the CUDA architecture, sm_75 by default"
  echo "  --llvm-root <f>   the LLVM toolchain folder that cargo xtask toolchain"
  echo "                    would otherwise pick"
  echo "  --cuda-home <f>   one CUDA toolkit folder, which wins over the search"
  echo "  --help            this text"
}

case_name="all"
arrays="1000"
seed="12345"
arch="sm_75"
llvm_root=""
cuda_home=""

while [ "$#" -gt 0 ]; do
  case "$1" in
  --help)
    usage
    exit 0
    ;;
  --arrays)
    need_value "$@"
    arrays="$2"
    shift
    ;;
  all | ceswap | net32)
    case_name="$1"
    ;;
  *)
    if ! shared_option "$@"; then
      echo "unknown argument '$1'" >&2
      usage >&2
      exit 2
    fi
    shift
    ;;
  esac
  shift
done

mkdir -p "$build"

llvm_tools
cuda_tools ptxas
ptxas="$cuda/bin/ptxas.exe"
cuobjdump="$cuda/bin/cuobjdump.exe"

# build_host compiles and links host.cpp with cl. The compiler runs from a batch
# file that cmd starts, for two reasons: nested quotes through `cmd //c "call
# \"...\""` reach cmd with the backslashes kept, and bash rewrites an argument
# such as /O2 into a path before cl ever sees the argument. An exe that is newer
# than the source of the exe is kept, the way gpu1.sh keeps an exe that gpu1.sh
# has already built.
build_host() {
  local host="$build/host.exe"
  if [ -f "$host" ] && [ "$host" -nt "$here/host.cpp" ]; then
    return 0
  fi
  local cuda_include cuda_lib host_source
  cuda_include="$(cygpath -w "$cuda/include")"
  cuda_lib="$(cygpath -w "$cuda/lib/x64")"
  host_source="$(cygpath -w "$here/host.cpp")"
  local bat="$build/cl-host.bat"
  {
    echo "@echo off"
    echo "cd /d \"$(cygpath -w "$build")\""
    echo "call \"$(vcvars64)\" >nul"
    echo "set TEMP=$(cygpath -w "$build")"
    echo "set TMP=$(cygpath -w "$build")"
    echo "cl /nologo /EHsc /O2 /W4 /std:c++17 /D_CRT_SECURE_NO_WARNINGS \"\
/I$cuda_include\" \"$host_source\" /link /LIBPATH:\"$cuda_lib\" cuda.lib \
/Fe:host.exe"
  } >"$bat"
  cmd //c "$(cygpath -w "$bat")" >"$build/cl.log" 2>&1 || {
    echo "   cl failed, see $build/cl.log" >&2
    cat "$build/cl.log" >&2
    return 1
  }
}

# run_case builds and checks one kernel.
run_case() {
  local case_name="$1" source kernel mode
  case "$case_name" in
  ceswap)
    source="$here/warp-ceswap.mlir"
    kernel="ceswap"
    mode="ceswap"
    ;;
  net32)
    source="$here/warp-net32.mlir"
    kernel="net32"
    mode="net32"
    ;;
  *)
    echo "unknown case '$case_name'" >&2
    return 2
    ;;
  esac

  echo "== $case_name: $source"
  local nvvm="$build/$case_name-nvvm.mlir"
  local flat="$build/$case_name-flat.mlir"
  local llvm="$build/$case_name.ll"
  local ptx="$build/$case_name.ptx"
  local cubin="$build/$case_name.cubin"

  echo "-- 1. mlir-opt --convert-gpu-to-nvvm"
  "$mlir_opt" "$source" --convert-gpu-to-nvvm >"$nvvm"

  echo "-- 2. unwrap the gpu.module"
  unwrap_gpu_module <"$nvvm" >"$flat"

  echo "-- 3. mlir-translate --mlir-to-llvmir"
  "$mlir_translate" "$flat" --mlir-to-llvmir -o "$llvm"

  echo "-- 4. llc -mtriple=nvptx64-nvidia-cuda -mcpu=$arch"
  "$llc" -O3 -mtriple=nvptx64-nvidia-cuda "-mcpu=$arch" "$llvm" -o "$ptx"

  echo "-- 5. ptxas -arch=$arch"
  "$ptxas" "-arch=$arch" -O3 "$ptx" -o "$cubin"
  ls -l "$cubin" | awk '{ print "   cubin " $5 " bytes" }'

  echo "-- 6. cl /O2 host.cpp"
  build_host
  local host="$build/host.exe"

  echo "-- 7. run on the GPU"
  "$host" "$cubin" "$kernel" "$mode" "$arrays" "$seed"

  echo "-- 8. cuobjdump -sass"
  sass_counts "$cubin" "layer with shuffle"
}

if [ "$case_name" = "all" ]; then
  run_case ceswap
  run_case net32
else
  run_case "$case_name"
fi
