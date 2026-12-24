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
# The steps, in order, are the ones the route needs:
#
#   1. to_cubin of options.sh                the gpu dialect kernel to NVVM, LLVM IR, PTX
#                                            and a cubin, which proves the PTX
#   2. cl                                    build host.cpp, the CUDA driver host
#   3. host <cubin> <kernel> <mode>          run the kernel and compare with the CPU
#   4. cuobjdump -sass                       the SASS instructions of the cubin
#
# Every artifact goes to the build folder, which git ignores:
# target/cuda-route in the cargo target folder of the repository.

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
build="$repo/target/cuda-route"
# shellcheck source=../options.sh
source "$here/../options.sh"

usage() {
  cat <<'USAGE'
usage: route.sh [<case>] [<option> ...]

  <case>            all (the default), ceswap or net32
  --arrays <n>      arrays per kernel, 1000 by default
  --seed <n>        the seed of the random input, 12345 by default
  --arch <sm>       the CUDA architecture, sm_75 by default
  --llvm-root <f>   the LLVM toolchain folder that cargo xtask toolchain
                    would otherwise pick
  --cuda-home <f>   one CUDA toolkit folder, which wins over the search
  --help            this text
USAGE
}

cases=(ceswap net32)
arrays="1000"
seed="12345"
variable_of[--arrays]=arrays

while [ "$#" -gt 0 ]; do
  case "$1" in
  --help)
    usage
    exit 0
    ;;
  all) ;;
  ceswap | net32) cases=("$1") ;;
  *)
    value_option "$@"
    shift
    ;;
  esac
  shift
done

mkdir -p "$build"
llvm_tools
cuda_tools ptxas

echo "-- cl /O2 host.cpp"
if [ ! "$build/host.exe" -nt "$here/host.cpp" ]; then
  in_msvc cl-host "cl /nologo /EHsc /O2 /W4 /std:c++17 /D_CRT_SECURE_NO_WARNINGS \
\"/I$(cygpath -w "$cuda/include")\" \"$(cygpath -w "$here/host.cpp")\" \
/link /LIBPATH:\"$(cygpath -w "$cuda/lib/x64")\" cuda.lib /OUT:host.exe"
fi

for name in "${cases[@]}"; do
  echo "== $name: $here/warp-$name.mlir"
  to_cubin "$here/warp-$name.mlir" "$name"
  echo "-- run on the GPU"
  "$build/host.exe" "$build/$name.cubin" "$name" "$name" "$arrays" "$seed"
  echo "-- cuobjdump -sass"
  sass_counts "$build/$name.cubin" "layer with shuffle"
done
