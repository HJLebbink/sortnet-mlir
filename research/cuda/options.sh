# options.sh holds what research/cuda/route/route.sh and research/cuda/gpu1/gpu1.sh share:
# the options the two scripts take, the LLVM tools of cargo xtask toolchain, the search for the
# CUDA toolkit, the MSVC environment, and the steps from a gpu dialect kernel to a cubin. A
# script sets `repo` and `build`, sources options.sh, defines `usage`, and calls the functions
# below. Sourcing options.sh runs nothing.

arch="sm_75"
seed=""
llvm_root=""
cuda_home=""

# variable_of names the variable that each option with a value sets. A script adds the options
# of the script alone.
declare -A variable_of=([--arch]=arch [--seed]=seed [--llvm-root]=llvm_root
  [--cuda-home]=cuda_home)

# value_option reads the option $1 with the value $2 into the variable of the option, and stops
# the run when the word names no option or holds no value. The option loop calls value_option
# with "$@" and shifts past the value.
value_option() {
  if [ -z "${variable_of["$1"]:-}" ]; then
    echo "unknown argument '$1'" >&2
  elif [ -z "${2:-}" ]; then
    echo "option $1 needs a value" >&2
  else
    printf -v "${variable_of["$1"]}" '%s' "$2"
    return
  fi
  usage >&2
  exit 2
}

# llvm_tools sets mlir_opt, mlir_translate and llc to the LLVM tools that xtask uses. `cargo
# xtask toolchain`, run in the workspace `repo`, prints the folder of the tools: --llvm-root
# when the run names one, else the newest accepted release (docs/development.md). The command
# stops with a message that names the missing tool when the folder lacks a tool.
llvm_tools() {
  local toolchain=()
  if [ -n "$llvm_root" ]; then
    toolchain=(--llvm-root "$llvm_root")
  fi
  llvm_root="$(cd "$repo" && cargo xtask toolchain "${toolchain[@]}")"
  llvm_root="$(cygpath -m "$llvm_root")"
  mlir_opt="$llvm_root/bin/mlir-opt.exe"
  mlir_translate="$llvm_root/bin/mlir-translate.exe"
  llc="$llvm_root/bin/llc.exe"
}

# cuda_tools sets cuda to the CUDA toolkit folder that holds every tool the caller names, and
# ptxas and cuobjdump to the two tools of that folder. CUDA_PATH names the toolkit that Visual
# Studio builds against, and that folder can lack ptxas, so the newest toolkit folder that
# holds the tools wins. --cuda-home names one folder and wins over the search.
cuda_tools() {
  local candidate tool found=()
  local folders=("${CUDA_PATH:-}" "/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA"/*)
  if [ -n "$cuda_home" ]; then
    folders=("$cuda_home")
  fi
  for candidate in "${folders[@]}"; do
    candidate="${candidate//\\//}"
    candidate="${candidate%/}"
    for tool in "$@"; do
      [ -f "$candidate/bin/$tool.exe" ] || continue 2
    done
    found+=("${candidate##*/}"$'\t'"$candidate")
  done
  if [ "${#found[@]}" = 0 ]; then
    echo "no CUDA toolkit with $*" >&2
    exit 1
  fi
  # A toolkit folder has the name of the version, and `sort -V` puts v9.2 in front of v13.4.
  cuda="$(printf '%s\n' "${found[@]}" | sort -V | tail -n 1 | cut -f 2)"
  echo "using CUDA in $cuda"
  ptxas="$cuda/bin/ptxas.exe"
  cuobjdump="$cuda/bin/cuobjdump.exe"
}

# vcvars64 finds the MSVC x64 environment script of Visual Studio, the script that
# tools/mlir/env.ps1 loads.
vcvars64() {
  local vswhere="/c/Program Files (x86)/Microsoft Visual Studio/Installer/vswhere.exe"
  if [ ! -f "$vswhere" ]; then
    echo "no vswhere at $vswhere" >&2
    exit 1
  fi
  local vs
  vs="$("$vswhere" -latest -prerelease -products '*' \
    -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 \
    -property installationPath)"
  cygpath -w "$vs/VC/Auxiliary/Build/vcvars64.bat"
}

# in_msvc runs the command line $2 in the build folder and in the MSVC environment, whose PATH
# holds `cl`, and keeps the output in $build/$1.log. The command runs from a batch file that cmd
# starts, for two reasons: nested quotes through `cmd //c "call \"...\""` reach cmd with the
# backslashes kept, and bash rewrites an argument such as /O2 into a path.
in_msvc() {
  local log="$build/$1.log" folder vcvars
  folder="$(cygpath -w "$build")"
  vcvars="$(vcvars64)"
  cat >"$build/$1.bat" <<BAT
@echo off
cd /d "$folder"
call "$vcvars" >nul
set TEMP=$folder
set TMP=$folder
$2
BAT
  cmd //c "$(cygpath -w "$build/$1.bat")" >"$log" 2>&1 || {
    echo "   the compiler failed, see $log" >&2
    tail -30 "$log" >&2
    return 1
  }
}

# to_cubin takes the gpu dialect kernel in the file $1 to $build/$2.ptx and $build/$2.cubin. The
# arguments behind the two name more passes for the first step.
#
# The unwrap step is needed because mlir-translate leaves the operations of a gpu.module
# alone: mlir-translate reports success and writes an LLVM module without the kernel. The
# alternative that stays inside MLIR is --gpu-module-to-binary, which runs a separate NVPTX
# back end and hides the PTX.
to_cubin() {
  local input="$1" stem="$build/$2"
  shift 2
  echo "-- mlir-opt --convert-gpu-to-nvvm $*"
  "$mlir_opt" "$input" --convert-gpu-to-nvvm "$@" >"$stem-nvvm.mlir"
  echo "-- unwrap the gpu.module"
  unwrap_gpu_module <"$stem-nvvm.mlir" >"$stem-flat.mlir"
  echo "-- mlir-translate --mlir-to-llvmir"
  "$mlir_translate" "$stem-flat.mlir" --mlir-to-llvmir -o "$stem.ll"
  echo "-- llc -mtriple=nvptx64-nvidia-cuda -mcpu=$arch"
  "$llc" -O3 -mtriple=nvptx64-nvidia-cuda "-mcpu=$arch" "$stem.ll" -o "$stem.ptx"
  echo "-- ptxas -arch=$arch"
  "$ptxas" "-arch=$arch" -O3 --verbose "$stem.ptx" -o "$stem.cubin" >"$stem-ptxas.log" 2>&1 || {
    cat "$stem-ptxas.log" >&2
    return 1
  }
  grep -E "regist|shared|bytes" "$stem-ptxas.log" | head -6 || true
  echo "   cubin $(stat -c %s "$stem.cubin") bytes"
}

# unwrap_gpu_module drops the `module` and `gpu.module` wrappers that mlir-opt prints,
# and puts the operations between the wrappers into a plain module. The function counts
# braces, and so drops exactly the two closing braces of the wrappers.
unwrap_gpu_module() {
  echo "module {"
  awk '
    {
      before = depth
      depth += gsub(/{/, "{") - gsub(/}/, "}")
      if (before == 0) next
      if (before == 1 && (depth == 0 || /gpu\.module/)) next
      if (before == 2 && depth == 1) next
      print
    }'
  echo "}"
}

# sass_counts prints the SASS instruction counts of the kernel in the file $1, split at
# the warp shuffles, and the total. $2 is the label of one line. A kernel holds one
# shuffle per crossing compare, so the instructions up to a shuffle are one layer.
sass_counts() {
  "$cuobjdump" -sass "$1" |
    awk -v label="$2" '
      /^[ \t]*\/\*[0-9a-f]+\*\/[ \t]/ { total++; layer++ }
      /SHFL/ { printf "  %s %2d: %d instructions\n", label, ++shuffles, layer; layer = 0 }
      END { printf "  total: %d SASS instructions, %d shuffles\n", total, shuffles }'
}
