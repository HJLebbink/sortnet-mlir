# options.sh holds what research/cuda/route/route.sh and research/cuda/gpu1/gpu1.sh share:
# the options the two scripts take, the LLVM tools of cargo xtask toolchain, the search for the
# CUDA toolkit, and the MSVC environment. A script sources options.sh, defines `usage`, and
# calls the functions below. Sourcing options.sh runs nothing.

# need_value stops the run when an option is the last argument and so holds no value. The
# helper reads the arguments of the option loop, so the loop calls need_value with "$@".
need_value() {
  if [ "$#" -lt 2 ] || [ -z "$2" ]; then
    echo "option $1 needs a value" >&2
    usage >&2
    exit 2
  fi
}

# shared_option reads one option that both scripts take into arch, seed, llvm_root or
# cuda_home. The option loop calls shared_option with "$@" and shifts past the value when
# shared_option returns 0. shared_option returns 1 for a word that names none of the shared
# options, and leaves the word to the script.
shared_option() {
  case "$1" in
  --arch)
    need_value "$@"
    arch="$2"
    ;;
  --seed)
    need_value "$@"
    seed="$2"
    ;;
  --llvm-root)
    need_value "$@"
    llvm_root="$2"
    ;;
  --cuda-home)
    need_value "$@"
    cuda_home="$2"
    ;;
  *)
    return 1
    ;;
  esac
}

# llvm_tools sets llvm_root, mlir_opt, mlir_translate and llc to the LLVM tools that xtask
# uses. `cargo xtask toolchain`, run in the workspace `repo`, prints the folder of the tools:
# --llvm-root when the run names one, else the newest accepted release (docs/development.md).
# llvm_tools stops with a message that names the missing tool when the folder lacks a tool.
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

# cuda_tools sets cuda to the CUDA toolkit folder that holds every tool the caller names,
# such as ptxas. CUDA_PATH names the toolkit that Visual Studio builds against, and that
# folder can lack ptxas, so the newest toolkit folder that holds the tools wins. --cuda-home
# names one folder and wins over the search.
cuda_tools() {
  cuda=""
  local candidate tool holds_all wanted=""
  for tool in "$@"; do
    wanted="${wanted:+$wanted and }bin/$tool.exe"
  done
  for candidate in "$cuda_home" "${CUDA_PATH:-}" \
    "/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA"/*; do
    candidate="${candidate//\\//}"
    candidate="${candidate/c:/C:}"
    holds_all=1
    for tool in "$@"; do
      [ -f "$candidate/bin/$tool.exe" ] || holds_all=0
    done
    if [ "$holds_all" = 1 ]; then
      if [ -z "$cuda" ] || [[ "$candidate" > "$cuda" ]]; then
        cuda="$candidate"
      fi
    fi
  done
  if [ -z "$cuda" ]; then
    echo "no CUDA toolkit with $wanted" >&2
    exit 1
  fi
  echo "using CUDA in $cuda"
}

# vcvars64 finds the MSVC x64 environment script of Visual Studio, the script that
# tools/mlir/env.ps1 loads. The script answers the question of where `cl` is, and nvcc starts
# the host compiler from the PATH that the script sets.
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

# unwrap_gpu_module drops the `module` and `gpu.module` wrappers that mlir-opt prints,
# and puts the operations between the wrappers into a plain module. The function counts
# braces, and so drops exactly the two closing braces of the wrappers.
unwrap_gpu_module() {
  {
    echo "module {"
    awk '
      BEGIN { depth = 0 }
      {
        before = depth
        opens = gsub(/{/, "{", $0)
        closes = gsub(/}/, "}", $0)
        depth = before + opens - closes
        if (before == 0) next
        if (before == 1 && $0 ~ /gpu\.module/) next
        if (before == 1 && depth == 0) next
        if (before == 2 && depth == 1) next
        print
      }'
    echo "}"
  }
}

# sass_counts prints the SASS instruction counts of the kernel in the file $1, split at
# the warp shuffles, and the total. $2 is the label of one line. A kernel holds one
# shuffle per crossing compare, so the instructions up to a shuffle are one layer. The
# caller sets $cuobjdump.
sass_counts() {
  "$cuobjdump" -sass "$1" |
    awk -v label="$2" '
      { if ($0 ~ /^[ \t]*\/\*[0-9a-f]+\*\/[ \t]/) { total++; layer++ } }
      /SHFL/ { printf "  %s %2d: %d instructions\n", label, ++shuffles, layer; layer = 0 }
      END {
        printf "  total: %d SASS instructions, %d shuffles\n", total, shuffles
      }'
}
