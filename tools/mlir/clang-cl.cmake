# CMake toolchain file for projects that link the installed LLVM and MLIR
# libraries. tools/mlir/env.ps1 names it in CMAKE_TOOLCHAIN_FILE, so a plain
# `cmake -G Ninja ...` picks it up.
#
# The libraries hold ThinLTO bitcode and use the static C runtime, so the
# project must compile with clang-cl, link with lld-link, and use the same
# runtime. MSVC link.exe cannot read the bitcode. The tools sit first on PATH
# (env.ps1), so the plain names resolve to the toolchain's own copies.
set(CMAKE_C_COMPILER clang-cl)
set(CMAKE_CXX_COMPILER clang-cl)
set(CMAKE_LINKER lld-link)
set(CMAKE_AR llvm-lib)
set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded)
