# CMake toolchain file for projects that link the installed LLVM and MLIR
# libraries. tools/mlir/env.ps1 names clang-cl.cmake in CMAKE_TOOLCHAIN_FILE, so
# a plain `cmake -G Ninja ...` reads the toolchain file.
#
# The libraries hold ThinLTO bitcode and use the static C runtime, so a project
# must compile with clang-cl, link with lld-link, and use the static runtime.
# MSVC link.exe cannot read the bitcode. env.ps1 puts the bin folder of the
# toolchain first on PATH, so the plain names resolve to the copies of the
# toolchain.
set(CMAKE_C_COMPILER clang-cl)
set(CMAKE_CXX_COMPILER clang-cl)
set(CMAKE_LINKER lld-link)
set(CMAKE_AR llvm-lib)
set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreaded)
