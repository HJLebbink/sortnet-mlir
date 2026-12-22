# The sortnet dialect, its passes and the driver sortnet-opt. `cargo xtask
# test-mlir` builds it; docs/development.md shows the build by hand. The layout follows
# MLIR's standalone example.
cmake_minimum_required(VERSION 3.20)
project(sortnet-dialect LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17 CACHE STRING "The C++ standard; LLVM's headers need 17")

find_package(MLIR REQUIRED CONFIG)
message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")

set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/bin)
set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/lib)
set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
# Warnings stop the build (docs/code-style.md). HandleLLVMOptions turns the warnings
# on and reads this switch.
set(LLVM_ENABLE_WERROR ON)
# Applies the compiler flags of the LLVM build, such as RTTI off.
include(HandleLLVMOptions)

# The LLVM and MLIR headers are system headers, so their own warnings stay out.
if(MSVC)
  add_compile_options(/external:W0)
endif()
include_directories(SYSTEM ${LLVM_INCLUDE_DIRS})
include_directories(SYSTEM ${MLIR_INCLUDE_DIRS})
include_directories(${PROJECT_SOURCE_DIR}/include)
include_directories(${PROJECT_BINARY_DIR}/include)
link_directories(${LLVM_BUILD_LIBRARY_DIR})
# ${LLVM_DEFINITIONS} is one string that holds every definition joined by spaces.
# Passed as it stands, CMake defines each macro that carries a value twice, once
# again inside the quoted rest of the string, and the warning stops the build.
# Splitting the string first gives one definition per argument, as MLIR's
# standalone example does.
separate_arguments(LLVM_DEFINITIONS_LIST NATIVE_COMMAND ${LLVM_DEFINITIONS})
add_definitions(${LLVM_DEFINITIONS_LIST})

add_subdirectory(include/sortnet)
add_subdirectory(lib)
add_subdirectory(sortnet-opt)
