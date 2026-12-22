# The project sortnet-filecheck builds FileCheck against an installed LLVM. The
# install of the LLVM toolchain lacks FileCheck.exe but holds the LLVMFileCheck
# library, so the build compiles the one source file of the FileCheck tool.
# tools/mlir/build-filecheck.ps1 starts the build.
cmake_minimum_required(VERSION 3.20)
project(sortnet-filecheck LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(LLVM REQUIRED CONFIG)

set(LLVM_SOURCE_DIR "" CACHE PATH
  "The llvm folder of an llvm-project source tree of the same version as the install")
if(NOT EXISTS "${LLVM_SOURCE_DIR}/utils/FileCheck/FileCheck.cpp")
  message(FATAL_ERROR "Set LLVM_SOURCE_DIR to the llvm folder of the LLVM ${LLVM_PACKAGE_VERSION} source")
endif()

# HandleLLVMOptions applies the compiler flags of the LLVM build, such as /GR-
# (RTTI off), so the tool compiles exactly as the libraries did.
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")
include(HandleLLVMOptions)

include_directories(${LLVM_INCLUDE_DIRS})
separate_arguments(LLVM_DEFINITIONS_LIST NATIVE_COMMAND ${LLVM_DEFINITIONS})
add_definitions(${LLVM_DEFINITIONS_LIST})

llvm_map_components_to_libnames(filecheck_libs FileCheck Support)
add_executable(FileCheck "${LLVM_SOURCE_DIR}/utils/FileCheck/FileCheck.cpp")
target_link_libraries(FileCheck PRIVATE ${filecheck_libs})

install(TARGETS FileCheck RUNTIME DESTINATION bin)
