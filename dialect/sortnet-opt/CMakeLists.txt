set(LIBS
  MLIROptLib
  MLIRRegisterAllDialects
  MLIRRegisterAllExtensions
  MLIRRegisterAllPasses
  MLIRSortnet
)
add_llvm_executable(sortnet-opt sortnet-opt.cpp)
llvm_update_compile_flags(sortnet-opt)
target_link_libraries(sortnet-opt PRIVATE ${LIBS})
mlir_check_all_link_libraries(sortnet-opt)
