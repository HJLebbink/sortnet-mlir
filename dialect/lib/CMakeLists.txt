add_mlir_dialect_library(MLIRSortnet
  BlockProgram.h
  Facets.h
  GpuKernelLowering.h
  HalfSplits.h
  Lowering.h
  MaskPolicy.h
  Payload.h
  Plan.h
  RegisterMoves.h
  RegisterOrder.h
  Sortnet.cpp
  SortnetLowerCpuPass.cpp
  SortnetOrderForRegistersPass.cpp
  SortnetSetCallingConventionPass.cpp
  SortnetSplitRegisterMovesPass.cpp
  SortnetToGpuPass.cpp
  SortnetToVectorPass.cpp
  Targets.h
  TrackedLowering.h
  WholeVectorLowering.h
  Workarounds.h

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/sortnet

  DEPENDS
  MLIRSortnetIncGen
  MLIRSortnetPassesIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  # The conversion passes that `--sortnet-lower-cpu` runs (design decision D14).
  MLIRArithToLLVM
  MLIRControlFlowToLLVM
  MLIRFuncToLLVM
  MLIRFunctionInterfaces
  MLIRGPUDialect
  MLIRIR
  MLIRLLVMDialect
  MLIRMemRefDialect
  MLIRMemRefToLLVM
  MLIRMemRefUtils
  MLIRPass
  MLIRReconcileUnrealizedCasts
  MLIRSCFDialect
  MLIRSCFToControlFlow
  MLIRSideEffectInterfaces
  MLIRTransformUtils
  MLIRVectorDialect
  MLIRVectorToLLVM
  MLIRVectorToLLVMPass
)
