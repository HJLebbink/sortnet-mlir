add_mlir_dialect_library(MLIRSortnet
  Facets.h
  GpuKernelLowering.h
  Lowering.h
  MaskPolicy.h
  Payload.h
  Plan.h
  Sortnet.cpp
  SortnetToGpuPass.cpp
  SortnetToVectorPass.cpp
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
  MLIRGPUDialect
  MLIRIR
  MLIRLLVMDialect
  MLIRMemRefDialect
  MLIRPass
  MLIRSCFDialect
  MLIRSideEffectInterfaces
  MLIRVectorDialect
)
