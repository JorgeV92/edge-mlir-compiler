set(LLVM_TARGET_DEFINITIONS ${CMAKE_CURRENT_SOURCE_DIR}/../../include/edge/Dialect/Edge/EdgePasses.td)
mlir_tablegen(${EDGE_GEN_INCLUDE_DIR}/edge/Dialect/Edge/EdgePasses.h.inc -gen-pass-decls -name Edge)
add_public_tablegen_target(EdgePassesIncGen)

add_mlir_library(EdgeTransforms
  Canonicalize.cpp
  Cleanup.cpp
  FuseLinearRelu.cpp
  Passes.cpp
  QuantPrep.cpp
  ShapeInference.cpp

  DEPENDS
  EdgePassesIncGen
  EdgeOpsIncGen

  LINK_LIBS PUBLIC
  EdgeDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRIR
  MLIRPass
  MLIRPatternMatch
  MLIRSupport
  MLIRTransforms
)
