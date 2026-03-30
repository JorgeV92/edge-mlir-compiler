set(LLVM_TARGET_DEFINITIONS ${CMAKE_CURRENT_SOURCE_DIR}/../../../include/edge/Dialect/Edge/EdgeDialect.td)
mlir_tablegen(${EDGE_GEN_INCLUDE_DIR}/edge/Dialect/Edge/EdgeDialect.h.inc -gen-dialect-decls)
mlir_tablegen(${EDGE_GEN_INCLUDE_DIR}/edge/Dialect/Edge/EdgeDialect.cpp.inc -gen-dialect-defs)
add_public_tablegen_target(EdgeDialectIncGen)

set(LLVM_TARGET_DEFINITIONS ${CMAKE_CURRENT_SOURCE_DIR}/../../../include/edge/Dialect/Edge/EdgeOps.td)
mlir_tablegen(${EDGE_GEN_INCLUDE_DIR}/edge/Dialect/Edge/EdgeOps.h.inc -gen-op-decls)
mlir_tablegen(${EDGE_GEN_INCLUDE_DIR}/edge/Dialect/Edge/EdgeOps.cpp.inc -gen-op-defs)
add_public_tablegen_target(EdgeOpsIncGen)

add_mlir_dialect(EdgeOps edge)

add_mlir_library(EdgeDialect
  EdgeDialect.cpp
  EdgeOps.cpp

  DEPENDS
  EdgeDialectIncGen
  EdgeOpsIncGen
  MLIREdgeOpsIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRDialect
  MLIRFuncDialect
  MLIRIR
  MLIRInferTypeOpInterface
  MLIRParser
  MLIRSideEffectInterfaces
  MLIRSupport
)
