add_mlir_library(EdgeToLinalg
  EdgeToLinalg.cpp

  DEPENDS
  EdgeOpsIncGen

  LINK_LIBS PUBLIC
  EdgeDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRIR
  MLIRLinalgDialect
  MLIRLinalgTransforms
  MLIRPass
  MLIRTensorDialect
  MLIRTransforms
)
