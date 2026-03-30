add_mlir_library(EdgeFrontend
  ModelBuilder.cpp

  LINK_LIBS PUBLIC
  EdgeDialect
  MLIRFuncDialect
  MLIRIR
)
