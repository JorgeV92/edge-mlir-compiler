add_mlir_library(EdgeReference
  Interpreter.cpp

  LINK_LIBS PUBLIC
  EdgeDialect
  MLIRFuncDialect
  MLIRIR
  MLIRParser
  MLIRSupport
)
