add_llvm_executable(edge-opt
  edge-opt.cpp
)
llvm_update_compile_flags(edge-opt)
target_link_libraries(edge-opt PRIVATE
  EdgeDialect
  EdgeToLinalg
  EdgeTransforms
  MLIRArithDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRParser
  MLIRPass
  MLIRSupport
  MLIRTensorDialect
  MLIROptLib
)

add_llvm_executable(edge-runner
  edge-runner.cpp
)
llvm_update_compile_flags(edge-runner)
target_link_libraries(edge-runner PRIVATE
  EdgeDialect
  EdgeReference
  EdgeTransforms
  MLIRArithDialect
  MLIRFuncDialect
  MLIRIR
  MLIRParser
  MLIRPass
  MLIRSupport
)

install(TARGETS edge-opt edge-runner RUNTIME DESTINATION bin)
