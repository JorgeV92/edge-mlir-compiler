#include "edge/Dialect/Edge/EdgeDialect.h"
#include "edge/Dialect/Edge/EdgePasses.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Support/MlirOptMain.h"

using namespace mlir;

int main(int argc, char **argv) {
  registerAllPasses();
  edge::registerEdgePasses();

  DialectRegistry registry;
  registerAllDialects(registry);
  registry.insert<edge::EdgeDialect, arith::ArithDialect, func::FuncDialect,
                  linalg::LinalgDialect, tensor::TensorDialect>();

  return failed(MlirOptMain(argc, argv, "edge MLIR optimizer\n", registry));
}
