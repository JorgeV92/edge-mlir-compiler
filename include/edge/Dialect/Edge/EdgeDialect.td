#ifndef EDGE_DIALECT_EDGE_EDGEDIALECT_TD
#define EDGE_DIALECT_EDGE_EDGEDIALECT_TD

include "mlir/IR/DialectBase.td"

def Edge_Dialect : Dialect {
  let name = "edge";
  let cppNamespace = "::edge";
  let summary = "Tiny ML inference dialect for showcase compiler project";
  let description = [{
    The edge dialect represents a very small tensor-oriented inference graph IR.
    It is designed to be large enough for meaningful compiler passes and small
    enough to remain understandable in a portfolio repository.
  }];
}

#endif // EDGE_DIALECT_EDGE_EDGEDIALECT_TD
