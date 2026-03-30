#ifndef EDGE_DIALECT_EDGE_EDGEPASSES_TD
#define EDGE_DIALECT_EDGE_EDGEPASSES_TD

include "mlir/Pass/PassBase.td"

def EdgeShapeInferencePass : Pass<"edge-shape-inference", "mlir::ModuleOp"> {
  let summary = "Annotate edge ops with inferred shape metadata";
}

def EdgeCanonicalizePass : Pass<"edge-canonicalize", "mlir::ModuleOp"> {
  let summary = "Apply edge-specific canonicalization patterns";
}

def EdgeFuseLinearReluPass : Pass<"edge-fuse-linear-relu", "mlir::ModuleOp"> {
  let summary = "Fuse edge.matmul + edge.add + edge.relu";
}

def EdgeCleanupPass : Pass<"edge-cleanup", "mlir::ModuleOp"> {
  let summary = "Remove trivially dead pure edge ops";
}

def EdgePrepareInt8Pass : Pass<"edge-prepare-int8", "mlir::ModuleOp"> {
  let summary = "Annotate constant weights with simple int8 preparation metadata";
}

def EdgeLowerToLinalgPass : Pass<"edge-lower-to-linalg", "mlir::ModuleOp"> {
  let summary = "Lower edge dialect ops to standard tensor/linalg/arith ops";
}

#endif // EDGE_DIALECT_EDGE_EDGEPASSES_TD
