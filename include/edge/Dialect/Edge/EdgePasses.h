#ifndef EDGE_DIALECT_EDGE_EDGEPASSES_H
#define EDGE_DIALECT_EDGE_EDGEPASSES_H

#include "mlir/Pass/Pass.h"

namespace mlir {
class ModuleOp;
} // namespace mlir

namespace edge {

std::unique_ptr<mlir::Pass> createEdgeShapeInferencePass();
std::unique_ptr<mlir::Pass> createEdgeCanonicalizePass();
std::unique_ptr<mlir::Pass> createEdgeFuseLinearReluPass();
std::unique_ptr<mlir::Pass> createEdgeCleanupPass();
std::unique_ptr<mlir::Pass> createEdgePrepareInt8Pass();
std::unique_ptr<mlir::Pass> createEdgeLowerToLinalgPass();

void registerEdgePasses();

} // namespace edge

#define GEN_PASS_DECL
#include "edge/Dialect/Edge/EdgePasses.h.inc"

#endif // EDGE_DIALECT_EDGE_EDGEPASSES_H
