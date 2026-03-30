#include "edge/Conversion/EdgeToLinalg/EdgeToLinalg.h"
#include "edge/Dialect/Edge/EdgePasses.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/Passes.h"

using namespace mlir;

void edge::registerEdgePasses() {
  static bool registered = false;
  if (registered)
    return;
  registered = true;

  PassRegistration<>([]{
    return edge::createEdgeShapeInferencePass();
  });
  PassRegistration<>([]{
    return edge::createEdgeCanonicalizePass();
  });
  PassRegistration<>([]{
    return edge::createEdgeFuseLinearReluPass();
  });
  PassRegistration<>([]{
    return edge::createEdgeCleanupPass();
  });
  PassRegistration<>([]{
    return edge::createEdgePrepareInt8Pass();
  });
  PassRegistration<>([]{
    return edge::createEdgeLowerToLinalgPass();
  });

  PassPipelineRegistration<>(
      "edge-pipeline",
      "Run the recommended optimization pipeline for the edge dialect",
      [](OpPassManager &pm) {
        pm.addPass(edge::createEdgeShapeInferencePass());
        pm.addPass(edge::createEdgePrepareInt8Pass());
        pm.addPass(edge::createEdgeCanonicalizePass());
        pm.addPass(createCSEPass());
        pm.addPass(edge::createEdgeFuseLinearReluPass());
        pm.addPass(edge::createEdgeCleanupPass());
      });
}
