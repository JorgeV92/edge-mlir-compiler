#include "edge/Dialect/Edge/EdgeOps.h"
#include "edge/Dialect/Edge/EdgePasses.h"

#include "mlir/IR/Operation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;
using namespace edge;

namespace {

struct EdgeCleanupPass : public PassWrapper<EdgeCleanupPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(EdgeCleanupPass)

  StringRef getArgument() const final { return "edge-cleanup"; }
  StringRef getDescription() const final { return "Remove trivially dead edge ops"; }

  void runOnOperation() override {
    SmallVector<Operation *> eraseList;
    getOperation()->walk([&](Operation *op) {
      if (isa<ConstantOp, MatMulOp, AddOp, ReluOp, FusedLinearReluOp>(op) &&
          isOpTriviallyDead(op)) {
        eraseList.push_back(op);
      }
    });

    for (Operation *op : llvm::reverse(eraseList))
      op->erase();
  }
};

} // namespace

std::unique_ptr<Pass> edge::createEdgeCleanupPass() {
  return std::make_unique<EdgeCleanupPass>();
}
