#include "edge/Dialect/Edge/EdgeOps.h"
#include "edge/Dialect/Edge/EdgePasses.h"

#include "mlir/Pass/Pass.h"

using namespace mlir;
using namespace edge;

namespace {

struct EdgeFuseLinearReluPass : public PassWrapper<EdgeFuseLinearReluPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(EdgeFuseLinearReluPass)

  StringRef getArgument() const final { return "edge-fuse-linear-relu"; }
  StringRef getDescription() const final {
    return "Fuse edge.matmul + edge.add + edge.relu into edge.fused_linear_relu";
  }

  void runOnOperation() override {
    SmallVector<ReluOp> relus;
    getOperation()->walk([&](ReluOp op) { relus.push_back(op); });

    for (ReluOp relu : relus) {
      auto add = relu.getInput().getDefiningOp<AddOp>();
      if (!add)
        continue;

      MatMulOp matmul;
      Value bias;
      if ((matmul = add.getLhs().getDefiningOp<MatMulOp>())) {
        bias = add.getRhs();
      } else if ((matmul = add.getRhs().getDefiningOp<MatMulOp>())) {
        bias = add.getLhs();
      } else {
        continue;
      }

      OpBuilder builder(relu);
      auto fused = builder.create<FusedLinearReluOp>(
          relu.getLoc(), relu.getResult().getType(), matmul.getLhs(),
          matmul.getRhs(), bias);
      relu.replaceAllUsesWith(fused.getResult());
      relu.erase();

      if (add->use_empty())
        add.erase();
      if (matmul->use_empty())
        matmul.erase();
    }
  }
};

} // namespace

std::unique_ptr<Pass> edge::createEdgeFuseLinearReluPass() {
  return std::make_unique<EdgeFuseLinearReluPass>();
}
