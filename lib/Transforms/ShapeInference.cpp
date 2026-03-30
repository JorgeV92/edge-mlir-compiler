#include "edge/Dialect/Edge/EdgeOps.h"
#include "edge/Dialect/Edge/EdgePasses.h"

#include "mlir/Pass/Pass.h"

using namespace mlir;
using namespace edge;

namespace {

static void setShapeAttr(Operation *op, ArrayRef<int64_t> shape) {
  Builder b(op->getContext());
  SmallVector<Attribute> dims;
  dims.reserve(shape.size());
  for (int64_t dim : shape)
    dims.push_back(b.getI64IntegerAttr(dim));
  op->setAttr("edge.inferred_shape", b.getArrayAttr(dims));
}

struct EdgeShapeInferencePass
    : public PassWrapper<EdgeShapeInferencePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(EdgeShapeInferencePass)

  StringRef getArgument() const final { return "edge-shape-inference"; }
  StringRef getDescription() const final {
    return "Annotate edge ops with inferred tensor shape metadata";
  }

  void runOnOperation() override {
    getOperation()->walk([&](Operation *op) {
      if (auto matmul = dyn_cast<MatMulOp>(op)) {
        auto lhs = dyn_cast<RankedTensorType>(matmul.getLhs().getType());
        auto rhs = dyn_cast<RankedTensorType>(matmul.getRhs().getType());
        if (lhs && rhs && lhs.getRank() == 2 && rhs.getRank() == 2)
          setShapeAttr(op, {lhs.getShape()[0], rhs.getShape()[1]});
        return;
      }

      if (auto add = dyn_cast<AddOp>(op)) {
        if (auto type = dyn_cast<RankedTensorType>(add.getResult().getType()))
          setShapeAttr(op, type.getShape());
        return;
      }

      if (auto relu = dyn_cast<ReluOp>(op)) {
        if (auto type = dyn_cast<RankedTensorType>(relu.getResult().getType()))
          setShapeAttr(op, type.getShape());
        return;
      }

      if (auto fused = dyn_cast<FusedLinearReluOp>(op)) {
        if (auto type = dyn_cast<RankedTensorType>(fused.getResult().getType()))
          setShapeAttr(op, type.getShape());
        return;
      }

      if (auto constant = dyn_cast<ConstantOp>(op)) {
        if (auto type = dyn_cast<RankedTensorType>(constant.getResult().getType()))
          setShapeAttr(op, type.getShape());
      }
    });
  }
};

} // namespace

std::unique_ptr<Pass> edge::createEdgeShapeInferencePass() {
  return std::make_unique<EdgeShapeInferencePass>();
}
