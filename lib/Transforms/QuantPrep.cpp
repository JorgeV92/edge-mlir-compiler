#include "edge/Dialect/Edge/EdgeOps.h"
#include "edge/Dialect/Edge/EdgePasses.h"

#include <algorithm>
#include <limits>

#include "mlir/Pass/Pass.h"

using namespace mlir;
using namespace edge;

namespace {

static std::optional<std::pair<double, int64_t>>
computePerTensorInt8Params(DenseElementsAttr dense) {
  if (!dense.getElementType().isF32())
    return std::nullopt;

  double minValue = std::numeric_limits<double>::infinity();
  double maxValue = -std::numeric_limits<double>::infinity();
  for (APFloat value : dense.getValues<APFloat>()) {
    double x = value.convertToDouble();
    minValue = std::min(minValue, x);
    maxValue = std::max(maxValue, x);
  }

  if (minValue == maxValue)
    return std::pair<double, int64_t>{1.0, 0};

  constexpr double qmin = -128.0;
  constexpr double qmax = 127.0;
  double scale = (maxValue - minValue) / (qmax - qmin);
  int64_t zeroPoint =
      static_cast<int64_t>(std::llround(qmin - minValue / std::max(scale, 1e-8)));
  zeroPoint = std::clamp<int64_t>(zeroPoint, -128, 127);
  return std::pair<double, int64_t>{scale, zeroPoint};
}

static bool isWeightLikeConstant(ConstantOp op) {
  for (Operation *user : op->getUsers()) {
    if (isa<MatMulOp, FusedLinearReluOp, AddOp>(user))
      return true;
  }
  return false;
}

struct EdgePrepareInt8Pass : public PassWrapper<EdgePrepareInt8Pass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(EdgePrepareInt8Pass)

  StringRef getArgument() const final { return "edge-prepare-int8"; }
  StringRef getDescription() const final {
    return "Annotate edge.constant weights with simple int8 preparation metadata";
  }

  void runOnOperation() override {
    MLIRContext *ctx = &getContext();
    getOperation()->walk([&](ConstantOp op) {
      if (!isWeightLikeConstant(op))
        return;

      auto dense = llvm::dyn_cast<DenseElementsAttr>(op.getValue());
      if (!dense)
        return;

      auto params = computePerTensorInt8Params(dense);
      if (!params)
        return;

      op->setAttr("edge.quant.scale", FloatAttr::get(Float64Type::get(ctx), params->first));
      op->setAttr("edge.quant.zero_point", IntegerAttr::get(IntegerType::get(ctx, 32), params->second));
      op->setAttr("edge.quant.storage", StringAttr::get(ctx, "i8"));
    });
  }
};

} // namespace

std::unique_ptr<Pass> edge::createEdgePrepareInt8Pass() {
  return std::make_unique<EdgePrepareInt8Pass>();
}
