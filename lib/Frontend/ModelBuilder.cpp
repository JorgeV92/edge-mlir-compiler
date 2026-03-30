#include "edge/Frontend/ModelBuilder.h"
#include "edge/Dialect/Edge/EdgeOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"

using namespace mlir;
using namespace edge;

namespace edge {

ModuleOp buildLinearReluExample(MLIRContext &context) {
  OpBuilder builder(&context);
  auto loc = builder.getUnknownLoc();
  auto module = ModuleOp::create(loc);

  auto f32 = builder.getF32Type();
  auto inputType = RankedTensorType::get({1, 3}, f32);
  auto weightType = RankedTensorType::get({3, 2}, f32);
  auto biasType = RankedTensorType::get({1, 2}, f32);
  auto resultType = RankedTensorType::get({1, 2}, f32);

  auto fnType = builder.getFunctionType({}, {resultType});
  auto fn = builder.create<func::FuncOp>(loc, "main", fnType);
  auto *entry = fn.addEntryBlock();
  builder.setInsertionPointToStart(entry);

  auto input = builder.create<ConstantOp>(
      loc, inputType,
      DenseElementsAttr::get(inputType,
                             {APFloat(1.0f), APFloat(2.0f), APFloat(3.0f)}));
  auto weight = builder.create<ConstantOp>(
      loc, weightType,
      DenseElementsAttr::get(weightType,
                             {APFloat(1.0f), APFloat(-1.0f), APFloat(0.5f),
                              APFloat(0.25f), APFloat(2.0f), APFloat(1.0f)}));
  auto bias = builder.create<ConstantOp>(
      loc, biasType,
      DenseElementsAttr::get(biasType, {APFloat(0.5f), APFloat(-0.25f)}));

  auto mm = builder.create<MatMulOp>(loc, resultType, input, weight);
  auto add = builder.create<AddOp>(loc, resultType, mm, bias);
  auto relu = builder.create<ReluOp>(loc, resultType, add);
  builder.create<func::ReturnOp>(loc, ValueRange{relu.getResult()});

  module.push_back(fn);
  return module;
}

} // namespace edge
