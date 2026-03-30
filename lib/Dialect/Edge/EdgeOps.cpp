#include "edge/Dialect/Edge/EdgeOps.h"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace edge;

#define GET_OP_CLASSES
#include "edge/Dialect/Edge/EdgeOps.cpp.inc"

namespace {

static RankedTensorType getRankedTensor(Type type) {
  return llvm::dyn_cast<RankedTensorType>(type);
}

static FailureOr<std::vector<float>> extractDenseF32Elements(Attribute attr) {
  auto dense = llvm::dyn_cast_or_null<DenseElementsAttr>(attr);
  if (!dense || !dense.getElementType().isF32())
    return failure();

  std::vector<float> values;
  values.reserve(dense.getNumElements());
  for (auto element : dense.getValues<APFloat>())
    values.push_back(element.convertToFloat());
  return values;
}

static DenseElementsAttr buildDenseF32(RankedTensorType type,
                                       ArrayRef<float> values) {
  SmallVector<APFloat> apValues;
  apValues.reserve(values.size());
  for (float value : values)
    apValues.emplace_back(value);
  return DenseElementsAttr::get(type, apValues);
}

static bool sameShape(RankedTensorType a, RankedTensorType b) {
  return a && b && a.getShape() == b.getShape();
}

static bool isAllZero(Attribute attr) {
  auto dense = llvm::dyn_cast_or_null<SplatElementsAttr>(attr);
  if (!dense || !dense.getElementType().isF32())
    return false;
  return dense.getSplatValue<APFloat>().isZero();
}

static SmallVector<int64_t> computeMatmulShape(RankedTensorType lhs,
                                               RankedTensorType rhs) {
  return {lhs.getShape()[0], rhs.getShape()[1]};
}

} // namespace

LogicalResult ConstantOp::verify() {
  auto valueType = llvm::dyn_cast<ShapedType>(getValue().getType());
  auto resultType = llvm::dyn_cast<ShapedType>(getResult().getType());
  if (!valueType || !resultType)
    return emitOpError("expects tensor-like value and result types");
  if (valueType != resultType)
    return emitOpError("value type must match result type");
  return success();
}

LogicalResult MatMulOp::verify() {
  auto lhs = getRankedTensor(getLhs().getType());
  auto rhs = getRankedTensor(getRhs().getType());
  auto result = getRankedTensor(getResult().getType());
  if (!lhs || !rhs || !result)
    return success();

  if (lhs.getRank() != 2 || rhs.getRank() != 2 || result.getRank() != 2)
    return emitOpError("matmul expects rank-2 tensors");

  if (!lhs.isDynamicDim(1) && !rhs.isDynamicDim(0) &&
      lhs.getShape()[1] != rhs.getShape()[0]) {
    return emitOpError("inner dimensions must match");
  }

  SmallVector<int64_t> expected = computeMatmulShape(lhs, rhs);
  if (result.getShape() != ArrayRef<int64_t>(expected))
    return emitOpError("result shape must be [")
           << expected[0] << " x " << expected[1] << "]";
  return success();
}

LogicalResult AddOp::verify() {
  auto lhs = getRankedTensor(getLhs().getType());
  auto rhs = getRankedTensor(getRhs().getType());
  auto result = getRankedTensor(getResult().getType());
  if (!lhs || !rhs || !result)
    return success();
  if (!sameShape(lhs, rhs) || !sameShape(lhs, result))
    return emitOpError("add expects matching ranked tensor shapes");
  return success();
}

LogicalResult ReluOp::verify() {
  auto input = getRankedTensor(getInput().getType());
  auto result = getRankedTensor(getResult().getType());
  if (input && result && input != result)
    return emitOpError("relu result type must match input type");
  return success();
}

LogicalResult FusedLinearReluOp::verify() {
  auto input = getRankedTensor(getInput().getType());
  auto weight = getRankedTensor(getWeight().getType());
  auto bias = getRankedTensor(getBias().getType());
  auto result = getRankedTensor(getResult().getType());
  if (!input || !weight || !bias || !result)
    return success();

  if (input.getRank() != 2 || weight.getRank() != 2 || result.getRank() != 2)
    return emitOpError("expects rank-2 input, weight, and result tensors");

  if (!input.isDynamicDim(1) && !weight.isDynamicDim(0) &&
      input.getShape()[1] != weight.getShape()[0])
    return emitOpError("input K dimension must match weight K dimension");

  int64_t m = input.getShape()[0];
  int64_t n = weight.getShape()[1];
  if (result.getShape()[0] != m || result.getShape()[1] != n)
    return emitOpError("result shape must match [M x N]");

  if (bias.getRank() == 1) {
    if (bias.getShape()[0] != n)
      return emitOpError("rank-1 bias must have shape [N]");
  } else if (bias.getRank() == 2) {
    bool ok = (bias.getShape()[0] == 1 || bias.getShape()[0] == m) &&
              bias.getShape()[1] == n;
    if (!ok)
      return emitOpError("rank-2 bias must have shape [1 x N] or [M x N]");
  } else {
    return emitOpError("bias must be rank-1 or rank-2");
  }

  return success();
}

OpFoldResult AddOp::fold(FoldAdaptor adaptor) {
  Attribute lhsAttr = adaptor.getLhs();
  Attribute rhsAttr = adaptor.getRhs();

  if (rhsAttr && isAllZero(rhsAttr))
    return getLhs();
  if (lhsAttr && isAllZero(lhsAttr))
    return getRhs();

  auto lhsValues = extractDenseF32Elements(lhsAttr);
  auto rhsValues = extractDenseF32Elements(rhsAttr);
  auto resultType = getRankedTensor(getResult().getType());
  if (failed(lhsValues) || failed(rhsValues) || !resultType)
    return {};

  std::vector<float> out(lhsValues->size());
  for (size_t i = 0; i < out.size(); ++i)
    out[i] = (*lhsValues)[i] + (*rhsValues)[i];
  return buildDenseF32(resultType, out);
}

OpFoldResult ReluOp::fold(FoldAdaptor adaptor) {
  Attribute inputAttr = adaptor.getInput();
  auto values = extractDenseF32Elements(inputAttr);
  auto resultType = getRankedTensor(getResult().getType());
  if (failed(values) || !resultType)
    return {};

  std::vector<float> out(values->size());
  std::transform(values->begin(), values->end(), out.begin(),
                 [](float x) { return std::max(0.0f, x); });
  return buildDenseF32(resultType, out);
}

OpFoldResult MatMulOp::fold(FoldAdaptor adaptor) {
  auto lhsType = getRankedTensor(getLhs().getType());
  auto rhsType = getRankedTensor(getRhs().getType());
  auto resultType = getRankedTensor(getResult().getType());
  if (!lhsType || !rhsType || !resultType)
    return {};

  auto lhsValues = extractDenseF32Elements(adaptor.getLhs());
  auto rhsValues = extractDenseF32Elements(adaptor.getRhs());
  if (failed(lhsValues) || failed(rhsValues))
    return {};

  int64_t m = lhsType.getShape()[0];
  int64_t k = lhsType.getShape()[1];
  int64_t n = rhsType.getShape()[1];

  std::vector<float> out(m * n, 0.0f);
  for (int64_t i = 0; i < m; ++i) {
    for (int64_t j = 0; j < n; ++j) {
      float sum = 0.0f;
      for (int64_t kk = 0; kk < k; ++kk) {
        sum += (*lhsValues)[i * k + kk] * (*rhsValues)[kk * n + j];
      }
      out[i * n + j] = sum;
    }
  }

  return buildDenseF32(resultType, out);
}
