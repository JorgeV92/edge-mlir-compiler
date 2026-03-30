#include "edge/Reference/Interpreter.h"

#include <iomanip>
#include <sstream>
#include <unordered_map>

#include "edge/Dialect/Edge/EdgeOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

using namespace mlir;
using namespace edge;

namespace {

static std::vector<float> extractF32(DenseElementsAttr dense) {
  std::vector<float> out;
  out.reserve(dense.getNumElements());
  for (APFloat value : dense.getValues<APFloat>())
    out.push_back(value.convertToFloat());
  return out;
}

static TensorValue fromConstant(edge::ConstantOp op) {
  auto type = cast<RankedTensorType>(op.getResult().getType());
  auto dense = cast<DenseElementsAttr>(op.getValue());
  TensorValue tensor;
  tensor.shape.assign(type.getShape().begin(), type.getShape().end());
  tensor.data = extractF32(dense);
  return tensor;
}

static int64_t numElements(ArrayRef<int64_t> shape) {
  int64_t total = 1;
  for (int64_t dim : shape)
    total *= dim;
  return total;
}

static TensorValue add(const TensorValue &a, const TensorValue &b) {
  TensorValue out;
  out.shape = a.shape;
  out.data.resize(a.data.size());
  for (size_t i = 0; i < out.data.size(); ++i)
    out.data[i] = a.data[i] + b.data[i];
  return out;
}

static TensorValue relu(const TensorValue &a) {
  TensorValue out;
  out.shape = a.shape;
  out.data.resize(a.data.size());
  for (size_t i = 0; i < out.data.size(); ++i)
    out.data[i] = std::max(0.0f, a.data[i]);
  return out;
}

static TensorValue matmul(const TensorValue &lhs, const TensorValue &rhs) {
  int64_t m = lhs.shape[0];
  int64_t k = lhs.shape[1];
  int64_t n = rhs.shape[1];

  TensorValue out;
  out.shape = {m, n};
  out.data.assign(m * n, 0.0f);

  for (int64_t i = 0; i < m; ++i) {
    for (int64_t j = 0; j < n; ++j) {
      float sum = 0.0f;
      for (int64_t kk = 0; kk < k; ++kk)
        sum += lhs.data[i * k + kk] * rhs.data[kk * n + j];
      out.data[i * n + j] = sum;
    }
  }
  return out;
}

} // namespace

std::string edge::formatTensor(const TensorValue &tensor) {
  std::ostringstream os;
  os << "shape=[";
  for (size_t i = 0; i < tensor.shape.size(); ++i) {
    if (i)
      os << ", ";
    os << tensor.shape[i];
  }
  os << "] values=[";
  for (size_t i = 0; i < tensor.data.size(); ++i) {
    if (i)
      os << ", ";
    os << std::fixed << std::setprecision(4) << tensor.data[i];
  }
  os << "]";
  return os.str();
}

std::optional<RunResult> Interpreter::run(ModuleOp module,
                                          const std::string &functionName) {
  auto fn = module.lookupSymbol<func::FuncOp>(functionName);
  if (!fn || fn.empty())
    return std::nullopt;

  std::unordered_map<const void *, TensorValue> values;
  TensorValue finalValue;

  for (Operation &op : fn.front()) {
    if (auto constant = dyn_cast<edge::ConstantOp>(op)) {
      values[constant.getResult().getAsOpaquePointer()] = fromConstant(constant);
      continue;
    }

    if (auto mm = dyn_cast<edge::MatMulOp>(op)) {
      const auto &lhs = values.at(mm.getLhs().getAsOpaquePointer());
      const auto &rhs = values.at(mm.getRhs().getAsOpaquePointer());
      values[mm.getResult().getAsOpaquePointer()] = matmul(lhs, rhs);
      continue;
    }

    if (auto addOp = dyn_cast<edge::AddOp>(op)) {
      const auto &lhs = values.at(addOp.getLhs().getAsOpaquePointer());
      const auto &rhs = values.at(addOp.getRhs().getAsOpaquePointer());
      values[addOp.getResult().getAsOpaquePointer()] = add(lhs, rhs);
      continue;
    }

    if (auto reluOp = dyn_cast<edge::ReluOp>(op)) {
      const auto &input = values.at(reluOp.getInput().getAsOpaquePointer());
      values[reluOp.getResult().getAsOpaquePointer()] = relu(input);
      continue;
    }

    if (auto fused = dyn_cast<edge::FusedLinearReluOp>(op)) {
      const auto &input = values.at(fused.getInput().getAsOpaquePointer());
      const auto &weight = values.at(fused.getWeight().getAsOpaquePointer());
      const auto &bias = values.at(fused.getBias().getAsOpaquePointer());
      values[fused.getResult().getAsOpaquePointer()] = relu(add(matmul(input, weight), bias));
      continue;
    }

    if (auto ret = dyn_cast<func::ReturnOp>(op)) {
      if (ret.getNumOperands() != 1)
        return std::nullopt;
      finalValue = values.at(ret.getOperand(0).getAsOpaquePointer());
      return RunResult{finalValue, formatTensor(finalValue)};
    }
  }

  return std::nullopt;
}
