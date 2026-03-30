#ifndef EDGE_REFERENCE_INTERPRETER_H
#define EDGE_REFERENCE_INTERPRETER_H

#include <optional>
#include <string>
#include <vector>

#include "mlir/IR/BuiltinOps.h"

namespace edge {

struct TensorValue {
  std::vector<int64_t> shape;
  std::vector<float> data;
};

struct RunResult {
  TensorValue value;
  std::string pretty;
};

class Interpreter {
public:
  std::optional<RunResult> run(mlir::ModuleOp module, const std::string &functionName);
};

std::string formatTensor(const TensorValue &tensor);

} // namespace edge

#endif // EDGE_REFERENCE_INTERPRETER_H
