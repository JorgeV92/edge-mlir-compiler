#ifndef EDGE_FRONTEND_MODELBUILDER_H
#define EDGE_FRONTEND_MODELBUILDER_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Builders.h"

namespace edge {

mlir::ModuleOp buildLinearReluExample(mlir::MLIRContext &context);

} // namespace edge

#endif // EDGE_FRONTEND_MODELBUILDER_H
