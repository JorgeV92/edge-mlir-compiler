#ifndef EDGE_DIALECT_EDGE_EDGEOPS_H
#define EDGE_DIALECT_EDGE_EDGEOPS_H

#include "edge/Dialect/Edge/EdgeDialect.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#define GET_OP_CLASSES
#include "edge/Dialect/Edge/EdgeOps.h.inc"

#endif // EDGE_DIALECT_EDGE_EDGEOPS_H
