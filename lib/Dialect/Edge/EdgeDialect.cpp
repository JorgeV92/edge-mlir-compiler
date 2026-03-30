#include "edge/Dialect/Edge/EdgeDialect.h"
#include "edge/Dialect/Edge/EdgeOps.h"

#include "mlir/IR/DialectImplementation.h"

using namespace mlir;
using namespace edge;

#include "edge/Dialect/Edge/EdgeDialect.cpp.inc"

void EdgeDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "edge/Dialect/Edge/EdgeOps.cpp.inc"
      >();
}
