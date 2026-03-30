#ifndef EDGE_CONVERSION_EDGETOLINALG_EDGETOLINALG_H
#define EDGE_CONVERSION_EDGETOLINALG_EDGETOLINALG_H

#include <memory>

namespace mlir {
class Pass;
}

namespace edge {
std::unique_ptr<mlir::Pass> createEdgeLowerToLinalgPass();
} // namespace edge

#endif // EDGE_CONVERSION_EDGETOLINALG_EDGETOLINALG_H
