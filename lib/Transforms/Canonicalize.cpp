#include "edge/Dialect/Edge/EdgeOps.h"
#include "edge/Dialect/Edge/EdgePasses.h"

#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;
using namespace edge;

namespace {

struct ReluOfReluPattern : public OpRewritePattern<ReluOp> {
  using OpRewritePattern<ReluOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(ReluOp op,
                                PatternRewriter &rewriter) const override {
    auto parentRelu = op.getInput().getDefiningOp<ReluOp>();
    if (!parentRelu)
      return failure();
    rewriter.replaceOp(op, parentRelu.getResult());
    return success();
  }
};

struct AddZeroPattern : public OpRewritePattern<AddOp> {
  using OpRewritePattern<AddOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(AddOp op,
                                PatternRewriter &rewriter) const override {
    DenseElementsAttr lhs;
    DenseElementsAttr rhs;
    if (matchPattern(op.getLhs(), m_Constant(&lhs)) && lhs.isSplat() &&
        lhs.getSplatValue<APFloat>().isZero()) {
      rewriter.replaceOp(op, op.getRhs());
      return success();
    }
    if (matchPattern(op.getRhs(), m_Constant(&rhs)) && rhs.isSplat() &&
        rhs.getSplatValue<APFloat>().isZero()) {
      rewriter.replaceOp(op, op.getLhs());
      return success();
    }
    return failure();
  }
};

struct EdgeCanonicalizePass : public PassWrapper<EdgeCanonicalizePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(EdgeCanonicalizePass)

  StringRef getArgument() const final { return "edge-canonicalize"; }
  StringRef getDescription() const final {
    return "Apply edge-specific canonicalization patterns";
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<ReluOfReluPattern, AddZeroPattern>(&getContext());

    GreedyRewriteConfig config;
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns), config)))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> edge::createEdgeCanonicalizePass() {
  return std::make_unique<EdgeCanonicalizePass>();
}
