#include "edge/Conversion/EdgeToLinalg/EdgeToLinalg.h"
#include "edge/Dialect/Edge/EdgeOps.h"
#include "edge/Dialect/Edge/EdgePasses.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;
using namespace edge;

namespace {

static Value createEmptyTensor(PatternRewriter &rewriter, Location loc,
                               RankedTensorType type) {
  SmallVector<OpFoldResult> dims;
  for (int64_t dim : type.getShape())
    dims.push_back(rewriter.getIndexAttr(dim));
  return rewriter.create<tensor::EmptyOp>(loc, type.getShape(),
                                          type.getElementType());
}

static Value buildElementwiseBinary(PatternRewriter &rewriter, Location loc,
                                    RankedTensorType resultType, Value lhs,
                                    Value rhs,
                                    function_ref<Value(OpBuilder &, Location, Value, Value)> bodyBuilder) {
  Value init = createEmptyTensor(rewriter, loc, resultType);
  SmallVector<AffineMap> indexingMaps = {
      AffineMap::getMultiDimIdentityMap(resultType.getRank(), rewriter.getContext()),
      AffineMap::getMultiDimIdentityMap(resultType.getRank(), rewriter.getContext()),
      AffineMap::getMultiDimIdentityMap(resultType.getRank(), rewriter.getContext())};
  SmallVector<utils::IteratorType> iterators(resultType.getRank(),
                                             utils::IteratorType::parallel);

  auto generic = rewriter.create<linalg::GenericOp>(
      loc, resultType, ValueRange{lhs, rhs}, ValueRange{init}, indexingMaps,
      iterators,
      [&](OpBuilder &nestedBuilder, Location nestedLoc, ValueRange args) {
        Value result = bodyBuilder(nestedBuilder, nestedLoc, args[0], args[1]);
        nestedBuilder.create<linalg::YieldOp>(nestedLoc, result);
      });
  return generic.getResult(0);
}

static Value buildElementwiseUnary(PatternRewriter &rewriter, Location loc,
                                   RankedTensorType resultType, Value input,
                                   function_ref<Value(OpBuilder &, Location, Value)> bodyBuilder) {
  Value init = createEmptyTensor(rewriter, loc, resultType);
  SmallVector<AffineMap> indexingMaps = {
      AffineMap::getMultiDimIdentityMap(resultType.getRank(), rewriter.getContext()),
      AffineMap::getMultiDimIdentityMap(resultType.getRank(), rewriter.getContext())};
  SmallVector<utils::IteratorType> iterators(resultType.getRank(),
                                             utils::IteratorType::parallel);

  auto generic = rewriter.create<linalg::GenericOp>(
      loc, resultType, ValueRange{input}, ValueRange{init}, indexingMaps,
      iterators,
      [&](OpBuilder &nestedBuilder, Location nestedLoc, ValueRange args) {
        Value result = bodyBuilder(nestedBuilder, nestedLoc, args[0]);
        nestedBuilder.create<linalg::YieldOp>(nestedLoc, result);
      });
  return generic.getResult(0);
}

struct ConstantLowering : public OpRewritePattern<ConstantOp> {
  using OpRewritePattern<ConstantOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(ConstantOp op,
                                PatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(op, op.getResult().getType(),
                                                   op.getValue());
    return success();
  }
};

struct AddLowering : public OpRewritePattern<AddOp> {
  using OpRewritePattern<AddOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(AddOp op,
                                PatternRewriter &rewriter) const override {
    auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!resultType)
      return rewriter.notifyMatchFailure(op, "expected ranked tensor result");

    Value lowered = buildElementwiseBinary(
        rewriter, op.getLoc(), resultType, op.getLhs(), op.getRhs(),
        [&](OpBuilder &b, Location loc, Value a, Value c) {
          return b.create<arith::AddFOp>(loc, a, c).getResult();
        });
    rewriter.replaceOp(op, lowered);
    return success();
  }
};

struct ReluLowering : public OpRewritePattern<ReluOp> {
  using OpRewritePattern<ReluOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(ReluOp op,
                                PatternRewriter &rewriter) const override {
    auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!resultType)
      return rewriter.notifyMatchFailure(op, "expected ranked tensor result");

    Value lowered = buildElementwiseUnary(
        rewriter, op.getLoc(), resultType, op.getInput(),
        [&](OpBuilder &b, Location loc, Value x) {
          Value zero = b.create<arith::ConstantOp>(
              loc, b.getF32FloatAttr(0.0f));
          return b.create<arith::MaximumFOp>(loc, x, zero).getResult();
        });
    rewriter.replaceOp(op, lowered);
    return success();
  }
};

struct MatMulLowering : public OpRewritePattern<MatMulOp> {
  using OpRewritePattern<MatMulOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(MatMulOp op,
                                PatternRewriter &rewriter) const override {
    auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!resultType)
      return rewriter.notifyMatchFailure(op, "expected ranked tensor result");

    Value init = createEmptyTensor(rewriter, op.getLoc(), resultType);
    auto matmul = rewriter.create<linalg::MatmulOp>(
        op.getLoc(), TypeRange{resultType}, ValueRange{op.getLhs(), op.getRhs()},
        ValueRange{init});
    rewriter.replaceOp(op, matmul->getResults());
    return success();
  }
};

struct FusedLinearReluLowering : public OpRewritePattern<FusedLinearReluOp> {
  using OpRewritePattern<FusedLinearReluOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(FusedLinearReluOp op,
                                PatternRewriter &rewriter) const override {
    auto resultType = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!resultType)
      return rewriter.notifyMatchFailure(op, "expected ranked tensor result");

    Value init = createEmptyTensor(rewriter, op.getLoc(), resultType);
    auto matmul = rewriter.create<linalg::MatmulOp>(
        op.getLoc(), TypeRange{resultType}, ValueRange{op.getInput(), op.getWeight()},
        ValueRange{init});
    Value added = buildElementwiseBinary(
        rewriter, op.getLoc(), resultType, matmul.getResult(0), op.getBias(),
        [&](OpBuilder &b, Location loc, Value a, Value c) {
          return b.create<arith::AddFOp>(loc, a, c).getResult();
        });
    Value relu = buildElementwiseUnary(
        rewriter, op.getLoc(), resultType, added,
        [&](OpBuilder &b, Location loc, Value x) {
          Value zero = b.create<arith::ConstantOp>(
              loc, b.getF32FloatAttr(0.0f));
          return b.create<arith::MaximumFOp>(loc, x, zero).getResult();
        });
    rewriter.replaceOp(op, relu);
    return success();
  }
};

struct EdgeLowerToLinalgPass
    : public PassWrapper<EdgeLowerToLinalgPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(EdgeLowerToLinalgPass)

  StringRef getArgument() const final { return "edge-lower-to-linalg"; }
  StringRef getDescription() const final {
    return "Lower the edge dialect into arith/tensor/linalg/func";
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<ConstantLowering, AddLowering, ReluLowering, MatMulLowering,
                 FusedLinearReluLowering>(&getContext());

    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> edge::createEdgeLowerToLinalgPass() {
  return std::make_unique<EdgeLowerToLinalgPass>();
}
