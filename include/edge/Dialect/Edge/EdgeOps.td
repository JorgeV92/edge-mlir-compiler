#ifndef EDGE_DIALECT_EDGE_EDGEOPS_TD
#define EDGE_DIALECT_EDGE_EDGEOPS_TD

include "edge/Dialect/Edge/EdgeDialect.td"
include "mlir/IR/OpAsmInterface.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/IR/BuiltinAttributes.td"
include "mlir/IR/BuiltinTypes.td"
include "mlir/IR/OpBase.td"

class Edge_Op<string mnemonic, list<Trait> traits = []> :
    Op<Edge_Dialect, mnemonic, traits>;

def Edge_ConstantOp : Edge_Op<"constant", [Pure]> {
  let summary = "Tensor constant";
  let arguments = (ins DenseElementsAttr:$value);
  let results = (outs AnyTensor:$result);
  let assemblyFormat = "$value attr-dict `:` type($result)";
  let hasVerifier = 1;
}

def Edge_MatMulOp : Edge_Op<"matmul", [Pure]> {
  let summary = "2D matrix multiplication";
  let arguments = (ins AnyTensor:$lhs, AnyTensor:$rhs);
  let results = (outs AnyTensor:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($lhs) `,` type($rhs) `->` type($result)";
  let hasVerifier = 1;
  let hasFolder = 1;
}

def Edge_AddOp : Edge_Op<"add", [Pure]> {
  let summary = "Elementwise add";
  let arguments = (ins AnyTensor:$lhs, AnyTensor:$rhs);
  let results = (outs AnyTensor:$result);
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($lhs) `,` type($rhs) `->` type($result)";
  let hasVerifier = 1;
  let hasFolder = 1;
}

def Edge_ReluOp : Edge_Op<"relu", [Pure]> {
  let summary = "Elementwise relu";
  let arguments = (ins AnyTensor:$input);
  let results = (outs AnyTensor:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
  let hasVerifier = 1;
  let hasFolder = 1;
}

def Edge_FusedLinearReluOp : Edge_Op<"fused_linear_relu", [Pure]> {
  let summary = "Fused matmul + bias add + relu";
  let arguments = (ins AnyTensor:$input, AnyTensor:$weight, AnyTensor:$bias);
  let results = (outs AnyTensor:$result);
  let assemblyFormat = "$input `,` $weight `,` $bias attr-dict `:` `(` type($input) `,` type($weight) `,` type($bias) `)` `->` type($result)";
  let hasVerifier = 1;
}

#endif // EDGE_DIALECT_EDGE_EDGEOPS_TD
