# edge-mlir-compiler

`edge-mlir-compiler` is a MLIR + LLVM project for tiny machine-learning inference workloads.

The repository demonstrates the parts of compiler engineering that matter for ML compiler and backend roles:

- custom dialect design
- op verification and type/shape reasoning
- rewrite-pattern based optimization
- fusion and cleanup passes
- lowering from a custom tensor IR into standard MLIR dialects
- end-to-end IR inspection and reference execution
- lit / FileCheck regression testing
- reproducible benchmarking scripts

## Why MLIR instead of building a compiler from scratch?

For inference-style tensor programs, MLIR is a strong fit because it lets us:

1. represent the same program at multiple abstraction levels,
2. use dialect conversion instead of ad hoc lowering glue,
3. separate algebraic graph rewrites from loop/codegen lowering,
4. reuse mature infrastructure for canonicalization, pattern rewriting, testing, and backend translation.


## Problem this compiler solves

The compiler accepts a small tensor-oriented IR for inference graphs made of operations such as:

- `edge.constant`
- `edge.matmul`
- `edge.add`
- `edge.relu`
- `edge.fused_linear_relu`

The `edge` dialect is designed for tiny CPU-bound inference workloads and examples such as:

- linear layer + bias + ReLU
- small MLP fragments
- constant-weight microbenchmarks

The optimization pipeline performs:

- shape annotation / inference metadata
- algebraic cleanup
- dead op elimination
- linear+bias+relu fusion
- quantization-prep metadata annotation for constant weights
- lowering into `arith`, `tensor`, `linalg`, `func`, and then onward to LLVM with upstream MLIR tools

## IR levels in the pipeline

```text
edge dialect (high-level inference graph)
  ↓
optimized edge dialect
  ↓
linalg / tensor / arith / func
  ↓
bufferization + loop / memref lowering (upstream MLIR)
  ↓
LLVM dialect
  ↓
LLVM IR
```

The repository owns the `edge` dialect and its optimization/lowering entry point into standard MLIR. Once the program is in standard dialects, the usual MLIR/LLVM pipeline takes over.

## Key optimization passes

### 1. Shape inference / annotation
`-edge-shape-inference`

Annotates ops with an `edge.inferred_shape` array attribute when ranked shapes are known. This is intentionally lightweight but useful for debugging and follow-on passes.

### 2. Canonicalization
`-edge-canonicalize`

Applies local rewrites such as:

- `relu(relu(x)) -> relu(x)`
- `add(x, 0) -> x`

The ops also provide constant folding hooks for pure constant subgraphs.

### 3. Dead op elimination
`-edge-cleanup`

Removes trivially dead pure ops after rewrites and fusion.

### 4. Fusion
`-edge-fuse-linear-relu`

Detects:

```text
edge.matmul -> edge.add -> edge.relu
```

and rewrites it to:

```text
edge.fused_linear_relu
```

This is the pass with the clearest *graph optimization*.

### 5. Quantization prep
`-edge-prepare-int8`

Annotates constant tensors used as weights with simple per-tensor int8 preparation metadata:

- `edge.quant.scale`
- `edge.quant.zero_point`
- `edge.quant.storage = "i8"`

This is intentionally a preparation pass, not a full quantized backend.

### 6. Lowering
`-edge-lower-to-linalg`

Rewrites `edge` ops into standard MLIR tensor/linalg ops so that upstream pipelines can continue toward LLVM.

## Build requirements

- CMake 3.20+
- C++20 compiler
- an LLVM/MLIR build or install with CMake package files
- Python 3 for benchmark helpers
- lit + FileCheck from the LLVM build

Typical environment variables:

```bash
export LLVM_DIR=/path/to/lib/cmake/llvm
export MLIR_DIR=/path/to/lib/cmake/mlir
```

## Build

```bash
cmake -S . -B build \
  -DMLIR_DIR="${MLIR_DIR}" \
  -DLLVM_DIR="${LLVM_DIR}" \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build --target edge-opt edge-runner -j
```

## Run example models

### Parse + print
```bash
build/bin/edge-opt examples/linear_relu.mlir
```

### Run the optimization pipeline
```bash
build/bin/edge-opt \
  --edge-pipeline \
  examples/linear_relu.mlir
```

### Inspect lowering to linalg
```bash
build/bin/edge-opt \
  --edge-pipeline \
  --edge-lower-to-linalg \
  examples/linear_relu.mlir
```

### Reference execution
```bash
build/bin/edge-runner examples/linear_relu.mlir --function=main
```

Expected output shape is small enough to inspect by eye; the interpreter prints the resulting tensor.


## Inspect intermediate IR after each pass

You can run individual passes explicitly:

```bash
build/bin/edge-opt --edge-shape-inference examples/linear_relu.mlir
build/bin/edge-opt --edge-canonicalize examples/linear_relu.mlir
build/bin/edge-opt --edge-fuse-linear-relu examples/linear_relu.mlir
build/bin/edge-opt --edge-cleanup examples/linear_relu.mlir
build/bin/edge-opt --edge-lower-to-linalg examples/linear_relu.mlir
```

Or use the helper script:

```bash
./scripts/run_pipeline.sh build/bin/edge-opt examples/linear_relu.mlir
```

## Emit LLVM IR

This repository owns the lowering from `edge` to standard MLIR dialects. The final lowering to LLVM IR uses upstream MLIR tools from the same LLVM build:

```bash
build/bin/edge-opt --edge-pipeline --edge-lower-to-linalg examples/linear_relu.mlir \
  | mlir-opt \
      --one-shot-bufferize \
      --convert-linalg-to-loops \
      --convert-scf-to-cf \
      --convert-func-to-llvm \
      --finalize-memref-to-llvm \
      --convert-arith-to-llvm \
      --reconcile-unrealized-casts \
  | mlir-translate --mlir-to-llvmir
```

## Benchmarks

The benchmark harness compares:

- baseline: parse + reference execution
- optimized: shape inference + canonicalize + fusion + cleanup + reference execution
- structural metrics: op counts before/after optimization

Run:

```bash
python3 benchmarks/bench.py \
  --edge-opt build/bin/edge-opt \
  --edge-runner build/bin/edge-runner \
  --example examples/linear_relu.mlir \
  --repeat 200
```

Sample metric categories:

- `edge.matmul` count
- `edge.add` count
- `edge.relu` count
- `edge.fused_linear_relu` count
- wall-clock execution through the reference interpreter
- pass pipeline wall time
  

## Testing

This repo uses both:

- `lit` / `FileCheck` for IR transformation testing
- small end-to-end interpreter checks

Run:

```bash
cmake --build build --target check-edge
```

or directly:

```bash
llvm-lit -sv build/test
```

Representative test coverage:

- dialect parse/print
- verifier failures
- fusion rewrites
- shape annotation
- lowering to linalg
- end-to-end reference execution

## Example before/after IR

### Before fusion
```mlir
%0 = edge.matmul %input, %weight : tensor<1x3xf32>, tensor<3x2xf32> -> tensor<1x2xf32>
%1 = edge.add %0, %bias : tensor<1x2xf32>, tensor<1x2xf32> -> tensor<1x2xf32>
%2 = edge.relu %1 : tensor<1x2xf32> -> tensor<1x2xf32>
return %2 : tensor<1x2xf32>
```

### After fusion
```mlir
%0 = edge.fused_linear_relu %input, %weight, %bias
    : (tensor<1x3xf32>, tensor<3x2xf32>, tensor<1x2xf32>) -> tensor<1x2xf32>
return %0 : tensor<1x2xf32>
```
