# Benchmark notes

This file is intended to capture local benchmark runs after building the project.

## Recommended recording format

```text
machine:
compiler:
llvm/mlir revision:
build type:
date:

command:
python3 benchmarks/bench.py --edge-opt build/bin/edge-opt --edge-runner build/bin/edge-runner --example examples/linear_relu.mlir --repeat 200

result:
{
  "example": "examples/linear_relu.mlir",
  "repeat": 200,
  "before": {
    "edge.matmul": 1,
    "edge.add": 1,
    "edge.relu": 1,
    "edge.fused_linear_relu": 0
  },
  "after": {
    "edge.matmul": 0,
    "edge.add": 0,
    "edge.relu": 0,
    "edge.fused_linear_relu": 1
  }
}
```

The structural counts above are the expected transformation shape for `examples/linear_relu.mlir`.
