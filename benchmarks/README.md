# Benchmarks

This directory contains a small harness for comparing baseline and optimized execution on tiny `edge` dialect examples.

The benchmark focuses on:
- high-level op-count reduction
- reference interpreter runtime
- optimization pipeline overhead

## Run

```bash
python3 benchmarks/bench.py \
  --edge-opt build/bin/edge-opt \
  --edge-runner build/bin/edge-runner \
  --example examples/linear_relu.mlir \
  --repeat 200
```

## Output

The script emits JSON so results are easy to version or post-process.
