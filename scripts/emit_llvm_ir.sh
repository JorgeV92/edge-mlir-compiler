#!/usr/bin/env bash
set -euo pipefail

EDGE_OPT="${1:-build/bin/edge-opt}"
INPUT="${2:-examples/linear_relu.mlir}"

"${EDGE_OPT}" "${INPUT}" --edge-pipeline --edge-lower-to-linalg \
  | mlir-opt \
      --one-shot-bufferize \
      --convert-linalg-to-loops \
      --convert-scf-to-cf \
      --convert-func-to-llvm \
      --finalize-memref-to-llvm \
      --convert-arith-to-llvm \
      --reconcile-unrealized-casts \
  | mlir-translate --mlir-to-llvmir
