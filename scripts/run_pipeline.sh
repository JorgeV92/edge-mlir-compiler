#!/usr/bin/env bash
set -euo pipefail

EDGE_OPT="${1:-build/bin/edge-opt}"
INPUT="${2:-examples/linear_relu.mlir}"

echo "=== input ==="
cat "${INPUT}"
echo

echo "=== edge-shape-inference ==="
"${EDGE_OPT}" "${INPUT}" --edge-shape-inference
echo

echo "=== edge-prepare-int8 ==="
"${EDGE_OPT}" "${INPUT}" --edge-prepare-int8
echo

echo "=== edge-canonicalize ==="
"${EDGE_OPT}" "${INPUT}" --edge-canonicalize
echo

echo "=== edge-fuse-linear-relu ==="
"${EDGE_OPT}" "${INPUT}" --edge-fuse-linear-relu
echo

echo "=== edge-pipeline ==="
"${EDGE_OPT}" "${INPUT}" --edge-pipeline
echo

echo "=== edge-lower-to-linalg ==="
"${EDGE_OPT}" "${INPUT}" --edge-pipeline --edge-lower-to-linalg
