#!/usr/bin/env python3
import argparse
import json
import re
import subprocess
import time

OPS = ["edge.matmul", "edge.add", "edge.relu", "edge.fused_linear_relu"]

def run(cmd):
    completed = subprocess.run(cmd, text=True, capture_output=True, check=True)
    return completed.stdout

def count_ops(text):
    return {op: len(re.findall(r"\b" + re.escape(op) + r"\b", text)) for op in OPS}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--edge-opt", required=True)
    parser.add_argument("--edge-runner", required=True)
    parser.add_argument("--example", required=True)
    parser.add_argument("--repeat", type=int, default=100)
    args = parser.parse_args()

    before_ir = run([args.edge_opt, args.example])
    after_ir = run([args.edge_opt, args.example, "--edge-pipeline"])

    t0 = time.perf_counter()
    baseline_out = run([args.edge_runner, args.example, "--repeat", str(args.repeat)])
    t1 = time.perf_counter()
    optimized_out = run(
        [args.edge_runner, args.example, "--optimize", "--repeat", str(args.repeat)]
    )
    t2 = time.perf_counter()

    result = {
        "example": args.example,
        "repeat": args.repeat,
        "before": count_ops(before_ir),
        "after": count_ops(after_ir),
        "baseline_ms": round((t1 - t0) * 1000.0, 3),
        "optimized_ms": round((t2 - t1) * 1000.0, 3),
        "baseline_tail": baseline_out.strip().splitlines()[-1] if baseline_out.strip() else "",
        "optimized_tail": optimized_out.strip().splitlines()[-1] if optimized_out.strip() else "",
    }
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
