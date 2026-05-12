#!/bin/bash
set -e

PROJECT_DIR="/home/qwen_quant/project"
cd ${PROJECT_DIR}

echo "=== Running Full Benchmark Suite ==="

# 1. Accuracy comparison
echo ""
echo "--- Step 1: Logits Comparison ---"
python3 benchmarks/compare/compare_logits.py

echo ""
echo "--- Step 2: Token Comparison ---"
python3 benchmarks/compare/compare_tokens.py

echo ""
echo "--- Step 3: Text Similarity ---"
python3 benchmarks/compare/compare_metrics.py

# 2. Performance benchmarks
echo ""
echo "--- Step 4: Latency Breakdown ---"
python3 benchmarks/latency.py

echo ""
echo "--- Step 5: Throughput ---"
python3 benchmarks/throughput.py

# 3. Full benchmark
echo ""
echo "--- Step 6: Full Benchmark ---"
python3 benchmarks/benchmark.py

echo ""
echo "=== Benchmark Suite Complete ==="
echo "Reports: benchmarks/reports/"
ls -lh benchmarks/reports/
