#!/bin/bash
set -e

PROJECT_DIR="/home/qwen_quant/project"
cd ${PROJECT_DIR}

echo "=========================================="
echo "SmoothQuant W8A8 Quantization Pipeline"
echo "=========================================="

# Phase 1: Download model
echo ""
echo "=== Step 1: Download Qwen3.5-4B ==="
bash scripts/download_model.sh

# Phase 2: Build calibration dataset
echo ""
echo "=== Step 2: Build Calibration Dataset ==="
python3 calibration/build_dataset.py

# Phase 3: Run FP16 reference
echo ""
echo "=== Step 3: FP16 Reference Inference ==="
python3 quantization/reference.py

# Phase 4: Export FP16 ONNX
echo ""
echo "=== Step 4: Export FP16 ONNX ==="
python3 quantization/export_onnx.py

# Phase 5: SmoothQuant Calibration
echo ""
echo "=== Step 5: SmoothQuant W8A8 Calibration ==="
python3 quantization/smoothquant.py

# Phase 6: Verify quantized model
echo ""
echo "=== Step 6: Verify Quantized Model ==="
python3 quantization/verify_quant.py

# Phase 7: Export QDQ ONNX
echo ""
echo "=== Step 7: Export QDQ ONNX ==="
python3 quantization/export_qdq.py

# Phase 8: Build TensorRT engines
echo ""
echo "=== Step 8: Build TensorRT INT8 Engine ==="
python3 tensorrt/build_engine.py

echo ""
echo "=========================================="
echo "Quantization Pipeline Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "  cd ${PROJECT_DIR} && bash build.sh   # Build C++ runtime"
echo "  python3 runtime/run.py --prompt 'Hello'  # Run inference"
echo "  python3 benchmarks/benchmark.py       # Run benchmarks"
