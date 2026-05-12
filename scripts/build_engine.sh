#!/bin/bash
set -e

PROJECT_DIR="/home/qwen_quant/project"
cd ${PROJECT_DIR}

echo "=== Building TensorRT Engines ==="

# Find ONNX file
ONNX_FILE=""
if [ -f "onnx/qwen_w8a8.onnx" ]; then
    ONNX_FILE="onnx/qwen_w8a8.onnx"
    echo "Using INT8 QDQ ONNX: ${ONNX_FILE}"
elif [ -f "onnx/qwen_fp16.onnx" ]; then
    ONNX_FILE="onnx/qwen_fp16.onnx"
    echo "Using FP16 ONNX: ${ONNX_FILE}"
else
    echo "No ONNX file found. Run quantize.sh first."
    exit 1
fi

# Build prefill engine
echo ""
echo "Building prefill engine..."
python3 tensorrt/build_engine.py --onnx ${ONNX_FILE} --mode prefill

# Build decode engine
echo ""
echo "Building decode engine..."
python3 tensorrt/build_engine.py --onnx ${ONNX_FILE} --mode decode

echo ""
echo "=== Engines built ==="
ls -lh tensorrt/engines/
