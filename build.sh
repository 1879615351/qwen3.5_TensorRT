#!/bin/bash
set -e

PROJECT_DIR="/home/qwen_quant/project"
BUILD_DIR="${PROJECT_DIR}/build"

echo "=== Building Qwen TensorRT LLM Runtime ==="
echo "Project: ${PROJECT_DIR}"
echo "Build: ${BUILD_DIR}"

# Create build directory
mkdir -p ${BUILD_DIR}
cd ${BUILD_DIR}

# Configure
echo ""
echo "--- CMake Configure ---"
cmake ${PROJECT_DIR}/runtime \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="86" \
    -DTENSORRT_DIR=/usr

# Build
echo ""
echo "--- Build ---"
make -j$(nproc)

# Verify
echo ""
echo "--- Build Complete ---"
ls -lh ${BUILD_DIR}/qwen_runtime

echo ""
echo "Runtime binary: ${BUILD_DIR}/qwen_runtime"
echo "Usage: ./qwen_runtime --help"
