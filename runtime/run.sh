#!/bin/bash
# TensorRT C++ 推理脚本 - 支持多 token 生成
# 用法: ./run.sh "your prompt" [FP16|FP32] [max_tokens]

set -e

PROMPT="${1:-what model you are}"
MODE="${2:-FP16}"
MAX_TOKENS="${3:-1}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
RUNTIME="${SCRIPT_DIR}/build/qwen_runtime"
MODEL_PATH="/home/qwen_quant/project/models/qwen3.5-0.8b"

case "$MODE" in
    FP32) ENGINE="/home/qwen_quant/project/tensorrt/engines/qwen0.8b_fp32.plan" ;;
    FP16) ENGINE="/home/qwen_quant/project/tensorrt/engines/qwen0.8b_fp16.plan" ;;
    *)    ENGINE="/home/qwen_quant/project/tensorrt/engines/qwen0.8b_fp16.plan" ;;
esac

# Tokenize
TOKEN_IDS=$(python3 -c "
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained('${MODEL_PATH}')
ids = t.encode('${PROMPT}')
print(','.join(str(i) for i in ids))
")

echo "=========================================="
echo " Qwen3.5-0.8B TensorRT C++ Inference"
echo "=========================================="
echo " Prompt:      ${PROMPT}"
echo " Mode:        ${MODE}"
echo " Max tokens:  ${MAX_TOKENS}"
echo " Input IDs:   ${TOKEN_IDS}"
echo " Engine:      ${ENGINE}"
echo "=========================================="

# Compile runtime if needed
if [ ! -f "${RUNTIME}" ]; then
    echo "Compiling C++ runtime..."
    mkdir -p "${SCRIPT_DIR}/build"
    /usr/local/cuda/bin/nvcc -std=c++17 -O3 \
        -I/usr/local/tensorrt/include -I/usr/local/cuda/include \
        -L/usr/local/tensorrt/lib -lnvinfer \
        -L/usr/local/cuda/lib64 -lcudart -ldl \
        -o "${RUNTIME}" "${SCRIPT_DIR}/src/main.cpp"
fi

# Run inference
OUTPUT=$("${RUNTIME}" \
    --engine "${ENGINE}" \
    --tokens "${TOKEN_IDS}" \
    --max-tokens "${MAX_TOKENS}" \
    --runs 5 2>&1)

echo "$OUTPUT"

# Decode tokens if multi-token generation
if [ "${MAX_TOKENS}" -gt 1 ]; then
    NEW_TOKENS=$(echo "$OUTPUT" | grep "Output token IDs:" | sed 's/.*: //')
    if [ -n "$NEW_TOKENS" ]; then
        DECODED=$(python3 -c "
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained('${MODEL_PATH}')
ids = [int(x) for x in '${NEW_TOKENS}'.split()]
print(t.decode(ids))
" 2>/dev/null)
        echo "Decoded text: ${DECODED}"
    fi
fi
