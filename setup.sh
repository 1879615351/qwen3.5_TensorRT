#!/bin/bash
set -e

echo "=== Installing Python dependencies ==="
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install transformers==4.57.6
pip install onnx==1.19.1 onnxruntime-gpu==1.22.0
pip install tensorrt==10.16.1.11
pip install datasets nltk rouge-score sacrebleu evaluate
pip install psutil numpy pandas

echo "=== Verifying CUDA ==="
python3 -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python3 -c "import tensorrt; print(f'TensorRT version: {tensorrt.__version__}')"

echo "=== Setup complete ==="
