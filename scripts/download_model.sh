#!/bin/bash
set -e

export HF_TOKEN="YOUR_HF_TOKEN_HERE"
MODEL_NAME="Qwen/Qwen3.5-4B"
MODEL_DIR="/home/qwen_quant/project/models/qwen3.5-4b"

echo "=== Downloading ${MODEL_NAME} ==="
python3 -c "
from huggingface_hub import login, snapshot_download
import os

login(token=os.environ['HF_TOKEN'])
snapshot_download(
    repo_id='${MODEL_NAME}',
    local_dir='${MODEL_DIR}',
    local_dir_use_symlinks=False,
    resume_download=True,
    max_workers=4
)
print('Download complete')
"

echo "=== Model downloaded to ${MODEL_DIR} ==="
ls -lh ${MODEL_DIR}
