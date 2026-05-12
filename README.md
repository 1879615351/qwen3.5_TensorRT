# Qwen3.5-0.8B TensorRT FP16 Inference

Qwen3.5-0.8B 模型的 TensorRT 推理部署，**13ms/token**（**7.3x** 加速 vs PyTorch）。

## 架构

```
PyTorch → 权重提取(.npz) → TRT Network API(逐层构建) → .plan → C++ Runtime
```

## 快速开始

```bash
# 1. 构建引擎
python3 tensorrt/build_engine.py

# 2. C++ 单 token 预测
cd runtime && bash run.sh "what model are you?" FP16

# 3. C++ 多 token 生成
bash run.sh "what model are you?" FP16 20
```

## Benchmark

| Framework | Token | Latency | Speedup |
|-----------|-------|---------|---------|
| PyTorch FP16 | 1608 | 88ms | 1x |
| TensorRT FP16 | 1608 | 13ms | 7.3x |
