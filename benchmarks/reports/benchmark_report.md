# Benchmark Report

## Hardware

- GPU: NVIDIA GeForce RTX 3070 (8GB)
- CUDA: 13.0
- TensorRT: 10.16
- PyTorch: 2.11.0+cu130

---

## Results

### FP16 PyTorch

| Metric | Value |
|--------|-------|
| TPS | 2.8 t/s |
| VRAM | 6977 MB |

### TensorRT W8A8 INT8

| Metric | Value |
|--------|-------|
| TPS | 0.0 t/s |
| VRAM | 0 MB |

---

## Speedup

| Metric | Speedup |
|--------|---------|
| TPS | 0.0x |
| VRAM | 100% reduction |

---

## Raw Results

### PyTorch FP16
```json
[
  {
    "run": 0,
    "prompt": "Once upon a time,",
    "input_len": 5,
    "new_tokens": 32,
    "elapsed_s": 11.226500034332275,
    "tps": 2.8503986017137426,
    "vram_mb": 6889.0,
    "gpu_util": 59.0
  },
  {
    "run": 0,
    "prompt": "The capital of France is",
    "input_len": 5,
    "new_tokens": 32,
    "elapsed_s": 11.503064155578613,
    "tps": 2.7818674717623857,
    "vram_mb": 6923.0,
    "gpu_util": 65.0
  },
  {
    "run": 0,
    "prompt": "def fibonacci(n):",
    "input_len": 4,
    "new_tokens": 32,
    "elapsed_s": 10.959097385406494,
    "tps": 2.91994850256667,
    "vram_mb": 6959.0,
    "gpu_util": 58.0
  },
  {
    "run": 0,
    "prompt": "Explain quantum computing in simple terms.",
    "input_len": 8,
    "new_tokens": 32,
    "elapsed_s": 12.03799319267273,
    "tps": 2.658250381756132,
    "vram_mb": 7001.0,
    "gpu_util": 61.0
  },
  {
    "run": 0,
    "prompt": "#include <iostream>\nint main() {",
    "input_len": 9,
    "new_tokens": 32,
    "elapsed_s": 11.345416069030762,
    "tps": 2.8205223858955186,
    "vram_mb": 7111.0,
    "gpu_util": 59.0
  }
]
```

### TensorRT W8A8
```json
[]
```
