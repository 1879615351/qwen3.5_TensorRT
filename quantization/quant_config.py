"""
Quantization configuration for SmoothQuant W8A8.
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class QuantConfig:
    """SmoothQuant W8A8 quantization configuration."""

    # Quantization precision
    weight_dtype: str = "int8"       # W8
    activation_dtype: str = "int8"   # A8

    # SmoothQuant parameters
    alpha: float = 0.5               # Smoothing factor (0=all to weights, 1=all to activations)
    percentile: float = 99.99        # Activation range percentile

    # Calibration
    num_calib_samples: int = 512
    calib_batch_size: int = 1
    calib_seq_len: int = 2048

    # ONNX export
    opset_version: int = 17
    dynamic_batch: bool = True
    dynamic_seq: bool = True

    # TensorRT builder
    trt_min_batch: int = 1
    trt_opt_batch: int = 1
    trt_max_batch: int = 8
    trt_min_seq: int = 1
    trt_opt_seq: int = 512
    trt_max_seq: int = 4096
    trt_fp16: bool = True
    trt_int8: bool = True

    # Model info
    model_name: str = "Qwen3.5-4B"
    hidden_size: int = 2560
    num_heads: int = 32
    num_kv_heads: int = 8
    num_layers: int = 36
    head_dim: int = 128
    intermediate_size: int = 9728
    vocab_size: int = 151936

    # Runtime
    kv_cache_dtype: str = "fp16"
    max_context_len: int = 4096
    max_batch_size: int = 8


def get_default_config() -> QuantConfig:
    return QuantConfig()


def get_rtx3070_config() -> QuantConfig:
    """Optimized config for RTX 3070 8GB."""
    cfg = QuantConfig()
    cfg.trt_max_batch = 4
    cfg.trt_max_seq = 4096
    cfg.max_context_len = 4096
    cfg.max_batch_size = 4
    return cfg
