"""
TensorRT Engine build configuration.
"""
from dataclasses import dataclass
from typing import Tuple


@dataclass
class EngineConfig:
    """TensorRT Engine configuration."""

    # Precision
    fp16: bool = True
    int8: bool = True

    # Dynamic shapes
    min_batch: int = 1
    opt_batch: int = 1
    max_batch: int = 8
    min_seq: int = 1
    opt_seq: int = 512
    max_seq: int = 4096

    # Builder optimization
    max_workspace_size: int = 4 * 1024 * 1024 * 1024  # 4GB
    tf32: bool = True
    memory_pool_limit_workspace: int = 2 * 1024 * 1024 * 1024
    builder_optimization_level: int = 3

    # Calibration
    calib_batch_size: int = 1
    calib_max_samples: int = 512

    # Timing cache
    use_timing_cache: bool = True
    timing_cache_path: str = "/home/qwen_quant/project/tensorrt/timing_cache.bin"


@dataclass
class PrefillConfig(EngineConfig):
    """Prefill engine specific config."""
    name: str = "prefill"
    min_seq: int = 1
    opt_seq: int = 512
    max_seq: int = 4096


@dataclass
class DecodeConfig(EngineConfig):
    """Decode engine specific config."""
    name: str = "decode"
    min_seq: int = 1
    opt_seq: int = 1
    max_seq: int = 1


def get_shape_profile(prefix: str, cfg: EngineConfig) -> dict:
    """Build TensorRT optimization profile shape dict."""
    return {
        f"{prefix}_input_ids": {
            "min": (cfg.min_batch, cfg.min_seq),
            "opt": (cfg.opt_batch, cfg.opt_seq),
            "max": (cfg.max_batch, cfg.max_seq),
        },
        f"{prefix}_attention_mask": {
            "min": (cfg.min_batch, cfg.min_seq),
            "opt": (cfg.opt_batch, cfg.opt_seq),
            "max": (cfg.max_batch, cfg.max_seq),
        },
        f"{prefix}_position_ids": {
            "min": (cfg.min_batch, cfg.min_seq),
            "opt": (cfg.opt_batch, cfg.opt_seq),
            "max": (cfg.max_batch, cfg.max_seq),
        },
    }
