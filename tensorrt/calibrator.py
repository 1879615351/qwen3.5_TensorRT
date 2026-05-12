"""
TensorRT INT8 Entropy Calibrator for ONNX models.
"""
import os
import torch
import numpy as np
import tensorrt as trt


TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


class EntropyCalibrator(trt.IInt8EntropyCalibrator2):
    """Entropy-based INT8 calibrator for TensorRT."""

    def __init__(
        self,
        calibration_data: list,
        cache_file: str,
        batch_size: int = 1,
    ):
        super().__init__()
        self.calibration_data = calibration_data
        self.cache_file = cache_file
        self.batch_size = batch_size
        self.current_idx = 0

        # Pre-allocate device buffers
        self.device_input = None
        self._allocate_buffers()

    def _allocate_buffers(self):
        """Allocate pinned memory for calibration batches."""
        if len(self.calibration_data) > 0:
            sample = self.calibration_data[0]
            self.input_shape = (self.batch_size,) + tuple(sample.shape[1:])

    def get_batch_size(self) -> int:
        return self.batch_size

    def get_batch(self, names) -> list:
        if self.current_idx >= len(self.calibration_data):
            return None

        batch_start = self.current_idx
        batch_end = min(batch_start + self.batch_size, len(self.calibration_data))

        batches = []
        for i in range(batch_start, batch_end):
            sample = self.calibration_data[i]
            if isinstance(sample, torch.Tensor):
                batches.append(sample.numpy().astype(np.int64).ravel())

        self.current_idx = batch_end

        if len(batches) == 0:
            return None

        return batches

    def read_calibration_cache(self):
        if os.path.exists(self.cache_file):
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        os.makedirs(os.path.dirname(self.cache_file), exist_ok=True)
        with open(self.cache_file, "wb") as f:
            f.write(cache)
        print(f"Calibration cache written to {self.cache_file}")


class MinMaxCalibrator(trt.IInt8MinMaxCalibrator):
    """MinMax INT8 calibrator for TensorRT."""

    def __init__(self, calibration_data: list, cache_file: str):
        super().__init__()
        self.calibration_data = calibration_data
        self.cache_file = cache_file
        self.current_idx = 0

    def get_batch_size(self) -> int:
        return 1

    def get_batch(self, names) -> list:
        if self.current_idx >= len(self.calibration_data):
            return None
        sample = self.calibration_data[self.current_idx].numpy().astype(np.int64).ravel()
        self.current_idx += 1
        return [sample]

    def read_calibration_cache(self):
        if os.path.exists(self.cache_file):
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        os.makedirs(os.path.dirname(self.cache_file), exist_ok=True)
        with open(self.cache_file, "wb") as f:
            f.write(cache)


def load_calibration_data(max_samples: int = 512):
    """Load calibration data for TensorRT INT8 calibration."""
    data_path = "/home/qwen_quant/project/calibration/dataset/calibration_data.pt"

    if not os.path.exists(data_path):
        print("No calibration data found, generating synthetic...")
        return [
            torch.randint(100, 50000, (1, 2048), dtype=torch.long)
            for _ in range(max_samples)
        ]

    data = torch.load(data_path, weights_only=False)
    return data["input_ids"][:max_samples]
