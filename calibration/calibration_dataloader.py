"""
Calibration DataLoader for TensorRT Model Optimizer SmoothQuant.
Provides batched input_ids for activation calibration.
"""
import torch
from typing import Iterator, List
from torch.utils.data import DataLoader, IterableDataset


class CalibrationDataset(IterableDataset):
    """Streaming calibration dataset for quantization."""

    def __init__(self, data_path: str, batch_size: int = 1):
        self.data = torch.load(data_path, weights_only=False)
        self.batch_size = batch_size
        self.input_ids_list: List[torch.Tensor] = self.data["input_ids"]

    def __iter__(self):
        for input_ids in self.input_ids_list:
            batch = input_ids.unsqueeze(0)  # [1, seq_len]
            yield {"input_ids": batch}

    def __len__(self):
        return len(self.input_ids_list)


def get_calibration_dataloader(
    data_path: str = "/home/qwen_quant/project/calibration/dataset/calibration_data.pt",
    batch_size: int = 1,
    num_samples: int = 512,
) -> DataLoader:
    """Create calibration dataloader for SmoothQuant.

    Args:
        data_path: Path to calibration data .pt file
        batch_size: Batch size for calibration (usually 1)
        num_samples: Maximum number of calibration samples

    Returns:
        DataLoader yielding {"input_ids": tensor} batches
    """
    dataset = CalibrationDataset(data_path, batch_size=batch_size)

    dataloader = DataLoader(
        dataset,
        batch_size=None,  # dataset already batches
        num_workers=0,
    )

    return dataloader


def get_calibration_data_as_list(
    data_path: str = "/home/qwen_quant/project/calibration/dataset/calibration_data.pt",
    max_samples: int = 512,
) -> List[torch.Tensor]:
    """Return calibration data as list of tensors for Model Optimizer."""
    data = torch.load(data_path, weights_only=False)
    tensors = data["input_ids"][:max_samples]
    return [t.unsqueeze(0) for t in tensors]  # [1, seq_len] each


if __name__ == "__main__":
    loader = get_calibration_dataloader()
    for i, batch in enumerate(loader):
        print(f"Batch {i}: input_ids shape = {batch['input_ids'].shape}")
        if i >= 2:
            break
    print("Calibration dataloader OK")
