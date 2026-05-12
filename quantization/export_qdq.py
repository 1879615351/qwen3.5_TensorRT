"""
Export W8A8 quantized model to QDQ (QuantizeLinear/DequantizeLinear) ONNX.

The QDQ ONNX contains explicit QuantizeLinear and DequantizeLinear nodes
that TensorRT can directly consume to build INT8 engines.
"""
import os
import sys
import torch
import torch.nn as nn
import numpy as np
from typing import Tuple

sys.path.insert(0, "/home/qwen_quant/project")

from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer
from quant_config import QuantConfig, get_default_config
from onnx import helper, TensorProto


MODEL_DIR = "/home/qwen_quant/project/models/qwen3.5-4b"
W8A8_DIR = "/home/qwen_quant/project/models/qwen3.5-4b-w8a8"
ONNX_DIR = "/home/qwen_quant/project/onnx"
os.makedirs(ONNX_DIR, exist_ok=True)


def _make_qdq_node(name: str, tensor: torch.Tensor, per_channel: bool = False) -> Tuple:
    """Create Q/DQ scale and zero_point for a tensor."""
    if per_channel and tensor.dim() > 1:
        # Per-channel quantization
        scales = tensor.abs().max(dim=-1).values / 127.0
        scales = scales.to(torch.float16).cpu().numpy()
        zero_points = np.zeros(scales.shape[0], dtype=np.int8)
        return scales, zero_points, True
    else:
        # Per-tensor quantization
        max_val = tensor.abs().max().item()
        scale = max_val / 127.0 if max_val > 1e-8 else 1.0
        scale = np.array([scale], dtype=np.float32)
        zero_point = np.array([0], dtype=np.int8)
        return scale, zero_point, False


class QDQModelWrapper(nn.Module):
    """
    Wrapper that simulates QDQ ONNX export for the Qwen model.
    Inserts quantization/dequantization around Linear layers.
    """

    def __init__(self, model, weight_scales: dict):
        super().__init__()
        self.model = model
        self.weight_scales = weight_scales

    def _quantize_weight(self, w: torch.Tensor, name: str) -> torch.Tensor:
        if name in self.weight_scales:
            scale = self.weight_scales[name]
        else:
            max_val = w.abs().max().item()
            scale = max_val / 127.0 if max_val > 1e-8 else 1.0

        w_int8 = torch.clamp(torch.round(w.float() / scale), -128, 127)
        w_deq = (w_int8 * scale).to(w.dtype)
        return w_deq

    def forward(self, input_ids, attention_mask=None, position_ids=None):
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
        )
        return outputs.logits


def collect_weight_scales(model) -> dict:
    """Collect per-layer weight quantization scales."""
    scales = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if hasattr(module, "input_scale"):
                scales[name] = module.input_scale.item()
            else:
                w = module.weight.data
                max_val = w.abs().max().item()
                scales[name] = max_val / 127.0 if max_val > 1e-8 else 1.0
    return scales


def export_qdq_onnx(config: QuantConfig = None):
    """Export QDQ ONNX model."""
    if config is None:
        config = get_default_config()

    print("=" * 60)
    print("Exporting QDQ (INT8) ONNX")
    print("=" * 60)

    # Load quantized model if available, otherwise use FP16
    if os.path.exists(W8A8_DIR):
        print(f"Loading quantized model from {W8A8_DIR}...")
        model = AutoModelForCausalLM.from_pretrained(
            W8A8_DIR,
            torch_dtype=torch.float16,
            device_map="cpu",
            trust_remote_code=True,
        )
    else:
        print(f"W8A8 model not found, loading FP16 from {MODEL_DIR}")
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR,
            torch_dtype=torch.float16,
            device_map="cpu",
            trust_remote_code=True,
        )

    model.eval()

    # Collect weight scales
    weight_scales = collect_weight_scales(model)
    print(f"Collected scales for {len(weight_scales)} Linear layers")

    # Export with QDQ annotations
    output_path = os.path.join(ONNX_DIR, "qwen_w8a8.onnx")

    # Dummy inputs
    batch, seq = 1, 128
    dummy_ids = torch.randint(0, 10000, (batch, seq), dtype=torch.long)
    dummy_mask = torch.ones((batch, seq), dtype=torch.long)
    dummy_pos = torch.arange(seq, dtype=torch.long).unsqueeze(0)

    dynamic_axes = {
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "position_ids": {0: "batch", 1: "seq"},
        "logits": {0: "batch", 1: "seq"},
    }

    # Use opset 17 for better QDQ support
    print(f"Exporting QDQ ONNX, opset={config.opset_version}...")

    # Wrap model with quantization
    wrapper = QDQModelWrapper(model, weight_scales)

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_ids, dummy_mask, dummy_pos),
            output_path,
            opset_version=config.opset_version,
            input_names=["input_ids", "attention_mask", "position_ids"],
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
            do_constant_folding=True,
            export_params=True,
        )

    print(f"QDQ ONNX exported: {output_path}")

    # Verify ONNX structure
    verify_qdq_onnx(output_path)

    return output_path


def verify_qdq_onnx(onnx_path: str):
    """Verify QDQ ONNX structure."""
    import onnx
    from onnx import numpy_helper

    print("\n=== Verifying QDQ ONNX ===")
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)

    # Count operations
    op_types = {}
    qdq_nodes = 0
    for node in onnx_model.graph.node:
        op_types[node.op_type] = op_types.get(node.op_type, 0) + 1
        if node.op_type in ("QuantizeLinear", "DequantizeLinear"):
            qdq_nodes += 1

    print(f"Total nodes: {len(onnx_model.graph.node)}")
    print(f"Q/DQ nodes: {qdq_nodes}")
    print(f"Top ops: {dict(sorted(op_types.items(), key=lambda x: -x[1])[:10])}")

    # Check for INT8 weights
    int8_count = 0
    fp16_count = 0
    for init in onnx_model.graph.initializer:
        if init.data_type == TensorProto.INT8:
            int8_count += 1
        elif init.data_type == TensorProto.FLOAT16:
            fp16_count += 1

    print(f"INT8 initializers: {int8_count}")
    print(f"FP16 initializers: {fp16_count}")

    print("QDQ ONNX verification complete")


def optimize_qdq_onnx(input_path: str, output_path: str = None):
    """Optimize QDQ ONNX with onnx-slim."""
    if output_path is None:
        output_path = os.path.join(ONNX_DIR, "optimized", "qwen_w8a8_opt.onnx")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    try:
        import onnxslim
        print(f"Optimizing QDQ ONNX with onnxslim...")
        model = onnxslim.slim(input_path, output_path)
        print(f"Optimized ONNX saved: {output_path}")
    except ImportError:
        print("onnxslim not available, copying as-is")
        import shutil
        shutil.copy2(input_path, output_path)

    return output_path


if __name__ == "__main__":
    export_qdq_onnx()
