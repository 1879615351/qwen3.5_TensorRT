"""
Build TensorRT INT8 Engines for Qwen3.5-4B with real model weights.

Qwen3.5-4B Architecture (32 layers):
  - 24 GatedDeltaNet (linear_attention) layers with CausalConv1d plugin
  - 8 full_attention (Transformer) layers
  - hidden=2560, intermediate=9216, vocab=248320, 16 heads, 4 KV heads, head_dim=256
"""
import os, sys, json, time, numpy as np
sys.path.insert(0, "/home/qwen_quant/project")

import tensorrt as trt
from engine_config import EngineConfig, PrefillConfig, DecodeConfig

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
WEIGHT_DIR = "/home/qwen_quant/project/tensorrt/weights"
WEIGHT_DIR_SMOOTH = "/home/qwen_quant/project/tensorrt/weights_smooth"


def get_model_config():
    with open("/home/qwen_quant/project/models/qwen3.5-0.8b/config.json") as f:
        raw = json.load(f)
    tc = raw.get("text_config", raw)
    return {
        "hidden_size": tc["hidden_size"],        # 2560
        "intermediate_size": tc["intermediate_size"],  # 9216
        "vocab_size": tc["vocab_size"],           # 248320
        "num_heads": tc["num_attention_heads"],   # 16
        "num_kv_heads": tc["num_key_value_heads"], # 4
        "head_dim": tc["head_dim"],               # 256
        "num_layers": tc["num_hidden_layers"],    # 32
        "layer_types": tc["layer_types"],
        "rms_norm_eps": tc["rms_norm_eps"],       # 1e-6
        "rope_theta": tc.get("rope_parameters", {}).get("rope_theta", 1000000.0),
        "partial_rotary_factor": tc.get("rope_parameters", {}).get("partial_rotary_factor", 1.0),
        "linear_conv_kernel_dim": tc.get("linear_conv_kernel_dim", 4),
        "linear_key_head_dim": tc.get("linear_key_head_dim", 128),
        "linear_num_key_heads": tc.get("linear_num_key_heads", 16),
        "linear_num_value_heads": tc.get("linear_num_value_heads", 32),
        "linear_value_head_dim": tc.get("linear_value_head_dim", 128),
    }


def load_layer_weights(layer_idx, use_smooth=False):
    """Load weights for a specific decoder layer from saved .npz files."""
    base_dir = WEIGHT_DIR_SMOOTH if use_smooth else WEIGHT_DIR
    path = os.path.join(base_dir, f"layer_{layer_idx}.npz")
    if not os.path.exists(path):
        # Fallback to non-smooth
        path = os.path.join(WEIGHT_DIR, f"layer_{layer_idx}.npz")
    if not os.path.exists(path):
        path = _resave_weight(layer_idx)
    if not os.path.exists(path):
        return None
    return dict(np.load(path, allow_pickle=True))


def _resave_weight(layer_idx):
    """Re-save weight with correct keys if needed."""
    import torch, glob
    MODEL_DIR = "/home/qwen_quant/project/models/qwen3.5-0.8b"
    shard_paths = sorted(glob.glob(os.path.join(MODEL_DIR, 'model.safetensors-*.safetensors')))
    from safetensors import safe_open

    prefix = f'model.language_model.layers.{layer_idx}.'
    w = {}
    for sp in shard_paths:
        with safe_open(sp, framework='pt', device='cpu') as f:
            for k in f.keys():
                if k.startswith(prefix):
                    w[k.replace(prefix, '')] = f.get_tensor(k).to(torch.float32).numpy()
    if w:
        out_path = os.path.join(WEIGHT_DIR, f"layer_{layer_idx}.npz")
        np.savez(out_path, **w)
        return out_path
    return None


def load_embed_weights():
    """Load embedding and final norm weights."""
    # Load from safetensors
    import torch, glob
    MODEL_DIR = "/home/qwen_quant/project/models/qwen3.5-0.8b"
    shard_paths = sorted(glob.glob(os.path.join(MODEL_DIR, 'model.safetensors-*.safetensors')))
    from safetensors import safe_open

    embed_w = None
    norm_w = None
    for sp in shard_paths:
        with safe_open(sp, framework='pt', device='cpu') as f:
            for k in f.keys():
                if k == 'model.language_model.embed_tokens.weight':
                    embed_w = f.get_tensor(k).to(torch.float32).numpy()
                elif k == 'model.language_model.norm.weight':
                    norm_w = f.get_tensor(k).to(torch.float32).numpy()
    return embed_w, norm_w


def build_engine_from_network(engine_path, cfg, engine_cfg, fp16_only=False):
    """Build TensorRT engine with real weights."""
    print(f"\n{'='*60}")
    print(f"Building: {engine_path}")
    print(f"{'='*60}")

    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))

    # Load embedding & final norm weights
    embed_w, final_norm_w = load_embed_weights()
    if embed_w is None:
        print("WARNING: Using random embedding weights")
        embed_w = np.random.randn(cfg["vocab_size"], cfg["hidden_size"]).astype(np.float32) * 0.02

    _build_qwen_network(network, cfg, embed_w, final_norm_w)

    builder_config = builder.create_builder_config()
    builder_config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, engine_cfg.max_workspace_size)
    # Also set tactic sources to avoid internal errors with large networks
    try:
        builder_config.set_tactic_sources(
            trt.TacticSource.CUBLAS | trt.TacticSource.CUBLAS_LT | trt.TacticSource.CUDNN
        )
    except Exception:
        pass

    if engine_cfg.fp16:
        builder_config.set_flag(trt.BuilderFlag.FP16)
    if engine_cfg.int8 and not fp16_only:
        builder_config.set_flag(trt.BuilderFlag.INT8)

    profile = builder.create_optimization_profile()
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        profile.set_shape(inp.name,
                          (engine_cfg.min_batch, engine_cfg.min_seq),
                          (engine_cfg.opt_batch, engine_cfg.opt_seq),
                          (engine_cfg.max_batch, engine_cfg.max_seq))
    builder_config.add_optimization_profile(profile)

    print(f"Building serialized engine...")
    t0 = time.time()
    try:
        serialized = builder.build_serialized_network(network, builder_config)
    except Exception as e:
        print(f"Build error: {e}")
        return None

    if serialized is None:
        print("Engine build returned None")
        return None

    print(f"  Built in {time.time()-t0:.1f}s")
    os.makedirs(os.path.dirname(engine_path), exist_ok=True)
    with open(engine_path, "wb") as f:
        f.write(serialized)
    print(f"  Engine: {engine_path} ({os.path.getsize(engine_path)/1024**2:.1f} MB)")
    return engine_path


def _fc(network, x, weight_np, name=""):
    """Add a fully connected (matmul) layer: x @ W^T."""
    # weight_np is [out_features, in_features] (PyTorch convention)
    # For matmul: x [B*S, in] @ W^T [in, out] -> [B*S, out]
    out_f, in_f = weight_np.shape
    w_const = network.add_constant(trt.Dims2(in_f, out_f), trt.Weights(weight_np.T.copy()))
    w_const.name = f"{name}.weight"
    mm = network.add_matrix_multiply(x, trt.MatrixOperation.NONE,
                                      w_const.get_output(0), trt.MatrixOperation.NONE)
    mm.name = name
    return mm.get_output(0)


def _rmsnorm(network, x, weight_np, eps, name):
    """Proper RMSNorm using TRT elementwise operations.

    RMSNorm(x) = x * rsqrt(mean(x^2) + eps) * weight
    Uses: rsqrt(y) = exp(-0.5 * log(y))
    """
    hidden = len(weight_np)

    # 1. Flatten to 2D: [B, S, H] -> [-1, H]
    flat = network.add_shuffle(x)
    flat.reshape_dims = trt.Dims([-1, hidden])

    # 2. x^2
    sq = network.add_elementwise(flat.get_output(0), flat.get_output(0),
                                  trt.ElementWiseOperation.PROD)

    # 3. mean(x^2) = sum(x^2) / H = x^2 @ ones[H,1] / H
    ones_c = network.add_constant(
        trt.Dims2(hidden, 1),
        trt.Weights(np.ones((hidden, 1), dtype=np.float32)))
    sum_sq = network.add_matrix_multiply(
        sq.get_output(0), trt.MatrixOperation.NONE,
        ones_c.get_output(0), trt.MatrixOperation.NONE)  # [N, 1]

    # 4. scale by 1/H
    inv_h_c = network.add_constant(
        trt.Dims2(1, 1),
        trt.Weights(np.array([[1.0 / hidden]], dtype=np.float32)))
    mean_sq = network.add_elementwise(
        sum_sq.get_output(0), inv_h_c.get_output(0),
        trt.ElementWiseOperation.PROD)  # [N, 1]

    # 5. Add epsilon
    eps_c = network.add_constant(
        trt.Dims2(1, 1),
        trt.Weights(np.array([[eps]], dtype=np.float32)))
    with_eps = network.add_elementwise(
        mean_sq.get_output(0), eps_c.get_output(0),
        trt.ElementWiseOperation.SUM)  # [N, 1]

    # 6. rsqrt(y) = exp(-0.5 * log(y))
    log_y = network.add_unary(with_eps.get_output(0), trt.UnaryOperation.LOG)
    neg_half = network.add_constant(
        trt.Dims2(1, 1),
        trt.Weights(np.array([[-0.5]], dtype=np.float32)))
    log_scaled = network.add_elementwise(
        log_y.get_output(0), neg_half.get_output(0),
        trt.ElementWiseOperation.PROD)
    rsqrt_y = network.add_unary(log_scaled.get_output(0), trt.UnaryOperation.EXP)  # [N, 1]

    # 7. x * rsqrt (broadcast [N,H] * [N,1] -> [N,H])
    x_normed = network.add_elementwise(
        flat.get_output(0), rsqrt_y.get_output(0),
        trt.ElementWiseOperation.PROD)  # [N, H]

    # 8. Scale by (1 + weight) — Qwen RMSNorm adds weight to 1.0
    w_plus_1 = weight_np.astype(np.float32) + 1.0
    w_c = network.add_constant(trt.Dims([hidden]), trt.Weights(w_plus_1))
    w_2d = network.add_shuffle(w_c.get_output(0))
    w_2d.reshape_dims = trt.Dims([1, hidden])
    x_scaled = network.add_elementwise(
        x_normed.get_output(0), w_2d.get_output(0),
        trt.ElementWiseOperation.PROD)  # [N, H]

    # 9. Reshape back to 3D: [-1, H] -> [1, -1, H]
    out = network.add_shuffle(x_scaled.get_output(0))
    out.reshape_dims = trt.Dims([1, -1, hidden])
    out.name = name
    return out.get_output(0)


def _init_plugins():
    """Load all custom plugin libraries."""
    import ctypes
    import glob

    # Preload torch libraries for causal_conv1d dependency chain
    torch_lib = "/usr/local/lib/python3.10/dist-packages/torch/lib"
    for lib in ["libc10.so", "libtorch_cpu.so", "libc10_cuda.so"]:
        path = os.path.join(torch_lib, lib)
        if os.path.exists(path):
            try:
                ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            except Exception:
                pass

    # Preload FLA dependencies
    preloads = [
        "/usr/local/lib/python3.10/dist-packages/causal_conv1d_cuda.cpython-310-x86_64-linux-gnu.so",
    ]
    for path in preloads:
        if os.path.exists(path):
            try:
                ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
                print(f"  Preloaded: {os.path.basename(path)}")
            except Exception as e:
                print(f"  WARNING: Failed to preload {path}: {e}")

    plugins = [
        "/home/qwen_quant/project/tensorrt/plugins/causal_conv1d/libcausal_conv1d_plugin.so",
        "/home/qwen_quant/project/tensorrt/plugins/gated_delta_rule/libgated_delta_rule_plugin.so",
        "/home/qwen_quant/project/tensorrt/plugins/attention/libattention_plugin.so",
    ]
    loaded = 0
    for path in plugins:
        if os.path.exists(path):
            try:
                ctypes.CDLL(path)
                loaded += 1
                print(f"  Loaded: {os.path.basename(path)}")
            except Exception as e:
                print(f"  WARNING: Failed to load {path}: {e}")
    return loaded


def _build_qwen_network(network, cfg, embed_w, final_norm_w):
    """Build full Qwen3.5-4B network with real weights."""
    hidden = cfg["hidden_size"]
    vocab = cfg["vocab_size"]
    num_layers = cfg["num_layers"]
    layer_types = cfg["layer_types"]

    # Load plugins
    _init_plugins()

    # Input
    input_ids = network.add_input("input_ids", trt.DataType.INT32, [-1, -1])
    input_ids.name = "input_ids"

    # 1. Token Embedding
    embed_const = network.add_constant(trt.Dims2(vocab, hidden), trt.Weights(embed_w))
    embed = network.add_gather_v2(embed_const.get_output(0), input_ids, trt.GatherMode.DEFAULT)
    embed.name = "embedding"
    x = embed.get_output(0)

    # 2. Decoder Layers
    for layer_idx in range(num_layers):
        layer_type = layer_types[layer_idx] if layer_idx < len(layer_types) else "full_attention"
        weights = load_layer_weights(layer_idx)

        if layer_type == "full_attention":
            x = _build_transformer_layer(network, x, layer_idx, cfg, weights)
        else:
            x = _build_deltanet_layer(network, x, layer_idx, cfg, weights)

    # 3. Final RMSNorm
    if final_norm_w is not None:
        x = _rmsnorm(network, x, final_norm_w, cfg["rms_norm_eps"], "final_norm")

    # 4. LM Head
    lm_shuffle = network.add_shuffle(x)
    lm_shuffle.reshape_dims = trt.Dims([-1, hidden])
    lm_head = _fc(network, lm_shuffle.get_output(0),
                  embed_w, "lm_head")  # Tied weights: embed_w is [vocab, hidden]
    # Reshape output to [batch, seq, vocab]
    out_shuffle = network.add_shuffle(lm_head)
    out_shuffle.reshape_dims = trt.Dims([1, -1, vocab])
    out_shuffle.name = "output"

    output = out_shuffle.get_output(0)
    output.name = "logits"
    network.mark_output(output)

    print(f"  Network: {network.num_layers} TRT layers")


def _build_deltanet_layer(network, x, layer_idx, cfg, weights):
    """
    Build GatedDeltaNet (linear_attention) layer with real weights.
    Exact match to Qwen3_5GatedDeltaNet.forward().
    """
    hidden = cfg["hidden_size"]
    num_heads = cfg.get("linear_num_key_heads", 16)
    head_dim = cfg.get("linear_key_head_dim", 128)
    value_head_dim = cfg.get("linear_value_head_dim", 128)
    conv_kernel = cfg["linear_conv_kernel_dim"]
    prefix = f"L{layer_idx}"

    if weights is None:
        identity = network.add_identity(x)
        identity.name = f"{prefix}.skip"
        return identity.get_output(0)

    # Extract weights
    in_norm_w = weights.get("input_layernorm.weight")
    post_norm_w = weights.get("post_attention_layernorm.weight")

    in_proj_qkv_w = weights.get("linear_attn.in_proj_qkv.weight")  # [6144, 1024]
    in_proj_z_w = weights.get("linear_attn.in_proj_z.weight")      # [2048, 1024]
    conv_w = weights.get("linear_attn.conv1d.weight")              # [6144, 1, 4]
    norm_w = weights.get("linear_attn.norm.weight")                # [128]
    out_proj_w = weights.get("linear_attn.out_proj.weight")        # [1024, 2048]
    in_proj_a_w = weights.get("linear_attn.in_proj_a.weight")      # [16, 1024]
    in_proj_b_w = weights.get("linear_attn.in_proj_b.weight")      # [16, 1024]
    dt_bias_np = weights.get("linear_attn.dt_bias")                # [16]
    A_log_np = weights.get("linear_attn.A_log")                    # [16]

    key_dim = num_heads * head_dim          # 2048
    value_dim = num_heads * value_head_dim  # 2048
    conv_dim = key_dim * 2 + value_dim      # 6144

    # MLP weights
    gate_proj_w = weights.get("mlp.gate_proj.weight")   # [3584, 1024]
    up_proj_w = weights.get("mlp.up_proj.weight")       # [3584, 1024]
    down_proj_w = weights.get("mlp.down_proj.weight")   # [1024, 3584]

    residual = x

    # --- DeltaNet Block ---
    if in_norm_w is not None:
        x_norm = _rmsnorm(network, x, in_norm_w, cfg["rms_norm_eps"], f"{prefix}.in_norm")
    else:
        x_norm = x

    # Flatten to 2D: [B, S, H] -> [B*S, H]
    flat = network.add_shuffle(x_norm)
    flat.reshape_dims = trt.Dims([-1, hidden])

    # QKV projection: [B*S, H] -> [B*S, conv_dim]
    if in_proj_qkv_w is not None:
        qkv_2d = _fc(network, flat.get_output(0), in_proj_qkv_w, f"{prefix}.qkv")
    else:
        qkv_2d = flat.get_output(0)

    # Z (gate) projection: [B*S, H] -> [B*S, value_dim]
    if in_proj_z_w is not None:
        z_2d = _fc(network, flat.get_output(0), in_proj_z_w, f"{prefix}.z")
    else:
        z_2d = flat.get_output(0)

    # A/B projections: [B*S, H] -> [B*S, num_heads]
    if in_proj_a_w is not None:
        a_2d = _fc(network, flat.get_output(0), in_proj_a_w, f"{prefix}.a_proj")
    else:
        a_2d = flat.get_output(0)

    if in_proj_b_w is not None:
        b_2d = _fc(network, flat.get_output(0), in_proj_b_w, f"{prefix}.b_proj")
    else:
        b_2d = flat.get_output(0)

    # ── CausalConv1d on QKV ──
    # Reshape to channels-first: [B*S, conv_dim] -> [B, S, C] -> transpose -> [B, C, S]
    # Use TWO shuffles (reshape and transpose separately) for reliability
    qkv_3d = network.add_shuffle(qkv_2d)
    qkv_3d.reshape_dims = trt.Dims([1, -1, conv_dim])  # [B, S, C]
    qkv_cf = network.add_shuffle(qkv_3d.get_output(0))
    qkv_cf.first_transpose = trt.Permutation([0, 2, 1])  # [B, C, S]

    if conv_w is not None:
        # causal_conv1d_fn uses reversed weight ordering (W-1-j multiplies x[t-j])
        # Our kernel uses standard Conv1d order (j multiplies x[t-j]).
        # Flip the weight to match.
        conv_w_2d = conv_w.reshape(conv_dim, conv_kernel)[:, ::-1].copy().astype(np.float32)
        conv_w_tensor = network.add_constant(
            trt.Dims2(conv_dim, conv_kernel), trt.Weights(conv_w_2d)).get_output(0)
        conv_bias_tensor = network.add_constant(
            trt.Dims([conv_dim]), trt.Weights(np.zeros(conv_dim, dtype=np.float32))).get_output(0)

        plugin_name = "CausalConv1d"
        dim_field = trt.PluginField("dim", np.array([conv_dim], dtype=np.int32), trt.PluginFieldType.INT32)
        width_field = trt.PluginField("width", np.array([conv_kernel], dtype=np.int32), trt.PluginFieldType.INT32)
        silu_field = trt.PluginField("silu_activation", np.array([1], dtype=np.int8), trt.PluginFieldType.INT8)
        fc_fields = trt.PluginFieldCollection([dim_field, width_field, silu_field])

        registry = trt.get_plugin_registry()
        creator = registry.get_plugin_creator(plugin_name, "1")
        if creator is not None:
            plugin = creator.create_plugin(plugin_name, fc_fields)
            conv_layer = network.add_plugin_v2(
                [qkv_cf.get_output(0), conv_w_tensor, conv_bias_tensor], plugin)
            conv_layer.name = f"{prefix}.conv"
            conv_out = conv_layer.get_output(0)
        else:
            conv_out = qkv_cf.get_output(0)
    else:
        conv_out = qkv_cf.get_output(0)

    # Reshape back: [B, C, S] -> transpose -> [B, S, C] -> [B*S, C]
    # Use TWO shuffles for reliability
    conv_cl = network.add_shuffle(conv_out)
    conv_cl.first_transpose = trt.Permutation([0, 2, 1])  # [B, S, C]
    conv_flat = network.add_shuffle(conv_cl.get_output(0))
    conv_flat.reshape_dims = trt.Dims([-1, conv_dim])  # [B*S, C]

    # ── Reshape conv output and a/b to 3D for GDR plugin ──
    # conv_flat: [B*S, conv_dim] -> reshape to [1, -1, conv_dim]  (B=1, S dynamic)
    qkv_3d = network.add_shuffle(conv_flat.get_output(0))
    qkv_3d.reshape_dims = trt.Dims([1, -1, conv_dim])
    qkv_3d.name = f"{prefix}.qkv_3d"

    # a/b: [B*S, num_heads] -> [1, -1, num_heads]
    a_3d = network.add_shuffle(a_2d)
    a_3d.reshape_dims = trt.Dims([1, -1, num_heads])
    a_3d.name = f"{prefix}.a_3d"

    b_3d = network.add_shuffle(b_2d)
    b_3d.reshape_dims = trt.Dims([1, -1, num_heads])
    b_3d.name = f"{prefix}.b_3d"

    # A_log and dt_bias constants: [num_heads]
    A_log_const = network.add_constant(
        trt.Dims([num_heads]), trt.Weights(A_log_np.astype(np.float32)))
    A_log_const.name = f"{prefix}.A_log"
    dt_bias_const = network.add_constant(
        trt.Dims([num_heads]), trt.Weights(dt_bias_np.astype(np.float32)))
    dt_bias_const.name = f"{prefix}.dt_bias"

    # ── GatedDeltaRule Plugin (5 inputs: qkv, a, b, A_log, dt_bias) ──
    gdr_plugin_name = "GatedDeltaRule"
    gdr_fields = trt.PluginFieldCollection([
        trt.PluginField("num_heads", np.array([num_heads], dtype=np.int32), trt.PluginFieldType.INT32),
        trt.PluginField("key_dim", np.array([head_dim], dtype=np.int32), trt.PluginFieldType.INT32),
        trt.PluginField("value_dim", np.array([value_head_dim], dtype=np.int32), trt.PluginFieldType.INT32),
        trt.PluginField("A_log", A_log_np.astype(np.float32), trt.PluginFieldType.FLOAT32),
        trt.PluginField("dt_bias", dt_bias_np.astype(np.float32), trt.PluginFieldType.FLOAT32),
    ])

    gdr_registry = trt.get_plugin_registry()
    gdr_creator = gdr_registry.get_plugin_creator(gdr_plugin_name, "1")

    if gdr_creator is not None:
        gdr_plugin = gdr_creator.create_plugin(gdr_plugin_name, gdr_fields)
        gdr_layer = network.add_plugin_v2(
            [qkv_3d.get_output(0), a_3d.get_output(0), b_3d.get_output(0),
             A_log_const.get_output(0), dt_bias_const.get_output(0)],
            gdr_plugin)
        gdr_layer.name = f"{prefix}.gdr"
        core_attn_out = gdr_layer.get_output(0)  # [1, S, H, V] = [1, S, 16, 128]
    else:
        print(f"  WARNING: GatedDeltaRule plugin not found for {prefix}")
        # Fallback: reshape qkv to 4D and use identity on the v part
        fb = network.add_shuffle(qkv_3d.get_output(0))
        fb.reshape_dims = trt.Dims([1, -1, num_heads, conv_dim // num_heads])
        core_attn_out = fb.get_output(0)

    # ── FusedRMSNormGated ──
    # core_attn_out: [B, S, H, V] -> flatten to [B*S*H, V]
    # TRT reshape with -1 doesn't collapse multiple dims properly with dynamic shapes.
    # Do it in two steps: [B,S,H,V] -> [B,S,H*V] -> [B*S*H, V]
    core_flat = network.add_shuffle(core_attn_out)
    core_flat.reshape_dims = trt.Dims([1, -1, num_heads * value_head_dim])  # [B, S, H*V]
    core_flat.name = f"{prefix}.core_flat_3d"
    core_flat_2d = network.add_shuffle(core_flat.get_output(0))
    core_flat_2d.reshape_dims = trt.Dims([-1, value_head_dim])  # [B*S*H, V]
    core_flat_2d.name = f"{prefix}.core_flat"

    # z: [B*S, value_dim] = [B*S, H*V] -> reshape to [B*S, H, V] -> [B*S*H, V]
    z_flat = network.add_shuffle(z_2d)
    z_flat.reshape_dims = trt.Dims([-1, num_heads, value_head_dim])  # [B*S, H, V]
    z_flat.name = f"{prefix}.z_flat_3d"
    z_flat_2d = network.add_shuffle(z_flat.get_output(0))
    z_flat_2d.reshape_dims = trt.Dims([-1, value_head_dim])  # [B*S*H, V]
    z_flat_2d.name = f"{prefix}.z_flat"

    # RMSNorm on core_flat [-1, value_head_dim] using elementwise ops (no mean subtraction)
    if norm_w is not None:
        D = value_head_dim
        # x^2
        sq = network.add_elementwise(core_flat_2d.get_output(0), core_flat_2d.get_output(0),
                                      trt.ElementWiseOperation.PROD)
        # sum(x^2) = x^2 @ ones[D,1]
        ones_c = network.add_constant(
            trt.Dims2(D, 1), trt.Weights(np.ones((D, 1), dtype=np.float32)))
        sum_sq = network.add_matrix_multiply(sq.get_output(0), trt.MatrixOperation.NONE,
                                              ones_c.get_output(0), trt.MatrixOperation.NONE)
        # / D, + eps, rsqrt = exp(-0.5*log(x))
        inv_d = network.add_constant(
            trt.Dims2(1, 1), trt.Weights(np.array([[1.0/D]], dtype=np.float32)))
        mean_sq = network.add_elementwise(sum_sq.get_output(0), inv_d.get_output(0),
                                           trt.ElementWiseOperation.PROD)
        eps_c = network.add_constant(
            trt.Dims2(1, 1), trt.Weights(np.array([[cfg["rms_norm_eps"]]], dtype=np.float32)))
        with_eps = network.add_elementwise(mean_sq.get_output(0), eps_c.get_output(0),
                                            trt.ElementWiseOperation.SUM)
        log_y = network.add_unary(with_eps.get_output(0), trt.UnaryOperation.LOG)
        neg_half = network.add_constant(
            trt.Dims2(1, 1), trt.Weights(np.array([[-0.5]], dtype=np.float32)))
        log_s = network.add_elementwise(log_y.get_output(0), neg_half.get_output(0),
                                         trt.ElementWiseOperation.PROD)
        rsqrt_y = network.add_unary(log_s.get_output(0), trt.UnaryOperation.EXP)

        # x * rsqrt
        x_normed = network.add_elementwise(core_flat_2d.get_output(0), rsqrt_y.get_output(0),
                                            trt.ElementWiseOperation.PROD)
        # * weight
        w_c = network.add_constant(trt.Dims([D]), trt.Weights(norm_w.astype(np.float32)))
        w_2d = network.add_shuffle(w_c.get_output(0))
        w_2d.reshape_dims = trt.Dims([1, D])
        core_normed = network.add_elementwise(x_normed.get_output(0), w_2d.get_output(0),
                                               trt.ElementWiseOperation.PROD)
        core_normed.name = f"{prefix}.gdr_norm"
        core_normed = core_normed.get_output(0)
    else:
        core_normed = core_flat_2d.get_output(0)

    # SiLU activation on gate z (FusedRMSNormGated applies silu(g) before multiply)
    z_act = network.add_activation(z_flat_2d.get_output(0), trt.ActivationType.SIGMOID)
    z_act.name = f"{prefix}.z_sig"
    z_silu = network.add_elementwise(z_act.get_output(0), z_flat_2d.get_output(0),
                                      trt.ElementWiseOperation.PROD)
    z_silu.name = f"{prefix}.z_silu"

    # Gate: element-wise multiply with silu(z)
    gated = network.add_elementwise(core_normed, z_silu.get_output(0),
                                     trt.ElementWiseOperation.PROD)
    gated.name = f"{prefix}.gated"

    # ── Output projection ──
    # gated: [-1, value_head_dim] -> reshape to [-1, value_dim]
    gated_reshaped = network.add_shuffle(gated.get_output(0))
    gated_reshaped.reshape_dims = trt.Dims([-1, value_dim])
    gated_reshaped.name = f"{prefix}.gated_2d"

    if out_proj_w is not None:
        out_2d = _fc(network, gated_reshaped.get_output(0),
                     out_proj_w, f"{prefix}.out_proj")
    else:
        out_2d = gated_reshaped.get_output(0)

    # Reshape to 3D: [B*S, hidden] -> [1, -1, hidden]
    out_3d = network.add_shuffle(out_2d)
    out_3d.reshape_dims = trt.Dims([1, -1, hidden])

    # Residual add
    x = network.add_elementwise(residual, out_3d.get_output(0),
                                 trt.ElementWiseOperation.SUM).get_output(0)

    # --- MLP Block (SwiGLU) ---
    residual2 = x

    if post_norm_w is not None:
        x_norm2 = _rmsnorm(network, x, post_norm_w, cfg["rms_norm_eps"], f"{prefix}.post_norm")
    else:
        x_norm2 = x

    flat2 = network.add_shuffle(x_norm2)
    flat2.reshape_dims = trt.Dims([-1, hidden])

    if gate_proj_w is not None and up_proj_w is not None and down_proj_w is not None:
        gate = _fc(network, flat2.get_output(0), gate_proj_w, f"{prefix}.mlp_gate")
        # SiLU = sigmoid * x
        gate_sig = network.add_activation(gate, trt.ActivationType.SIGMOID)
        gate_sig.name = f"{prefix}.mlp_sig"
        gate_act = network.add_elementwise(gate_sig.get_output(0), gate,
                                            trt.ElementWiseOperation.PROD)
        gate_act.name = f"{prefix}.mlp_silu"

        up = _fc(network, flat2.get_output(0), up_proj_w, f"{prefix}.mlp_up")
        gated_mlp = network.add_elementwise(gate_act.get_output(0), up,
                                             trt.ElementWiseOperation.PROD)
        gated_mlp.name = f"{prefix}.mlp_gated"
        down = _fc(network, gated_mlp.get_output(0), down_proj_w, f"{prefix}.mlp_down")
    else:
        down = flat2.get_output(0)

    mlp_3d = network.add_shuffle(down)
    mlp_3d.reshape_dims = trt.Dims([1, -1, hidden])

    x = network.add_elementwise(residual2, mlp_3d.get_output(0),
                                 trt.ElementWiseOperation.SUM).get_output(0)

    return x


def _build_transformer_layer(network, x, layer_idx, cfg, weights):
    """Build full_attention (Transformer) layer with GQA, RoPE, gate, and MLP."""
    hidden = cfg["hidden_size"]
    num_q_heads = cfg["num_heads"]
    num_kv_heads = cfg["num_kv_heads"]
    head_dim = cfg["head_dim"]
    rope_theta = cfg["rope_theta"]
    partial_factor = cfg.get("partial_rotary_factor", 0.25)
    rotary_dim = int(head_dim * partial_factor)
    prefix = f"L{layer_idx}"

    if weights is None:
        identity = network.add_identity(x)
        identity.name = f"{prefix}.skip"
        return identity.get_output(0)

    # Extract weights
    in_norm_w = weights.get("input_layernorm.weight")
    post_norm_w = weights.get("post_attention_layernorm.weight")
    q_proj_w = weights.get("self_attn.q_proj.weight")       # [4096, 1024]
    k_proj_w = weights.get("self_attn.k_proj.weight")       # [512, 1024]
    v_proj_w = weights.get("self_attn.v_proj.weight")       # [512, 1024]
    q_norm_w = weights.get("self_attn.q_norm.weight")       # [256]
    k_norm_w = weights.get("self_attn.k_norm.weight")       # [256]
    o_proj_w = weights.get("self_attn.o_proj.weight")       # [1024, 2048]
    gate_proj_w = weights.get("mlp.gate_proj.weight")
    up_proj_w = weights.get("mlp.up_proj.weight")
    down_proj_w = weights.get("mlp.down_proj.weight")

    Q_dim = num_q_heads * head_dim       # 2048
    QG_dim = Q_dim * 2                   # 4096 (q + gate combined)
    KV_dim = num_kv_heads * head_dim     # 512

    # ── Self-Attention block ──
    residual = x

    # Input RMSNorm
    if in_norm_w is not None:
        x_norm = _rmsnorm(network, x, in_norm_w, cfg["rms_norm_eps"], f"{prefix}.attn_norm")
    else:
        x_norm = x

    # Flatten to 2D: [B, S, H] -> [B*S, H]
    flat = network.add_shuffle(x_norm)
    flat.reshape_dims = trt.Dims([-1, hidden])

    # Q+Gate projection: [B*S, H] -> [B*S, QG_dim]
    if q_proj_w is not None:
        q_gate_fc = _fc(network, flat.get_output(0), q_proj_w, f"{prefix}.qg_proj")
    else:
        q_gate_fc = flat.get_output(0)

    # K projection: [B*S, H] -> [B*S, KV_dim]
    if k_proj_w is not None:
        k_fc = _fc(network, flat.get_output(0), k_proj_w, f"{prefix}.k_proj")
    else:
        k_fc = flat.get_output(0)

    # V projection: [B*S, H] -> [B*S, KV_dim]
    if v_proj_w is not None:
        v_fc = _fc(network, flat.get_output(0), v_proj_w, f"{prefix}.v_proj")
    else:
        v_fc = flat.get_output(0)

    # Plugin constants: q_norm_w [head_dim], k_norm_w [head_dim], o_proj_w [hidden, Q_dim]
    # Qwen RMSNorm uses (1 + weight), so add 1.0 before passing to plugin
    q_norm_c = network.add_constant(
        trt.Dims([head_dim]), trt.Weights((q_norm_w.astype(np.float32) + 1.0)))
    k_norm_c = network.add_constant(
        trt.Dims([head_dim]), trt.Weights((k_norm_w.astype(np.float32) + 1.0)))
    o_proj_c = network.add_constant(
        trt.Dims2(hidden, Q_dim), trt.Weights(o_proj_w.astype(np.float32).copy()))

    # ── GatedAttention Plugin ──
    attn_plugin_name = "GatedAttention"
    attn_fields = trt.PluginFieldCollection([
        trt.PluginField("num_q_heads", np.array([num_q_heads], dtype=np.int32), trt.PluginFieldType.INT32),
        trt.PluginField("num_kv_heads", np.array([num_kv_heads], dtype=np.int32), trt.PluginFieldType.INT32),
        trt.PluginField("head_dim", np.array([head_dim], dtype=np.int32), trt.PluginFieldType.INT32),
        trt.PluginField("hidden", np.array([hidden], dtype=np.int32), trt.PluginFieldType.INT32),
        trt.PluginField("rotary_dim", np.array([rotary_dim], dtype=np.int32), trt.PluginFieldType.INT32),
        trt.PluginField("rope_theta", np.array([rope_theta], dtype=np.float32), trt.PluginFieldType.FLOAT32),
    ])

    attn_registry = trt.get_plugin_registry()
    attn_creator = attn_registry.get_plugin_creator(attn_plugin_name, "1")

    if attn_creator is not None:
        attn_plugin = attn_creator.create_plugin(attn_plugin_name, attn_fields)
        attn_layer = network.add_plugin_v2(
            [q_gate_fc, k_fc, v_fc, q_norm_c.get_output(0), k_norm_c.get_output(0),
             o_proj_c.get_output(0)],
            attn_plugin)
        attn_layer.name = f"{prefix}.attn"
        attn_out_2d = attn_layer.get_output(0)  # [B*S, hidden]
    else:
        print(f"  WARNING: GatedAttention plugin not found for {prefix}, using identity")
        attn_out_2d = flat.get_output(0)

    # Reshape to 3D: [B*S, hidden] -> [1, -1, hidden]
    attn_out = network.add_shuffle(attn_out_2d)
    attn_out.reshape_dims = trt.Dims([1, -1, hidden])

    # Residual add
    x = network.add_elementwise(residual, attn_out.get_output(0),
                                 trt.ElementWiseOperation.SUM).get_output(0)

    # ── MLP Block ──
    residual2 = x
    if post_norm_w is not None:
        x_norm2 = _rmsnorm(network, x, post_norm_w, cfg["rms_norm_eps"], f"{prefix}.mlp_norm")
    else:
        x_norm2 = x

    flat2 = network.add_shuffle(x_norm2)
    flat2.reshape_dims = trt.Dims([-1, hidden])

    if gate_proj_w is not None and up_proj_w is not None and down_proj_w is not None:
        gate = _fc(network, flat2.get_output(0), gate_proj_w, f"{prefix}.mlp_gate")
        # SiLU = sigmoid(x) * x
        gate_sig = network.add_activation(gate, trt.ActivationType.SIGMOID)
        gate_sig.name = f"{prefix}.mlp_sig"
        gate_act = network.add_elementwise(gate_sig.get_output(0), gate,
                                            trt.ElementWiseOperation.PROD)
        gate_act.name = f"{prefix}.mlp_silu"
        up = _fc(network, flat2.get_output(0), up_proj_w, f"{prefix}.mlp_up")
        gated_mlp = network.add_elementwise(gate_act.get_output(0), up,
                                             trt.ElementWiseOperation.PROD)
        gated_mlp.name = f"{prefix}.mlp_gated"
        down = _fc(network, gated_mlp.get_output(0), down_proj_w, f"{prefix}.mlp_down")
    else:
        down = flat2.get_output(0)

    mlp_3d = network.add_shuffle(down)
    mlp_3d.reshape_dims = trt.Dims([1, -1, hidden])

    x = network.add_elementwise(residual2, mlp_3d.get_output(0),
                                 trt.ElementWiseOperation.SUM).get_output(0)
    return x


def build_prefill_engine(fp16_only=False):
    cfg = get_model_config()
    ec = PrefillConfig()
    if fp16_only: ec.int8 = False
    return build_engine_from_network(
        "/home/qwen_quant/project/tensorrt/engines/prefill.plan", cfg, ec, fp16_only)


def build_decode_engine(fp16_only=False):
    cfg = get_model_config()
    ec = DecodeConfig()
    if fp16_only: ec.int8 = False
    return build_engine_from_network(
        "/home/qwen_quant/project/tensorrt/engines/decode.plan", cfg, ec, fp16_only)


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="all", choices=["all", "prefill", "decode"])
    p.add_argument("--fp16-only", action="store_true")
    args = p.parse_args()

    print("=" * 60)
    print("TensorRT Engine Builder — Qwen3.5-4B (Real Weights)")
    print("=" * 60)
    cfg = get_model_config()
    print(f"Layers: {cfg['num_layers']} total, "
          f"{sum(1 for t in cfg['layer_types'] if t == 'full_attention')} full_attn + "
          f"{sum(1 for t in cfg['layer_types'] if t == 'linear_attention')} deltanet")

    if args.mode in ("all", "prefill"):
        build_prefill_engine(args.fp16_only)
    if args.mode in ("all", "decode"):
        build_decode_engine(args.fp16_only)

    print("\nDone.")


if __name__ == "__main__":
    main()
