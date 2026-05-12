/**
 * Rotary Position Embedding (RoPE) CUDA Kernel.
 * Applies rotary position embedding to query and key tensors.
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>

namespace trt_llm {

__global__ void rope_kernel(
    half* q,                  // [batch, num_heads, seq_len, head_dim]
    half* k,                  // [batch, num_heads, seq_len, head_dim]
    const int* position_ids,  // [batch, seq_len]
    int num_heads,
    int seq_len,
    int head_dim,
    float rope_theta = 10000.0f
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_heads * seq_len * (head_dim / 2);

    if (idx >= total) return;

    // Decode indices
    int pair_idx = idx % (head_dim / 2);
    int seq_idx = (idx / (head_dim / 2)) % seq_len;
    int head_idx = idx / ((head_dim / 2) * seq_len);

    int pos = position_ids[seq_idx];

    // Compute rotary frequency
    float freq = 1.0f / powf(rope_theta, (2.0f * pair_idx) / head_dim);
    float angle = pos * freq;
    float cos_val = cosf(angle);
    float sin_val = sinf(angle);

    // Apply to Q
    int base_q = head_idx * seq_len * head_dim + seq_idx * head_dim;
    half q0 = q[base_q + 2 * pair_idx];
    half q1 = q[base_q + 2 * pair_idx + 1];

    float q0_f = __half2float(q0);
    float q1_f = __half2float(q1);

    q[base_q + 2 * pair_idx] = __float2half(q0_f * cos_val - q1_f * sin_val);
    q[base_q + 2 * pair_idx + 1] = __float2half(q0_f * sin_val + q1_f * cos_val);

    // Apply to K
    int base_k = head_idx * seq_len * head_dim + seq_idx * head_dim;
    half k0 = k[base_k + 2 * pair_idx];
    half k1 = k[base_k + 2 * pair_idx + 1];

    float k0_f = __half2float(k0);
    float k1_f = __half2float(k1);

    k[base_k + 2 * pair_idx] = __float2half(k0_f * cos_val - k1_f * sin_val);
    k[base_k + 2 * pair_idx + 1] = __float2half(k0_f * sin_val + k1_f * cos_val);
}

void apply_rotary_embedding(
    half* q,
    half* k,
    const int* d_position_ids,
    int batch_size,
    int num_heads,
    int seq_len,
    int head_dim,
    cudaStream_t stream
) {
    int total_elems = num_heads * seq_len * (head_dim / 2);
    int block_size = 256;
    int grid_size = (total_elems + block_size - 1) / block_size;

    rope_kernel<<<grid_size, block_size, 0, stream>>>(
        q, k, d_position_ids, num_heads, seq_len, head_dim
    );
}

} // namespace trt_llm
