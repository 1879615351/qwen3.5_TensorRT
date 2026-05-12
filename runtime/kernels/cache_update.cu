/**
 * KV Cache Update CUDA Kernel.
 * Copies new K/V values into the paged cache.
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace trt_llm {

__global__ void cache_update_kernel(
    const half* new_k,       // [num_heads, num_tokens, head_dim]
    const half* new_v,       // [num_heads, num_tokens, head_dim]
    half* k_cache,           // [num_blocks, num_heads, block_size, head_dim]
    half* v_cache,           // [num_blocks, num_heads, block_size, head_dim]
    const int* block_table,  // [max_blocks]
    int start_pos,
    int num_tokens,
    int num_heads,
    int head_dim,
    int block_size
) {
    int total = num_tokens * num_heads * head_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= total) return;

    // Decode indices
    int d = idx % head_dim;
    int h = (idx / head_dim) % num_heads;
    int t = (idx / (num_heads * head_dim));

    int global_pos = start_pos + t;
    int block_idx = global_pos / block_size;
    int offset = global_pos % block_size;

    int phys_block = block_table[block_idx];

    // Write K
    int k_dst = phys_block * num_heads * block_size * head_dim
              + h * block_size * head_dim
              + offset * head_dim + d;
    int k_src = t * num_heads * head_dim + h * head_dim + d;

    k_cache[k_dst] = new_k[k_src];

    // Write V
    int v_dst = phys_block * num_heads * block_size * head_dim
              + h * block_size * head_dim
              + offset * head_dim + d;
    int v_src = t * num_heads * head_dim + h * head_dim + d;

    v_cache[v_dst] = new_v[v_src];
}

void update_kv_cache_kernel_launch(
    const half* new_k,
    const half* new_v,
    half* k_cache,
    half* v_cache,
    const int* block_table,
    int start_pos,
    int num_tokens,
    int num_heads,
    int head_dim,
    int block_size,
    cudaStream_t stream
) {
    int total = num_tokens * num_heads * head_dim;
    int block_dim = 256;
    int grid_dim = (total + block_dim - 1) / block_dim;

    cache_update_kernel<<<grid_dim, block_dim, 0, stream>>>(
        new_k, new_v, k_cache, v_cache, block_table,
        start_pos, num_tokens, num_heads, head_dim, block_size
    );
}

} // namespace trt_llm
