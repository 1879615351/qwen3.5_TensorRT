/**
 * RMS Normalization CUDA Kernel.
 * Used by Qwen models instead of LayerNorm.
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>

namespace trt_llm {

__global__ void rmsnorm_kernel(
    const half* input,    // [batch, seq_len, hidden_size]
    const half* weight,   // [hidden_size]
    half* output,         // [batch, seq_len, hidden_size]
    int batch_size,
    int seq_len,
    int hidden_size,
    float epsilon = 1e-6f
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    if (row >= batch_size * seq_len) return;

    const half* in_row = input + row * hidden_size;
    half* out_row = output + row * hidden_size;

    // Compute RMS
    float sum_sq = 0.0f;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        float val = __half2float(in_row[i]);
        sum_sq += val * val;
    }

    // Warp-level reduction
    __shared__ float shared_sum[32];
    int warp_id = tid / 32;
    int lane_id = tid % 32;

    // Reduce within warp
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
    }

    if (lane_id == 0) {
        shared_sum[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        sum_sq = (tid < blockDim.x / 32) ? shared_sum[tid] : 0.0f;
        for (int offset = (blockDim.x / 32) / 2; offset > 0; offset >>= 1) {
            sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
        }
    }
    __syncthreads();

    if (tid == 0) {
        float rms = rsqrtf(sum_sq / hidden_size + epsilon);
        shared_sum[0] = rms;
    }
    __syncthreads();

    float rms = shared_sum[0];

    // Apply normalization and scale
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        float val = __half2float(in_row[i]);
        float w = __half2float(weight[i]);
        out_row[i] = __float2half(val * rms * w);
    }
}

void apply_rmsnorm(
    const half* input,
    const half* weight,
    half* output,
    int batch_size,
    int seq_len,
    int hidden_size,
    cudaStream_t stream
) {
    int num_rows = batch_size * seq_len;
    int block_size = 256;

    rmsnorm_kernel<<<num_rows, block_size, 0, stream>>>(
        input, weight, output, batch_size, seq_len, hidden_size
    );
}

} // namespace trt_llm
