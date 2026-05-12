#include "kv_cache.h"

#include <cuda_runtime.h>
#include <cstring>
#include <iostream>
#include <algorithm>
#include <stdexcept>

namespace trt_llm {

KVCache::KVCache() = default;

KVCache::~KVCache() {
    destroy();
}

bool KVCache::init(int num_layers, int num_heads, int head_dim,
                   int max_seq_len, int block_size, int max_batch_size) {
    num_layers_ = num_layers;
    num_heads_ = num_heads;
    head_dim_ = head_dim;
    max_seq_len_ = max_seq_len;
    block_size_ = block_size;
    max_batch_size_ = max_batch_size;

    // Calculate number of blocks
    num_blocks_ = (max_seq_len + block_size - 1) / block_size * max_batch_size;

    std::cout << "[KVCache] Init: layers=" << num_layers
              << " heads=" << num_heads
              << " dim=" << head_dim
              << " max_seq=" << max_seq_len
              << " block_size=" << block_size
              << " max_batch=" << max_batch_size
              << " total_blocks=" << num_blocks_ << std::endl;

    // Allocate memory: [num_blocks, num_heads, block_size, head_dim] per layer
    size_t block_bytes = num_heads_ * block_size_ * head_dim_ * sizeof(half);

    k_cache_.resize(num_layers_);
    v_cache_.resize(num_layers_);

    for (int l = 0; l < num_layers_; l++) {
        size_t total = num_blocks_ * block_bytes;
        cudaError_t err = cudaMalloc(&k_cache_[l], total);
        if (err != cudaSuccess) {
            std::cerr << "[KVCache] cudaMalloc K[" << l << "] failed: "
                      << cudaGetErrorString(err) << std::endl;
            return false;
        }
        err = cudaMalloc(&v_cache_[l], total);
        if (err != cudaSuccess) {
            std::cerr << "[KVCache] cudaMalloc V[" << l << "] failed: "
                      << cudaGetErrorString(err) << std::endl;
            return false;
        }

        // Zero out
        cudaMemset(k_cache_[l], 0, total);
        cudaMemset(v_cache_[l], 0, total);
    }

    size_t total_mb = num_layers_ * 2 * num_blocks_ * block_bytes / (1024 * 1024);
    std::cout << "[KVCache] Allocated " << total_mb << " MB" << std::endl;

    // Initialize free block list
    free_blocks_.reserve(num_blocks_);
    for (int i = num_blocks_ - 1; i >= 0; i--) {
        free_blocks_.push_back(i);
    }

    // Initialize sequences
    sequences_.resize(max_batch_size_);

    return true;
}

int KVCache::allocateSequence(int seq_len) {
    int num_needed = (seq_len + block_size_ - 1) / block_size_;

    // Find free sequence slot
    int seq_id = -1;
    for (int i = 0; i < max_batch_size_; i++) {
        if (sequences_[i].allocated_blocks == 0) {
            seq_id = i;
            break;
        }
    }
    if (seq_id < 0) {
        std::cerr << "[KVCache] No free sequence slots" << std::endl;
        return -1;
    }

    // Allocate blocks
    if ((int)free_blocks_.size() < num_needed) {
        std::cerr << "[KVCache] Not enough free blocks: need " << num_needed
                  << " have " << free_blocks_.size() << std::endl;
        return -1;
    }

    auto& seq = sequences_[seq_id];
    seq.block_table.resize(num_needed);
    for (int i = 0; i < num_needed; i++) {
        seq.block_table[i] = free_blocks_.back();
        free_blocks_.pop_back();
    }
    seq.allocated_blocks = num_needed;
    seq.seq_len = 0;

    return seq_id;
}

void KVCache::freeSequence(int seq_id) {
    if (seq_id < 0 || seq_id >= max_batch_size_) return;

    auto& seq = sequences_[seq_id];
    for (int blk : seq.block_table) {
        free_blocks_.push_back(blk);
    }
    seq.block_table.clear();
    seq.allocated_blocks = 0;
    seq.seq_len = 0;
}

half* KVCache::getKCache(int layer) const {
    if (layer < 0 || layer >= num_layers_) return nullptr;
    return k_cache_[layer];
}

half* KVCache::getVCache(int layer) const {
    if (layer < 0 || layer >= num_layers_) return nullptr;
    return v_cache_[layer];
}

const std::vector<int32_t>& KVCache::getBlockTable(int seq_id) const {
    return sequences_[seq_id].block_table;
}

int KVCache::getNumBlocks(int seq_id) const {
    return sequences_[seq_id].allocated_blocks;
}

bool KVCache::update(int seq_id, int layer,
                     const half* new_k, const half* new_v,
                     int start_pos, int num_tokens,
                     cudaStream_t stream) {
    if (seq_id < 0 || seq_id >= max_batch_size_) return false;
    if (layer < 0 || layer >= num_layers_) return false;

    auto& seq = sequences_[seq_id];
    const auto& table = seq.block_table;

    size_t block_size_bytes = num_heads_ * block_size_ * head_dim_ * sizeof(half);
    size_t head_bytes = block_size_ * head_dim_ * sizeof(half);

    int token_written = 0;
    int pos = start_pos;

    while (token_written < num_tokens) {
        int block_idx = pos / block_size_;
        int offset = pos % block_size_;
        int copy_len = std::min(num_tokens - token_written, block_size_ - offset);

        if (block_idx >= (int)table.size()) break;

        int phys_block = table[block_idx];

        // Offset into the block: [heads, offset, head_dim]
        half* k_block = k_cache_[layer] + phys_block * (num_heads_ * block_size_ * head_dim_);
        half* v_block = v_cache_[layer] + phys_block * (num_heads_ * block_size_ * head_dim_);

        // Copy K
        for (int h = 0; h < num_heads_; h++) {
            half* dst = k_block + h * block_size_ * head_dim_ + offset * head_dim_;
            const half* src = new_k + token_written * num_heads_ * head_dim_ + h * head_dim_;
            cudaMemcpyAsync(dst, src, copy_len * head_dim_ * sizeof(half),
                           cudaMemcpyDeviceToDevice, stream);
        }

        // Copy V
        for (int h = 0; h < num_heads_; h++) {
            half* dst = v_block + h * block_size_ * head_dim_ + offset * head_dim_;
            const half* src = new_v + token_written * num_heads_ * head_dim_ + h * head_dim_;
            cudaMemcpyAsync(dst, src, copy_len * head_dim_ * sizeof(half),
                           cudaMemcpyDeviceToDevice, stream);
        }

        pos += copy_len;
        token_written += copy_len;
    }

    // Update sequence length
    seq.seq_len = std::max(seq.seq_len, start_pos + num_tokens);

    return true;
}

bool KVCache::copyToContiguous(int seq_id, int layer, int seq_len,
                                half* k_out, half* v_out,
                                cudaStream_t stream) {
    if (seq_id < 0 || seq_id >= max_batch_size_) return false;
    if (layer < 0 || layer >= num_layers_) return false;

    auto& seq = sequences_[seq_id];
    const auto& table = seq.block_table;

    size_t head_bytes = block_size_ * head_dim_ * sizeof(half);
    size_t block_elems = num_heads_ * block_size_ * head_dim_;

    int copied = 0;

    for (int blk = 0; blk < (int)table.size() && copied < seq_len; blk++) {
        int phys_block = table[blk];
        int copy_len = std::min(block_size_, seq_len - copied);

        half* k_src = k_cache_[layer] + phys_block * block_elems;
        half* v_src = v_cache_[layer] + phys_block * block_elems;

        for (int h = 0; h < num_heads_; h++) {
            cudaMemcpyAsync(
                k_out + copied * num_heads_ * head_dim_ + h * head_dim_,
                k_src + h * block_size_ * head_dim_,
                copy_len * head_dim_ * sizeof(half),
                cudaMemcpyDeviceToDevice, stream);

            cudaMemcpyAsync(
                v_out + copied * num_heads_ * head_dim_ + h * head_dim_,
                v_src + h * block_size_ * head_dim_,
                copy_len * head_dim_ * sizeof(half),
                cudaMemcpyDeviceToDevice, stream);
        }

        copied += copy_len;
    }

    return true;
}

void KVCache::destroy() {
    for (auto ptr : k_cache_) {
        if (ptr) cudaFree(ptr);
    }
    for (auto ptr : v_cache_) {
        if (ptr) cudaFree(ptr);
    }
    k_cache_.clear();
    v_cache_.clear();
    free_blocks_.clear();
    sequences_.clear();

    num_layers_ = 0;
    num_heads_ = 0;
    head_dim_ = 0;
    num_blocks_ = 0;
}

} // namespace trt_llm
