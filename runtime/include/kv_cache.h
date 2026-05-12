#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <vector>
#include <cstdint>
#include <cstddef>

namespace trt_llm {

/**
 * Paged KV Cache for LLM inference.
 *
 * K Cache layout: [num_blocks, num_heads, block_size, head_dim]
 * V Cache layout: [num_blocks, num_heads, block_size, head_dim]
 *
 * Each block stores 'block_size' tokens.
 * Page table maps logical token positions to physical blocks.
 */
class KVCache {
public:
    KVCache();
    ~KVCache();

    /**
     * Initialize the KV cache.
     *
     * @param num_layers       Number of transformer layers
     * @param num_heads        Number of KV heads
     * @param head_dim         Dimension per head
     * @param max_seq_len      Maximum total sequence length
     * @param block_size       Tokens per block
     * @param max_batch_size   Maximum batch size
     */
    bool init(int num_layers, int num_heads, int head_dim,
              int max_seq_len, int block_size, int max_batch_size);

    /**
     * Allocate blocks for a new sequence.
     * Returns the sequence ID.
     */
    int allocateSequence(int seq_len);

    /**
     * Free blocks for a sequence.
     */
    void freeSequence(int seq_id);

    /**
     * Get K cache pointer for a specific layer.
     */
    half* getKCache(int layer) const;

    /**
     * Get V cache pointer for a specific layer.
     */
    half* getVCache(int layer) const;

    /**
     * Get the block table for a sequence.
     */
    const std::vector<int32_t>& getBlockTable(int seq_id) const;

    /**
     * Get number of allocated blocks for a sequence.
     */
    int getNumBlocks(int seq_id) const;

    /**
     * Update KV cache with new tokens for a sequence.
     *
     * @param seq_id        Sequence ID
     * @param layer         Transformer layer index
     * @param new_k         New K values [batch, num_heads, new_tokens, head_dim]
     * @param new_v         New V values [batch, num_heads, new_tokens, head_dim]
     * @param start_pos     Starting position to write
     * @param num_tokens    Number of new tokens
     * @param stream        CUDA stream
     */
    bool update(int seq_id, int layer,
                const half* new_k, const half* new_v,
                int start_pos, int num_tokens,
                cudaStream_t stream);

    /**
     * Copy KV cache for a sequence as contiguous tensors (needed for some engines).
     *
     * @param seq_id        Sequence ID
     * @param layer         Layer index
     * @param seq_len       Current sequence length
     * @param k_out         Output K [num_heads, seq_len, head_dim] (GPU)
     * @param v_out         Output V [num_heads, seq_len, head_dim] (GPU)
     * @param stream        CUDA stream
     */
    bool copyToContiguous(int seq_id, int layer, int seq_len,
                          half* k_out, half* v_out,
                          cudaStream_t stream);

    /**
     * Release all resources.
     */
    void destroy();

    // Accessors
    int getNumLayers() const { return num_layers_; }
    int getNumHeads() const { return num_heads_; }
    int getHeadDim() const { return head_dim_; }
    int getMaxSeqLen() const { return max_seq_len_; }
    int getBlockSize() const { return block_size_; }
    int getMaxBatchSize() const { return max_batch_size_; }
    int getNumBlocks() const { return num_blocks_; }

private:
    int num_layers_ = 0;
    int num_heads_ = 0;
    int head_dim_ = 0;
    int max_seq_len_ = 0;
    int block_size_ = 0;
    int max_batch_size_ = 0;
    int num_blocks_ = 0;

    // Device memory: one per layer
    // [num_blocks, num_heads, block_size, head_dim]
    std::vector<half*> k_cache_;   // per-layer pointers
    std::vector<half*> v_cache_;   // per-layer pointers

    // Block tables for each sequence
    struct SeqInfo {
        std::vector<int32_t> block_table;
        int allocated_blocks = 0;
        int seq_len = 0;
    };
    std::vector<SeqInfo> sequences_;

    // Free block management
    std::vector<int32_t> free_blocks_;
};

} // namespace trt_llm
