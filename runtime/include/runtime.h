#pragma once

#include <cuda_runtime.h>
#include <NvInfer.h>

#include <string>
#include <vector>
#include <memory>
#include <functional>

#include "engine.h"
#include "kv_cache.h"
#include "sampler.h"
#include "tokenizer.h"

namespace trt_llm {

using StreamCallback = std::function<void(const std::string& token)>;

struct RuntimeConfig {
    std::string model_dir;
    std::string prefill_engine_path;
    std::string decode_engine_path;

    int max_batch_size = 4;
    int max_seq_len = 4096;
    int block_size = 64;

    SamplingConfig sampling;

    bool enable_cuda_graph = false;
    int num_streams = 1;
};

/**
 * LLM Runtime: orchestrates the full inference pipeline.
 *
 * Pipeline:
 *   Tokenizer -> Prefill Engine -> KV Cache -> Decode Engine -> Sampler -> Output
 */
class LLMRuntime {
public:
    LLMRuntime();
    ~LLMRuntime();

    /**
     * Initialize the runtime with configuration.
     */
    bool init(const RuntimeConfig& config);

    /**
     * Generate text from a prompt.
     *
     * @param prompt      Input text
     * @param callback    Streaming output callback (called per token)
     * @return            Generated text
     */
    std::string generate(const std::string& prompt,
                         StreamCallback callback = nullptr);

    /**
     * Generate text from token IDs (no tokenizer encoding).
     */
    std::vector<int32_t> generateFromIds(
        const std::vector<int32_t>& input_ids,
        StreamCallback callback = nullptr);

    /**
     * Prefill: encode the prompt and populate KV Cache.
     */
    bool prefill(const std::vector<int32_t>& input_ids,
                 int batch_idx = 0);

    /**
     * Decode: generate a single next token.
     */
    int32_t decodeStep(int batch_idx = 0);

    /**
     * Release all resources.
     */
    void destroy();

    // Accessors
    const RuntimeConfig& getConfig() const { return config_; }
    int getCurrentSeqLen(int batch_idx = 0) const;
    const std::vector<int32_t>& getGeneratedTokens(int batch_idx = 0) const;

private:
    RuntimeConfig config_;

    // Components
    std::unique_ptr<Tokenizer> tokenizer_;
    std::unique_ptr<TRTEngine> prefill_engine_;
    std::unique_ptr<TRTEngine> decode_engine_;
    std::unique_ptr<KVCache> kv_cache_;
    std::unique_ptr<Sampler> sampler_;

    // CUDA resources
    std::vector<cudaStream_t> streams_;

    // Per-batch state
    struct BatchState {
        std::vector<int32_t> input_ids;
        std::vector<int32_t> generated_ids;
        int seq_len = 0;
        int kv_seq_id = -1;
    };
    std::vector<BatchState> batch_states_;

    // CUDA Graph
    bool cuda_graph_captured_ = false;
    cudaGraph_t decode_graph_ = nullptr;
    cudaGraphExec_t decode_graph_exec_ = nullptr;

    bool captureDecodeGraph();

    // Internal helpers
    bool loadEngines();
    bool allocateRuntimeBuffers();
};

} // namespace trt_llm
