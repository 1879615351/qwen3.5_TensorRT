#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <random>
#include <vector>

namespace trt_llm {

struct SamplingConfig {
    int max_new_tokens = 256;
    int top_k = 50;
    float top_p = 0.9f;
    float temperature = 1.0f;
    float repetition_penalty = 1.0f;
    int eos_token_id = -1;
    int pad_token_id = -1;
};

class Sampler {
public:
    Sampler();
    ~Sampler();

    /**
     * Initialize the sampler.
     */
    bool init(const SamplingConfig& config);

    /**
     * Sample next token from logits.
     *
     * @param logits    [batch, vocab_size] on GPU
     * @param batch_size  Number of sequences
     * @param vocab_size  Vocabulary size
     * @param stream    CUDA stream
     * @return          Sampled token IDs [batch] on CPU
     */
    std::vector<int32_t> sample(const float* d_logits,
                                 int batch_size, int vocab_size,
                                 cudaStream_t stream);

    /**
     * Greedy sampling (argmax).
     */
    std::vector<int32_t> sampleGreedy(const float* d_logits,
                                       int batch_size, int vocab_size,
                                       cudaStream_t stream);

    /**
     * Top-K sampling.
     */
    std::vector<int32_t> sampleTopK(const float* d_logits,
                                     int batch_size, int vocab_size,
                                     int top_k,
                                     cudaStream_t stream);

    /**
     * Top-P (nucleus) sampling.
     */
    std::vector<int32_t> sampleTopP(const float* d_logits,
                                     int batch_size, int vocab_size,
                                     float top_p,
                                     cudaStream_t stream);

    /**
     * Apply temperature scaling to logits on GPU.
     */
    void applyTemperature(float* d_logits, int batch_size,
                          int vocab_size, float temperature,
                          cudaStream_t stream);

    /**
     * Apply repetition penalty.
     */
    void applyRepetitionPenalty(float* d_logits,
                                 const std::vector<int32_t>& prev_tokens,
                                 int batch_size, int vocab_size,
                                 float penalty,
                                 cudaStream_t stream);

    // Configuration
    void setConfig(const SamplingConfig& config) { config_ = config; }
    const SamplingConfig& getConfig() const { return config_; }

    // Destroy
    void destroy();

private:
    SamplingConfig config_;

    // GPU workspace
    float* d_sorted_logits_ = nullptr;
    int32_t* d_sorted_indices_ = nullptr;
    int32_t* d_sampled_tokens_ = nullptr;
    size_t workspace_size_ = 0;

    // CPU random engine
    std::mt19937 rng_;
};

} // namespace trt_llm
