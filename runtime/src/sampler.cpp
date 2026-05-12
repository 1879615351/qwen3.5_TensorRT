#include "sampler.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <numeric>
#include <iostream>
#include <cmath>
#include <random>

namespace trt_llm {

Sampler::Sampler() : rng_(std::random_device{}()) {}

Sampler::~Sampler() {
    destroy();
}

bool Sampler::init(const SamplingConfig& config) {
    config_ = config;
    return true;
}

std::vector<int32_t> Sampler::sample(const float* d_logits,
                                      int batch_size, int vocab_size,
                                      cudaStream_t stream) {
    if (config_.temperature == 0.0f || config_.top_k <= 1) {
        return sampleGreedy(d_logits, batch_size, vocab_size, stream);
    }
    if (config_.top_p > 0.0f && config_.top_p < 1.0f) {
        return sampleTopP(d_logits, batch_size, vocab_size, config_.top_p, stream);
    }
    if (config_.top_k > 0 && config_.top_k < vocab_size) {
        return sampleTopK(d_logits, batch_size, vocab_size, config_.top_k, stream);
    }
    return sampleGreedy(d_logits, batch_size, vocab_size, stream);
}

std::vector<int32_t> Sampler::sampleGreedy(const float* d_logits,
                                            int batch_size, int vocab_size,
                                            cudaStream_t stream) {
    // Copy logits to host
    std::vector<float> h_logits(batch_size * vocab_size);
    cudaMemcpyAsync(h_logits.data(), d_logits, h_logits.size() * sizeof(float),
                   cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    std::vector<int32_t> tokens(batch_size);
    for (int b = 0; b < batch_size; b++) {
        const float* batch_logits = h_logits.data() + b * vocab_size;
        tokens[b] = std::distance(batch_logits,
                                   std::max_element(batch_logits, batch_logits + vocab_size));
    }
    return tokens;
}

std::vector<int32_t> Sampler::sampleTopK(const float* d_logits,
                                          int batch_size, int vocab_size,
                                          int top_k,
                                          cudaStream_t stream) {
    if (top_k <= 0 || top_k > vocab_size) {
        return sampleGreedy(d_logits, batch_size, vocab_size, stream);
    }

    // Copy to host
    std::vector<float> h_logits(batch_size * vocab_size);
    cudaMemcpyAsync(h_logits.data(), d_logits, h_logits.size() * sizeof(float),
                   cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    std::vector<int32_t> tokens(batch_size);
    for (int b = 0; b < batch_size; b++) {
        const float* batch_logits = h_logits.data() + b * vocab_size;

        // Get top-k indices
        std::vector<std::pair<float, int>> scored;
        scored.reserve(vocab_size);
        for (int i = 0; i < vocab_size; i++) {
            scored.emplace_back(batch_logits[i], i);
        }

        int k = std::min(top_k, vocab_size);
        std::partial_sort(scored.begin(), scored.begin() + k, scored.end(),
                         [](auto& a, auto& b) { return a.first > b.first; });

        // Sample from top-k
        float sum_exp = 0.0f;
        std::vector<float> probs(k);
        for (int i = 0; i < k; i++) {
            probs[i] = std::exp(scored[i].first / config_.temperature);
            sum_exp += probs[i];
        }
        for (int i = 0; i < k; i++) {
            probs[i] /= sum_exp;
        }

        std::discrete_distribution<int> dist(probs.begin(), probs.end());
        int idx = dist(rng_);
        tokens[b] = scored[idx].second;
    }

    return tokens;
}

std::vector<int32_t> Sampler::sampleTopP(const float* d_logits,
                                          int batch_size, int vocab_size,
                                          float top_p,
                                          cudaStream_t stream) {
    // Copy to host
    std::vector<float> h_logits(batch_size * vocab_size);
    cudaMemcpyAsync(h_logits.data(), d_logits, h_logits.size() * sizeof(float),
                   cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    std::vector<int32_t> tokens(batch_size);
    for (int b = 0; b < batch_size; b++) {
        const float* batch_logits = h_logits.data() + b * vocab_size;

        // Sort by probability
        std::vector<std::pair<float, int>> scored;
        scored.reserve(vocab_size);
        for (int i = 0; i < vocab_size; i++) {
            scored.emplace_back(batch_logits[i], i);
        }
        std::sort(scored.begin(), scored.end(),
                  [](auto& a, auto& b) { return a.first > b.first; });

        // Compute softmax
        float max_val = scored[0].first;
        float sum_exp = 0.0f;
        for (auto& s : scored) {
            s.first = std::exp((s.first - max_val) / config_.temperature);
            sum_exp += s.first;
        }

        // Find nucleus
        float cumsum = 0.0f;
        int nucleus_size = 0;
        for (int i = 0; i < (int)scored.size(); i++) {
            scored[i].first /= sum_exp;
            cumsum += scored[i].first;
            nucleus_size++;
            if (cumsum >= top_p) break;
        }

        // Sample from nucleus
        std::vector<float> nucleus_probs(nucleus_size);
        for (int i = 0; i < nucleus_size; i++) {
            nucleus_probs[i] = scored[i].first;
        }

        std::discrete_distribution<int> dist(nucleus_probs.begin(), nucleus_probs.end());
        int idx = dist(rng_);
        tokens[b] = scored[idx].second;
    }

    return tokens;
}

void Sampler::applyTemperature(float* d_logits, int batch_size,
                                int vocab_size, float temperature,
                                cudaStream_t stream) {
    if (temperature == 1.0f) return;

    // Simple kernel: scale all logits
    // For production, this would be a CUDA kernel
    std::vector<float> h_logits(batch_size * vocab_size);
    cudaMemcpyAsync(h_logits.data(), d_logits, h_logits.size() * sizeof(float),
                   cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    for (auto& v : h_logits) v /= temperature;

    cudaMemcpyAsync(d_logits, h_logits.data(), h_logits.size() * sizeof(float),
                   cudaMemcpyHostToDevice, stream);
}

void Sampler::applyRepetitionPenalty(float* d_logits,
                                      const std::vector<int32_t>& prev_tokens,
                                      int batch_size, int vocab_size,
                                      float penalty,
                                      cudaStream_t stream) {
    if (penalty == 1.0f || prev_tokens.empty()) return;

    std::vector<float> h_logits(batch_size * vocab_size);
    cudaMemcpyAsync(h_logits.data(), d_logits, h_logits.size() * sizeof(float),
                   cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    for (int b = 0; b < batch_size; b++) {
        for (int token : prev_tokens) {
            float& val = h_logits[b * vocab_size + token];
            if (val < 0) val *= penalty;
            else val /= penalty;
        }
    }

    cudaMemcpyAsync(d_logits, h_logits.data(), h_logits.size() * sizeof(float),
                   cudaMemcpyHostToDevice, stream);
}

void Sampler::destroy() {
    if (d_sorted_logits_) {
        cudaFree(d_sorted_logits_);
        d_sorted_logits_ = nullptr;
    }
    if (d_sorted_indices_) {
        cudaFree(d_sorted_indices_);
        d_sorted_indices_ = nullptr;
    }
    if (d_sampled_tokens_) {
        cudaFree(d_sampled_tokens_);
        d_sampled_tokens_ = nullptr;
    }
    workspace_size_ = 0;
}

} // namespace trt_llm
