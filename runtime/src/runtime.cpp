#include "runtime.h"

#include <cuda_runtime.h>
#include <NvInferRuntime.h>

#include <iostream>
#include <algorithm>
#include <chrono>
#include <thread>

namespace trt_llm {

LLMRuntime::LLMRuntime() = default;

LLMRuntime::~LLMRuntime() {
    destroy();
}

bool LLMRuntime::init(const RuntimeConfig& config) {
    config_ = config;

    std::cout << "\n=== Initializing LLM Runtime ===" << std::endl;
    std::cout << "Max batch: " << config_.max_batch_size << std::endl;
    std::cout << "Max seq: " << config_.max_seq_len << std::endl;

    // Initialize tokenizer
    tokenizer_ = std::make_unique<Tokenizer>();
    if (!tokenizer_->load(config_.model_dir)) {
        std::cerr << "Failed to load tokenizer" << std::endl;
        return false;
    }

    // Load engines
    if (!loadEngines()) {
        std::cerr << "Failed to load engines" << std::endl;
        return false;
    }

    // Initialize KV Cache
    // Qwen3.5-4B: 36 layers, 8 KV heads, 128 head_dim
    kv_cache_ = std::make_unique<KVCache>();
    if (!kv_cache_->init(
            36,     // num_layers (Qwen3.5-4B)
            8,      // num_kv_heads (GQA: 32 q heads, 8 kv heads)
            128,    // head_dim
            config_.max_seq_len,
            config_.block_size,
            config_.max_batch_size)) {
        std::cerr << "Failed to init KV Cache" << std::endl;
        return false;
    }

    // Initialize sampler
    sampler_ = std::make_unique<Sampler>();
    if (!sampler_->init(config_.sampling)) {
        std::cerr << "Failed to init sampler" << std::endl;
        return false;
    }

    // Create CUDA streams
    streams_.resize(config_.num_streams);
    for (int i = 0; i < config_.num_streams; i++) {
        cudaStreamCreate(&streams_[i]);
    }

    // Initialize batch states
    batch_states_.resize(config_.max_batch_size);

    std::cout << "=== Runtime initialized ===" << std::endl;
    return true;
}

bool LLMRuntime::loadEngines() {
    // Load prefill engine
    if (!config_.prefill_engine_path.empty()) {
        prefill_engine_ = std::make_unique<TRTEngine>();
        if (!prefill_engine_->load(config_.prefill_engine_path)) {
            std::cerr << "Failed to load prefill engine" << std::endl;
            return false;
        }
        prefill_engine_->allocateBuffers();
    }

    // Load decode engine
    if (!config_.decode_engine_path.empty()) {
        decode_engine_ = std::make_unique<TRTEngine>();
        if (!decode_engine_->load(config_.decode_engine_path)) {
            std::cerr << "Failed to load decode engine" << std::endl;
            return false;
        }
        decode_engine_->allocateBuffers();
    }

    return true;
}

std::string LLMRuntime::generate(const std::string& prompt,
                                  StreamCallback callback) {
    if (!tokenizer_) {
        std::cerr << "Tokenizer not initialized" << std::endl;
        return "";
    }

    // Tokenize (using integrated tokenizer)
    std::vector<int32_t> input_ids = tokenizer_->encode(prompt);

    std::cout << "[Generate] Prompt: \"" << prompt.substr(0, 60)
              << (prompt.size() > 60 ? "..." : "") << "\"" << std::endl;
    std::cout << "[Generate] Input tokens: " << input_ids.size() << std::endl;

    auto generated = generateFromIds(input_ids, callback);

    // Decode (using integrated tokenizer)
    std::string result = tokenizer_->decode(generated);

    return result;
}

std::vector<int32_t> LLMRuntime::generateFromIds(
    const std::vector<int32_t>& input_ids,
    StreamCallback callback) {

    int batch_idx = 0; // Single batch for now
    auto& state = batch_states_[batch_idx];
    state.input_ids = input_ids;
    state.generated_ids.clear();
    state.seq_len = input_ids.size();

    // Prefill
    if (!prefill(input_ids, batch_idx)) {
        std::cerr << "Prefill failed" << std::endl;
        return state.generated_ids;
    }

    if (callback) {
        // Stream first token if available
        if (!state.generated_ids.empty()) {
            std::string token_text = tokenizer_->decode(state.generated_ids.back());
            callback(token_text);
        }
    }

    // Autoregressive decode loop
    int max_new_tokens = config_.sampling.max_new_tokens;
    for (int step = 0; step < max_new_tokens; step++) {
        int32_t next_token = decodeStep(batch_idx);

        if (next_token < 0) {
            std::cerr << "Decode step " << step << " failed" << std::endl;
            break;
        }

        state.generated_ids.push_back(next_token);

        if (callback) {
            std::string token_text = tokenizer_->decode(next_token);
            callback(token_text);
        }

        // Check EOS
        if (next_token == config_.sampling.eos_token_id ||
            next_token == tokenizer_->eosTokenId()) {
            std::cout << "[Generate] EOS at step " << step << std::endl;
            break;
        }
    }

    return state.generated_ids;
}

bool LLMRuntime::prefill(const std::vector<int32_t>& input_ids,
                          int batch_idx) {
    if (!prefill_engine_) {
        std::cerr << "No prefill engine loaded" << std::endl;
        return false;
    }

    int input_len = input_ids.size();
    std::cout << "[Prefill] Processing " << input_len << " tokens..." << std::endl;

    auto t0 = std::chrono::high_resolution_clock::now();

    // Allocate KV cache sequence
    int seq_id = kv_cache_->allocateSequence(input_len + config_.sampling.max_new_tokens);
    if (seq_id < 0) {
        std::cerr << "Failed to allocate KV cache sequence" << std::endl;
        return false;
    }
    batch_states_[batch_idx].kv_seq_id = seq_id;

    // Copy input_ids to GPU
    DeviceBuffer<int32_t> d_input_ids(input_len);
    cudaMemcpy(d_input_ids.get(), input_ids.data(),
               input_len * sizeof(int32_t), cudaMemcpyHostToDevice);

    // Create attention mask and position IDs
    std::vector<int32_t> attn_mask(input_len, 1);
    std::vector<int32_t> pos_ids(input_len);
    std::iota(pos_ids.begin(), pos_ids.end(), 0);

    DeviceBuffer<int32_t> d_attn_mask(input_len);
    DeviceBuffer<int32_t> d_pos_ids(input_len);
    cudaMemcpy(d_attn_mask.get(), attn_mask.data(),
               input_len * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos_ids.get(), pos_ids.data(),
               input_len * sizeof(int32_t), cudaMemcpyHostToDevice);

    // Allocate output
    DeviceBuffer<float> d_logits(input_len * 151936); // vocab_size

    // Run prefill
    cudaStream_t stream = streams_[0];

    // Set dynamic shape
    auto context = prefill_engine_->getContext();
    context->setInputShape("input_ids", nvinfer1::Dims2(1, input_len));
    context->setInputShape("attention_mask", nvinfer1::Dims2(1, input_len));
    context->setInputShape("position_ids", nvinfer1::Dims2(1, input_len));

    bool ok = prefill_engine_->infer(
        d_input_ids.get(), d_attn_mask.get(), d_pos_ids.get(),
        d_logits.get(), stream);

    cudaStreamSynchronize(stream);

    if (!ok) {
        std::cerr << "Prefill inference failed" << std::endl;
        return false;
    }

    // Sample first token from final position logits
    std::vector<int32_t> tokens = sampler_->sample(
        d_logits.get() + (input_len - 1) * 151936, 1, 151936, stream);

    batch_states_[batch_idx].generated_ids.clear();
    if (!tokens.empty()) {
        batch_states_[batch_idx].generated_ids.push_back(tokens[0]);
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    std::cout << "[Prefill] Done in " << elapsed << " ms" << std::endl;

    return true;
}

int32_t LLMRuntime::decodeStep(int batch_idx) {
    if (!decode_engine_) {
        std::cerr << "No decode engine loaded" << std::endl;
        return -1;
    }

    auto& state = batch_states_[batch_idx];
    int current_len = state.seq_len + state.generated_ids.size();

    // Get last token
    int32_t last_token;
    if (state.generated_ids.empty()) {
        last_token = state.input_ids.back();
    } else {
        last_token = state.generated_ids.back();
    }

    // Prepare inputs for single token
    DeviceBuffer<int32_t> d_token(1);
    cudaMemcpy(d_token.get(), &last_token, sizeof(int32_t), cudaMemcpyHostToDevice);

    DeviceBuffer<int32_t> d_attn_mask(1);
    int32_t mask_val = 1;
    cudaMemcpy(d_attn_mask.get(), &mask_val, sizeof(int32_t), cudaMemcpyHostToDevice);

    DeviceBuffer<int32_t> d_pos(1);
    int32_t pos = current_len;
    cudaMemcpy(d_pos.get(), &pos, sizeof(int32_t), cudaMemcpyHostToDevice);

    // Output
    DeviceBuffer<float> d_logits(151936);

    cudaStream_t stream = streams_[0];

    auto context = decode_engine_->getContext();
    context->setInputShape("input_ids", nvinfer1::Dims2(1, 1));
    context->setInputShape("attention_mask", nvinfer1::Dims2(1, 1));
    context->setInputShape("position_ids", nvinfer1::Dims2(1, 1));

    bool ok = decode_engine_->infer(
        d_token.get(), d_attn_mask.get(), d_pos.get(),
        d_logits.get(), stream);

    cudaStreamSynchronize(stream);

    if (!ok) {
        std::cerr << "Decode inference failed" << std::endl;
        return -1;
    }

    // Sample next token
    std::vector<int32_t> tokens = sampler_->sample(
        d_logits.get(), 1, 151936, stream);

    return tokens.empty() ? -1 : tokens[0];
}

bool LLMRuntime::captureDecodeGraph() {
    if (cuda_graph_captured_) return true;

    // CUDA Graph capture for the decode step
    // This amortizes kernel launch overhead for small decode steps
    cudaStream_t stream = streams_[0];

    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);

    // Capture a dummy decode step
    // (Actual implementation would replay a captured graph)
    // For now, this is a placeholder for the CUDA Graph optimization

    cudaStreamEndCapture(stream, &decode_graph_);
    cudaGraphInstantiate(&decode_graph_exec_, decode_graph_, nullptr, nullptr, 0);

    cuda_graph_captured_ = true;
    std::cout << "[Runtime] CUDA Graph captured for decode" << std::endl;
    return true;
}

int LLMRuntime::getCurrentSeqLen(int batch_idx) const {
    if (batch_idx < 0 || batch_idx >= (int)batch_states_.size()) return 0;
    const auto& state = batch_states_[batch_idx];
    return state.seq_len + (int)state.generated_ids.size();
}

const std::vector<int32_t>& LLMRuntime::getGeneratedTokens(int batch_idx) const {
    return batch_states_[batch_idx].generated_ids;
}

void LLMRuntime::destroy() {
    // Destroy CUDA graph
    if (cuda_graph_exec_) {
        cudaGraphExecDestroy(cuda_graph_exec_);
        cuda_graph_exec_ = nullptr;
    }
    if (decode_graph_) {
        cudaGraphDestroy(decode_graph_);
        decode_graph_ = nullptr;
    }

    // Destroy streams
    for (auto& stream : streams_) {
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
    }
    streams_.clear();

    // Destroy components
    sampler_.reset();
    kv_cache_.reset();
    prefill_engine_.reset();
    decode_engine_.reset();
    tokenizer_.reset();

    batch_states_.clear();
    cuda_graph_captured_ = false;

    std::cout << "[Runtime] Destroyed" << std::endl;
}

} // namespace trt_llm
