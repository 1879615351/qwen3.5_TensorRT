#pragma once

#include <string>
#include <vector>
#include <cstdint>
#include <memory>

namespace trt_llm {

/**
 * Tokenizer wrapper.
 * Uses HuggingFace tokenizers via tiktoken or sentencepiece backend.
 */
class Tokenizer {
public:
    Tokenizer();
    ~Tokenizer();

    /**
     * Load tokenizer from a HuggingFace model directory.
     */
    bool load(const std::string& model_dir);

    /**
     * Encode a text prompt into token IDs.
     */
    std::vector<int32_t> encode(const std::string& text) const;

    /**
     * Decode token IDs back to text.
     */
    std::string decode(const std::vector<int32_t>& tokens) const;

    /**
     * Decode a single token ID.
     */
    std::string decode(int32_t token_id) const;

    /**
     * Get vocabulary size.
     */
    int32_t vocabSize() const { return vocab_size_; }

    /**
     * Get EOS token ID.
     */
    int32_t eosTokenId() const { return eos_token_id_; }

    /**
     * Get PAD token ID.
     */
    int32_t padTokenId() const { return pad_token_id_; }

private:
    // Internal implementation uses Python tokenizer via subprocess
    // or direct HF tokenizers C++ API
    void* tokenizer_impl_ = nullptr;
    int32_t vocab_size_ = 0;
    int32_t eos_token_id_ = 0;
    int32_t pad_token_id_ = 0;
    std::string model_dir_;
};

} // namespace trt_llm
