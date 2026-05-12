#include "tokenizer.h"

#include <iostream>
#include <fstream>
#include <sstream>
#include <cstring>
#include <unordered_map>

namespace trt_llm {

Tokenizer::Tokenizer() = default;

Tokenizer::~Tokenizer() = default;

bool Tokenizer::load(const std::string& model_dir) {
    model_dir_ = model_dir;
    std::cout << "[Tokenizer] Loading from: " << model_dir << std::endl;

    // Read tokenizer.json and extract vocab/eos/pad
    // This is a simplified loader for Qwen tokenizer
    std::string tokenizer_path = model_dir + "/tokenizer.json";

    // For Qwen models, try to load from tokenizer_config.json
    std::string config_path = model_dir + "/tokenizer_config.json";
    std::ifstream cf(config_path);
    if (cf.is_open()) {
        std::string line;
        while (std::getline(cf, line)) {
            // Parse simple JSON keys
            if (line.find("\"eos_token_id\"") != std::string::npos) {
                // Extract number
                size_t pos = line.find(":");
                if (pos != std::string::npos) {
                    std::string num = line.substr(pos + 1);
                    // Remove comma and whitespace
                    num.erase(std::remove_if(num.begin(), num.end(),
                        [](char c) { return c == ',' || c == ' ' || c == '\r'; }), num.end());
                    try {
                        eos_token_id_ = std::stoi(num);
                    } catch (...) {
                        eos_token_id_ = 151643; // Qwen default
                    }
                }
            }
            if (line.find("\"pad_token_id\"") != std::string::npos) {
                size_t pos = line.find(":");
                if (pos != std::string::npos) {
                    std::string num = line.substr(pos + 1);
                    num.erase(std::remove_if(num.begin(), num.end(),
                        [](char c) { return c == ',' || c == ' ' || c == '\r'; }), num.end());
                    try {
                        pad_token_id_ = std::stoi(num);
                    } catch (...) {
                        pad_token_id_ = 151643;
                    }
                }
            }
        }
        cf.close();
    }

    // Read vocab size from tokenizer.json
    std::ifstream tf(tokenizer_path);
    if (tf.is_open()) {
        std::string content((std::istreambuf_iterator<char>(tf)),
                           std::istreambuf_iterator<char>());
        // Count "token" entries to estimate vocab size
        size_t count = 0;
        size_t pos = 0;
        while ((pos = content.find("\"id\":", pos)) != std::string::npos) {
            count++;
            pos++;
        }
        if (count > 0) {
            vocab_size_ = static_cast<int32_t>(count);
        } else {
            vocab_size_ = 151936; // Qwen3.5-4B default
        }
        tf.close();
    } else {
        vocab_size_ = 151936; // Qwen3.5-4B default
    }

    std::cout << "[Tokenizer] vocab_size=" << vocab_size_
              << " eos=" << eos_token_id_
              << " pad=" << pad_token_id_ << std::endl;

    // Note: For actual tokenization, we use the Python tokenizer via subprocess
    // The C++ side handles the token buffer and passes raw IDs from Python
    return true;
}

std::vector<int32_t> Tokenizer::encode(const std::string& text) const {
    // For C++-only operation, use a basic character-level fallback
    // In production, this calls the Python tokenizer via pipe/socket
    //
    // Placeholder: returns character IDs (NOT actual tokens)
    // The actual tokenization is done by the Python wrapper script
    std::vector<int32_t> tokens;
    tokens.reserve(text.size());

    for (char c : text) {
        tokens.push_back(static_cast<int32_t>(static_cast<unsigned char>(c)));
    }

    return tokens;
}

std::string Tokenizer::decode(const std::vector<int32_t>& tokens) const {
    // Placeholder: basic character-level decoding
    // Actual decoding is done by Python wrapper
    std::string result;
    result.reserve(tokens.size());

    for (int32_t t : tokens) {
        if (t >= 0 && t < 256) {
            result += static_cast<char>(t);
        }
    }

    return result;
}

std::string Tokenizer::decode(int32_t token_id) const {
    if (token_id >= 0 && token_id < 256) {
        return std::string(1, static_cast<char>(token_id));
    }
    return "[UNK]";
}

} // namespace trt_llm
