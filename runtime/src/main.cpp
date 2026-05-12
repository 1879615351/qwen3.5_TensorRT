/**
 * Qwen3.5-0.8B TensorRT C++ Inference Runtime
 *
 * Usage:
 *   ./qwen_runtime --engine model.plan --tokens "1,2,3"           # single prediction
 *   ./qwen_runtime --engine model.plan --tokens "1,2,3" --max-tokens 10  # autoregressive
 */
#include <cuda_runtime.h>
#include <NvInfer.h>
#include <NvInferRuntime.h>

#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <chrono>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstring>
#include <getopt.h>
#include <dlfcn.h>

class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING)
            std::cerr << "[TRT] " << msg << std::endl;
    }
};

class TRTEngine {
public:
    TRTEngine(const std::string& engine_path) {
        const char* plugins[] = {
            "/home/qwen_quant/project/tensorrt/plugins/causal_conv1d/libcausal_conv1d_plugin.so",
            "/home/qwen_quant/project/tensorrt/plugins/gated_delta_rule/libgated_delta_rule_plugin.so",
            "/home/qwen_quant/project/tensorrt/plugins/attention/libattention_plugin.so",
        };
        for (auto p : plugins) {
            void* h = dlopen(p, RTLD_NOW | RTLD_GLOBAL);
            if (h) std::cout << "  Plugin loaded: " << p << std::endl;
        }

        std::ifstream file(engine_path, std::ios::binary);
        if (!file) { std::cerr << "Cannot open: " << engine_path << std::endl; return; }
        file.seekg(0, std::ios::end);
        size_t size = file.tellg();
        file.seekg(0, std::ios::beg);
        std::vector<char> data(size);
        file.read(data.data(), size);

        runtime_ = nvinfer1::createInferRuntime(logger_);
        engine_ = runtime_->deserializeCudaEngine(data.data(), size);
        if (!engine_) { std::cerr << "Deserialize failed" << std::endl; return; }
        context_ = engine_->createExecutionContext();

        int nb = engine_->getNbIOTensors();
        for (int i = 0; i < nb; i++) {
            const char* name = engine_->getIOTensorName(i);
            auto mode = engine_->getTensorIOMode(name);
            if (mode == nvinfer1::TensorIOMode::kINPUT) {
                input_name_ = name;
                auto shape = engine_->getTensorShape(name);
                for (int d = 0; d < shape.nbDims; d++)
                    input_size_ = std::max(input_size_, (int)shape.d[d]);
            } else {
                output_name_ = name;
            }
        }
        std::cout << "Engine loaded: " << engine_path << std::endl;
    }

    ~TRTEngine() {
        if (context_) delete context_;
        if (engine_) delete engine_;
        if (runtime_) delete runtime_;
    }

    bool ok() const { return engine_ && context_; }

    int getVocabSize() const {
        auto dims = engine_->getTensorShape(output_name_.c_str());
        return (int)dims.d[dims.nbDims - 1];
    }

    // Single inference: returns logits for the last token
    std::vector<float> infer(const std::vector<int32_t>& token_ids) {
        int T = (int)token_ids.size();
        nvinfer1::Dims dims;
        dims.nbDims = 2;
        dims.d[0] = 1;
        dims.d[1] = T;
        context_->setInputShape(input_name_.c_str(), dims);

        int vocab = getVocabSize();
        int out_total = T * vocab;

        void *d_input = nullptr, *d_output = nullptr;
        cudaMalloc(&d_input, T * sizeof(int32_t));
        cudaMalloc(&d_output, out_total * sizeof(float));
        cudaMemcpy(d_input, token_ids.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemset(d_output, 0, out_total * sizeof(float));

        context_->setTensorAddress(input_name_.c_str(), d_input);
        context_->setTensorAddress(output_name_.c_str(), d_output);

        cudaStream_t stream;
        cudaStreamCreate(&stream);
        context_->enqueueV3(stream);
        cudaStreamSynchronize(stream);

        std::vector<float> out(out_total);
        cudaMemcpy(out.data(), d_output, out_total * sizeof(float), cudaMemcpyDeviceToHost);

        cudaFree(d_input); cudaFree(d_output);
        cudaStreamDestroy(stream);

        // Return logits for last token
        int offset = (T - 1) * vocab;
        return std::vector<float>(out.begin() + offset, out.begin() + offset + vocab);
    }

    // Autoregressive generation
    std::vector<int32_t> generate(const std::vector<int32_t>& prompt_ids, int max_tokens) {
        std::vector<int32_t> generated = prompt_ids;
        std::vector<int32_t> new_tokens;

        for (int step = 0; step < max_tokens; step++) {
            // Ensure we don't exceed max_seq (64 for this engine)
            if ((int)generated.size() >= 64) break;

            auto logits = infer(generated);
            int next = std::max_element(logits.begin(), logits.end()) - logits.begin();

            // Simple EOS check (Qwen EOS = 248044)
            if (next == 248044) break;

            new_tokens.push_back(next);
            generated.push_back(next);
        }
        return new_tokens;
    }

private:
    Logger logger_;
    nvinfer1::IRuntime* runtime_ = nullptr;
    nvinfer1::ICudaEngine* engine_ = nullptr;
    nvinfer1::IExecutionContext* context_ = nullptr;
    std::string input_name_, output_name_;
    int input_size_ = 0;
};

void printUsage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --engine <path>     TRT engine plan file\n"
              << "  --tokens <ids>      Comma-separated token IDs\n"
              << "  --max-tokens <n>    Autoregressive generation steps (default: 1)\n"
              << "  --warmup <n>        Warmup runs (default: 5)\n"
              << "  --runs <n>          Benchmark runs (default: 10)\n"
              << "  --topk <n>          Show top-K predictions (default: 5)\n"
              << std::endl;
}

int main(int argc, char* argv[]) {
    std::string engine_path = "/home/qwen_quant/project/tensorrt/engines/qwen0.8b_fp16.plan";
    std::string token_str = "12195,1558,488,513";
    int warmup = 5, runs = 10, topk = 5, max_tokens = 1;

    static struct option long_opts[] = {
        {"engine",     required_argument, 0, 'e'},
        {"tokens",     required_argument, 0, 't'},
        {"max-tokens", required_argument, 0, 'm'},
        {"warmup",     required_argument, 0, 'w'},
        {"runs",       required_argument, 0, 'r'},
        {"topk",       required_argument, 0, 'k'},
        {"help",       no_argument,       0, 'h'},
        {0, 0, 0, 0}
    };

    int opt, idx = 0;
    while ((opt = getopt_long(argc, argv, "e:t:m:w:r:k:h", long_opts, &idx)) != -1) {
        switch (opt) {
            case 'e': engine_path = optarg; break;
            case 't': token_str = optarg; break;
            case 'm': max_tokens = std::stoi(optarg); break;
            case 'w': warmup = std::stoi(optarg); break;
            case 'r': runs = std::stoi(optarg); break;
            case 'k': topk = std::stoi(optarg); break;
            case 'h': printUsage(argv[0]); return 0;
        }
    }

    // Parse tokens
    std::vector<int32_t> token_ids;
    std::stringstream ss(token_str);
    std::string item;
    while (std::getline(ss, item, ','))
        token_ids.push_back(std::stoi(item));

    std::cout << "========================================" << std::endl;
    std::cout << "Qwen3.5-0.8B TensorRT C++ Runtime" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Tokens: " << token_ids.size() << " IDs" << std::endl;
    std::cout << "Max new tokens: " << max_tokens << std::endl;

    TRTEngine engine(engine_path);
    if (!engine.ok()) { std::cerr << "Engine load failed!" << std::endl; return 1; }

    // Warmup
    for (int i = 0; i < warmup; i++)
        engine.infer(token_ids);

    if (max_tokens == 1) {
        // Single prediction + benchmark
        std::cout << "Benchmark (" << runs << " runs)..." << std::endl;
        std::vector<double> times;
        std::vector<float> logits;

        for (int i = 0; i < runs; i++) {
            auto t0 = std::chrono::high_resolution_clock::now();
            logits = engine.infer(token_ids);
            auto t1 = std::chrono::high_resolution_clock::now();
            times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }

        std::sort(times.begin(), times.end());
        double mean = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
        double sq = 0;
        for (auto t : times) sq += (t - mean) * (t - mean);

        std::vector<std::pair<float, int>> indexed;
        for (int i = 0; i < (int)logits.size(); i++)
            indexed.push_back({logits[i], i});
        std::partial_sort(indexed.begin(), indexed.begin() + topk, indexed.end(),
                         [](auto& a, auto& b) { return a.first > b.first; });

        std::cout << "\nLatency: " << mean << " ms ± " << std::sqrt(sq / times.size()) << " ms" << std::endl;
        std::cout << "Min: " << times[0] << " ms, Max: " << times.back() << " ms" << std::endl;
        std::cout << "\nTop-" << topk << " predictions:" << std::endl;
        for (int i = 0; i < topk; i++)
            std::cout << "  " << (i+1) << ". token=" << indexed[i].second
                      << "  logit=" << indexed[i].first << std::endl;
    } else {
        // Autoregressive generation
        std::cout << "Generating " << max_tokens << " tokens..." << std::endl;
        auto t0 = std::chrono::high_resolution_clock::now();
        auto new_tokens = engine.generate(token_ids, max_tokens);
        auto t1 = std::chrono::high_resolution_clock::now();
        double elapsed = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::cout << "Generated " << new_tokens.size() << " tokens in " << elapsed << " ms" << std::endl;
        std::cout << "(" << elapsed / new_tokens.size() << " ms/token)" << std::endl;
        std::cout << "\nOutput token IDs: ";
        for (auto t : new_tokens) std::cout << t << " ";
        std::cout << std::endl;
    }

    return 0;
}
