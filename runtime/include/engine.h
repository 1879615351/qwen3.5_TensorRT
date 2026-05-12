#pragma once

#include <cuda_runtime.h>
#include <NvInfer.h>
#include <NvInferRuntime.h>

#include <string>
#include <vector>
#include <memory>
#include <unordered_map>

namespace trt_llm {

class TRTEngine {
public:
    TRTEngine();
    ~TRTEngine();

    /**
     * Load a serialized TensorRT engine from file.
     */
    bool load(const std::string& engine_path);

    /**
     * Allocate device buffers for all I/O tensors.
     * Must be called after load().
     */
    bool allocateBuffers();

    /**
     * Run inference with the engine.
     * input_ids: [batch, seq_len] on GPU
     * logits: [batch, seq_len, vocab_size] on GPU (output)
     * stream: CUDA stream for execution
     */
    bool infer(const int32_t* d_input_ids,
               const int32_t* d_attention_mask,
               const int32_t* d_position_ids,
               float* d_logits,
               cudaStream_t stream);

    /**
     * Enqueue inference for CUDA Graph capture.
     */
    bool enqueue(cudaStream_t stream);

    /**
     * Free all resources.
     */
    void destroy();

    // Accessors
    int64_t getTensorSize(const std::string& name) const;
    nvinfer1::Dims getTensorShape(const std::string& name) const;
    int getNumIOTensors() const { return num_io_; }
    int getMaxBatchSize() const { return max_batch_size_; }

    // Buffer access for external KV Cache
    void* getBuffer(const std::string& name);
    void setBuffer(const std::string& name, void* ptr, size_t size);

    nvinfer1::ICudaEngine* getEngine() { return engine_.get(); }
    nvinfer1::IExecutionContext* getContext() { return context_.get(); }

private:
    std::string engine_path_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;

    // Generic I/O buffers
    struct Buffer {
        void* device_ptr = nullptr;
        void* host_ptr = nullptr;
        size_t size = 0;
        nvinfer1::Dims dims;
        nvinfer1::DataType dtype;
        nvinfer1::TensorIOMode mode;
    };
    std::unordered_map<std::string, Buffer> buffers_;
    std::vector<std::string> tensor_names_;

    int num_io_ = 0;
    int max_batch_size_ = 8;

    cudaStream_t stream_ = nullptr;
};

} // namespace trt_llm
