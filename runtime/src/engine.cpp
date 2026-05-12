#include "engine.h"
#include "cuda_buffer.h"

#include <NvInferRuntime.h>
#include <cuda_runtime.h>

#include <fstream>
#include <iostream>
#include <sstream>
#include <cstring>

namespace trt_llm {

class TRTLogger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cerr << "[TRT] " << msg << std::endl;
        }
    }
};

static TRTLogger gLogger;

TRTEngine::TRTEngine() = default;

TRTEngine::~TRTEngine() {
    destroy();
}

bool TRTEngine::load(const std::string& engine_path) {
    engine_path_ = engine_path;
    std::cout << "[Engine] Loading: " << engine_path << std::endl;

    // Read serialized engine
    std::ifstream file(engine_path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        std::cerr << "[Engine] Failed to open: " << engine_path << std::endl;
        return false;
    }

    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);

    std::vector<char> engine_data(size);
    if (!file.read(engine_data.data(), size)) {
        std::cerr << "[Engine] Failed to read: " << engine_path << std::endl;
        return false;
    }
    file.close();

    std::cout << "[Engine] Read " << size / (1024*1024) << " MB" << std::endl;

    // Create runtime and deserialize
    runtime_.reset(nvinfer1::createInferRuntime(gLogger));
    if (!runtime_) {
        std::cerr << "[Engine] Failed to create runtime" << std::endl;
        return false;
    }

    engine_.reset(runtime_->deserializeCudaEngine(engine_data.data(), size));
    if (!engine_) {
        std::cerr << "[Engine] Failed to deserialize engine" << std::endl;
        return false;
    }

    // Create execution context
    context_.reset(engine_->createExecutionContext());
    if (!context_) {
        std::cerr << "[Engine] Failed to create execution context" << std::endl;
        return false;
    }

    // Inspect I/O tensors
    num_io_ = engine_->getNbIOTensors();
    std::cout << "[Engine] " << num_io_ << " I/O tensors:" << std::endl;

    for (int i = 0; i < num_io_; i++) {
        std::string name = engine_->getIOTensorName(i);
        auto dims = engine_->getTensorShape(name.c_str());
        auto dtype = engine_->getTensorDataType(name.c_str());
        auto mode = engine_->getTensorMode(name.c_str());

        tensor_names_.push_back(name);

        Buffer buf;
        buf.dims = dims;
        buf.dtype = dtype;
        buf.mode = mode;
        // Calculate size
        buf.size = 1;
        for (int d = 0; d < dims.nbDims; d++) {
            buf.size *= dims.d[d];
        }
        switch (dtype) {
            case nvinfer1::DataType::kFLOAT: buf.size *= sizeof(float); break;
            case nvinfer1::DataType::kHALF:  buf.size *= sizeof(__half); break;
            case nvinfer1::DataType::kINT8:  buf.size *= sizeof(int8_t); break;
            case nvinfer1::DataType::kINT32: buf.size *= sizeof(int32_t); break;
            default: break;
        }
        buffers_[name] = buf;

        std::cout << "  [" << i << "] " << name
                  << " mode=" << (mode == nvinfer1::TensorIOMode::kINPUT ? "IN" : "OUT")
                  << " dtype=" << int(dtype)
                  << " dims=";
        for (int d = 0; d < dims.nbDims; d++) {
            std::cout << dims.d[d] << (d < dims.nbDims - 1 ? "x" : "");
        }
        std::cout << " size=" << buf.size / 1024.0f << " KB" << std::endl;
    }

    std::cout << "[Engine] Loaded successfully" << std::endl;
    return true;
}

bool TRTEngine::allocateBuffers() {
    for (auto& [name, buf] : buffers_) {
        cudaError_t err = cudaMalloc(&buf.device_ptr, buf.size);
        if (err != cudaSuccess) {
            std::cerr << "[Engine] cudaMalloc failed for " << name
                      << ": " << cudaGetErrorString(err) << std::endl;
            return false;
        }

        // Also allocate pinned host buffer for I/O
        err = cudaMallocHost(&buf.host_ptr, buf.size);
        if (err != cudaSuccess) {
            std::cerr << "[Engine] cudaMallocHost failed for " << name
                      << ": " << cudaGetErrorString(err) << std::endl;
            return false;
        }

        // Set tensor address in context
        context_->setTensorAddress(name.c_str(), buf.device_ptr);
    }

    std::cout << "[Engine] Buffers allocated ("
              << buffers_.size() << " tensors)" << std::endl;
    return true;
}

bool TRTEngine::infer(const int32_t* d_input_ids,
                       const int32_t* d_attention_mask,
                       const int32_t* d_position_ids,
                       float* d_logits,
                       cudaStream_t stream) {
    // Set input tensors if provided
    for (auto& [name, buf] : buffers_) {
        if (name.find("input_ids") != std::string::npos && d_input_ids) {
            // Copy from provided input
            cudaMemcpyAsync(buf.device_ptr, d_input_ids, buf.size,
                           cudaMemcpyDeviceToDevice, stream);
        } else if (name.find("attention_mask") != std::string::npos && d_attention_mask) {
            cudaMemcpyAsync(buf.device_ptr, d_attention_mask, buf.size,
                           cudaMemcpyDeviceToDevice, stream);
        } else if (name.find("position_ids") != std::string::npos && d_position_ids) {
            cudaMemcpyAsync(buf.device_ptr, d_position_ids, buf.size,
                           cudaMemcpyDeviceToDevice, stream);
        }
    }

    // Execute
    bool ok = context_->enqueueV3(stream);
    if (!ok) {
        std::cerr << "[Engine] enqueueV3 failed" << std::endl;
        return false;
    }

    // Copy logits output if provided
    if (d_logits) {
        for (auto& [name, buf] : buffers_) {
            if (name.find("logits") != std::string::npos && buf.mode == nvinfer1::TensorIOMode::kOUTPUT) {
                cudaMemcpyAsync(d_logits, buf.device_ptr, buf.size,
                               cudaMemcpyDeviceToDevice, stream);
            }
        }
    }

    return true;
}

bool TRTEngine::enqueue(cudaStream_t stream) {
    return context_->enqueueV3(stream);
}

void TRTEngine::destroy() {
    context_.reset();
    engine_.reset();
    runtime_.reset();

    for (auto& [name, buf] : buffers_) {
        if (buf.device_ptr) {
            cudaFree(buf.device_ptr);
            buf.device_ptr = nullptr;
        }
        if (buf.host_ptr) {
            cudaFreeHost(buf.host_ptr);
            buf.host_ptr = nullptr;
        }
    }
    buffers_.clear();
    tensor_names_.clear();
    num_io_ = 0;
}

int64_t TRTEngine::getTensorSize(const std::string& name) const {
    auto it = buffers_.find(name);
    if (it != buffers_.end()) {
        return it->second.size;
    }
    return 0;
}

nvinfer1::Dims TRTEngine::getTensorShape(const std::string& name) const {
    auto it = buffers_.find(name);
    if (it != buffers_.end()) {
        return it->second.dims;
    }
    return {};
}

void* TRTEngine::getBuffer(const std::string& name) {
    auto it = buffers_.find(name);
    if (it != buffers_.end()) {
        return it->second.device_ptr;
    }
    return nullptr;
}

void TRTEngine::setBuffer(const std::string& name, void* ptr, size_t size) {
    auto it = buffers_.find(name);
    if (it != buffers_.end()) {
        if (it->second.device_ptr) {
            cudaFree(it->second.device_ptr);
        }
        it->second.device_ptr = ptr;
        it->second.size = size;
        context_->setTensorAddress(name.c_str(), ptr);
    }
}

} // namespace trt_llm
