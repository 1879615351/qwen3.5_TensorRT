#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>
#include <stdexcept>

namespace trt_llm {

/**
 * RAII wrapper for CUDA device memory.
 */
template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;

    explicit DeviceBuffer(size_t count) {
        allocate(count);
    }

    ~DeviceBuffer() {
        free();
    }

    void allocate(size_t count) {
        free();
        size_t bytes = count * sizeof(T);
        cudaError_t err = cudaMalloc(&ptr_, bytes);
        if (err != cudaSuccess) {
            throw std::runtime_error(
                "cudaMalloc failed: " + std::string(cudaGetErrorString(err)));
        }
        count_ = count;
        bytes_ = bytes;
    }

    void free() {
        if (ptr_) {
            cudaFree(ptr_);
            ptr_ = nullptr;
            count_ = 0;
            bytes_ = 0;
        }
    }

    T* get() { return ptr_; }
    const T* get() const { return ptr_; }
    size_t count() const { return count_; }
    size_t bytes() const { return bytes_; }

    // Non-copyable
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    // Movable
    DeviceBuffer(DeviceBuffer&& other) noexcept {
        *this = std::move(other);
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            free();
            ptr_ = other.ptr_;
            count_ = other.count_;
            bytes_ = other.bytes_;
            other.ptr_ = nullptr;
            other.count_ = 0;
            other.bytes_ = 0;
        }
        return *this;
    }

private:
    T* ptr_ = nullptr;
    size_t count_ = 0;
    size_t bytes_ = 0;
};

/**
 * RAII wrapper for CUDA pinned (host) memory.
 */
template <typename T>
class PinnedBuffer {
public:
    PinnedBuffer() = default;

    explicit PinnedBuffer(size_t count) {
        allocate(count);
    }

    ~PinnedBuffer() {
        free();
    }

    void allocate(size_t count) {
        free();
        size_t bytes = count * sizeof(T);
        cudaError_t err = cudaMallocHost(&ptr_, bytes);
        if (err != cudaSuccess) {
            throw std::runtime_error(
                "cudaMallocHost failed: " + std::string(cudaGetErrorString(err)));
        }
        count_ = count;
    }

    void free() {
        if (ptr_) {
            cudaFreeHost(ptr_);
            ptr_ = nullptr;
            count_ = 0;
        }
    }

    T* get() { return ptr_; }
    const T* get() const { return ptr_; }
    size_t count() const { return count_; }

    // Non-copyable
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;

    // Movable
    PinnedBuffer(PinnedBuffer&& other) noexcept {
        *this = std::move(other);
    }

    PinnedBuffer& operator=(PinnedBuffer&& other) noexcept {
        if (this != &other) {
            free();
            ptr_ = other.ptr_;
            count_ = other.count_;
            other.ptr_ = nullptr;
            other.count_ = 0;
        }
        return *this;
    }

private:
    T* ptr_ = nullptr;
    size_t count_ = 0;
};

} // namespace trt_llm
