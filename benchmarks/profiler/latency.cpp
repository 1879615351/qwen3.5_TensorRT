/**
 * GPU Latency Profiler (C++/CUDA).
 * Measures fine-grained kernel execution times using CUDA events.
 */
#include <cuda_runtime.h>
#include <iostream>
#include <iomanip>
#include <vector>
#include <chrono>

struct ProfileResult {
    std::string name;
    float time_ms;
    float gpu_time_ms;
};

class GPUProfiler {
public:
    GPUProfiler() {
        cudaEventCreate(&start_);
        cudaEventCreate(&end_);
    }

    ~GPUProfiler() {
        cudaEventDestroy(start_);
        cudaEventDestroy(end_);
    }

    void start(cudaStream_t stream = nullptr) {
        cpu_start_ = std::chrono::high_resolution_clock::now();
        cudaEventRecord(start_, stream);
    }

    float stop(cudaStream_t stream = nullptr) {
        cpu_end_ = std::chrono::high_resolution_clock::now();
        cudaEventRecord(end_, stream);
        cudaEventSynchronize(end_);

        float gpu_ms = 0;
        cudaEventElapsedTime(&gpu_ms, start_, end_);

        auto cpu_ms = std::chrono::duration_cast<std::chrono::microseconds>(
            cpu_end_ - cpu_start_).count() / 1000.0f;

        gpu_time_ms_ = gpu_ms;
        cpu_time_ms_ = cpu_ms;
        return gpu_ms;
    }

    float getGPUTime() const { return gpu_time_ms_; }
    float getCPUTime() const { return cpu_time_ms_; }

private:
    cudaEvent_t start_, end_;
    std::chrono::time_point<std::chrono::high_resolution_clock> cpu_start_, cpu_end_;
    float gpu_time_ms_ = 0;
    float cpu_time_ms_ = 0;
};

// Example usage
int main() {
    std::cout << "=== GPU Latency Profiler ===" << std::endl;

    GPUProfiler profiler;
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // Profile a kernel launch
    profiler.start(stream);

    // (kernel launch would go here)
    cudaStreamSynchronize(stream);

    float ms = profiler.stop(stream);
    std::cout << "GPU time: " << profiler.getGPUTime() << " ms" << std::endl;
    std::cout << "CPU time: " << profiler.getCPUTime() << " ms" << std::endl;

    cudaStreamDestroy(stream);
    return 0;
}
