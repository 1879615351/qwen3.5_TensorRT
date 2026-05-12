/**
 * GPU Metrics Collector (C++).
 * Monitors VRAM usage, GPU utilization, and power during inference.
 */
#include <cuda_runtime.h>
#include <iostream>
#include <iomanip>
#include <chrono>
#include <thread>

struct GPUMetrics {
    size_t vram_used_bytes = 0;
    size_t vram_total_bytes = 0;
    float gpu_utilization_pct = 0;
    float power_watts = 0;
    float temperature_c = 0;
};

class GPUMetricsCollector {
public:
    GPUMetricsCollector(int device_id = 0) : device_id_(device_id) {}

    GPUMetrics collect() {
        GPUMetrics m;

        // Get memory info
        cudaMemGetInfo(&m.vram_used_bytes, &m.vram_total_bytes);
        m.vram_used_bytes = m.vram_total_bytes - m.vram_used_bytes; // Used = total - free

        // Note: GPU utilization and temperature require NVML
        // This simplified version uses CUDA API only

        return m;
    }

    void printHeader() {
        std::cout << std::setw(12) << "VRAM(MB)"
                  << std::setw(12) << "Total(MB)"
                  << std::setw(12) << "Util%"
                  << std::endl;
    }

    void printMetrics(const GPUMetrics& m) {
        std::cout << std::setw(12) << std::fixed << std::setprecision(1)
                  << (m.vram_used_bytes / (1024.0 * 1024.0))
                  << std::setw(12)
                  << (m.vram_total_bytes / (1024.0 * 1024.0))
                  << std::setw(12)
                  << m.gpu_utilization_pct
                  << std::endl;
    }

private:
    int device_id_;
};

int main() {
    GPUMetricsCollector collector;

    std::cout << "=== GPU Metrics ===" << std::endl;
    collector.printHeader();

    auto metrics = collector.collect();
    collector.printMetrics(metrics);

    return 0;
}
