/**
 * Throughput Measurement Utility (C++).
 * Measures sustained tokens/second over long generation runs.
 */
#include <iostream>
#include <chrono>
#include <vector>
#include <numeric>
#include <algorithm>
#include <cmath>

struct ThroughputStats {
    double total_tokens = 0;
    double total_time_s = 0;
    double tokens_per_second = 0;
    double p50_latency_ms = 0;
    double p95_latency_ms = 0;
    double p99_latency_ms = 0;
    std::vector<double> per_token_ms;
};

ThroughputStats measureThroughput(
    const std::vector<double>& per_token_latencies_ms
) {
    ThroughputStats stats;

    stats.total_tokens = per_token_latencies_ms.size();
    stats.total_time_s = std::accumulate(
        per_token_latencies_ms.begin(),
        per_token_latencies_ms.end(), 0.0
    ) / 1000.0;

    stats.tokens_per_second = stats.total_tokens / stats.total_time_s;

    // Percentiles
    auto sorted = per_token_latencies_ms;
    std::sort(sorted.begin(), sorted.end());

    if (!sorted.empty()) {
        stats.p50_latency_ms = sorted[sorted.size() * 0.5];
        stats.p95_latency_ms = sorted[sorted.size() * 0.95];
        stats.p99_latency_ms = sorted[sorted.size() * 0.99];
    }

    stats.per_token_ms = per_token_latencies_ms;

    return stats;
}

int main() {
    // Example: print metrics format
    std::cout << "Throughput Profiler Ready" << std::endl;
    std::cout << "Format: tokens, time_s, tps, p50_ms, p95_ms, p99_ms" << std::endl;
    return 0;
}
