#pragma once

#include <chrono>

namespace learned_index {

class BenchmarkTimer {
public:
    void start() {
        start_time_ = std::chrono::high_resolution_clock::now();
    }

    void stop() {
        end_time_ = std::chrono::high_resolution_clock::now();
    }

    // Total elapsed time in nanoseconds
    double elapsed_ns() const {
        return std::chrono::duration<double, std::nano>(end_time_ - start_time_).count();
    }

    // Average latency per operation in nanoseconds
    double ns_per_op(size_t num_operations) const {
        if (num_operations == 0) return 0.0;
        return elapsed_ns() / static_cast<double>(num_operations);
    }

    // Total elapsed time in milliseconds
    double elapsed_ms() const {
        return std::chrono::duration<double, std::milli>(end_time_ - start_time_).count();
    }

private:
    std::chrono::high_resolution_clock::time_point start_time_;
    std::chrono::high_resolution_clock::time_point end_time_;
};

} // namespace learned_index
