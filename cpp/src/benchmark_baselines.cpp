/**
 * Benchmark runner for Baseline Indexes:
 * - Binary Search (std::lower_bound)
 * - Branchless Binary Search
 * - Read-Optimized Static B-Tree (Page Sizes: 32, 64, 128, 256, 512)
 *
 * Implements the evaluation methodology from Kraska et al. 2018 (ACM SIGMOD).
 */

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "binary_search.hpp"
#include "dataset_loader.hpp"
#include "rmi.hpp"
#include "static_btree.hpp"
#include "timer.hpp"

using namespace learned_index;

struct BenchmarkResult {
    std::string name;
    size_t page_size;
    double size_mb;
    double latency_ns;
    double speedup_vs_ref;
    size_t checksum;
};

// Benchmarks a lookup callable over a query workload with warm-up
template <typename LookupFunc>
BenchmarkResult run_benchmark(
    const std::string& name,
    size_t page_size,
    double size_mb,
    double ref_latency,
    const std::vector<int64_t>& queries,
    int repeat_runs,
    LookupFunc&& lookup_fn
) {
    // Warm-up run to prime CPU caches
    volatile size_t warmup_sum = 0;
    for (size_t i = 0; i < std::min<size_t>(queries.size(), 10000); ++i) {
        warmup_sum += lookup_fn(queries[i]);
    }

    std::vector<double> latencies;
    size_t last_checksum = 0;

    for (int run = 0; run < repeat_runs; ++run) {
        BenchmarkTimer timer;
        size_t checksum = 0;

        timer.start();
        for (int64_t q : queries) {
            checksum += lookup_fn(q);
        }
        timer.stop();

        latencies.push_back(timer.ns_per_op(queries.size()));
        last_checksum = checksum;
    }

    // Average latency across runs
    double avg_latency = std::accumulate(latencies.begin(), latencies.end(), 0.0) / latencies.size();
    double speedup = (ref_latency > 0.0) ? (ref_latency / avg_latency) : 1.0;

    return BenchmarkResult{name, page_size, size_mb, avg_latency, speedup, last_checksum};
}

void print_table(const std::vector<BenchmarkResult>& results) {
    std::cout << "\n"
              << std::left << std::setw(28) << "Method"
              << std::right << std::setw(12) << "Page Size"
              << std::right << std::setw(14) << "Size (MB)"
              << std::right << std::setw(16) << "Lookup (ns)"
              << std::right << std::setw(16) << "Speedup vs B-128"
              << "\n";
    std::cout << std::string(86, '-') << "\n";

    for (const auto& r : results) {
        std::cout << std::left << std::setw(28) << r.name;
        if (r.page_size > 0) {
            std::cout << std::right << std::setw(12) << r.page_size;
        } else {
            std::cout << std::right << std::setw(12) << "-";
        }
        std::cout << std::right << std::setw(14) << std::fixed << std::setprecision(2) << r.size_mb
                  << std::right << std::setw(16) << std::fixed << std::setprecision(1) << r.latency_ns;

        if (r.speedup_vs_ref > 0.0) {
            std::cout << std::right << std::setw(15) << std::fixed << std::setprecision(2) << r.speedup_vs_ref << "x\n";
        } else {
            std::cout << std::right << std::setw(16) << "reference\n";
        }
    }
    std::cout << std::string(86, '-') << "\n";
}

int main(int argc, char* argv[]) {
    std::string data_path = "data/lognormal_100k.bin";
    std::string query_path = "data/queries_lognormal_100k_hits.bin";
    int runs = 5;
    std::vector<std::string> rmi_paths;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--data" && i + 1 < argc) data_path = argv[++i];
        else if (arg == "--queries" && i + 1 < argc) query_path = argv[++i];
        else if (arg == "--runs" && i + 1 < argc) runs = std::stoi(argv[++i]);
        else if (arg == "--rmi" && i + 1 < argc) rmi_paths.push_back(argv[++i]);
    }

    std::cout << "========================================================\n";
    std::cout << " Learned Index Baselines Benchmark (C++)\n";
    std::cout << " Dataset: " << data_path << "\n";
    std::cout << " Queries: " << query_path << "\n";
    std::cout << " Repeat runs: " << runs << "\n";
    std::cout << "========================================================\n";

    // 1. Load Dataset
    std::cout << "Loading dataset..." << std::flush;
    std::vector<int64_t> dataset = load_binary_keys(data_path);
    std::cout << " (" << dataset.size() << " keys)\n";

    // 2. Load Queries
    std::cout << "Loading query workload..." << std::flush;
    std::vector<int64_t> queries = load_binary_keys(query_path);
    std::cout << " (" << queries.size() << " queries)\n";

    const int64_t* data_ptr = dataset.data();
    size_t n = dataset.size();

    // 3. Build B-Trees
    std::cout << "Building B-Trees across page sizes (32, 64, 128, 256, 512)...\n";
    StaticBTree<32>  btree_32;  btree_32.build(data_ptr, n);
    StaticBTree<64>  btree_64;  btree_64.build(data_ptr, n);
    StaticBTree<128> btree_128; btree_128.build(data_ptr, n);
    StaticBTree<256> btree_256; btree_256.build(data_ptr, n);
    StaticBTree<512> btree_512; btree_512.build(data_ptr, n);

    // 4. Run Reference: B-Tree with PageSize 128 (Paper's standard reference)
    std::cout << "Running reference benchmark (B-Tree 128)...\n";
    auto ref_result = run_benchmark(
        "B-Tree (Reference)", 128, btree_128.size_mb(), 0.0, queries, runs,
        [&](int64_t k) { return btree_128.lookup(k); }
    );
    double ref_latency = ref_result.latency_ns;

    // 5. Benchmark All Baselines
    std::vector<BenchmarkResult> results;

    // Binary Search
    results.push_back(run_benchmark(
        "Binary Search (std)", 0, 0.0, ref_latency, queries, runs,
        [&](int64_t k) { return binary_search_std(data_ptr, n, k); }
    ));

    // Branchless Binary Search
    results.push_back(run_benchmark(
        "Binary Search (branchless)", 0, 0.0, ref_latency, queries, runs,
        [&](int64_t k) { return binary_search_branchless(data_ptr, n, k); }
    ));

    // B-Tree 32
    results.push_back(run_benchmark(
        "B-Tree (Page 32)", 32, btree_32.size_mb(), ref_latency, queries, runs,
        [&](int64_t k) { return btree_32.lookup(k); }
    ));

    // B-Tree 64
    results.push_back(run_benchmark(
        "B-Tree (Page 64)", 64, btree_64.size_mb(), ref_latency, queries, runs,
        [&](int64_t k) { return btree_64.lookup(k); }
    ));

    // B-Tree 128
    ref_result.speedup_vs_ref = 1.0;
    results.push_back(ref_result);

    // B-Tree 256
    results.push_back(run_benchmark(
        "B-Tree (Page 256)", 256, btree_256.size_mb(), ref_latency, queries, runs,
        [&](int64_t k) { return btree_256.lookup(k); }
    ));

    // B-Tree 512
    results.push_back(run_benchmark(
        "B-Tree (Page 512)", 512, btree_512.size_mb(), ref_latency, queries, runs,
        [&](int64_t k) { return btree_512.lookup(k); }
    ));

    // Learned Index (RMI), one row per --rmi model file
    std::vector<RMIContainer> rmis(rmi_paths.size());
    for (size_t i = 0; i < rmi_paths.size(); ++i) {
        try {
            rmis[i].load_json(rmi_paths[i]);
            rmis[i].check_dataset(n);
        } catch (const std::exception& e) {
            std::cerr << "Error loading RMI " << rmi_paths[i] << ": " << e.what() << "\n";
            return 1;
        }
        const RMIContainer& rmi = rmis[i];
        results.push_back(run_benchmark(
            "RMI (" + std::to_string(rmi.num_leaf_models()) + " models)", 0, rmi.size_mb(),
            ref_latency, queries, runs,
            [&](int64_t k) { return rmi.lookup(data_ptr, k); }
        ));
    }

    // Verify Checksums Match (correctness check)
    size_t expected_checksum = results[0].checksum;
    bool all_match = true;
    for (const auto& r : results) {
        if (r.checksum != expected_checksum) {
            all_match = false;
            std::cerr << "Warning: Checksum mismatch in " << r.name << "!\n";
        }
    }
    if (all_match) {
        std::cout << "All baseline lookups returned identical checksums: 100% CORRECT.\n";
    }

    // Print Results Table
    print_table(results);

    return 0;
}
