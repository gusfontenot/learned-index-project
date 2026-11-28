/**
 * Experiment harness: RMI vs. B-Tree vs. binary search (Kraska et al. 2018, Figure 4).
 *
 * For one dataset and one or more query workloads, benchmarks:
 *   - Binary search (std::lower_bound over the whole array, and a branchless variant)
 *   - Read-optimized static B-Tree, page sizes 32..512
 *   - RMI, one row per exported model file (e.g. one per second-stage size)
 *
 * Every method's answer for every query is checked against std::lower_bound,
 * so a row is only reported as correct if all lookups returned the exact position.
 *
 * Usage:
 *   benchmark_rmi --data data/lognormal_1m.bin --dataset-name lognormal_1m \
 *                 --queries hits=data/queries_lognormal_1m_hits.bin \
 *                 --queries misses=data/queries_lognormal_1m_misses.bin \
 *                 --model 10000=results/models/lognormal_1m_m10000.json \
 *                 --runs 10 --csv results/raw.csv
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "binary_search.hpp"
#include "dataset_loader.hpp"
#include "rmi.hpp"
#include "static_btree.hpp"
#include "timer.hpp"

using namespace learned_index;

struct Row {
    std::string dataset;
    size_t n;
    std::string workload;
    std::string method;
    std::string param;  // page size or #leaf models
    size_t size_bytes;
    double build_ms;    // B-Tree build / RMI JSON load (training time is recorded in Python)
    double mean_ns, median_ns, stdev_ns, min_ns;
    double model_ns;    // RMI only: time to compute the search window (no search)
    double mean_window; // RMI only: mean (upper - lower + 1)
    int64_t max_window; // RMI only
    bool correct;
};

struct Timing {
    double mean, median, stdev, min;
};

static Timing summarize(std::vector<double> v) {
    Timing t{};
    t.mean = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
    double ss = 0.0;
    for (double x : v) ss += (x - t.mean) * (x - t.mean);
    t.stdev = v.size() > 1 ? std::sqrt(ss / static_cast<double>(v.size() - 1)) : 0.0;
    std::sort(v.begin(), v.end());
    t.median = v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
    t.min = v.front();
    return t;
}

// Runs `runs` timed passes over the queries (after one untimed warm-up pass) and
// returns per-query latency statistics in ns. The sum of results is accumulated
// into a volatile sink so the compiler cannot elide the lookups.
template <typename F>
static Timing time_lookups(const std::vector<int64_t>& queries, int runs, F&& fn) {
    volatile size_t sink = 0;
    size_t warm = 0;
    for (int64_t q : queries) warm += fn(q);
    sink = sink + warm;

    std::vector<double> per_op;
    per_op.reserve(static_cast<size_t>(runs));
    for (int r = 0; r < runs; ++r) {
        BenchmarkTimer t;
        size_t acc = 0;
        t.start();
        for (int64_t q : queries) acc += fn(q);
        t.stop();
        sink = sink + acc;
        per_op.push_back(t.ns_per_op(queries.size()));
    }
    (void)sink;
    return summarize(per_op);
}

template <typename F>
static bool all_correct(const std::vector<size_t>& expected, const std::vector<int64_t>& queries,
                        F&& fn) {
    for (size_t i = 0; i < queries.size(); ++i) {
        if (fn(queries[i]) != expected[i]) return false;
    }
    return true;
}

static std::pair<std::string, std::string> split_eq(const std::string& s) {
    auto p = s.find('=');
    if (p == std::string::npos) return {s, s};
    return {s.substr(0, p), s.substr(p + 1)};
}

int main(int argc, char* argv[]) {
    std::string data_path, dataset_name, csv_path;
    std::vector<std::pair<std::string, std::string>> workloads;  // label, path
    std::vector<std::pair<std::string, std::string>> models;     // label, path
    int runs = 10;
    bool baselines = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--data" && i + 1 < argc) data_path = argv[++i];
        else if (a == "--dataset-name" && i + 1 < argc) dataset_name = argv[++i];
        else if (a == "--queries" && i + 1 < argc) workloads.push_back(split_eq(argv[++i]));
        else if (a == "--model" && i + 1 < argc) models.push_back(split_eq(argv[++i]));
        else if (a == "--runs" && i + 1 < argc) runs = std::stoi(argv[++i]);
        else if (a == "--csv" && i + 1 < argc) csv_path = argv[++i];
        else if (a == "--no-baselines") baselines = false;
        else {
            std::cerr << "Unknown or incomplete argument: " << a << "\n";
            return 2;
        }
    }
    if (data_path.empty() || workloads.empty()) {
        std::cerr << "Usage: benchmark_rmi --data D --queries [label=]Q [--queries ...] "
                     "[--model [label=]M ...] [--runs R] [--csv out.csv] [--dataset-name name] "
                     "[--no-baselines]\n";
        return 2;
    }
    if (dataset_name.empty()) dataset_name = data_path;

    try {
        std::vector<int64_t> data = load_binary_keys(data_path);
        const int64_t* d = data.data();
        const size_t n = data.size();
        std::cout << "Dataset " << dataset_name << ": " << n << " keys, runs=" << runs << "\n";

        // ---- build indexes once (timed) ----
        BenchmarkTimer bt;
        bt.start(); StaticBTree<32>  b32;  b32.build(d, n);  bt.stop(); double b32_ms = bt.elapsed_ms();
        bt.start(); StaticBTree<64>  b64;  b64.build(d, n);  bt.stop(); double b64_ms = bt.elapsed_ms();
        bt.start(); StaticBTree<128> b128; b128.build(d, n); bt.stop(); double b128_ms = bt.elapsed_ms();
        bt.start(); StaticBTree<256> b256; b256.build(d, n); bt.stop(); double b256_ms = bt.elapsed_ms();
        bt.start(); StaticBTree<512> b512; b512.build(d, n); bt.stop(); double b512_ms = bt.elapsed_ms();

        std::vector<RMIContainer> rmis(models.size());
        std::vector<double> rmi_load_ms(models.size());
        for (size_t i = 0; i < models.size(); ++i) {
            bt.start();
            rmis[i].load_json(models[i].second);
            bt.stop();
            rmi_load_ms[i] = bt.elapsed_ms();
            rmis[i].check_dataset(n);
        }
        std::vector<RMIContainer> tight(rmis);
        std::vector<double> tight_ms(models.size(), 0.0);
        for (size_t i = 0; i < tight.size(); ++i) {
            bt.start();
            tight[i].tighten_empty_leaves(d, n);
            bt.stop();
            tight_ms[i] = bt.elapsed_ms();
        }

        std::vector<Row> rows;

        for (const auto& wl : workloads) {
            const std::string& wl_label = wl.first;
            const std::string& wl_path = wl.second;
            std::vector<int64_t> q = load_binary_keys(wl_path);
            std::vector<size_t> expected(q.size());
            for (size_t i = 0; i < q.size(); ++i) expected[i] = binary_search_std(d, n, q[i]);
            std::cout << "  workload " << wl_label << " (" << q.size() << " queries)\n";

            auto add = [&](const std::string& method, const std::string& param, size_t bytes,
                           double build_ms, auto&& fn) {
                Row r{};
                r.dataset = dataset_name; r.n = n; r.workload = wl_label;
                r.method = method; r.param = param; r.size_bytes = bytes; r.build_ms = build_ms;
                r.correct = all_correct(expected, q, fn);
                Timing t = time_lookups(q, runs, fn);
                r.mean_ns = t.mean; r.median_ns = t.median; r.stdev_ns = t.stdev; r.min_ns = t.min;
                r.model_ns = std::nan(""); r.mean_window = std::nan(""); r.max_window = -1;
                rows.push_back(r);
                return rows.size() - 1;
            };

            if (baselines) {
                add("binary_search", "-", 0, 0.0, [&](int64_t k) { return binary_search_std(d, n, k); });
                add("binary_search_branchless", "-", 0, 0.0,
                    [&](int64_t k) { return binary_search_branchless(d, n, k); });
                add("btree", "32",  b32.size_bytes(),  b32_ms,  [&](int64_t k) { return b32.lookup(k); });
                add("btree", "64",  b64.size_bytes(),  b64_ms,  [&](int64_t k) { return b64.lookup(k); });
                add("btree", "128", b128.size_bytes(), b128_ms, [&](int64_t k) { return b128.lookup(k); });
                add("btree", "256", b256.size_bytes(), b256_ms, [&](int64_t k) { return b256.lookup(k); });
                add("btree", "512", b512.size_bytes(), b512_ms, [&](int64_t k) { return b512.lookup(k); });
            }

            for (size_t i = 0; i < rmis.size(); ++i) {
                const RMIContainer& rmi = rmis[i];
                size_t idx = add("rmi", models[i].first, rmi.size_bytes(), rmi_load_ms[i],
                                 [&](int64_t k) { return rmi.lookup(d, k); });
                // Model-only cost: compute the window but do not search it.
                Timing mt = time_lookups(q, runs, [&](int64_t k) { return rmi.search_range(k).lower; });
                rows[idx].model_ns = mt.mean;
                rows[idx].mean_window = rmi.mean_window(q);
                rows[idx].max_window = rmi.max_leaf_window();

                // Same model with empty-leaf windows tightened (see RMIContainer::tighten_empty_leaves).
                if (rmi.num_empty_leaves() > 0) {
                    const RMIContainer& t = tight[i];
                    size_t tidx = add("rmi_tight", models[i].first, t.size_bytes(), rmi_load_ms[i] + tight_ms[i],
                                      [&](int64_t k) { return t.lookup(d, k); });
                    Timing tt = time_lookups(q, runs, [&](int64_t k) { return t.search_range(k).lower; });
                    rows[tidx].model_ns = tt.mean;
                    rows[tidx].mean_window = t.mean_window(q);
                    rows[tidx].max_window = t.max_leaf_window();
                }
            }
        }

        // ---- print table ----
        std::cout << "\n" << std::left << std::setw(9) << "workload" << std::setw(26) << "method"
                  << std::setw(9) << "param" << std::right << std::setw(12) << "size(KB)"
                  << std::setw(11) << "mean(ns)" << std::setw(10) << "+-sd" << std::setw(11)
                  << "model(ns)" << std::setw(12) << "avg window" << std::setw(9) << "correct" << "\n";
        std::cout << std::string(109, '-') << "\n";
        for (const auto& r : rows) {
            std::cout << std::left << std::setw(9) << r.workload << std::setw(26) << r.method
                      << std::setw(9) << r.param << std::right << std::fixed << std::setprecision(2)
                      << std::setw(12) << r.size_bytes / 1024.0 << std::setprecision(1)
                      << std::setw(11) << r.mean_ns << std::setw(10) << r.stdev_ns;
            if (std::isnan(r.model_ns)) std::cout << std::setw(11) << "-" << std::setw(12) << "-";
            else std::cout << std::setw(11) << r.model_ns << std::setw(12) << r.mean_window;
            std::cout << std::setw(9) << (r.correct ? "yes" : "NO") << "\n";
        }

        bool ok = std::all_of(rows.begin(), rows.end(), [](const Row& r) { return r.correct; });
        std::cout << (ok ? "All methods returned the exact lower_bound for every query.\n"
                         : "ERROR: at least one method returned a wrong position!\n");

        // ---- CSV (append; header if new) ----
        if (!csv_path.empty()) {
            bool exists = std::ifstream(csv_path).good();
            std::ofstream out(csv_path, std::ios::app);
            if (!exists) {
                out << "dataset,n,workload,method,param,size_bytes,build_ms,mean_ns,median_ns,"
                       "stdev_ns,min_ns,model_ns,mean_window,max_window,correct,runs\n";
            }
            out << std::setprecision(6);
            for (const auto& r : rows) {
                out << r.dataset << ',' << r.n << ',' << r.workload << ',' << r.method << ','
                    << r.param << ',' << r.size_bytes << ',' << r.build_ms << ',' << r.mean_ns
                    << ',' << r.median_ns << ',' << r.stdev_ns << ',' << r.min_ns << ',';
                if (std::isnan(r.model_ns)) out << ",,";
                else out << r.model_ns << ',' << r.mean_window << ',' << r.max_window;
                out << ',' << (r.correct ? 1 : 0) << ',' << runs << '\n';
            }
        }
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
