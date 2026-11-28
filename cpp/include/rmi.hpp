#pragma once

/**
 * Two-stage Recursive Model Index (RMI) lookup container.
 *
 * Loads the model parameters exported by training/export_rmi.py (format_version 1)
 * and answers lower_bound queries over the same sorted int64 key array that the
 * model was trained on.
 *
 * Lookup = model-guided prediction + bounded local search:
 *   1. Stage 1 linear model predicts a position, which is scaled to a leaf index
 *      (truncate toward zero, clamp to [0, M-1]).
 *   2. The selected leaf linear model predicts a position (floor, clamp to [0, N-1]).
 *   3. The leaf's recorded error bounds give an inclusive window [lower, upper]
 *      that is guaranteed to contain every *trained* key routed to that leaf.
 *   4. Binary search inside the window.
 *   5. If the window cannot be proven to contain the lower_bound (this happens for
 *      keys absent from the dataset, which the error bounds say nothing about),
 *      the search is expanded exponentially past the window edge. This keeps
 *      lookups 100% correct for misses while costing nothing on the common path.
 *
 * The prediction arithmetic intentionally mirrors training/train_rmi.py exactly so
 * that C++ and Python agree on leaf assignment, integer prediction and window
 * (verified against tests/reference_predictions.json by cpp/src/test_rmi.cpp).
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"

namespace learned_index {

/**
 * Compact leaf model: 32 bytes. Empty leaves (no training keys) are encoded
 * with error bounds that span the whole dataset, which reproduces the
 * "empty_leaf: full_dataset_search" rule without a branch in the hot path.
 */
struct RMILeaf {
    double slope = 0.0;
    double intercept = 0.0;
    int64_t min_error = 0;
    int64_t max_error = 0;
};

struct SearchRange {
    size_t leaf_index;
    int64_t prediction;
    size_t lower;  // inclusive
    size_t upper;  // inclusive
};

class RMIContainer {
public:
    RMIContainer() = default;

    // ------------------------------------------------------------------ loading

    void load_json(const std::string& json_path) {
        std::ifstream f(json_path);
        if (!f.is_open()) {
            throw std::runtime_error("Cannot open RMI JSON: " + json_path);
        }
        nlohmann::json j;
        f >> j;
        load(j);
    }

    void load(const nlohmann::json& j) {
        if (j.at("format_version").get<int>() != 1) {
            throw std::runtime_error("Unsupported RMI export format_version");
        }

        const nlohmann::json expected_rules = {
            {"routing", "truncate_toward_zero_then_clamp"},
            {"leaf_prediction", "floor_then_clamp"},
            {"search_bounds", "inclusive"},
            {"empty_leaf", "full_dataset_search"},
        };
        if (j.at("prediction_rules") != expected_rules) {
            throw std::runtime_error("Unsupported RMI prediction_rules");
        }

        const int64_t n = j.at("num_keys").get<int64_t>();
        const int64_t m = j.at("num_leaf_models").get<int64_t>();
        if (n <= 0) throw std::runtime_error("Invalid num_keys in RMI JSON");
        if (m <= 0) throw std::runtime_error("Invalid num_leaf_models in RMI JSON");

        const auto& leaves_json = j.at("leaf_models");
        if (static_cast<int64_t>(leaves_json.size()) != m) {
            throw std::runtime_error("leaf_models length does not match num_leaf_models");
        }

        num_keys_ = n;
        num_leaves_ = m;
        stage1_slope_ = j.at("stage1").at("slope").get<double>();
        stage1_intercept_ = j.at("stage1").at("intercept").get<double>();
        check_finite(stage1_slope_, stage1_intercept_);

        leaves_.assign(static_cast<size_t>(m), RMILeaf{});
        num_empty_leaves_ = 0;
        for (size_t i = 0; i < leaves_json.size(); ++i) {
            const auto& item = leaves_json[i];
            if (item.at("model_index").get<size_t>() != i) {
                throw std::runtime_error("leaf_models are not in model_index order");
            }
            RMILeaf& leaf = leaves_[i];
            leaf.slope = item.at("slope").get<double>();
            leaf.intercept = item.at("intercept").get<double>();
            check_finite(leaf.slope, leaf.intercept);

            if (item.at("is_empty").get<bool>()) {
                if (!item.at("min_error").is_null() || !item.at("max_error").is_null()) {
                    throw std::runtime_error("Empty leaf must have null error bounds");
                }
                // Full-dataset window regardless of the (clamped) prediction.
                leaf.min_error = -n;
                leaf.max_error = n;
                ++num_empty_leaves_;
            } else {
                leaf.min_error = item.at("min_error").get<int64_t>();
                leaf.max_error = item.at("max_error").get<int64_t>();
                if (leaf.min_error > leaf.max_error) {
                    throw std::runtime_error("Leaf has min_error > max_error");
                }
            }
        }

        // Precompute the stage-1 -> leaf scaling (pred * M / N). Kept as the
        // same two-step expression as Python to get bit-identical routing.
        leaf_scale_m_ = static_cast<double>(m);
        leaf_scale_n_ = static_cast<double>(n);
    }

    /** Throws if the dataset does not match what the model was trained on. */
    void check_dataset(size_t n) const {
        if (static_cast<int64_t>(n) != num_keys_) {
            throw std::runtime_error(
                "Dataset size (" + std::to_string(n) + ") does not match RMI num_keys (" +
                std::to_string(num_keys_) + ")");
        }
    }

    /**
     * Optional optimisation (not part of the export spec, so search_range() no longer
     * matches Python for empty leaves after calling it).
     *
     * With a non-negative stage-1 slope, routing is monotone in the key, so every key
     * routed to an empty leaf i lies strictly between the dataset keys routed to
     * leaves < i and those routed to leaves > i. Its lower_bound is therefore exactly
     * p_i = #keys routed to leaves < i, and the full-dataset fallback window can be
     * replaced by the single slot p_i. This mainly helps miss queries, which are the
     * only queries that can land in an empty leaf.
     *
     * Returns the number of leaves tightened (0 if the slope is negative).
     */
    size_t tighten_empty_leaves(const int64_t* data, size_t n) {
        check_dataset(n);
        if (num_empty_leaves_ == 0 || !(stage1_slope_ >= 0.0)) return 0;

        std::vector<int64_t> count(static_cast<size_t>(num_leaves_) + 1, 0);
        for (size_t i = 0; i < n; ++i) ++count[route(data[i]) + 1];
        for (size_t i = 1; i < count.size(); ++i) count[i] += count[i - 1];  // prefix: keys in leaves < i

        size_t tightened = 0;
        for (size_t i = 0; i < leaves_.size(); ++i) {
            RMILeaf& leaf = leaves_[i];
            const bool is_empty = (leaf.min_error == -num_keys_ && leaf.max_error == num_keys_);
            if (!is_empty) continue;
            // Constant model predicting p_i (clamped to N-1 by predict()), zero error.
            // If p_i == N the window is [N-1, N-1] and lower_bound correctly yields N.
            leaf.slope = 0.0;
            leaf.intercept = static_cast<double>(count[i]);
            leaf.min_error = 0;
            leaf.max_error = 0;
            ++tightened;
        }
        num_empty_leaves_ -= static_cast<int64_t>(tightened);
        return tightened;
    }

    // ------------------------------------------------------------- prediction

    /** Stage 1: choose a leaf (truncate toward zero, then clamp). */
    inline size_t route(int64_t key) const {
        const double pred = stage1_slope_ * static_cast<double>(key) + stage1_intercept_;
        const double scaled = pred * leaf_scale_m_ / leaf_scale_n_;
        // Clamp in floating point first so the integer cast can never overflow.
        // Truncation toward zero means anything in (-1, 0) becomes leaf 0 too.
        if (!(scaled > 0.0)) return 0;  // also handles NaN
        const double max_leaf = static_cast<double>(num_leaves_ - 1);
        if (scaled >= max_leaf) return static_cast<size_t>(num_leaves_ - 1);
        return static_cast<size_t>(scaled);
    }

    /** Stage 2: integer position prediction (floor, then clamp to [0, N-1]). */
    inline int64_t predict(int64_t key, size_t leaf_index) const {
        const RMILeaf& leaf = leaves_[leaf_index];
        const double pred = std::floor(leaf.slope * static_cast<double>(key) + leaf.intercept);
        if (!(pred > 0.0)) return 0;
        const double max_pos = static_cast<double>(num_keys_ - 1);
        if (pred >= max_pos) return num_keys_ - 1;
        return static_cast<int64_t>(pred);
    }

    /** Inclusive search window predicted for a key. */
    inline SearchRange search_range(int64_t key) const {
        const size_t leaf_index = route(key);
        const int64_t pos = predict(key, leaf_index);
        const RMILeaf& leaf = leaves_[leaf_index];
        const int64_t lo = std::max<int64_t>(0, pos + leaf.min_error);
        const int64_t hi = std::min<int64_t>(num_keys_ - 1, pos + leaf.max_error);
        return SearchRange{leaf_index, pos, static_cast<size_t>(lo), static_cast<size_t>(hi)};
    }

    // ----------------------------------------------------------------- lookup

    /**
     * Returns lower_bound(key): the index of the first element >= key, or N if
     * every element is < key. Same contract as binary_search_std / StaticBTree.
     */
    inline size_t lookup(const int64_t* data, int64_t key) const {
        const SearchRange r = search_range(key);
        const size_t n = static_cast<size_t>(num_keys_);

        size_t idx = static_cast<size_t>(
            std::lower_bound(data + r.lower, data + r.upper + 1, key) - data);

        // Window is provably correct iff data[lower-1] < key (or lower == 0)
        // and (idx <= upper, or data[upper+1] >= key, or upper == N-1).
        if (idx == r.lower && r.lower > 0 && data[r.lower - 1] >= key) {
            idx = expand_left(data, r.lower, key);
        } else if (idx == r.upper + 1 && idx < n && data[idx] < key) {
            idx = expand_right(data, n, idx, key);
        }
        return idx;
    }

    /** Lookup without the expansion step: only valid for keys present in the data. */
    inline size_t lookup_bounded_only(const int64_t* data, int64_t key) const {
        const SearchRange r = search_range(key);
        return static_cast<size_t>(
            std::lower_bound(data + r.lower, data + r.upper + 1, key) - data);
    }

    /** True if key is present (exact-match lookup). */
    inline bool contains(const int64_t* data, int64_t key) const {
        const size_t idx = lookup(data, key);
        return idx < static_cast<size_t>(num_keys_) && data[idx] == key;
    }

    // ------------------------------------------------------------- accounting

    /**
     * Index size: stage-1 parameters (2 doubles) + every leaf's slope, intercept
     * and both error bounds. The data array itself is excluded, as for the B-Tree.
     */
    size_t size_bytes() const {
        return 2 * sizeof(double) + leaves_.size() * sizeof(RMILeaf);
    }

    double size_mb() const { return static_cast<double>(size_bytes()) / (1024.0 * 1024.0); }

    /** Mean window width (upper - lower + 1) over the given keys. */
    double mean_window(const std::vector<int64_t>& keys) const {
        if (keys.empty()) return 0.0;
        double total = 0.0;
        for (int64_t k : keys) {
            const SearchRange r = search_range(k);
            total += static_cast<double>(r.upper - r.lower + 1);
        }
        return total / static_cast<double>(keys.size());
    }

    /** Largest window any non-empty leaf can produce (max_error - min_error + 1). */
    int64_t max_leaf_window() const {
        int64_t w = 0;
        for (const auto& leaf : leaves_) {
            if (leaf.min_error == -num_keys_ && leaf.max_error == num_keys_) continue;
            w = std::max(w, leaf.max_error - leaf.min_error + 1);
        }
        return w;
    }

    int64_t num_keys() const { return num_keys_; }
    int64_t num_leaf_models() const { return num_leaves_; }
    int64_t num_empty_leaves() const { return num_empty_leaves_; }
    const std::vector<RMILeaf>& leaves() const { return leaves_; }
    double stage1_slope() const { return stage1_slope_; }
    double stage1_intercept() const { return stage1_intercept_; }

private:
    static void check_finite(double a, double b) {
        if (!std::isfinite(a) || !std::isfinite(b)) {
            throw std::runtime_error("RMI model parameters must be finite");
        }
    }

    // lower_bound for a key known to be <= data[hi] where hi is the window edge
    // (data[hi] >= key). Gallop left, then binary search the final bracket.
    static size_t expand_left(const int64_t* data, size_t hi, int64_t key) {
        size_t step = 1;
        size_t right = hi;  // data[right] >= key
        while (true) {
            if (step >= right) {
                return static_cast<size_t>(std::lower_bound(data, data + right, key) - data);
            }
            const size_t probe = right - step;
            if (data[probe] < key) {
                return static_cast<size_t>(
                    std::lower_bound(data + probe + 1, data + right, key) - data);
            }
            right = probe;
            step *= 2;
        }
    }

    // lower_bound for a key known to be > data[lo] (lo is just past the window).
    static size_t expand_right(const int64_t* data, size_t n, size_t lo, int64_t key) {
        size_t step = 1;
        size_t left = lo;  // data[left] < key
        while (true) {
            const size_t probe = left + step;
            if (probe >= n) {
                return static_cast<size_t>(std::lower_bound(data + left + 1, data + n, key) - data);
            }
            if (data[probe] >= key) {
                return static_cast<size_t>(
                    std::lower_bound(data + left + 1, data + probe + 1, key) - data);
            }
            left = probe;
            step *= 2;
        }
    }

    int64_t num_keys_ = 0;
    int64_t num_leaves_ = 0;
    int64_t num_empty_leaves_ = 0;
    double stage1_slope_ = 0.0;
    double stage1_intercept_ = 0.0;
    double leaf_scale_m_ = 1.0;
    double leaf_scale_n_ = 1.0;
    std::vector<RMILeaf> leaves_;
};

}  // namespace learned_index
