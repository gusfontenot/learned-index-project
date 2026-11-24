#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace learned_index {

/**
 * An internal node of the read-optimized static B-Tree.
 * Contains separator keys and child pointers/offsets.
 */
struct StaticBTreeNode {
    std::vector<int64_t> keys;
    std::vector<int64_t> child_pointers;

    size_t num_keys() const { return keys.size(); }
    size_t size_bytes() const {
        return keys.size() * sizeof(int64_t) + child_pointers.size() * sizeof(int64_t);
    }
};

/**
 * Read-optimized, static in-memory B-Tree index with 100% fill factor.
 *
 * Implements the B-Tree baseline described in Kraska et al. 2018 (Sections 2 & 3.7.1).
 * Traverses internal separator levels and performs a final local binary search
 * within the targeted logical data page of size PageSize.
 */
template <size_t PageSize = 128>
class StaticBTree {
public:
    StaticBTree() : data_(nullptr), n_(0), height_(0) {
        static_assert(PageSize >= 2, "PageSize must be at least 2");
    }

    /**
     * Build the B-Tree over a sorted array of keys.
     * The underlying data array is NOT copied; the index only stores separator keys
     * and pointers/offsets.
     */
    void build(const int64_t* data, size_t n) {
        if (!data || n == 0) {
            throw std::invalid_argument("Cannot build B-Tree on empty data");
        }

        data_ = data;
        n_ = n;
        levels_.clear();

        size_t num_pages = (n + PageSize - 1) / PageSize;

        // Level 0: Index leaf level containing separator keys for each logical data page
        std::vector<int64_t> page_first_keys(num_pages);
        std::vector<int64_t> page_offsets(num_pages);
        for (size_t i = 0; i < num_pages; ++i) {
            page_offsets[i] = static_cast<int64_t>(i * PageSize);
            page_first_keys[i] = data_[page_offsets[i]];
        }

        // Chunk Level 0 into nodes of size PageSize
        std::vector<StaticBTreeNode> level0_nodes;
        for (size_t i = 0; i < num_pages; i += PageSize) {
            size_t chunk_size = std::min(PageSize, num_pages - i);
            StaticBTreeNode node;
            node.keys.assign(page_first_keys.begin() + i, page_first_keys.begin() + i + chunk_size);
            node.child_pointers.assign(page_offsets.begin() + i, page_offsets.begin() + i + chunk_size);
            level0_nodes.push_back(std::move(node));
        }
        levels_.push_back(std::move(level0_nodes));

        // Build upper internal levels until 1 root node remains
        while (levels_.back().size() > 1) {
            const auto& prev_level = levels_.back();
            std::vector<StaticBTreeNode> next_level_nodes;

            for (size_t i = 0; i < prev_level.size(); i += PageSize) {
                size_t chunk_size = std::min(PageSize, prev_level.size() - i);
                StaticBTreeNode node;
                node.keys.reserve(chunk_size);
                node.child_pointers.reserve(chunk_size);

                for (size_t j = 0; j < chunk_size; ++j) {
                    node.keys.push_back(prev_level[i + j].keys[0]);
                    node.child_pointers.push_back(static_cast<int64_t>(i + j));
                }
                next_level_nodes.push_back(std::move(node));
            }
            levels_.push_back(std::move(next_level_nodes));
        }

        height_ = levels_.size();
    }

    /**
     * Search for target key.
     * Returns the lower_bound position in [0, n).
     */
    inline size_t lookup(int64_t key) const {
        size_t curr_node_idx = 0;

        // Traverse down from root to level 1
        for (int lvl = static_cast<int>(height_) - 1; lvl > 0; --lvl) {
            const auto& node = levels_[lvl][curr_node_idx];
            const auto& keys = node.keys;
            auto it = std::lower_bound(keys.begin(), keys.end(), key);
            size_t idx = static_cast<size_t>(it - keys.begin());
            if (idx == keys.size() || (idx > 0 && keys[idx] > key)) {
                idx = (idx > 0) ? idx - 1 : 0;
            }
            curr_node_idx = static_cast<size_t>(node.child_pointers[idx]);
        }

        // Level 0: find logical data page
        const auto& leaf_node = levels_[0][curr_node_idx];
        const auto& leaf_keys = leaf_node.keys;
        auto it = std::lower_bound(leaf_keys.begin(), leaf_keys.end(), key);
        size_t p_idx = static_cast<size_t>(it - leaf_keys.begin());
        if (p_idx == leaf_keys.size() || (p_idx > 0 && leaf_keys[p_idx] > key)) {
            p_idx = (p_idx > 0) ? p_idx - 1 : 0;
        }

        size_t data_page_start = static_cast<size_t>(leaf_node.child_pointers[p_idx]);
        size_t data_page_end = std::min(n_, data_page_start + PageSize);

        // Final local binary search inside the target data page
        const int64_t* base = data_ + data_page_start;
        const int64_t* page_end = data_ + data_page_end;
        auto match_it = std::lower_bound(base, page_end, key);
        return static_cast<size_t>(match_it - data_);
    }

    /**
     * Returns total index memory in bytes (excluding the shared data array).
     */
    size_t size_bytes() const {
        size_t total = 0;
        for (const auto& lvl : levels_) {
            for (const auto& node : lvl) {
                total += node.size_bytes();
            }
        }
        return total;
    }

    double size_mb() const {
        return static_cast<double>(size_bytes()) / (1024.0 * 1024.0);
    }

    size_t height() const { return height_; }
    size_t page_size() const { return PageSize; }

private:
    const int64_t* data_;
    size_t n_;
    std::vector<std::vector<StaticBTreeNode>> levels_;
    size_t height_;
};

} // namespace learned_index
