#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace learned_index {

/**
 * Standard binary search using std::lower_bound.
 * Returns the index of the first element in [0, n) that is >= key.
 * If all elements are < key, returns n.
 */
inline size_t binary_search_std(const int64_t* data, size_t n, int64_t key) {
    const int64_t* it = std::lower_bound(data, data + n, key);
    return static_cast<size_t>(it - data);
}

/**
 * Branchless binary search over contiguous sorted array.
 * Eliminates branch mispredictions during traversal.
 */
inline size_t binary_search_branchless(const int64_t* data, size_t n, int64_t key) {
    const int64_t* base = data;
    size_t len = n;
    while (len > 1) {
        size_t half = len / 2;
        base = (base[half] < key) ? base + half : base;
        len -= half;
    }
    return static_cast<size_t>((base < data + n && *base < key ? base + 1 : base) - data);
}

} // namespace learned_index
