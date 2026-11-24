#pragma once

#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace learned_index {

/**
 * Loads a binary dataset or query workload stored in standard 64-bit integer format.
 *
 * File structure:
 *   Bytes 0..7: int64_t count N
 *   Bytes 8.. : int64_t keys[N]
 */
inline std::vector<int64_t> load_binary_keys(const std::string& filepath) {
    std::ifstream file(filepath, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Could not open binary file: " + filepath);
    }

    // Read 8-byte header
    int64_t count = 0;
    file.read(reinterpret_cast<char*>(&count), sizeof(int64_t));
    if (!file) {
        throw std::runtime_error("Failed to read header from: " + filepath);
    }

    if (count <= 0) {
        return {};
    }

    // Allocate contiguous buffer
    std::vector<int64_t> keys(static_cast<size_t>(count));
    file.read(reinterpret_cast<char*>(keys.data()), count * sizeof(int64_t));
    if (!file) {
        throw std::runtime_error("Failed to read expected key data from: " + filepath);
    }

    return keys;
}

} // namespace learned_index
