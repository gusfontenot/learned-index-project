# Dataset and Workload Specification

**COP 5725 - Learned Index Project**  
*Role: Data & Baselines (Jacob Copham)*

---

## 1. Overview

This document specifies the dataset generation, binary storage format, and query workloads created for benchmarking the 2-stage Recursive Model Index (RMI), B-Tree, and Binary Search baselines.

---

## 2. Binary Storage Format

Datasets and query workloads are stored as contiguous arrays of **64-bit signed integers (`int64_t`)** with an 8-byte length prefix:

| Offset (Bytes) | Type | Field | Description |
| :--- | :--- | :--- | :--- |
| `0 .. 7` | `int64_t` | `N` | Total number of keys in the file |
| `8 .. 8 + 8*N - 1` | `int64_t[N]` | `keys` | Contiguous array of 64-bit integer keys |

### Reading in C++:
```cpp
#include <fstream>
#include <vector>
#include <cstdint>
#include <string>
#include <stdexcept>

std::vector<int64_t> load_keys_binary(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open binary dataset: " + path);
    int64_t count = 0;
    file.read(reinterpret_cast<char*>(&count), sizeof(int64_t));
    std::vector<int64_t> keys(count);
    file.read(reinterpret_cast<char*>(keys.data()), count * sizeof(int64_t));
    return keys;
}
```

### Reading in Python:
```python
from datasets.io_utils import read_binary_keys

keys = read_binary_keys("data/lognormal_100k.bin", has_header=True)
```

---

## 3. Generated Datasets

The following datasets have been generated and saved to the `data/` directory across three scale tiers: **10k**, **100k**, and **1M** keys.

| Dataset Key | File Name | Size (Keys) | Description |
| :--- | :--- | :--- | :--- |
| **Log-Normal** | `data/lognormal_10k.bin` | 10,000 | Non-linear, heavy-tailed distribution ($\mu=0, \sigma=2$) scaled to integers up to $10^9$. |
| | `data/lognormal_100k.bin` | 100,000 | Matches the distribution used in Kraska et al. 2018 (Figure 4). |
| | `data/lognormal_1m.bin` | 1,000,000 | Demonstrates scalability and error bound tightening with leaf models. |
| **OpenStreetMap (OSM)** | `data/osm_10k.bin` | 10,000 | Real-world geospatial longitude distribution. |
| | `data/osm_100k.bin` | 100,000 | Multi-cluster density centered at major population centers with $10^7$ coordinate scale factor. |
| | `data/osm_1m.bin` | 1,000,000 | Relatively linear CDF with localized clustering. |
| **Uniform (Control)** | `data/uniform_10k.bin` | 10,000 | Uniform random integers sampled across $[0, 10^9]$. |
| | `data/uniform_100k.bin` | 100,000 | Serves as the control baseline where linear regression models achieve near-zero prediction error. |
| | `data/uniform_1m.bin` | 1,000,000 | |

---

## 4. Query Workloads

For every dataset, two dedicated query trace files are provided in `data/` to test both positive and negative lookup paths:

1. **Hit Queries (`queries_<dataset>_<size>_hits.bin`):**
   * Keys sampled uniformly at random with replacement from the indexed dataset.
   * Tests average in-distribution point lookup latency.
2. **Miss Queries (`queries_<dataset>_<size>_misses.bin`):**
   * Keys guaranteed **absent** from the indexed dataset.
   * Tests boundary adjustment, fallback behavior, and lookup correctness for absent keys.

---

## 5. CLI Usage

To regenerate or customize datasets:

```bash
# Generate synthetic log-normal and uniform datasets
python -m datasets.generate_synthetic --distributions lognormal uniform --sizes 10k 100k 1m --queries 100000

# Process or generate OpenStreetMap datasets
python -m datasets.process_osm --sizes 10k 100k 1m --queries 100000

# Process a custom CSV containing OSM coordinates
python -m datasets.process_osm --csv /path/to/osm_coordinates.csv --sizes 100k 1m
```
