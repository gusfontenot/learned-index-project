C++ RMI Integration & Analysis

**COP 5725 - Learned Index Project**  
*Role: C++ Integration & Analysis (Hubert Pilichowski)*

> **Status: implemented.** The container is in `cpp/include/rmi.hpp`. It follows the structure below, plus input validation, overflow-safe clamping and expansion of the search for missing keys. Tests, the experiment harness and the instructions for reproducing everything are in [experiments.md](experiments.md). Results are in [results.md](results.md).

---

## 1. Overview & Objective

Your milestone is to implement the **in-memory C++ RMI lookup container**, integrate it with the existing benchmarking harness, execute the experimental evaluation, and compile the final comparison results (reproducing Figure 4 of Kraska et al. 2018).

All upstream dependencies are complete:
- **Gus's Pipeline**: Python RMI training and JSON export (`models/rmi_parameters.json`).
- **Jacob's Pipeline**: Generated datasets in `data/`, C++ dataset loader (`dataset_loader.hpp`), high-resolution timer (`timer.hpp`), C++ baseline indexes (`binary_search.hpp`, `static_btree.hpp`), and automated MSVC build script (`build_cpp.bat`).
- **JSON Header**: `nlohmann/json.hpp` is provided directly in `cpp/include/nlohmann/json.hpp` for seamless JSON parsing in C++.

---

## 2. RMI Lookup Algorithm & Math Specification

The C++ RMI container takes an integer key and returns its position in the sorted dataset using the two-stage model hierarchy:

### Step 1: Stage 1 Routing Model
Compute the floating-point position prediction using Stage 1:
$$\text{pred}_1 = \text{stage1.slope} \times \text{key} + \text{stage1.intercept}$$

Compute the target leaf model index by scaling to the number of leaf models $M_2$:
$$\text{model\_index} = \text{static\_cast<int>}\left(\text{pred}_1 \times \frac{M_2}{N}\right)$$
*Note:* C++ integer casting naturally truncates toward zero. Clamp to $[0, M_2 - 1]$:
```cpp
model_index = std::max(0, std::min(model_index, static_cast<int>(num_leaf_models - 1)));
```

### Step 2: Stage 2 Leaf Position Prediction
Evaluate the selected leaf model:
$$\text{pred}_2 = \text{leaf.slope} \times \text{key} + \text{leaf.intercept}$$

Round down using `std::floor` and clamp to $[0, N - 1]$:
```cpp
int64_t pos = static_cast<int64_t>(std::floor(pred_2));
pos = std::max<int64_t>(0, std::min<int64_t>(pos, num_keys - 1));
```

### Step 3: Search Range Bounding
Using the leaf model's recorded error bounds $[\min\_error, \max\_error]$:
$$\text{lower} = \max(0, \text{pos} + \min\_error)$$
$$\text{upper} = \min(N - 1, \text{pos} + \max\_error)$$

*Fallback for empty leaves:* If `leaf.is_empty` is true (the leaf received no training keys), fall back to searching the entire dataset: $[0, N - 1]$.

### Step 4: Bounded Correction Search
Execute a localized binary search (`std::lower_bound`) strictly within $[lower, upper]$:
```cpp
const int64_t* it = std::lower_bound(data + lower, data + upper + 1, key);
size_t match_idx = static_cast<size_t>(it - data);
```

---

## 3. Recommended C++ Container Structure (`cpp/include/rmi.hpp`)

Hubert can implement this structure in `cpp/include/rmi.hpp`:

```cpp
#pragma once

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>

#include "nlohmann/json.hpp"

namespace learned_index {

struct LeafModel {
    double slope = 0.0;
    double intercept = 0.0;
    bool is_empty = false;
    int64_t min_error = 0;
    int64_t max_error = 0;
};

class RMIContainer {
public:
    int64_t num_keys = 0;
    int64_t num_leaf_models = 0;
    double stage1_slope = 0.0;
    double stage1_intercept = 0.0;
    std::vector<LeafModel> leaf_models;

    void load_json(const std::string& json_path) {
        std::ifstream f(json_path);
        if (!f.is_open()) throw std::runtime_error("Cannot open RMI JSON: " + json_path);

        nlohmann::json j;
        f >> j;

        num_keys = j["num_keys"].get<int64_t>();
        num_leaf_models = j["num_leaf_models"].get<int64_t>();
        stage1_slope = j["stage1"]["slope"].get<double>();
        stage1_intercept = j["stage1"]["intercept"].get<double>();

        leaf_models.resize(num_leaf_models);
        for (const auto& item : j["leaf_models"]) {
            size_t idx = item["model_index"].get<size_t>();
            leaf_models[idx].slope = item["slope"].get<double>();
            leaf_models[idx].intercept = item["intercept"].get<double>();
            leaf_models[idx].is_empty = item["is_empty"].get<bool>();
            if (!leaf_models[idx].is_empty) {
                leaf_models[idx].min_error = item["min_error"].get<int64_t>();
                leaf_models[idx].max_error = item["max_error"].get<int64_t>();
            }
        }
    }

    inline size_t lookup(const int64_t* data, int64_t key) const {
        // Stage 1: Route
        double pred1 = stage1_slope * static_cast<double>(key) + stage1_intercept;
        int leaf_idx = static_cast<int>(pred1 * static_cast<double>(num_leaf_models) / static_cast<double>(num_keys));
        leaf_idx = std::max(0, std::min(leaf_idx, static_cast<int>(num_leaf_models - 1)));

        const auto& leaf = leaf_models[leaf_idx];

        // Empty leaf fallback
        if (leaf.is_empty) {
            const int64_t* it = std::lower_bound(data, data + num_keys, key);
            return static_cast<size_t>(it - data);
        }

        // Stage 2: Predict
        double pred2 = leaf.slope * static_cast<double>(key) + leaf.intercept;
        int64_t pos = static_cast<int64_t>(std::floor(pred2));
        pos = std::max<int64_t>(0, std::min<int64_t>(pos, num_keys - 1));

        // Error bounding
        int64_t lower = std::max<int64_t>(0, pos + leaf.min_error);
        int64_t upper = std::min<int64_t>(num_keys - 1, pos + leaf.max_error);

        // Local binary search
        const int64_t* it = std::lower_bound(data + lower, data + upper + 1, key);
        return static_cast<size_t>(it - data);
    }

    size_t size_bytes() const {
        // Stage 1: 16 bytes (slope + intercept)
        // Each leaf: slope (8) + intercept (8) + min_err (8) + max_err (8) + is_empty (1) ~ 33 bytes
        return sizeof(double) * 2 + num_leaf_models * (sizeof(double) * 2 + sizeof(int64_t) * 2 + sizeof(bool));
    }

    double size_mb() const {
        return static_cast<double>(size_bytes()) / (1024.0 * 1024.0);
    }
};

} // namespace learned_index
```

---

## 4. Verification Check

Before running large-scale benchmarks, verify the C++ container against the reference values in `tests/reference_predictions.json` using the 6-key dataset:
* Dataset: `[10, 20, 33, 55, 77, 100]`
* Model file: `models/rmi_parameters.json`
* Confirm that C++ calculates the exact same leaf assignments, integer position predictions, and search ranges as Python.

---

## 5. Integrating with the Benchmark Harness

To add RMI to `cpp/src/benchmark_baselines.cpp`:

```cpp
#include "rmi.hpp"

// Inside main() after loading dataset and queries:
RMIContainer rmi;
rmi.load_json("models/rmi_lognormal_100k_m100.json");

results.push_back(run_benchmark(
    "Learned Index (RMI 100)", 0, rmi.size_mb(), ref_latency, queries, runs,
    [&](int64_t k) { return rmi.lookup(data_ptr, k); }
));
```

Compile using:
```cmd
build_cpp.bat
```

---

## 6. Experiments for Final Project Report

To reproduce the analysis from Figure 4 of Kraska et al. 2018:

### Experiment 1: Effect of Leaf Model Count ($M_2$)
Train RMI with different second-stage model counts ($M_2 \in [10, 50, 100, 500, 1000]$):
```bash
# Example Python command to export any model configuration:
python -c "
from datasets.io_utils import read_binary_keys
from training.train_rmi import RMI
from training.export_rmi import export_rmi

keys = read_binary_keys('data/lognormal_100k.bin')
for m in [10, 50, 100, 500, 1000]:
    rmi = RMI(num_leaf_models=m)
    rmi.train(keys)
    export_rmi(rmi, f'models/rmi_lognormal_100k_m{m}.json')
"
```
Measure:
1. Lookup latency (ns).
2. Model evaluation time vs. local binary search time.
3. Index size (MB).

### Experiment 2: Effect of Key Distribution
Compare the 3 generated datasets at 100k and 1M scale:
1. **Synthetic Log-Normal** (`data/lognormal_1m.bin`): Non-linear CDF.
2. **OpenStreetMap Longitude** (`data/osm_1m.bin`): Clustered real-world geospatial data.
3. **Uniform** (`data/uniform_1m.bin`): Perfectly linear control.

### Experiment 3: Correctness on Missing Keys
Run queries using `data/queries_*_misses.bin` to prove 100% lookup correctness on keys absent from the dataset.
