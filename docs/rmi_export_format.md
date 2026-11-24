
# RMI Training and Export Documentation

**COP 5725 - Learned Index Project**

## Overview

This document specifies the training, serialization, and C++ ingestion conventions for the two-stage Recursive Model Index (RMI).

For complete C++ implementation details, see [Hubert's C++ Integration Guide](hubert_cpp_guide.md).  
For dataset binary formats and query workloads, see [Dataset Specification](dataset_spec.md).

## Project Files

- `training/train_rmi.py` - Trains the two-stage RMI and calculates prediction error bounds.
- `training/export_rmi.py` - Exports trained model parameters to JSON and loads exported models.
- `models/rmi_parameters.json` - Reference exported model parameters for a 6-key toy dataset.
- `tests/test_rmi.py` - Unit tests for training, error bounds, and JSON export/load.
- `tests/test_large_datasets.py` - Scaling tests on large datasets with varying leaf model counts.
- `tests/reference_predictions.json` - Ground-truth predictions and search ranges for verifying C++ implementations.
- `cpp/include/nlohmann/json.hpp` - Single-header C++ JSON parser for loading model parameters.
- `cpp/include/static_btree.hpp` - C++ read-optimized B-Tree baseline.
- `cpp/include/binary_search.hpp` - C++ Binary search baselines.
- `cpp/src/benchmark_baselines.cpp` - C++ baseline benchmark harness.
- `build_cpp.bat` - Automated build script for compiling C++ benchmarks with MSVC.

## Training the RMI

The training code needs a sorted, nonempty, one dimensional array of integer keys. Duplicate keys are supported.

Currently, the supported integer range is from `-2^53` to `2^53`, inclusive. 

An example of training an RMI:

```python
import numpy as np
from training.train_rmi import RMI

keys = np.array([10, 20, 33, 55, 77, 100])

rmi = RMI(num_leaf_models=3)
rmi.train(keys)
```

The number of leaf models can be changed depending on the experiment.

To export the example model run this:

```bash
python -m training.export_rmi
```

This will produce `models/rmi_parameters.json`.

For larger datasets, the same training process can be used after loading the sorted integer keys into a NumPy array.

## Exported JSON Format

The exported JSON contains:

- `format_version` - Version of the export format, currently first version.
- `num_keys` - Number of keys used during training.
- `num_leaf_models` - Number of second stage models.
- `prediction_rules` - Rules for routing, rounding, and searching.
- `stage1` - Slope and intercept of the first stage model.
- `leaf_models` - Each second stage model's index, slope, intercept, error bounds, as well as empty leaf status.

The slope and intercept values are exported at full precision and should be loaded as `double` values in C++.

The JSON does not contain the dataset itself. The C++ implementation must use the same sorted keys that were used during training.

## C++ Integration

The C++ implementation needs to load the JSON parameters and reproduce the same routing and prediction calculations as Python.

### Stage 1: Routing

The first stage model predicts a position:

```text
prediction = stage1.slope * key + stage1.intercept
```

The leaf model index is calculated using:

```text
model_index = int(prediction * num_leaf_models / num_keys)
```

The conversion to an integer truncates toward zero. The result must be clamped between `0` and `num_leaf_models - 1`.

### Stage 2: Position Prediction

The selected leaf model predicts the position:

```text
prediction = leaf.slope * key + leaf.intercept
```

Round the prediction down using `floor()` and clamp the result between `0` and `num_keys - 1`.

### Error Bounds and Searching

The error bounds are calculated during training as:

```text
error = actual_position - predicted_position
```

Each leaf model stores its min and max observed errors.

The search interval is calculated using:

```text
lower = max(0, predicted_position + min_error)
upper = min(num_keys - 1, predicted_position + max_error)
```

Both endpoints are inclusive. The C++ implementation can then perform binary search within this range.

If a leaf model received no training keys, its error bounds are `null`. In this case, the implementation should fall back to searching the entire dataset.

For exact match lookups, the code should verify that the returned key matches the requested key. For duplicate keys, returning any matching position is acceptable unless the benchmark requires a specific occurrence.

These error bounds are calculated for the original read only dataset. They are not intended to support insertions or deletions without retraining.

### Verification

The `tests/reference_predictions.json` file contains the expected leaf assignments, integer position predictions, and search ranges for the six key example.

## Dataset and Benchmarking Integration (Jacob)

The training pipeline can be used with both synthetic integer datasets and OpenStreetMap derived integer keys.

The datasets have to be:

- Sorted in ascending order.
- Stored as integer keys.
- Within the supported integer range.
- Kept unchanged after the model has been trained.

The C++ implementation and the baseline indexes should use identical datasets and lookup workloads to keep the comparisons fair.

The main experiments should vary:

- Dataset size.
- Number of second stage models.
- Key distribution.

The primary evaluation metrics are lookup latency and index memory usage. Model construction time can also be measured.

For memory comparisons, the RMI index size should include the trained model parameters and error bounds. Dataset storage should be accounted for consistently across all indexing methods.

The current large dataset tests show that uniformly spaced integer keys produce very accurate predictions. Log normal keys result in larger search ranges, although increasing the number of leaf models reduced those ranges substantially.

## Testing

To run all Python tests from the project root:

```bash
python -m unittest discover -s tests -v
```

The current test suite contains 42 tests covering:

- Basic RMI training and routing.
- Prediction error bounds and leaf bounds calculation.
- Duplicate and unsorted keys validation.
- Empty leaf models and fallback search.
- JSON export and loading round-trips.
- Dataset binary I/O, validation, and precision safety limits.
- Synthetic Log-normal, Uniform, and OpenStreetMap coordinate generation.
- Query workload generation (hits and misses).
- Python Binary Search and Static B-Tree baselines.

All 42 tests pass cleanly.

These tests verify the Python training and export implementation. Final C++ lookup correctness and performance comparisons still need to be verified during integration.

