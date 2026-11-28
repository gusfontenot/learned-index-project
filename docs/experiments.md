# C++ RMI Container and Configuration Experiments

**COP 5725 - Learned Index Project**
*C++ Integration & Analysis (Hubert Pilichowski)*

This covers the C++ RMI lookup container, how it is tested against the Python pipeline, and how to reproduce the experiments. The compiled numbers are in [`results/summary.md`](../results/summary.md) and the discussion is in [`docs/results.md`](results.md).

## Files

| File | Purpose |
|---|---|
| `cpp/include/rmi.hpp` | `RMIContainer`: loads the exported JSON, does model-guided lookup + bounded local search |
| `cpp/src/test_rmi.cpp` | C++ correctness tests (reference fixture, edge cases, whole-dataset checks, `--dump` for Python cross-checks) |
| `cpp/src/benchmark_rmi.cpp` | Experiment harness: RMI vs. B-Tree (pages 32–512) vs. binary search, CSV output |
| `cpp/src/benchmark_baselines.cpp` | Jacob's baseline harness; now accepts `--rmi model.json` to add an RMI row |
| `tests/test_cpp_rmi.py` | Builds the C++ tests and checks C++ == Python on routing, predictions, windows and lookups |
| `experiments/run_experiments.py` | Trains/exports RMIs for every dataset and M, runs the harness, writes `results/raw.csv` |
| `experiments/analyze_results.py` | Turns `results/raw.csv` into `results/summary.md` and figures |
| `Makefile` / `build_cpp.bat` | Build on macOS/Linux / Windows (MSVC) |

## Lookup algorithm (`RMIContainer::lookup`)

`lookup(data, key)` returns `lower_bound(key)`: the index of the first key `>= key`, or `N`. That is the same contract as `binary_search_std` and `StaticBTree::lookup`, so every method can be checked against the others.

1. **Route.** `leaf = trunc(stage1(key) * M / N)`, clamped to `[0, M-1]`. The clamp is done in floating point *before* the integer cast, so extreme keys can't overflow the cast.
2. **Predict.** `pos = floor(leaf(key))`, clamped to `[0, N-1]`.
3. **Window.** `[max(0, pos + min_error), min(N-1, pos + max_error)]`. Empty leaves are stored with bounds `[-N, N]`, which gives the full-dataset window that the export spec asks for, with no extra branch.
4. **Bounded search.** `std::lower_bound` inside the window.
5. **Expansion for misses.** The error bounds only cover keys that were in the training set. A key that is absent can have its true `lower_bound` one slot outside the window. The result is accepted only if it can be proven correct: `data[lower-1] < key` and either the result is inside the window or `data[upper+1] >= key`. Otherwise we gallop (exponential search) outward from the window edge, then binary search the bracket. For keys that are present this check never fails, so hits pay only one extra comparison.

The arithmetic matches `training/train_rmi.py` operation for operation. **Build with `-ffp-contract=off`** (the Makefile does this). Without that flag, clang/gcc may fuse `a*b+c` into an FMA instruction. That changes the last bit of a prediction, and C++ routing would then disagree with Python near leaf boundaries.

### Optional: tightening empty leaves (`tighten_empty_leaves`)

Least squares on sorted data always produces a stage-1 slope `>= 0`, so routing is monotone in the key. That means any key routed to an empty leaf `i` sorts after every dataset key routed to leaves `< i` and before every key routed to leaves `> i`. Its `lower_bound` is exactly `p_i = #keys routed to leaves < i`. `tighten_empty_leaves(data, n)` computes all `p_i` in one O(N) pass and replaces each empty leaf with a constant model predicting `p_i` with zero error. Only miss queries can land in empty leaves, so only misses benefit. This step is **not** part of the export spec, so it is opt-in and is benchmarked as a separate method (`rmi_tight`). The plain `rmi` rows follow the spec exactly.

### Index size accounting

`size_bytes() = 16 + 32 * M`: the stage-1 slope and intercept, plus a slope, intercept, `min_error` and `max_error` (8 bytes each) per leaf. The B-Tree counts its separator keys and child offsets. Neither method counts the key array, which all methods share.

## Correctness verification

```bash
make test                                          # 87 C++ checks
python -m unittest discover -s tests -v            # 46 Python tests incl. C++ cross-checks
./build/test_rmi --data data/osm_1m.bin --model <exported.json> \
    --queries data/queries_osm_1m_hits.bin --queries data/queries_osm_1m_misses.bin
```

The checks cover:

- **Reference fixture.** `models/rmi_parameters.json` reproduces every leaf index, integer prediction and search range in `tests/reference_predictions.json`.
- **Python equivalence.** `tests/test_cpp_rmi.py` trains models in Python (log-normal with M = 1, 10, 1000 and 20000; OSM; negative keys with duplicates), runs `test_rmi --dump`, and requires C++ and Python to agree exactly on leaf, prediction and window for 4,004 queries per model.
- **Expansion.** Models whose windows are deliberately wrong (a constant predictor, an inverted predictor) must still return the exact `lower_bound` for every key, every key ±1, `INT64_MIN` and `INT64_MAX`.
- **Empty leaves and clamping.** Covers routing into empty leaves, routing and prediction clamping, tightening, refusing to tighten when the slope is negative, and rejecting malformed model files.
- **Whole datasets.** Every trained key must fall inside its window, and every dataset key and query must equal `std::lower_bound`.
- **Inside the experiments.** The harness checks every method's answer to every query before timing it. The `correct` column in `raw.csv` is 1 only if all 100,000 answers were exact.

## Reproducing the experiments

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# datasets (Jacob's generators): 3 distributions x 3 sizes, 100k hit + 100k miss queries each
python -m datasets.generate_synthetic --sizes 100k 1m 10m
python -m datasets.process_osm --sizes 100k 1m 10m

make                                               # build/benchmark_rmi, build/test_rmi, ...
python -m experiments.run_experiments --runs 10    # results/raw.csv, training.csv, system.json
python -m experiments.analyze_results              # results/summary.md + figures
```

`run_experiments.py` accepts `--distributions`, `--sizes`, `--leaves` (default `10 100 1000 10000 50000 100000`) and `--runs`. To benchmark a single configuration by hand:

```bash
./build/benchmark_rmi --data data/lognormal_10m.bin --dataset-name lognormal_10m \
    --queries hits=data/queries_lognormal_10m_hits.bin \
    --queries misses=data/queries_lognormal_10m_misses.bin \
    --model 50000=path/to/model.json --runs 10
```

### Methodology

- Each method gets one untimed warm-up pass over the workload, then `--runs` timed passes over all 100,000 queries in random order. We report the mean per-query latency and the standard deviation across passes.
- **Model (ns)** times only the RMI's two model evaluations plus the window computation, with no search. The rest of the lookup time is the local search.
- **Avg window** is the mean number of slots in the RMI's search window for that workload. The local search costs about `log2(window)` probes.
- The B-Tree is Jacob's `StaticBTree` with page sizes 32–512. Page 128 is the reference, as in the paper.
- RMI training time comes from the Python pipeline and is listed separately. It is not comparable to the C++ B-Tree build time.
- All runs were on one machine, one thread, with nothing else running (see `results/system.json`).
