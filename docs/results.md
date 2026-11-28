# Final Results: Does the RMI Live Up to the Paper?

**COP 5725 - Learned Index Project**
*Analysis (Hubert Pilichowski)*

All numbers come from one run of `python -m experiments.run_experiments --runs 10` on an Apple M2 Pro (16 GB, Apple clang 17, `-O3`, one thread). The full tables are in [`results/summary.md`](../results/summary.md), the raw data is in `results/raw.csv`, and the setup is described in [experiments.md](experiments.md). Latency is the mean per-query time over 10 passes of 100,000 random queries.

**Correctness.** We ran 296 (dataset × workload × index) configurations. Every one returned the exact `lower_bound` for every query, including the workloads made entirely of missing keys.

## 1. Headline: reproducing Figure 4 (10M keys, hit queries)

Our scale is 10M keys, against 200M in the paper. At 10M the 80 MB key array no longer fits in cache, so this size is the closest match to the paper's setting.

| Dataset | B-Tree page 128 | Best B-Tree | Best binary search | RMI M=10,000 | RMI best |
|---|---|---|---|---|---|
| Log-normal | 232 ns, 1.20 MB | 179 ns (page 64, 2.42 MB) | 211 ns | **103 ns, 0.31 MB** (2.3× faster, 25% of size) | 71 ns, 3.05 MB (M=100k) |
| OSM longitude | 218 ns, 1.20 MB | 167 ns (page 32, 4.92 MB) | 231 ns | **104 ns, 0.31 MB** (2.1× faster, 25% of size) | 69 ns, 1.53 MB (M=50k) |
| Uniform | 243 ns, 1.20 MB | 226 ns (page 64, 2.42 MB) | 262 ns | **70 ns, 0.31 MB** (3.5× faster, 25% of size) | 56 ns, 1.53 MB (M=50k) |

**The paper's main claim reproduces at 10M keys.** With 10,000 second-stage models, the RMI is 2.1–3.5× faster than the reference B-Tree while using a quarter of its memory. It also beats the best B-Tree configuration of any size by 1.6–3.2×. The paper reports 1.5–3× speedups with much larger size savings. Our size savings are smaller for two reasons. Our B-Tree stores only one separator per page and is therefore small to begin with. Our leaves store 32 bytes each (two `double` model parameters plus two `int64` error bounds).

## 2. Effect of the number of second-stage models (M)

See `results/fig_latency_vs_leaves.png`.

- **The latency gain comes from shrinking the search window, not from cheaper models.** Evaluating both stages costs about 3 ns at every M (the "Model (ns)" column). The rest of the lookup is the local binary search, which costs about log₂(window) cache misses. On uniform 10M, going from M=10 to M=50,000 shrinks the mean window from 1,179 to 16 slots and the latency from 417 to 56 ns.
- **The RMI needs about M ≥ 1,000 (log-normal and OSM) or M ≥ 100 (uniform) to overtake the B-Tree.** With M=10 the windows hold hundreds of thousands of keys, and the RMI is 3–4× *slower* than a B-Tree.
- **Returns diminish past M ≈ 50,000** (fewer than ~200 keys per leaf). The window is already 10–30 slots, and a larger model array starts to cost its own cache misses. On OSM, M=100k (71 ns) is no faster than M=50k (69 ns).

## 3. Effect of the key distribution

- **Uniform** is nearly linear, so even a single linear stage predicts well. It gave the largest speedup (3.5–4.4×).
- **OSM** is clustered but locally smooth. With enough leaves each cluster is close to linear, and the windows shrink almost as fast as on uniform (32 slots at M=50k).
- **Log-normal is the hard case for a linear stage 1.** Linear routing sends about 45% of the leaves no keys at all, because most of the key range is a sparse tail. Meanwhile one leaf covering the dense head always holds tens of thousands of keys: on 10M keys the max leaf window stays at about 51,000 slots for every M ≥ 1,000. As a result the mean window for hits plateaus around 650 slots instead of falling to ~10. The paper addresses this with a neural-network top stage. Gus's pipeline (per the proposal) uses linear regression at both stages, and this is where the simplification shows. Even so, log-normal still achieves a 3.3× speedup at M=100k.

## 4. Effect of dataset size (cache effects)

See `results/fig_scaling.png`.

At 100k and 1M keys, the whole key array (0.8 / 8 MB) fits in the M2 Pro's caches, and the picture is very different:

- **At 100k and 1M keys, branchless binary search over the entire array (25–39 ns) beats the B-Tree and most RMI configurations.** Only on uniform and OSM at 1M with M ≥ 10k is the RMI clearly faster (32–42 ns).
- When the data fits in cache, a binary search's cost is dominated by branch mispredictions, not memory, and the branchless version removes those. Once the data leaves the cache (10M), every probe is a potential DRAM miss. The RMI wins there because it replaces about 23 dependent probes with a 3 ns calculation plus about 4–10 probes inside a small window.

**Takeaway: learned indexes pay off when the data is too big for the cache.** This agrees with the paper's argument, but at small scales a good binary search is a hard baseline to beat. The paper does not compare against a branchless binary search.

## 5. Missing keys

The proposal asked us to "expand the search when needed in order to handle things such as missing keys". The error bounds are computed only from keys in the training set, so for an absent key the window can end one slot before the true `lower_bound`. The C++ lookup checks the window edges and gallops outward when needed (see `rmi.hpp`). All 900,000 miss queries across the 9 datasets returned the exact position.

On the miss workload, the RMI still wins at 10M for OSM (61 vs 137 ns, B-Tree-128) and uniform (50–58 vs 308 ns). Log-normal is roughly a tie (88 vs 84 ns). That is because the miss generator samples uniformly over the key range, which for log-normal means almost every miss lands in the sparse tail where every index is fast.

**Empty-leaf tightening (our addition).** The export format says a key routed to an empty leaf must search the *whole dataset*. Because linear routing is monotone, we showed (and tested) that the answer for such a key is a single precomputable slot. The `rmi_tight` rows enable this. It changes nothing for hits, since trained keys never land in empty leaves. For misses at high M it removes the full-dataset fallbacks: OSM 1M at M=100k drops from 62 to 43 ns (mean window 193,913 → 13 slots), and OSM 10M at M=100k drops from 86 to 59 ns.

## 6. Construction time

| | 100k | 1M | 10M |
|---|---|---|---|
| B-Tree (C++) | < 0.1 ms | < 0.1 ms | ~0.7 ms |
| RMI (Python training, any M) | 0.1–0.9 s | 1.0–1.9 s | 9.8–11.9 s |

RMI training is about 1 µs per key. It is dominated by the per-key Python loop that routes keys and computes errors, and barely depends on M. The figures are not directly comparable, since this is Python against C++, but construction clearly is the RMI's cost. A static B-Tree samples one key per page, while the RMI must look at every key at least twice. This matches the paper's position that RMIs suit read-only data that is rebuilt rarely.

## 7. Caveats

- **Measurement noise is about ±10%.** `rmi` and `rmi_tight` are identical on hit workloads, yet their timings differ by up to 15% in a few rows (for example log-normal 10M at M=50k: 78 vs 92 ns). Differences smaller than that should not be read as real. The large effects above (2–4×) are far outside the noise.
- **The scale is 10M keys, not 200M.** Absolute latencies are lower than in the paper, but the relative trend from 1M to 10M (B-Tree latency roughly tripling while the RMI's grows much less) suggests the gap would widen further at 200M.
- **The OSM data is synthetic.** `datasets/process_osm.py` generated a multi-cluster longitude distribution because no raw OSM extract was supplied. Real OSM keys can be passed with `--csv`.
- **Our B-Tree is not a tuned implementation.** It is a straightforward static B-Tree (`std::vector` per node, `std::lower_bound` within nodes). A cache-aligned implementation such as STX or FAST would narrow the gap. The paper's B-Tree is likewise a standard one.

## 8. Summary

| Claim from the paper | Our result |
|---|---|
| RMI is faster than a B-Tree on integer keys | **Yes at 10M keys:** 2.1–3.5× faster than B-Tree-128 with M=10k. **Not at ≤1M keys**, where a branchless binary search wins. |
| RMI is much smaller than a B-Tree | **Partly:** 25% of the B-Tree's size at M=10k. The best-latency configurations are 1.3–2.5× larger than our compact B-Tree. |
| More second-stage models improve accuracy and latency | **Yes, up to about 50k models** (~200 keys per leaf), then it flattens. |
| Works across distributions | **Yes**, but log-normal shows the limit of a linear top stage. A better stage-1 model is the obvious next step. |
| Correct lookups with bounded search | **Yes**, 100% exact on all hit and miss workloads, given the expansion step for missing keys. |
