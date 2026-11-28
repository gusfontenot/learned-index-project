"""
Compiles the experiment output into report tables and plots.

Reads results/raw.csv, results/training.csv and results/system.json (written by
experiments/run_experiments.py) and writes:

  results/summary.md                    Markdown tables for the report
  results/fig_latency_vs_leaves.png     lookup latency vs. #second-stage models
  results/fig_size_vs_latency.png       index size vs. lookup latency (Figure 4 style)
  results/fig_scaling.png               latency vs. dataset size

Usage:
  python -m experiments.analyze_results [--results results]
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST_ORDER = ["lognormal", "osm", "uniform"]
DIST_LABEL = {"lognormal": "Log-normal", "osm": "OSM longitude", "uniform": "Uniform"}
REF = ("btree", "128")  # the paper's reference B-Tree page size


def size_of(name):
    s = name.rsplit("_", 1)[1]
    return int(float(s[:-1]) * (1_000 if s.endswith("k") else 1_000_000))


def load(results):
    rows = []
    with (results / "raw.csv").open() as f:
        for r in csv.DictReader(f):
            for k in ("n", "size_bytes", "runs"):
                r[k] = int(r[k])
            for k in ("build_ms", "mean_ns", "median_ns", "stdev_ns", "min_ns"):
                r[k] = float(r[k])
            for k in ("model_ns", "mean_window", "max_window"):
                r[k] = float(r[k]) if r[k] != "" else None
            r["correct"] = r["correct"] == "1"
            r["dist"] = r["dataset"].rsplit("_", 1)[0]
            rows.append(r)
    training = {}
    tpath = results / "training.csv"
    if tpath.exists():
        with tpath.open() as f:
            for r in csv.DictReader(f):
                training[(r["dataset"], r["leaves"])] = r
    system = {}
    spath = results / "system.json"
    if spath.exists():
        system = json.loads(spath.read_text())
    return rows, training, system


def fmt_size(b):
    if b == 0:
        return "0"
    if b < 1024 * 1024:
        return f"{b / 1024:.1f} KB"
    return f"{b / 1024 / 1024:.2f} MB"


def label(r):
    if r["method"] == "binary_search":
        return "Binary search"
    if r["method"] == "binary_search_branchless":
        return "Binary search (branchless)"
    if r["method"] == "btree":
        return f"B-Tree, page {r['param']}"
    if r["method"] == "rmi_tight":
        return f"RMI, {int(r['param']):,} models, tightened empty leaves"
    return f"RMI, {int(r['param']):,} models"


def method_rank(r):
    order = {"binary_search": 0, "binary_search_branchless": 1, "btree": 2, "rmi": 3, "rmi_tight": 3}
    return (order[r["method"]], int(r["param"]) if r["param"].isdigit() else 0, r["method"] == "rmi_tight")


def table_for(rows, dataset, workload):
    sel = [r for r in rows if r["dataset"] == dataset and r["workload"] == workload]
    if not sel:
        return None, None
    ref = next(r for r in sel if (r["method"], r["param"]) == REF)
    sel.sort(key=method_rank)
    lines = [
        "| Index | Size | Size vs B-Tree-128 | Lookup (ns) | ±sd | Speedup vs B-Tree-128 | Model (ns) | Avg window | Correct |",
        "|---|---:|---:|---:|---:|---:|---:|---:|:-:|",
    ]
    for r in sel:
        is_bs = r["method"].startswith("binary_search")
        sz = "–" if is_bs else fmt_size(r["size_bytes"])
        rel = ("–" if is_bs
               else f"{r['size_bytes'] / ref['size_bytes'] * 100:.1f}%")
        model = f"{r['model_ns']:.1f}" if r["model_ns"] is not None else "–"
        win = f"{r['mean_window']:.0f}" if r["mean_window"] is not None else "–"
        lines.append(
            f"| {label(r)} | {sz} | {rel} | {r['mean_ns']:.1f} | {r['stdev_ns']:.1f} | "
            f"{ref['mean_ns'] / r['mean_ns']:.2f}x | {model} | {win} | {'yes' if r['correct'] else '**NO**'} |"
        )
    return "\n".join(lines), sel


def best_rmi(rows, dataset, workload):
    rmis = [r for r in rows if r["dataset"] == dataset and r["workload"] == workload and r["method"] == "rmi"]
    return min(rmis, key=lambda r: r["mean_ns"]) if rmis else None


def make_plots(rows, results, largest):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plots")
        return []

    colors = {"lognormal": "#1f77b4", "osm": "#d62728", "uniform": "#2ca02c"}
    made = []
    dists = [d for d in DIST_ORDER if any(r["dist"] == d for r in rows)]

    # 1. Latency vs number of leaf models (largest size, hits)
    fig, axes = plt.subplots(1, len(dists), figsize=(5 * len(dists), 4), sharey=False)
    axes = axes if len(dists) > 1 else [axes]
    for ax, d in zip(axes, dists):
        name = f"{d}_{largest[d]}"
        sel = [r for r in rows if r["dataset"] == name and r["workload"] == "hits"]
        rmis = sorted([r for r in sel if r["method"] == "rmi"], key=lambda r: int(r["param"]))
        xs = [int(r["param"]) for r in rmis]
        ax.plot(xs, [r["mean_ns"] for r in rmis], "o-", color=colors[d], label="RMI lookup")
        ax.plot(xs, [r["model_ns"] for r in rmis], "s--", color=colors[d], alpha=0.5, label="RMI model only")
        for r in sel:
            if r["method"] == "btree" and r["param"] in ("128", "512"):
                ax.axhline(r["mean_ns"], color="gray", ls=":" if r["param"] == "128" else "-.",
                           label=f"B-Tree page {r['param']}")
            if r["method"] == "binary_search":
                ax.axhline(r["mean_ns"], color="black", ls="-", lw=0.8, label="Binary search")
            if r["method"] == "binary_search_branchless":
                ax.axhline(r["mean_ns"], color="purple", ls="--", lw=0.8, label="Branchless binary search")
        ax.set_xscale("log")
        ax.set_xlabel("second-stage models (M)")
        ax.set_ylabel("lookup latency (ns)")
        ax.set_title(f"{DIST_LABEL[d]} ({largest[d]} keys)")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    p = results / "fig_latency_vs_leaves.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    made.append(p)

    # 2. Size vs latency (Figure 4 style), largest size, hits
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for d in dists:
        name = f"{d}_{largest[d]}"
        sel = [r for r in rows if r["dataset"] == name and r["workload"] == "hits"]
        bt = sorted([r for r in sel if r["method"] == "btree"], key=lambda r: r["size_bytes"])
        rm = sorted([r for r in sel if r["method"] == "rmi"], key=lambda r: r["size_bytes"])
        ax.plot([r["size_bytes"] / 1024 for r in bt], [r["mean_ns"] for r in bt], "s:", color=colors[d],
                alpha=0.6, label=f"{DIST_LABEL[d]} B-Tree")
        ax.plot([r["size_bytes"] / 1024 for r in rm], [r["mean_ns"] for r in rm], "o-", color=colors[d],
                label=f"{DIST_LABEL[d]} RMI")
    ax.set_xscale("log")
    ax.set_xlabel("index size (KB, log scale)")
    ax.set_ylabel("lookup latency (ns)")
    ax.set_title("Index size vs. lookup latency (hit queries)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    p = results / "fig_size_vs_latency.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    made.append(p)

    # 3. Scaling with dataset size
    fig, axes = plt.subplots(1, len(dists), figsize=(5 * len(dists), 4))
    axes = axes if len(dists) > 1 else [axes]
    for ax, d in zip(axes, dists):
        names = sorted({r["dataset"] for r in rows if r["dist"] == d}, key=size_of)
        xs = [size_of(nm) for nm in names]
        def series(pred):
            out = []
            for nm in names:
                c = [r for r in rows if r["dataset"] == nm and r["workload"] == "hits" and pred(r)]
                out.append(min(r["mean_ns"] for r in c) if c else float("nan"))
            return out
        ax.plot(xs, series(lambda r: r["method"] == "binary_search"), "k^-", label="Binary search")
        ax.plot(xs, series(lambda r: r["method"] == "binary_search_branchless"), "v--", color="purple",
                label="Branchless binary search")
        ax.plot(xs, series(lambda r: (r["method"], r["param"]) == REF), "s:", color="gray", label="B-Tree page 128")
        ax.plot(xs, series(lambda r: r["method"] == "btree"), "s--", color="dimgray", label="Best B-Tree")
        ax.plot(xs, series(lambda r: r["method"] == "rmi"), "o-", color=colors[d], label="Best RMI")
        ax.set_xscale("log")
        ax.set_xlabel("dataset size (keys)")
        ax.set_ylabel("lookup latency (ns)")
        ax.set_title(DIST_LABEL[d])
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    p = results / "fig_scaling.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    made.append(p)
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    results = ROOT / args.results
    rows, training, system = load(results)

    datasets = sorted({r["dataset"] for r in rows},
                      key=lambda n: (DIST_ORDER.index(n.rsplit("_", 1)[0]), size_of(n)))
    largest = {}
    for nm in datasets:
        d = nm.rsplit("_", 1)[0]
        if d not in largest or size_of(nm) > size_of(f"{d}_{largest[d]}"):
            largest[d] = nm.rsplit("_", 1)[1]

    md = ["# Experiment Results: RMI vs. B-Tree vs. Binary Search", ""]
    md.append("_Generated by `python -m experiments.analyze_results` from `results/raw.csv`._")
    md.append("")
    if system:
        md.append("**Machine:** " + ", ".join(f"{k}: {v}" for k, v in system.items()))
        md.append("")
    runs = rows[0]["runs"] if rows else 0
    nq = "100,000"
    md.append(f"Each latency is the mean per-query time over {runs} timed passes of {nq} random queries "
              "(after one warm-up pass), ±sd across passes. Every answer of every method was checked "
              "against `std::lower_bound`. Index size excludes the key array itself for all methods. "
              "\"Model (ns)\" is the time to evaluate both RMI stages and compute the window without "
              "searching it; \"Avg window\" is the mean number of slots the RMI must search.")
    md.append("")
    all_ok = all(r["correct"] for r in rows)
    md.append(f"**Correctness:** {'all' if all_ok else 'NOT all'} {len(rows)} (dataset, workload, index) "
              f"configurations returned the exact lower_bound position for every query, including the "
              f"100% miss workloads.")
    md.append("")

    # Headline: Figure-4 style at the largest size
    md.append("## 1. Headline comparison (largest dataset size, hit queries)")
    md.append("")
    md.append("| Dataset | B-Tree-128 size | B-Tree-128 (ns) | Best B-Tree (ns) | Best RMI | RMI size | RMI (ns) | Speedup vs B-Tree-128 | Size vs B-Tree-128 |")
    md.append("|---|---:|---:|---:|---|---:|---:|---:|---:|")
    for d in DIST_ORDER:
        if d not in largest:
            continue
        name = f"{d}_{largest[d]}"
        sel = [r for r in rows if r["dataset"] == name and r["workload"] == "hits"]
        ref = next(r for r in sel if (r["method"], r["param"]) == REF)
        bbt = min((r for r in sel if r["method"] == "btree"), key=lambda r: r["mean_ns"])
        br = best_rmi(rows, name, "hits")
        if br is None:
            continue
        md.append(f"| {DIST_LABEL[d]} ({largest[d]}) | {fmt_size(ref['size_bytes'])} | {ref['mean_ns']:.1f} | "
                  f"{bbt['mean_ns']:.1f} (page {bbt['param']}) | M={int(br['param']):,} | {fmt_size(br['size_bytes'])} | "
                  f"{br['mean_ns']:.1f} | {ref['mean_ns'] / br['mean_ns']:.2f}x | "
                  f"{br['size_bytes'] / ref['size_bytes'] * 100:.1f}% |")
    md.append("")

    md.append("## 2. Full tables per dataset")
    md.append("")
    for name in datasets:
        d = name.rsplit("_", 1)[0]
        for wl in ("hits", "misses"):
            t, _ = table_for(rows, name, wl)
            if t is None:
                continue
            md.append(f"### {DIST_LABEL[d]}, {name.rsplit('_', 1)[1]} keys — {wl}")
            md.append("")
            md.append(t)
            md.append("")

    md.append("## 3. Construction time")
    md.append("")
    md.append("RMI training is the Python pipeline (`training/train_rmi.py`); B-Tree build is C++. "
              "Python training is not directly comparable to C++ build time, but shows how "
              "construction cost scales with M.")
    md.append("")
    md.append("| Dataset | B-Tree-128 build (ms, C++) | " +
              " | ".join(f"RMI M={m} train (s)" for m in sorted({int(k[1]) for k in training})) + " |")
    ms = sorted({int(k[1]) for k in training})
    md.append("|---|---:|" + "---:|" * len(ms))
    for name in datasets:
        ref = next((r for r in rows if r["dataset"] == name and (r["method"], r["param"]) == REF), None)
        cells = []
        for m in ms:
            t = training.get((name, str(m)))
            cells.append(f"{float(t['train_seconds']):.2f}" if t else "–")
        md.append(f"| {name} | {ref['build_ms']:.2f} | " + " | ".join(cells) + " |")
    md.append("")

    md.append("## 4. Error windows after training")
    md.append("")
    md.append("Mean and max `max_error - min_error + 1` over non-empty leaves, and empty-leaf count.")
    md.append("")
    md.append("| Dataset | M | Mean leaf window | Max leaf window | Empty leaves |")
    md.append("|---|---:|---:|---:|---:|")
    for name in datasets:
        for m in ms:
            t = training.get((name, str(m)))
            if t:
                md.append(f"| {name} | {m:,} | {float(t['mean_leaf_window']):,.1f} | "
                          f"{int(t['max_leaf_window']):,} | {int(t['empty_leaves']):,} |")
    md.append("")

    plots = make_plots(rows, results, largest)
    if plots:
        md.append("## 5. Figures")
        md.append("")
        for p in plots:
            md.append(f"![{p.stem}]({p.name})")
            md.append("")

    (results / "summary.md").write_text("\n".join(md))
    print(f"Wrote {results / 'summary.md'}" + (f" and {len(plots)} figures" if plots else ""))


if __name__ == "__main__":
    main()
