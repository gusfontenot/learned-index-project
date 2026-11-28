"""
Runs the configuration experiments (RMI vs. B-Tree vs. binary search).

For every (distribution, size) dataset in data/:
  1. Train a two-stage RMI for each second-stage size M (training time measured here).
  2. Export each model to results/models/.
  3. Run build/benchmark_rmi on the hit and miss workloads with all models, which
     times every index over repeated runs and checks every answer.

Outputs (in --out, default results/):
  raw.csv       one row per (dataset, workload, method, param) from the C++ harness
  training.csv  RMI construction time and error-window statistics per model
  system.json   hardware / compiler info for the report

Usage (from the repo root, after `make` and dataset generation):
  python -m experiments.run_experiments
  python -m experiments.run_experiments --sizes 1m --leaves 1000 10000 --runs 5
"""

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from datasets.io_utils import read_binary_keys
from training.export_rmi import export_rmi
from training.train_rmi import RMI

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "build" / "benchmark_rmi"


def system_info():
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }
    try:
        if platform.system() == "Darwin":
            info["cpu"] = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            info["memory_bytes"] = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True))
        elif platform.system() == "Linux":
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    info["cpu"] = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    try:
        info["compiler"] = subprocess.check_output(["c++", "--version"], text=True).splitlines()[0]
    except Exception:
        pass
    return info


def window_stats(rmi):
    widths = [hi - lo + 1 for b in rmi.error_bounds if b is not None for lo, hi in [b]]
    empty = sum(b is None for b in rmi.error_bounds)
    return float(np.mean(widths)), int(np.max(widths)), empty


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--distributions", nargs="+", default=["lognormal", "osm", "uniform"])
    p.add_argument("--sizes", nargs="+", default=["100k", "1m", "10m"])
    p.add_argument("--leaves", nargs="+", type=int, default=[10, 100, 1000, 10_000, 50_000, 100_000])
    p.add_argument("--runs", type=int, default=10, help="timed repetitions per method/workload")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="results")
    p.add_argument("--keep-models", action="store_true", help="keep exported model JSON files")
    args = p.parse_args()

    if not BENCH.exists():
        sys.exit("build/benchmark_rmi not found; run `make` first")

    out = ROOT / args.out
    models_dir = out / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    raw_csv = out / "raw.csv"
    if raw_csv.exists():
        raw_csv.unlink()

    (out / "system.json").write_text(json.dumps(system_info(), indent=2))

    train_rows = []
    data_dir = ROOT / args.data_dir
    for dist in args.distributions:
        for size in args.sizes:
            name = f"{dist}_{size}"
            data_path = data_dir / f"{name}.bin"
            hits = data_dir / f"queries_{name}_hits.bin"
            misses = data_dir / f"queries_{name}_misses.bin"
            if not (data_path.exists() and hits.exists() and misses.exists()):
                print(f"[skip] {name}: dataset or query files missing in {data_dir}")
                continue

            keys = read_binary_keys(data_path)
            print(f"\n=== {name}: {len(keys):,} keys ===")

            model_args = []
            for m in args.leaves:
                if m > len(keys):
                    continue
                rmi = RMI(num_leaf_models=m)
                t0 = time.perf_counter()
                rmi.train(keys)
                train_s = time.perf_counter() - t0
                mean_w, max_w, empty = window_stats(rmi)
                model_path = models_dir / f"{name}_m{m}.json"
                export_rmi(rmi, model_path)
                model_args += ["--model", f"{m}={model_path}"]
                train_rows.append({
                    "dataset": name, "n": len(keys), "leaves": m,
                    "train_seconds": round(train_s, 4),
                    "mean_leaf_window": round(mean_w, 2), "max_leaf_window": max_w,
                    "empty_leaves": empty,
                })
                print(f"  trained M={m:>6}: {train_s:6.2f}s, mean leaf window {mean_w:9.1f}, "
                      f"max {max_w}, empty leaves {empty}")

            cmd = [str(BENCH), "--data", str(data_path), "--dataset-name", name,
                   "--queries", f"hits={hits}", "--queries", f"misses={misses}",
                   "--runs", str(args.runs), "--csv", str(raw_csv)] + model_args
            result = subprocess.run(cmd, cwd=ROOT)
            if result.returncode != 0:
                sys.exit(f"benchmark failed for {name} (exit {result.returncode})")

            if not args.keep_models:
                for f in models_dir.glob(f"{name}_m*.json"):
                    f.unlink()

    with (out / "training.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(train_rows[0].keys()))
        w.writeheader()
        w.writerows(train_rows)

    print(f"\nWrote {raw_csv}, {out / 'training.csv'}, {out / 'system.json'}")
    print("Next: python -m experiments.analyze_results")


if __name__ == "__main__":
    main()
