"""
Synthetic dataset and query generator for the learned index project.
Generates sorted integer datasets following:
1. Log-Normal distribution (as in Kraska et al. 2018: mu=0, sigma=2, scaled to 1B).
2. Uniform distribution (both random uniform and dense sequential).
3. Query workloads (hits, misses, and mixed workloads).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Tuple, Union
import numpy as np

from datasets.io_utils import (
    MAX_EXACT_INTEGER,
    validate_keys,
    write_binary_keys,
    read_binary_keys,
    get_dataset_summary,
)


def generate_lognormal_keys(
    n_keys: int,
    mean: float = 0.0,
    sigma: float = 2.0,
    multiplier: int = 1_000_000,
    max_value: int = 1_000_000_000,
    unique: bool = True,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate sorted integer keys sampled from a Log-Normal distribution.

    Following Kraska et al. 2018 (Section 3.7.1):
        Values sampled from LogNormal(mu=0, sigma=2) scaled up to integers up to 1B.

    Parameters:
        n_keys: Total number of keys to generate.
        mean: Mean (mu) of the underlying normal distribution.
        sigma: Standard deviation (sigma) of the underlying normal distribution.
        multiplier: Scaling factor for raw log-normal float samples.
        max_value: Maximum allowed key value (clamped to 1B by default).
        unique: If True, guarantees all returned keys are unique integers.
        seed: Random seed for reproducibility.

    Returns:
        np.ndarray: Sorted 1D array of int64 keys.
    """
    if n_keys <= 0:
        raise ValueError("n_keys must be positive")
    if max_value > MAX_EXACT_INTEGER:
        raise ValueError(f"max_value {max_value} exceeds precision limit {MAX_EXACT_INTEGER}")

    rng = np.random.default_rng(seed)

    if not unique:
        raw = rng.lognormal(mean=mean, sigma=sigma, size=n_keys)
        scaled = np.clip((raw * multiplier).astype(np.int64), 0, max_value)
        scaled.sort()
        return validate_keys(scaled)

    # For unique keys: sample batches preserving distribution order until n_keys unique values
    seen: set[int] = set()
    keys_list: list[int] = []
    batch_size = max(n_keys // 2, 50_000)

    while len(keys_list) < n_keys:
        raw = rng.lognormal(mean=mean, sigma=sigma, size=batch_size)
        scaled = (raw * multiplier).astype(np.int64)
        valid_mask = (scaled >= 0) & (scaled <= max_value)
        filtered = scaled[valid_mask]

        for val in filtered:
            val_int = int(val)
            if val_int not in seen:
                seen.add(val_int)
                keys_list.append(val_int)
                if len(keys_list) == n_keys:
                    break

    arr = np.array(keys_list, dtype=np.int64)
    arr.sort()
    return validate_keys(arr, allow_duplicates=False)


def generate_uniform_keys(
    n_keys: int,
    min_value: int = 0,
    max_value: int = 1_000_000_000,
    mode: str = "random",
    unique: bool = True,
    step: int = 1,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate sorted integer keys with a uniform distribution.

    Parameters:
        n_keys: Total number of keys.
        min_value: Lower bound for key values.
        max_value: Upper bound for random uniform keys.
        mode: 'random' for uniformly random keys, or 'dense' for sequential step keys.
        unique: If True, guarantees all keys are unique.
        step: Step size between keys when mode='dense'.
        seed: Random seed for reproducibility.

    Returns:
        np.ndarray: Sorted 1D array of int64 keys.
    """
    if n_keys <= 0:
        raise ValueError("n_keys must be positive")

    if mode == "dense":
        stop = min_value + n_keys * step
        if stop > MAX_EXACT_INTEGER or min_value < -MAX_EXACT_INTEGER:
            raise ValueError(f"Sequential range exceeds float64 precision limit {MAX_EXACT_INTEGER}")
        keys = np.arange(min_value, stop, step, dtype=np.int64)
        return validate_keys(keys, allow_duplicates=not unique)

    if mode == "random":
        if unique:
            range_span = max_value - min_value
            if range_span < n_keys:
                raise ValueError(f"Range [{min_value}, {max_value}] cannot fit {n_keys} unique keys")
            rng = np.random.default_rng(seed)
            keys = rng.choice(range_span, size=n_keys, replace=False).astype(np.int64) + min_value
            keys.sort()
            return validate_keys(keys, allow_duplicates=False)
        else:
            rng = np.random.default_rng(seed)
            keys = rng.integers(min_value, max_value, size=n_keys, dtype=np.int64)
            keys.sort()
            return validate_keys(keys, allow_duplicates=True)

    raise ValueError(f"Unsupported mode: '{mode}'. Expected 'random' or 'dense'.")


def generate_queries(
    keys: np.ndarray,
    num_queries: int,
    hit_fraction: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """
    Generate a query workload for benchmark lookups.

    Parameters:
        keys: Sorted dataset array.
        num_queries: Number of query keys to generate.
        hit_fraction: Fraction of queries that are guaranteed to exist in `keys` (0.0 to 1.0).
                      Remaining (1.0 - hit_fraction) queries are guaranteed absent.
        seed: Random seed for reproducibility.

    Returns:
        np.ndarray: Array of query keys (dtype int64).
    """
    if num_queries <= 0:
        raise ValueError("num_queries must be positive")
    if not (0.0 <= hit_fraction <= 1.0):
        raise ValueError("hit_fraction must be between 0.0 and 1.0")

    rng = np.random.default_rng(seed)
    keys_arr = np.asarray(keys, dtype=np.int64)
    n_keys = len(keys_arr)

    num_hits = int(round(num_queries * hit_fraction))
    num_misses = num_queries - num_hits

    query_parts = []

    # 1. Generate hits (uniformly sampled from existing keys)
    if num_hits > 0:
        hit_indices = rng.integers(0, n_keys, size=num_hits)
        hit_queries = keys_arr[hit_indices]
        query_parts.append(hit_queries)

    # 2. Generate misses (guaranteed NOT present in keys)
    if num_misses > 0:
        key_set = set(keys_arr.tolist()) if n_keys <= 5_000_000 else None
        min_k, max_k = int(keys_arr[0]), int(keys_arr[-1])
        miss_queries = []

        while len(miss_queries) < num_misses:
            batch_size = (num_misses - len(miss_queries)) * 2
            # Sample candidate integers from within [min_k, max_k + 1000]
            candidates = rng.integers(min_k, max_k + 1000, size=batch_size, dtype=np.int64)

            if key_set is not None:
                for c in candidates:
                    c_int = int(c)
                    if c_int not in key_set:
                        miss_queries.append(c_int)
                        if len(miss_queries) == num_misses:
                            break
            else:
                # Fast binary search check for very large sets
                idx = np.searchsorted(keys_arr, candidates)
                idx = np.clip(idx, 0, n_keys - 1)
                not_found_mask = keys_arr[idx] != candidates
                misses = candidates[not_found_mask]
                miss_queries.extend(misses[: num_misses - len(miss_queries)])

        query_parts.append(np.array(miss_queries, dtype=np.int64))

    all_queries = np.concatenate(query_parts) if query_parts else np.empty(0, dtype=np.int64)
    rng.shuffle(all_queries)
    return all_queries


def parse_size_string(size_str: str) -> int:
    """Parse strings like '10k', '100k', '1m', '1000000' into integers."""
    s = size_str.strip().lower()
    if s.endswith("k"):
        return int(float(s[:-1]) * 1_000)
    if s.endswith("m"):
        return int(float(s[:-1]) * 1_000_000)
    if s.endswith("b"):
        return int(float(s[:-1]) * 1_000_000_000)
    return int(s)


def generate_and_save_dataset(
    distribution: str,
    n_keys: int,
    output_dir: Union[str, Path] = "data",
    include_queries: bool = True,
    num_queries: int = 100_000,
    seed: int = 42,
) -> Tuple[Path, Optional[Path], Optional[Path]]:
    """
    Generate a dataset and its query workloads, saving them to output_dir.

    Returns:
        (dataset_path, hit_queries_path, miss_queries_path)
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    size_label = f"{n_keys // 1_000}k" if n_keys < 1_000_000 else f"{n_keys // 1_000_000}m"

    if distribution == "lognormal":
        keys = generate_lognormal_keys(n_keys=n_keys, unique=True, seed=seed)
        extra_meta = {"distribution": "lognormal", "mu": 0.0, "sigma": 2.0, "max_scale": 1_000_000_000}
    elif distribution == "uniform":
        keys = generate_uniform_keys(n_keys=n_keys, mode="random", unique=True, seed=seed)
        extra_meta = {"distribution": "uniform_random", "min_value": 0, "max_value": 1_000_000_000}
    elif distribution == "dense":
        keys = generate_uniform_keys(n_keys=n_keys, mode="dense", unique=True, seed=seed)
        extra_meta = {"distribution": "uniform_dense", "step": 1}
    else:
        raise ValueError(f"Unknown distribution: {distribution}")

    # Write main dataset
    data_file = out_dir / f"{distribution}_{size_label}.bin"
    write_binary_keys(
        data_file,
        keys,
        include_header=True,
        write_metadata_json=True,
        metadata_extra=extra_meta,
    )
    print(f"Generated {distribution} dataset: {data_file} ({len(keys):,} keys)")

    hit_file = None
    miss_file = None

    if include_queries:
        q_count = min(num_queries, n_keys)
        # Generate 100% hits
        hit_queries = generate_queries(keys, num_queries=q_count, hit_fraction=1.0, seed=seed)
        hit_file = out_dir / f"queries_{distribution}_{size_label}_hits.bin"
        write_binary_keys(
            hit_file,
            hit_queries,
            include_header=True,
            write_metadata_json=False,
            strict_sorted=False,
        )

        # Generate 100% misses
        miss_queries = generate_queries(keys, num_queries=q_count, hit_fraction=0.0, seed=seed)
        miss_file = out_dir / f"queries_{distribution}_{size_label}_misses.bin"
        write_binary_keys(
            miss_file,
            miss_queries,
            include_header=True,
            write_metadata_json=False,
            strict_sorted=False,
        )

        print(f"  Generated queries: {hit_file.name} and {miss_file.name} ({q_count:,} queries each)")

    return data_file, hit_file, miss_file


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic benchmark datasets for learned index.")
    parser.add_argument(
        "--distributions",
        nargs="+",
        default=["lognormal", "uniform"],
        choices=["lognormal", "uniform", "dense"],
        help="Distributions to generate",
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        default=["10k", "100k", "1m"],
        help="Dataset sizes to generate (e.g., 10k, 100k, 1m)",
    )
    parser.add_argument("--output-dir", default="data", help="Directory to save binary datasets")
    parser.add_argument("--queries", type=int, default=100_000, help="Number of queries to generate per dataset")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()

    for dist in args.distributions:
        for size_str in args.sizes:
            n = parse_size_string(size_str)
            generate_and_save_dataset(
                distribution=dist,
                n_keys=n,
                output_dir=args.output_dir,
                include_queries=True,
                num_queries=args.queries,
                seed=args.seed,
            )
