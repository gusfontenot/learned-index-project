"""
OpenStreetMap (OSM) dataset processor and generator for the learned index project.

In the original SIGMOD 2018 paper (Section 3.7.1):
"For the maps dataset we indexed the longitude of ~200M user-maintained features
(e.g., roads, museums, coffee shops) across the world. Unsurprisingly, the longitude
of locations is relatively linear and has fewer irregularities than the Weblogs dataset."

In OpenStreetMap:
- Longitude values are degrees in [-180.0, 180.0].
- Standard OSM integer coordinate representation uses a fixed-point scale factor of 10^7
  (e.g., longitude -84.2807 becomes -842,807,000).
- To maintain non-negative integers suitable for all indexing architectures, we optionally
  apply a coordinate offset (+180.0 * 10^7 = 1,800,000,000), placing all keys in
  [0, 3,600,000,000], well within the float64 exact integer limit (2^53 ~ 9 * 10^15).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Optional, Tuple, Union, List
import numpy as np

from datasets.io_utils import (
    MAX_EXACT_INTEGER,
    validate_keys,
    write_binary_keys,
    read_binary_keys,
    get_dataset_summary,
)
from datasets.generate_synthetic import generate_queries, parse_size_string

OSM_SCALE_FACTOR = 10_000_000  # 10^7 standard OSM coordinate multiplier
OSM_OFFSET = 180 * OSM_SCALE_FACTOR  # 1.8 billion offset to map [-180, 180] -> [0, 3.6B]


def longitude_to_int64(
    lon: float,
    scale: int = OSM_SCALE_FACTOR,
    offset: int = OSM_OFFSET,
) -> int:
    """Convert a longitude float in [-180.0, 180.0] to a non-negative int64."""
    if not (-180.0 <= lon <= 180.0):
        lon = np.clip(lon, -180.0, 180.0)
    return int(round(lon * scale)) + offset


def int64_to_longitude(
    key: int,
    scale: int = OSM_SCALE_FACTOR,
    offset: int = OSM_OFFSET,
) -> float:
    """Convert an integer key back to floating-point longitude."""
    return (key - offset) / scale


def extract_longitudes_from_csv(
    csv_path: Union[str, Path],
    lon_column: Optional[str] = None,
    delimiter: str = ",",
    has_header: bool = True,
    max_rows: Optional[int] = None,
) -> np.ndarray:
    """
    Extract longitude coordinates from a CSV or TSV file.

    Parameters:
        csv_path: Path to CSV/TSV file.
        lon_column: Column name or 0-based column index for longitude.
        delimiter: Delimiter character (',' or '\\t').
        has_header: Whether the first row contains headers.
        max_rows: Maximum rows to read.

    Returns:
        np.ndarray: 1D array of float64 longitudes.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"CSV file not found: {path}")

    longitudes: list[float] = []

    with path.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f, delimiter=delimiter)

        col_idx = None
        if has_header:
            header = next(reader, None)
            if header:
                if lon_column is not None:
                    try:
                        col_idx = int(lon_column)
                    except ValueError:
                        col_idx = next(
                            (i for i, h in enumerate(header) if h.strip().lower() == lon_column.lower()),
                            None,
                        )
                else:
                    # Automatically find column named 'lon', 'longitude', or 'x'
                    for i, h in enumerate(header):
                        clean_h = h.strip().lower()
                        if clean_h in ("lon", "longitude", "lng", "x"):
                            col_idx = i
                            break

        if col_idx is None:
            col_idx = 0  # fallback to first column

        for row in reader:
            if not row or len(row) <= col_idx:
                continue
            try:
                val = float(row[col_idx].strip())
                if -180.0 <= val <= 180.0:
                    longitudes.append(val)
                    if max_rows and len(longitudes) >= max_rows:
                        break
            except ValueError:
                continue

    return np.array(longitudes, dtype=np.float64)


def process_osm_longitudes(
    longitudes: np.ndarray,
    scale: int = OSM_SCALE_FACTOR,
    offset: int = OSM_OFFSET,
    unique: bool = True,
) -> np.ndarray:
    """
    Convert raw longitude floats into sorted, validated 64-bit integer keys.

    Parameters:
        longitudes: Array of floating-point longitude coordinates in [-180.0, 180.0].
        scale: Coordinate multiplier (default 10^7).
        offset: Offset to ensure non-negative integers (default 1.8B).
        unique: Whether to eliminate duplicate keys.

    Returns:
        np.ndarray: Sorted int64 keys.
    """
    if len(longitudes) == 0:
        raise ValueError("Longitudes array cannot be empty")

    keys = (np.round(longitudes * scale) + offset).astype(np.int64)

    if unique:
        keys = np.unique(keys)
    else:
        keys.sort()

    return validate_keys(keys, allow_duplicates=not unique)


def generate_synthetic_osm_keys(
    n_keys: int,
    unique: bool = True,
    seed: int = 42,
    scale: int = OSM_SCALE_FACTOR,
    offset: int = OSM_OFFSET,
) -> np.ndarray:
    """
    Generate realistic OpenStreetMap-like longitude distributions.

    Features on Earth are clustered around major population centers
    with a continuous baseline. We model this as a mixture of Gaussians
    at major longitude clusters (North America, Europe, Asia) combined with
    a uniform global background. This mirrors the distribution described
    in Section 3.7.1 of the paper (mostly linear with localized clustering).
    """
    if n_keys <= 0:
        raise ValueError("n_keys must be positive")

    rng = np.random.default_rng(seed)

    # Major world urban longitude centers (approximate coordinates in degrees)
    clusters = [
        (-122.4, 2.5, 0.08),  # US West Coast
        (-84.3, 3.0, 0.12),   # US Southeast / East
        (-74.0, 2.0, 0.12),   # US Northeast
        (-3.7, 4.0, 0.05),    # Western Europe / UK
        (10.0, 5.0, 0.18),    # Central Europe
        (77.2, 4.0, 0.12),    # South Asia
        (116.4, 6.0, 0.15),   # East Asia
        (139.7, 2.0, 0.08),   # Japan
    ]
    background_weight = 0.10

    total_weight = sum(w for _, _, w in clusters) + background_weight
    probs = [w / total_weight for _, _, w in clusters] + [background_weight / total_weight]

    seen: set[int] = set()
    keys_list: list[int] = []
    batch_size = max(n_keys // 2, 50_000)

    while len(keys_list) < n_keys:
        chosen_components = rng.choice(len(probs), size=batch_size, p=probs)
        batch_lons = np.empty(batch_size, dtype=np.float64)

        for comp_idx in range(len(clusters)):
            mask = chosen_components == comp_idx
            count = int(np.sum(mask))
            if count > 0:
                mean, std, _ = clusters[comp_idx]
                batch_lons[mask] = rng.normal(loc=mean, scale=std, size=count)

        # Background uniform component
        bg_mask = chosen_components == len(clusters)
        bg_count = int(np.sum(bg_mask))
        if bg_count > 0:
            batch_lons[bg_mask] = rng.uniform(-180.0, 180.0, size=bg_count)

        # Clamp and scale to integers
        batch_lons = np.clip(batch_lons, -180.0, 180.0)
        batch_keys = (np.round(batch_lons * scale) + offset).astype(np.int64)

        if not unique:
            keys_list.extend(batch_keys[: n_keys - len(keys_list)])
        else:
            for k in batch_keys:
                k_int = int(k)
                if k_int not in seen:
                    seen.add(k_int)
                    keys_list.append(k_int)
                    if len(keys_list) == n_keys:
                        break

    arr = np.array(keys_list, dtype=np.int64)
    arr.sort()
    return validate_keys(arr, allow_duplicates=not unique)


def create_and_save_osm_dataset(
    n_keys: int,
    output_dir: Union[str, Path] = "data",
    input_csv: Optional[Union[str, Path]] = None,
    include_queries: bool = True,
    num_queries: int = 100_000,
    seed: int = 42,
) -> Tuple[Path, Optional[Path], Optional[Path]]:
    """
    Process an OSM CSV/TSV file or generate an OSM dataset of size n_keys,
    and save both the dataset and query workloads.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    size_label = f"{n_keys // 1_000}k" if n_keys < 1_000_000 else f"{n_keys // 1_000_000}m"
    data_file = out_dir / f"osm_{size_label}.bin"

    if input_csv and Path(input_csv).is_file():
        print(f"Loading raw OSM coordinates from: {input_csv}")
        raw_lons = extract_longitudes_from_csv(input_csv, max_rows=n_keys * 2)
        keys = process_osm_longitudes(raw_lons[:n_keys], unique=True)
        source_desc = f"Extracted from {Path(input_csv).name}"
    else:
        print(f"Generating realistic OSM longitude dataset ({n_keys:,} keys)...")
        keys = generate_synthetic_osm_keys(n_keys=n_keys, unique=True, seed=seed)
        source_desc = "Synthetic multi-cluster OSM longitude distribution"

    write_binary_keys(
        data_file,
        keys,
        include_header=True,
        write_metadata_json=True,
        metadata_extra={
            "distribution": "osm_longitude",
            "scale_factor": OSM_SCALE_FACTOR,
            "coordinate_offset": OSM_OFFSET,
            "source": source_desc,
        },
    )
    print(f"Saved OSM dataset: {data_file} ({len(keys):,} keys)")

    hit_file = None
    miss_file = None

    if include_queries:
        q_count = min(num_queries, n_keys)
        hit_queries = generate_queries(keys, num_queries=q_count, hit_fraction=1.0, seed=seed)
        hit_file = out_dir / f"queries_osm_{size_label}_hits.bin"
        write_binary_keys(
            hit_file,
            hit_queries,
            include_header=True,
            write_metadata_json=False,
            strict_sorted=False,
        )

        miss_queries = generate_queries(keys, num_queries=q_count, hit_fraction=0.0, seed=seed)
        miss_file = out_dir / f"queries_osm_{size_label}_misses.bin"
        write_binary_keys(
            miss_file,
            miss_queries,
            include_header=True,
            write_metadata_json=False,
            strict_sorted=False,
        )
        print(f"  Saved queries: {hit_file.name} and {miss_file.name} ({q_count:,} queries each)")

    return data_file, hit_file, miss_file


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process or generate OSM benchmark datasets.")
    parser.add_argument(
        "--sizes",
        nargs="+",
        default=["10k", "100k", "1m"],
        help="Dataset sizes to produce (e.g. 10k, 100k, 1m)",
    )
    parser.add_argument("--csv", default=None, help="Optional raw CSV/TSV file with OSM coordinates")
    parser.add_argument("--output-dir", default="data", help="Output directory")
    parser.add_argument("--queries", type=int, default=100_000, help="Number of queries per dataset")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()

    for size_str in args.sizes:
        n = parse_size_string(size_str)
        create_and_save_osm_dataset(
            n_keys=n,
            output_dir=args.output_dir,
            input_csv=args.csv,
            include_queries=True,
            num_queries=args.queries,
            seed=args.seed,
        )
