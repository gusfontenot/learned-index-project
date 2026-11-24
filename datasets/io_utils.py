"""
Dataset I/O and validation utilities for the learned index project.
Provides serialization, deserialization, and validation for 64-bit integer
datasets and query workloads.

Binary File Format:
-------------------
By default, datasets are stored as 64-bit signed integers (int64_t) with
an 8-byte uint64/int64 header indicating the total number of keys:

Offset (bytes) | Type     | Description
0..7           | int64    | Number of keys N
8..(8 + 8*N)-1 | int64[N] | Contiguous sorted 64-bit integer keys

C++ Ingestion Example:
----------------------
```cpp
#include <fstream>
#include <vector>
#include <cstdint>
#include <iostream>

std::vector<int64_t> load_keys_binary(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open file: " + path);
    int64_t count = 0;
    file.read(reinterpret_cast<char*>(&count), sizeof(int64_t));
    std::vector<int64_t> keys(count);
    file.read(reinterpret_cast<char*>(keys.data()), count * sizeof(int64_t));
    return keys;
}
```
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np

MAX_EXACT_INTEGER = 2**53  # Safe integer range for float64 IEEE 754 precision


def validate_keys(
    keys: Union[np.ndarray, list],
    strict_sorted: bool = True,
    allow_duplicates: bool = True,
    max_exact_integer: int = MAX_EXACT_INTEGER,
) -> np.ndarray:
    """
    Validate that an input sequence of keys meets the learned index requirements.

    Requirements:
    1. 1D non-empty array.
    2. Integer dtype (int32, int64, uint32, uint64).
    3. Values within [-max_exact_integer, max_exact_integer] (<= 2^53).
    4. Sorted in ascending order.
    5. Optionally reject duplicates if allow_duplicates=False.

    Returns:
        np.ndarray: Validated array with dtype int64.
    """
    arr = np.asarray(keys)

    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("Keys must be a 1-dimensional non-empty array")

    if arr.dtype.kind not in ("i", "u"):
        raise ValueError(f"Keys must be integers, but got dtype: {arr.dtype}")

    # Check bounds against 2^53 precision limit
    min_val = int(arr[0] if arr.size > 0 else 0)
    # Note: If unsorted, min_val might not be arr[0], but we'll check both ends or min/max
    min_key = int(np.min(arr))
    max_key = int(np.max(arr))
    if min_key < -max_exact_integer or max_key > max_exact_integer:
        raise ValueError(
            f"Keys exceed the supported float64 exact integer range "
            f"[-{max_exact_integer}, {max_exact_integer}]. "
            f"Observed min={min_key}, max={max_key}."
        )

    # Check sortedness
    if strict_sorted:
        diffs = arr[1:] - arr[:-1]
        if np.any(diffs < 0):
            raise ValueError("Keys must be sorted in non-decreasing order")
        if not allow_duplicates and np.any(diffs == 0):
            raise ValueError("Keys contain duplicate values but allow_duplicates is False")

    # Cast cleanly to int64
    if arr.dtype != np.int64:
        arr = arr.astype(np.int64)

    return arr


def get_dataset_summary(keys: Union[np.ndarray, list]) -> Dict[str, Any]:
    """Compute summary statistics for a key array."""
    arr = np.asarray(keys, dtype=np.int64)
    if len(arr) == 0:
        return {"num_keys": 0}

    unique_count = len(np.unique(arr))
    is_sorted = bool(np.all(arr[1:] >= arr[:-1])) if len(arr) > 1 else True

    return {
        "num_keys": int(len(arr)),
        "unique_keys": int(unique_count),
        "has_duplicates": bool(unique_count < len(arr)),
        "min_key": int(arr[0]) if is_sorted else int(np.min(arr)),
        "max_key": int(arr[-1]) if is_sorted else int(np.max(arr)),
        "is_sorted": is_sorted,
        "size_bytes_raw": int(len(arr) * 8),
        "size_bytes_with_header": int((len(arr) + 1) * 8),
    }


def write_binary_keys(
    filepath: Union[str, Path],
    keys: Union[np.ndarray, list],
    include_header: bool = True,
    write_metadata_json: bool = True,
    metadata_extra: Optional[Dict[str, Any]] = None,
    validate: bool = True,
    strict_sorted: bool = True,
) -> Path:
    """
    Serialize 64-bit integer keys to a binary file.

    Parameters:
        filepath: Target output file path (e.g. data/lognormal_100k.bin)
        keys: 1D array of integer keys
        include_header: If True, writes 8-byte int64 key count N at offset 0
        write_metadata_json: If True, writes companion <filepath>.json with summary metadata
        metadata_extra: Optional extra fields to include in the metadata JSON
        validate: Whether to validate keys before writing
        strict_sorted: If validate is True, whether to require ascending sorted order
                       (set to False for query lookup workloads)

    Returns:
        Path: Path to written binary file.
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    arr = validate_keys(keys, strict_sorted=strict_sorted) if validate else np.asarray(keys, dtype=np.int64)

    with path.open("wb") as f:
        if include_header:
            header = np.array([len(arr)], dtype=np.int64)
            header.tofile(f)
        arr.tofile(f)

    if write_metadata_json:
        meta_path = path.with_suffix(path.suffix + ".json")
        summary = get_dataset_summary(arr)
        summary["has_header"] = include_header
        summary["binary_file"] = path.name
        if metadata_extra:
            summary.update(metadata_extra)
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=4)

    return path


def read_binary_keys(
    filepath: Union[str, Path],
    has_header: bool = True,
    count: Optional[int] = None,
) -> np.ndarray:
    """
    Read 64-bit integer keys from a binary file.

    Parameters:
        filepath: Path to binary file
        has_header: If True, reads first 8 bytes as int64 count N
        count: Optional override for number of keys to read (when has_header is False)

    Returns:
        np.ndarray: Array of keys with dtype int64.
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"Binary file not found: {path}")

    file_size = path.stat().st_size

    with path.open("rb") as f:
        if has_header:
            header = np.fromfile(f, dtype=np.int64, count=1)
            if len(header) == 0:
                return np.empty(0, dtype=np.int64)
            n_keys = int(header[0])
            expected_size = (n_keys + 1) * 8
            if file_size != expected_size:
                raise ValueError(
                    f"File size mismatch for {path}: header specifies {n_keys} keys "
                    f"(expected {expected_size} bytes), but file size is {file_size} bytes."
                )
            keys = np.fromfile(f, dtype=np.int64, count=n_keys)
        else:
            n_keys = count if count is not None else file_size // 8
            keys = np.fromfile(f, dtype=np.int64, count=n_keys)

    return keys
