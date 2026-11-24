"""
Binary Search baseline for the learned index project.
Provides lower_bound and exact lookup for 64-bit integer sorted arrays.
"""

from __future__ import annotations
from typing import Tuple, Union
import numpy as np


def lower_bound(
    keys: Union[np.ndarray, list],
    target: int,
    low: int = 0,
    high: int | None = None,
) -> int:
    """
    Find the index of the first element in keys that is >= target.
    If all elements are < target, returns len(keys).
    
    Equivalent to std::lower_bound in C++ or bisect_left in Python bisect.
    """
    if high is None:
        high = len(keys)

    while low < high:
        mid = (low + high) // 2
        if keys[mid] < target:
            low = mid + 1
        else:
            high = mid
    return low


def binary_search(
    keys: Union[np.ndarray, list],
    target: int,
    low: int = 0,
    high: int | None = None,
) -> Tuple[bool, int]:
    """
    Search for target in sorted keys array within [low, high).

    Returns:
        (found: bool, index: int)
        If found is True, keys[index] == target.
        If found is False, index is the insertion position (lower_bound).
    """
    idx = lower_bound(keys, target, low=low, high=high)
    n = len(keys) if high is None else high
    if idx < n and keys[idx] == target:
        return True, idx
    return False, idx


def binary_search_lookup(
    keys: Union[np.ndarray, list],
    target: int,
) -> Tuple[bool, int]:
    """Top-level lookup wrapper for binary search baseline."""
    return binary_search(keys, target, low=0, high=len(keys))
