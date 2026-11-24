"""
Baselines package for the learned index project.
Provides standard Binary Search and read-optimized Static B-Tree baselines.
"""

from baselines.binary_search import (
    binary_search,
    lower_bound,
    binary_search_lookup,
)
from baselines.btree import StaticBTree

__all__ = [
    "binary_search",
    "lower_bound",
    "binary_search_lookup",
    "StaticBTree",
]
