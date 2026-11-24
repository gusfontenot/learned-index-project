"""
Read-optimized, cache-conscious Static B-Tree baseline.

As described in Kraska et al. 2018 (Section 2 & 3.7.1):
- A read-optimized B-Tree for in-memory, sorted, static arrays.
- 100% fill factor (dense nodes).
- Evaluated across page sizes: 32, 64, 128, 256, 512 keys per page.
- Index nodes store separator keys and child pointers/offsets.
- The leaf nodes point to logical pages in the continuous data array,
  where a local binary search of at most log2(page_size) steps locates the record.
- The shared base dataset is stored contiguously in memory; index size measures
  only the internal/leaf index node structures (separator keys + pointers).
"""

from __future__ import annotations

import math
from typing import List, Tuple, Union
import numpy as np

from baselines.binary_search import lower_bound


class BTreeNode:
    """An internal node in the static B-Tree index."""

    __slots__ = ("keys", "child_pointers")

    def __init__(self, keys: np.ndarray, child_pointers: np.ndarray):
        # keys: 1D int64 array of separator keys (length K <= page_size)
        # child_pointers: 1D int64 array of child node indices or data offsets (length K)
        self.keys = keys
        self.child_pointers = child_pointers

    @property
    def num_keys(self) -> int:
        return len(self.keys)


class StaticBTree:
    """
    Read-optimized Static B-Tree built over a sorted array of 64-bit integer keys.
    """

    def __init__(self, page_size: int = 128):
        if page_size < 2:
            raise ValueError("page_size must be at least 2")
        self.page_size = page_size
        self.keys: np.ndarray | None = None
        self.num_keys: int = 0
        self.levels: List[List[BTreeNode]] = []
        self.height: int = 0
        self.num_nodes: int = 0

    def build(self, keys: Union[np.ndarray, list]) -> StaticBTree:
        """
        Build the static B-Tree over sorted keys.
        """
        arr = np.asarray(keys, dtype=np.int64)
        if arr.ndim != 1 or len(arr) == 0:
            raise ValueError("keys must be a non-empty 1D integer array")

        self.keys = arr
        self.num_keys = len(arr)
        self.levels = []

        # Number of logical base data pages of size page_size
        num_pages = math.ceil(self.num_keys / self.page_size)

        # Level 0 of index: contains separator keys and base data array offsets for each page
        page_offsets = np.arange(0, self.num_keys, self.page_size, dtype=np.int64)
        page_first_keys = arr[page_offsets]

        # Group page separators into Level 0 index nodes (each containing up to page_size separators)
        current_level_nodes: List[BTreeNode] = []
        for i in range(0, num_pages, self.page_size):
            chunk_keys = page_first_keys[i : i + self.page_size]
            chunk_offsets = page_offsets[i : i + self.page_size]
            current_level_nodes.append(BTreeNode(chunk_keys, chunk_offsets))

        self.levels.append(current_level_nodes)

        # Build higher levels until the root node (level with 1 node) is reached
        while len(self.levels[-1]) > 1:
            prev_level = self.levels[-1]
            next_level_nodes: List[BTreeNode] = []

            # Each node at the next level points to up to page_size nodes of the previous level
            for i in range(0, len(prev_level), self.page_size):
                chunk = prev_level[i : i + self.page_size]
                # First key of each child node serves as the separator key
                node_keys = np.array([child.keys[0] for child in chunk], dtype=np.int64)
                # Child indices in the previous level
                node_children = np.arange(i, i + len(chunk), dtype=np.int64)
                next_level_nodes.append(BTreeNode(node_keys, node_children))

            self.levels.append(next_level_nodes)

        self.height = len(self.levels)
        self.num_nodes = sum(len(lvl) for lvl in self.levels)
        return self

    def lookup(self, target: int) -> Tuple[bool, int]:
        """
        Search for target key.

        Returns:
            (found: bool, index: int)
            If found is True, self.keys[index] == target.
            If found is False, index is the lower_bound insertion position in self.keys.
        """
        if self.keys is None or self.num_keys == 0:
            raise ValueError("B-Tree must be built before lookup")

        # Start from root node at the top level
        curr_node_idx = 0

        # Traverse down internal levels from root (highest level) down to level 1
        for lvl in range(self.height - 1, 0, -1):
            node = self.levels[lvl][curr_node_idx]
            # Binary search within node to find the child branch
            # We want the last separator key <= target
            idx = lower_bound(node.keys, target)
            if idx == len(node.keys) or (idx > 0 and node.keys[idx] > target):
                idx = max(0, idx - 1)
            curr_node_idx = int(node.child_pointers[idx])

        # At Level 0: find the target logical data page
        leaf_node = self.levels[0][curr_node_idx]
        p_idx = lower_bound(leaf_node.keys, target)
        if p_idx == len(leaf_node.keys) or (p_idx > 0 and leaf_node.keys[p_idx] > target):
            p_idx = max(0, p_idx - 1)

        data_page_start = int(leaf_node.child_pointers[p_idx])
        data_page_end = min(self.num_keys, data_page_start + self.page_size)

        # Final local binary search inside the data page
        pos = lower_bound(self.keys, target, low=data_page_start, high=data_page_end)

        if pos < self.num_keys and self.keys[pos] == target:
            return True, pos
        return False, min(pos, self.num_keys)

    def get_index_size_bytes(self) -> int:
        """
        Compute total memory footprint of the B-Tree index structure in bytes.
        
        Excludes the shared underlying sorted data array, strictly measuring
        index separator keys (8 bytes each) + child pointers/offsets (8 bytes each),
        matching the methodology in Kraska et al. 2018.
        """
        total_bytes = 0
        for lvl in self.levels:
            for node in lvl:
                # Each entry in a node has 1 separator key (int64 = 8 bytes)
                # and 1 pointer/offset (int64 = 8 bytes) = 16 bytes per entry
                total_bytes += node.num_keys * 16
        return total_bytes

    def get_index_size_mb(self) -> float:
        """Return index size in Megabytes (MB)."""
        return self.get_index_size_bytes() / (1024 * 1024)
