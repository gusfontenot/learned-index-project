import unittest
import numpy as np

from baselines.binary_search import binary_search, lower_bound, binary_search_lookup
from baselines.btree import StaticBTree
from datasets.io_utils import read_binary_keys


class TestBaselines(unittest.TestCase):

    def setUp(self):
        self.keys = np.array([10, 20, 33, 55, 77, 100, 150, 200, 300, 500], dtype=np.int64)

    def test_binary_search_exact_hits(self):
        for expected_idx, k in enumerate(self.keys):
            found, idx = binary_search_lookup(self.keys, int(k))
            self.assertTrue(found)
            self.assertEqual(idx, expected_idx)

    def test_binary_search_misses(self):
        miss_targets = [5, 15, 25, 40, 80, 250, 600]
        for target in miss_targets:
            found, idx = binary_search_lookup(self.keys, target)
            self.assertFalse(found)
            # Verify lower_bound contract: keys[idx-1] < target < keys[idx] (where in range)
            if idx > 0:
                self.assertLess(self.keys[idx - 1], target)
            if idx < len(self.keys):
                self.assertGreater(self.keys[idx], target)

    def test_btree_exact_hits(self):
        # Test across multiple page sizes
        for page_size in [2, 3, 4, 32]:
            btree = StaticBTree(page_size=page_size)
            btree.build(self.keys)

            for expected_idx, k in enumerate(self.keys):
                found, idx = btree.lookup(int(k))
                self.assertTrue(found, f"Failed to find key {k} with page_size {page_size}")
                self.assertEqual(idx, expected_idx)

    def test_btree_misses(self):
        btree = StaticBTree(page_size=3)
        btree.build(self.keys)

        miss_targets = [5, 15, 25, 40, 80, 250, 600]
        for target in miss_targets:
            found, idx = btree.lookup(target)
            self.assertFalse(found)
            if idx > 0:
                self.assertLess(self.keys[idx - 1], target)
            if idx < len(self.keys):
                self.assertGreater(self.keys[idx], target)

    def test_btree_large_dataset_and_page_sizes(self):
        # 10,000 keys with various standard page sizes from Kraska et al.
        keys = np.arange(0, 20000, 2, dtype=np.int64)

        for page_size in [32, 64, 128, 256, 512]:
            btree = StaticBTree(page_size=page_size)
            btree.build(keys)

            # Test hits
            test_hits = [keys[0], keys[100], keys[1000], keys[5000], keys[-1]]
            for k in test_hits:
                found, idx = btree.lookup(int(k))
                self.assertTrue(found)
                self.assertEqual(keys[idx], k)

            # Test misses (odd numbers)
            test_misses = [keys[100] + 1, keys[1000] + 1, keys[5000] + 1]
            for target in test_misses:
                found, idx = btree.lookup(int(target))
                self.assertFalse(found)

            # Verify memory accounting
            size_bytes = btree.get_index_size_bytes()
            self.assertGreater(size_bytes, 0)
            # Size should decrease as page_size increases
            self.assertLess(size_bytes, len(keys) * 16)

    def test_btree_memory_scaling(self):
        # Verify that larger page sizes yield smaller index sizes
        keys = np.arange(100000, dtype=np.int64)
        sizes = {}
        for ps in [32, 64, 128, 256, 512]:
            bt = StaticBTree(page_size=ps).build(keys)
            sizes[ps] = bt.get_index_size_bytes()

        self.assertGreater(sizes[32], sizes[64])
        self.assertGreater(sizes[64], sizes[128])
        self.assertGreater(sizes[128], sizes[256])
        self.assertGreater(sizes[256], sizes[512])


if __name__ == "__main__":
    unittest.main()
