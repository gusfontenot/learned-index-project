import tempfile
import unittest
from pathlib import Path
import numpy as np

from datasets.generate_synthetic import (
    generate_lognormal_keys,
    generate_uniform_keys,
    generate_queries,
    parse_size_string,
    generate_and_save_dataset,
)
from datasets.io_utils import read_binary_keys, MAX_EXACT_INTEGER


class TestGenerateSynthetic(unittest.TestCase):

    def test_parse_size_string(self):
        self.assertEqual(parse_size_string("10k"), 10_000)
        self.assertEqual(parse_size_string("100K"), 100_000)
        self.assertEqual(parse_size_string("1m"), 1_000_000)
        self.assertEqual(parse_size_string("2M"), 2_000_000)
        self.assertEqual(parse_size_string("5000"), 5000)

    def test_generate_lognormal_keys(self):
        n_keys = 5000
        keys = generate_lognormal_keys(n_keys=n_keys, unique=True, seed=123)

        self.assertEqual(len(keys), n_keys)
        self.assertEqual(keys.dtype, np.int64)
        # Verify strictly increasing (no duplicates)
        self.assertTrue(np.all(keys[1:] > keys[:-1]))
        # Verify within bounds
        self.assertGreaterEqual(keys[0], 0)
        self.assertLessEqual(keys[-1], 1_000_000_000)
        self.assertLessEqual(keys[-1], MAX_EXACT_INTEGER)

    def test_generate_uniform_random_keys(self):
        n_keys = 5000
        keys = generate_uniform_keys(n_keys=n_keys, mode="random", unique=True, seed=123)

        self.assertEqual(len(keys), n_keys)
        self.assertEqual(keys.dtype, np.int64)
        self.assertTrue(np.all(keys[1:] > keys[:-1]))
        self.assertGreaterEqual(keys[0], 0)
        self.assertLessEqual(keys[-1], 1_000_000_000)

    def test_generate_uniform_dense_keys(self):
        n_keys = 1000
        keys = generate_uniform_keys(n_keys=n_keys, min_value=100, mode="dense", step=2)

        self.assertEqual(len(keys), n_keys)
        self.assertEqual(keys[0], 100)
        self.assertEqual(keys[1], 102)
        self.assertEqual(keys[-1], 100 + (n_keys - 1) * 2)

    def test_generate_queries_hits(self):
        keys = np.array([10, 25, 40, 100, 500, 1000, 2000], dtype=np.int64)
        queries = generate_queries(keys, num_queries=100, hit_fraction=1.0, seed=42)

        self.assertEqual(len(queries), 100)
        # All queries must exist in keys
        key_set = set(keys.tolist())
        for q in queries:
            self.assertIn(q, key_set)

    def test_generate_queries_misses(self):
        keys = np.arange(0, 1000, 10, dtype=np.int64)  # multiples of 10
        queries = generate_queries(keys, num_queries=50, hit_fraction=0.0, seed=42)

        self.assertEqual(len(queries), 50)
        key_set = set(keys.tolist())
        for q in queries:
            self.assertNotIn(q, key_set)

    def test_generate_queries_mixed(self):
        keys = np.arange(0, 1000, 10, dtype=np.int64)
        queries = generate_queries(keys, num_queries=100, hit_fraction=0.6, seed=42)

        self.assertEqual(len(queries), 100)
        key_set = set(keys.tolist())
        hits = sum(1 for q in queries if q in key_set)
        misses = sum(1 for q in queries if q not in key_set)
        self.assertEqual(hits, 60)
        self.assertEqual(misses, 40)

    def test_generate_and_save_dataset_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_file, hit_file, miss_file = generate_and_save_dataset(
                distribution="lognormal",
                n_keys=1000,
                output_dir=tmp_dir,
                include_queries=True,
                num_queries=100,
                seed=42,
            )

            self.assertTrue(data_file.exists())
            self.assertTrue(data_file.with_suffix(".bin.json").exists())
            self.assertIsNotNone(hit_file)
            self.assertIsNotNone(miss_file)
            self.assertTrue(hit_file.exists())
            self.assertTrue(miss_file.exists())

            # Read back data
            keys = read_binary_keys(data_file, has_header=True)
            self.assertEqual(len(keys), 1000)
            self.assertTrue(np.all(keys[1:] > keys[:-1]))


if __name__ == "__main__":
    unittest.main()
