import unittest
import numpy as np
from training.train_rmi import RMI

class TestRMI(unittest.TestCase):

    def verify_search_ranges(self, keys, num_leaf_models):
        rmi = RMI(num_leaf_models = num_leaf_models)
        rmi.train(keys)

        for position, key in enumerate(keys):
            lower, upper = rmi.get_search_range(key)

            self.assertLessEqual(lower, position)
            self.assertGreaterEqual(upper, position)
            self.assertGreaterEqual(lower, 0)
            self.assertLess(upper, len(keys))

    def test_small_dataset(self):
        keys = np.array([10, 20, 33, 55, 77, 100])
        self.verify_search_ranges(keys, 3)

    def test_large_dataset(self):
        keys = np.arange(0, 10000, 2)
        self.verify_search_ranges(keys, 10)

    def test_lognormal_dataset(self):
        rng = np.random.default_rng(42)

        keys = np.sort(
            rng.lognormal(mean=8, sigma=2, size=5000)
            .astype(np.int64)
        )

        self.verify_search_ranges(keys, 20)

    def test_more_models_than_keys(self):
        keys = np.array([10, 20, 30, 40, 50])
        self.verify_search_ranges(keys, 20)

    def test_duplicate_keys(self):
        keys = np.array([10, 10, 20, 20, 30, 30])
        self.verify_search_ranges(keys, 3)

    def test_unsorted_dataset(self):
        keys = np.array([30, 10, 20])
        rmi = RMI(num_leaf_models=3)

        with self.assertRaises(ValueError):
            rmi.train(keys)


if __name__ == "__main__":
    unittest.main()