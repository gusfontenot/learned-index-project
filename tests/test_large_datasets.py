import unittest
import numpy as np
from training.train_rmi import RMI

class TestLargeDatasets(unittest.TestCase):

    def validate_dataset(self, keys, num_leaf_models):
        # Training an RMI and verifying whether the stored key positions are within their predicted ranges
        rmi = RMI(num_leaf_models=num_leaf_models)
        rmi.train(keys)

        total_range_size = 0
        max_range_size = 0

        for position, key in enumerate(keys):
            lower, upper = rmi.get_search_range(key)

            # Verifying that the actual position is included
            self.assertLessEqual(lower, position)
            self.assertGreaterEqual(upper, position)

            # Verifying that the range is within the dataset
            self.assertGreaterEqual(lower, 0)
            self.assertLess(upper, len(keys))

            range_size = upper - lower + 1

            total_range_size += range_size
            max_range_size = max(max_range_size, range_size)

        average_range_size = total_range_size / len(keys)

        print(f"\nDataset size: {len(keys):,}")
        print(f"Leaf models: {num_leaf_models}")
        print(f"Average search range: {average_range_size:.2f}")
        print(f"Maximum search range: {max_range_size}")
        print("All positions have been verified successfully.")

    def test_10000_keys(self):
        keys = np.arange(10000, dtype=np.int64)
        self.validate_dataset(keys, 10)

    def test_100000_keys(self):
        keys = np.arange(100000, dtype=np.int64)
        self.validate_dataset(keys, 100)

    def test_100000_lognormal_keys(self):
        rng = np.random.default_rng(42)
        keys = np.sort(rng.lognormal(mean = 8, sigma = 2,size = 100000).astype(np.int64))
        unique_keys = np.unique(keys)

        print("\nLog-normal Dataset Statistics:")
        print(f"Total keys: {len(keys):,}")
        print(f"Unique keys: {len(unique_keys):,}")
        print(f"Duplicate occurrences: {len(keys) - len(unique_keys):,}")
        print(f"Minimum key: {keys[0]}")
        print(f"Maximum key: {keys[-1]}")

        self.validate_dataset(keys, 100)

    
    def test_unique_lognormal_keys(self):
        rng = np.random.default_rng(42)

        # Generate the original log-normal dataset
        keys = np.sort(
            rng.lognormal(
                mean=8,
                sigma=2,
                size=100000
            ).astype(np.int64)
        )

        # Remove duplicate keys
        unique_keys = np.unique(keys)

        print("\nUnique Log-normal Dataset:")
        print(f"Original keys: {len(keys):,}")
        print(f"Unique keys: {len(unique_keys):,}")

        # Train and validate using only unique keys
        self.validate_dataset(unique_keys, 100)

    def test_lognormal_model_configurations(self):
        rng = np.random.default_rng(42)
        keys = np.unique(rng.lognormal(mean = 8, sigma = 2, size = 100000).astype(np.int64))

        print("\nComparing the RMI leaf model configurations")
        print(f"Dataset Size: {len(keys):,}")

        configurations = [10, 50, 100, 500, 1000]

        for num_models in configurations:
            print(f"\nTesting {num_models} leaf models")
            self.validate_dataset(keys, num_models)

if __name__ == "__main__":
    unittest.main()