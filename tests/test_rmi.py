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

    def test_model_export(self):
        import json
        import tempfile
        from pathlib import Path
        from training.export_rmi import export_rmi

        keys = np.array([10, 20, 33, 55, 77, 100])

        rmi = RMI(num_leaf_models=3)
        rmi.train(keys)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test_rmi.json"
            export_rmi(rmi, path)

            # Reading the JSOn file back into Python
            with path.open("r", encoding= "utf-8") as file:
                exported = json.load(file)

            # Verifying the metadata
            self.assertEqual(exported["format_version"], 1)
            self.assertEqual(exported["num_keys"], len(keys))
            self.assertEqual(exported["num_leaf_models"], 3)

            # Verify the first stage model parameters
            self.assertEqual(
                exported["stage1"]["slope"],
                rmi.stage1.slope
            )

            self.assertEqual(
                exported["stage1"]["intercept"],
                rmi.stage1.intercept
            )

            # Verifying each second stage model
            for i, model in enumerate(rmi.leaf_models):
                leaf = exported["leaf_models"][i]

                self.assertEqual(leaf["model_index"], i)
                self.assertEqual(leaf["slope"], model.slope)
                self.assertEqual(leaf["intercept"], model.intercept)

                bounds = rmi.error_bounds[i]

                if bounds is None:
                    self.assertTrue(leaf["is_empty"])
                    self.assertIsNone(leaf["min_error"])
                    self.assertIsNone(leaf["max_error"])
                else:
                    self.assertFalse(leaf["is_empty"])
                    self.assertEqual(leaf["min_error"], bounds[0])
                    self.assertEqual(leaf["max_error"], bounds[1])


if __name__ == "__main__":
    unittest.main()