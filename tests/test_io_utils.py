import tempfile
import unittest
from pathlib import Path
import numpy as np

from datasets.io_utils import (
    validate_keys,
    get_dataset_summary,
    write_binary_keys,
    read_binary_keys,
    MAX_EXACT_INTEGER,
)


class TestIOUtils(unittest.TestCase):

    def test_validate_keys_valid(self):
        keys = [10, 20, 30, 40, 50]
        validated = validate_keys(keys)
        self.assertEqual(validated.dtype, np.int64)
        self.assertEqual(len(validated), 5)
        np.testing.assert_array_equal(validated, np.array([10, 20, 30, 40, 50], dtype=np.int64))

    def test_validate_keys_empty_or_multidim(self):
        with self.assertRaises(ValueError):
            validate_keys([])
        with self.assertRaises(ValueError):
            validate_keys(np.zeros((2, 2), dtype=np.int64))

    def test_validate_keys_non_integer(self):
        with self.assertRaises(ValueError):
            validate_keys([1.5, 2.5, 3.5])

    def test_validate_keys_unsorted(self):
        with self.assertRaises(ValueError):
            validate_keys([30, 10, 20])

    def test_validate_keys_duplicates(self):
        # Default allows duplicates
        validated = validate_keys([10, 10, 20])
        self.assertEqual(len(validated), 3)

        # Reject duplicates when allow_duplicates=False
        with self.assertRaises(ValueError):
            validate_keys([10, 10, 20], allow_duplicates=False)

    def test_validate_keys_precision_limit(self):
        valid = np.array([MAX_EXACT_INTEGER - 1, MAX_EXACT_INTEGER], dtype=np.int64)
        validated = validate_keys(valid)
        self.assertEqual(validated[-1], MAX_EXACT_INTEGER)

        invalid = np.array([MAX_EXACT_INTEGER + 1], dtype=np.int64)
        with self.assertRaises(ValueError):
            validate_keys(invalid)

    def test_round_trip_with_header(self):
        keys = np.array([5, 12, 100, 543, 999999], dtype=np.int64)
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "test_data.bin"
            write_binary_keys(path, keys, include_header=True, write_metadata_json=True)

            # Check that binary file and json exist
            self.assertTrue(path.exists())
            self.assertTrue(path.with_suffix(".bin.json").exists())

            # Read back
            loaded = read_binary_keys(path, has_header=True)
            np.testing.assert_array_equal(keys, loaded)

    def test_round_trip_raw_no_header(self):
        keys = np.arange(100, 200, dtype=np.int64)
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "raw_data.bin"
            write_binary_keys(path, keys, include_header=False, write_metadata_json=False)

            loaded = read_binary_keys(path, has_header=False)
            np.testing.assert_array_equal(keys, loaded)

    def test_summary_statistics(self):
        keys = np.array([10, 20, 20, 30, 40], dtype=np.int64)
        summary = get_dataset_summary(keys)
        self.assertEqual(summary["num_keys"], 5)
        self.assertEqual(summary["unique_keys"], 4)
        self.assertTrue(summary["has_duplicates"])
        self.assertEqual(summary["min_key"], 10)
        self.assertEqual(summary["max_key"], 40)
        self.assertTrue(summary["is_sorted"])


if __name__ == "__main__":
    unittest.main()
