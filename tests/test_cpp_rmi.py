"""
Cross-checks the C++ RMI container (cpp/include/rmi.hpp) against the Python RMI.

For a trained + exported model, the C++ `test_rmi --dump` output must match Python
exactly on leaf routing, integer prediction and search window, and the C++ lookup
must equal numpy.searchsorted (lower_bound) for both hit and miss queries.

Skipped automatically when no C++ compiler / make is available.
"""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from datasets.generate_synthetic import generate_lognormal_keys, generate_queries
from datasets.io_utils import write_binary_keys
from datasets.process_osm import generate_synthetic_osm_keys
from training.export_rmi import export_rmi
from training.train_rmi import RMI

ROOT = Path(__file__).resolve().parent.parent
TEST_BIN = ROOT / "build" / "test_rmi"


def build_cpp():
    if shutil.which("make") is None or shutil.which("c++") is None:
        return False
    result = subprocess.run(["make", "build/test_rmi"], cwd=ROOT, capture_output=True, text=True)
    return result.returncode == 0 and TEST_BIN.exists()


@unittest.skipUnless(build_cpp(), "C++ toolchain not available")
class TestCppRmi(unittest.TestCase):

    def test_builtin_cpp_tests(self):
        result = subprocess.run([str(TEST_BIN)], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def _cross_check(self, keys, num_leaf_models):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            rmi = RMI(num_leaf_models=num_leaf_models)
            rmi.train(keys)
            export_rmi(rmi, tmp / "model.json")

            hits = generate_queries(keys, 2000, hit_fraction=1.0, seed=1)
            misses = generate_queries(keys, 2000, hit_fraction=0.0, seed=2)
            edges = np.array([keys[0] - 10, keys[0], keys[-1], keys[-1] + 10], dtype=np.int64)
            queries = np.concatenate([hits, misses, edges])

            write_binary_keys(tmp / "data.bin", keys, write_metadata_json=False)
            write_binary_keys(tmp / "q.bin", queries, write_metadata_json=False, strict_sorted=False)

            subprocess.run(
                [str(TEST_BIN), "--dump", "--data", str(tmp / "data.bin"),
                 "--model", str(tmp / "model.json"), "--queries", str(tmp / "q.bin"),
                 "--out", str(tmp / "out.csv")],
                cwd=ROOT, check=True, capture_output=True,
            )
            out = np.loadtxt(tmp / "out.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)

            expected_lookup = np.searchsorted(keys, queries, side="left")
            for row, q, exp in zip(out, queries, expected_lookup):
                key, leaf, pred, lower, upper, lookup = (int(v) for v in row)
                self.assertEqual(key, int(q))
                py_leaf = rmi.route(q, rmi.num_keys)
                self.assertEqual(leaf, py_leaf, f"leaf for key {q}")
                if rmi.error_bounds[py_leaf] is not None:
                    self.assertEqual(pred, rmi.predicted_position(q, py_leaf), f"prediction for key {q}")
                self.assertEqual((lower, upper), rmi.get_search_range(q), f"window for key {q}")
                self.assertEqual(lookup, int(exp), f"lookup for key {q}")

            # Full check: every dataset key + both query files against std::lower_bound.
            write_binary_keys(tmp / "hits.bin", hits, write_metadata_json=False, strict_sorted=False)
            write_binary_keys(tmp / "misses.bin", misses, write_metadata_json=False, strict_sorted=False)
            result = subprocess.run(
                [str(TEST_BIN), "--data", str(tmp / "data.bin"), "--model", str(tmp / "model.json"),
                 "--queries", str(tmp / "hits.bin"), "--queries", str(tmp / "misses.bin")],
                cwd=ROOT, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_lognormal_matches_python(self):
        keys = generate_lognormal_keys(n_keys=50_000, seed=3)
        for m in (1, 10, 1000, 20_000):
            with self.subTest(num_leaf_models=m):
                self._cross_check(keys, m)

    def test_osm_matches_python(self):
        keys = generate_synthetic_osm_keys(n_keys=50_000, seed=4)
        self._cross_check(keys, 500)

    def test_duplicates_and_negative_keys(self):
        rng = np.random.default_rng(5)
        keys = np.sort(rng.integers(-5_000, 5_000, size=20_000)).astype(np.int64)
        self._cross_check(keys, 64)


if __name__ == "__main__":
    unittest.main()
