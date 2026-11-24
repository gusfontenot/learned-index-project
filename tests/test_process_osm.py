import tempfile
import unittest
from pathlib import Path
import numpy as np

from datasets.process_osm import (
    longitude_to_int64,
    int64_to_longitude,
    extract_longitudes_from_csv,
    process_osm_longitudes,
    generate_synthetic_osm_keys,
    create_and_save_osm_dataset,
    OSM_SCALE_FACTOR,
    OSM_OFFSET,
)
from datasets.io_utils import read_binary_keys, MAX_EXACT_INTEGER


class TestProcessOSM(unittest.TestCase):

    def test_coordinate_conversion(self):
        lon = -84.2807  # Tallahassee longitude
        k = longitude_to_int64(lon)
        self.assertGreater(k, 0)
        self.assertLessEqual(k, MAX_EXACT_INTEGER)

        recovered_lon = int64_to_longitude(k)
        self.assertAlmostEqual(lon, recovered_lon, places=6)

    def test_extract_longitudes_from_csv(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_file = Path(tmp_dir) / "features.csv"
            with csv_file.open("w", encoding="utf-8") as f:
                f.write("id,latitude,longitude,name\n")
                f.write("1,30.4383,-84.2807,FSU\n")
                f.write("2,25.7617,-80.1918,Miami\n")
                f.write("3,28.5383,-81.3792,Orlando\n")

            lons = extract_longitudes_from_csv(csv_file)
            self.assertEqual(len(lons), 3)
            self.assertAlmostEqual(lons[0], -84.2807)
            self.assertAlmostEqual(lons[1], -80.1918)
            self.assertAlmostEqual(lons[2], -81.3792)

            keys = process_osm_longitudes(lons, unique=True)
            self.assertEqual(len(keys), 3)
            # Keys should be sorted in ascending order
            self.assertTrue(np.all(keys[1:] > keys[:-1]))

    def test_generate_synthetic_osm_keys(self):
        n_keys = 5000
        keys = generate_synthetic_osm_keys(n_keys=n_keys, unique=True, seed=42)

        self.assertEqual(len(keys), n_keys)
        self.assertEqual(keys.dtype, np.int64)
        self.assertTrue(np.all(keys[1:] > keys[:-1]))
        self.assertGreaterEqual(keys[0], 0)
        self.assertLessEqual(keys[-1], MAX_EXACT_INTEGER)

    def test_create_and_save_osm_dataset(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            data_file, hit_file, miss_file = create_and_save_osm_dataset(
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

            keys = read_binary_keys(data_file, has_header=True)
            self.assertEqual(len(keys), 1000)
            self.assertTrue(np.all(keys[1:] > keys[:-1]))


if __name__ == "__main__":
    unittest.main()
