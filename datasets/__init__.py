"""
Datasets package for generating, processing, and loading benchmark datasets.
"""

from datasets.io_utils import (
    validate_keys,
    get_dataset_summary,
    write_binary_keys,
    read_binary_keys,
    MAX_EXACT_INTEGER,
)
from datasets.generate_synthetic import (
    generate_lognormal_keys,
    generate_uniform_keys,
    generate_queries,
    generate_and_save_dataset,
)
from datasets.process_osm import (
    longitude_to_int64,
    int64_to_longitude,
    process_osm_longitudes,
    generate_synthetic_osm_keys,
    create_and_save_osm_dataset,
    OSM_SCALE_FACTOR,
    OSM_OFFSET,
)

__all__ = [
    "validate_keys",
    "get_dataset_summary",
    "write_binary_keys",
    "read_binary_keys",
    "MAX_EXACT_INTEGER",
    "generate_lognormal_keys",
    "generate_uniform_keys",
    "generate_queries",
    "generate_and_save_dataset",
    "longitude_to_int64",
    "int64_to_longitude",
    "process_osm_longitudes",
    "generate_synthetic_osm_keys",
    "create_and_save_osm_dataset",
    "OSM_SCALE_FACTOR",
    "OSM_OFFSET",
]
