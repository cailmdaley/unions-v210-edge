"""Measure a real patch catalogue, blinded, exactly as twins are measured.

    run.sh measure_patch.py <patch_dir> <out.json> [--nz DIR]

The data point a twin ensemble is compared with; the scorecard's ``score.py``
makes the same call for its old and new catalogues.
"""

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
from measure_twins import NZ, default

from scorecard import measure

parser = argparse.ArgumentParser()
parser.add_argument("patch")
parser.add_argument("out")
parser.add_argument("--nz", default=NZ)
args = parser.parse_args()
start = time.perf_counter()
gal = pd.read_parquet(Path(args.patch) / "galaxies.parquet")
stars = pd.read_parquet(Path(args.patch) / "stars.parquet")
result = measure.measure(gal, stars, measure.release_theory(args.nz, None),
                         threads=int(os.environ.get("OMP_NUM_THREADS", 1)))
Path(args.out).write_text(json.dumps(result, default=default))
print(f"{time.perf_counter() - start:.0f}s")
