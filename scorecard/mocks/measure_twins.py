"""Measure twins with the scorecard's own function, as the data are measured.

    run.sh measure_twins.py <patch_dir> <name> <seed> <variant> [--nz DIR] [--first K --count N]

Each placement of ``twins/<name>/sky_<seed>.npz`` is composed into the patch
catalogue (``twins.compose``) and passed with the patch's real stars to
``scorecard.measure.measure`` unblinded (twins carry no real shear), skipping
the star-only part, which is the same for every twin. One JSON per twin goes
to ``measured/<name>/<variant>/sky_<seed>_<k>.json``.

Variants: ``clean``; ``alpha`` adds ``ALPHA * e_PSF``; ``bmode`` adds
``B_SCALE`` times the sky's pure-B field (C_BB = B_SCALE² × 10⁻⁹
exp[−(ℓ/2000)²]).
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from twins import ROOT, compose, load_patch, load_twin

from scorecard import measure

ALPHA = 0.03
B_SCALE = 0.3
VARIANTS = {"clean": {}, "alpha": {"alpha": ALPHA}, "bmode": {"b_scale": B_SCALE}}
NZ = "/project/def-sfabbro/cdaley/unions/data/v2.x/v2.0.0/nz"


def default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("patch")
    parser.add_argument("name")
    parser.add_argument("seed", type=int)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("--nz", default=NZ)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--nrot", type=int, default=20)
    args = parser.parse_args()
    threads = int(os.environ.get("OMP_NUM_THREADS", 1))
    start = time.perf_counter()
    gal = load_patch(args.patch)
    stars = pd.read_parquet(Path(args.patch) / "stars.parquet")
    theory = measure.release_theory(args.nz, None)
    twin = load_twin(args.name, args.seed)
    out = ROOT / "measured" / args.name / args.variant
    out.mkdir(parents=True, exist_ok=True)
    workspaces = {}  # one pseudo-Cℓ coupling per sample, shared by every twin
    stop = len(twin["s1"]) if args.count is None else args.first + args.count
    for k in range(args.first, min(stop, len(twin["s1"]))):
        path = out / f"sky_{args.seed:04d}_{k:03d}.json"
        if path.exists():
            continue
        mock = compose(gal, twin, k, **VARIANTS[args.variant])
        result = measure.measure(
            mock, stars, theory, blind=False, threads=threads, nrot=args.nrot,
            parts=("shear", "leakage", "bmodes"), workspaces=workspaces,
        )
        result["twin"] = dict(seed=args.seed, placement=k, variant=args.variant,
                              **VARIANTS[args.variant])
        path.with_suffix(".tmp").write_text(json.dumps(result, default=default))
        path.with_suffix(".tmp").replace(path)
        print(f"[{time.perf_counter() - start:6.0f}s] placement {k}", flush=True)
