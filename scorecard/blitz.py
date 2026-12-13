"""The blitz's per-wave benchmark on any patch: the data-only tests.

``run2-hscz-blitz/scripts/benchmark_wave.py`` measures what needs more than a
calibrated catalogue: single-epoch intra-CCD B-modes (constant, linear,
quadratic terms of the leave-one-out residual on each CCD, from the
single-epoch refits), the shape-noise-cancelled ``g_r − g_z`` tests against
HSC z shapes (``analyses/hsc-z-pilot`` tiles), same-pixel ⟨e·P⟩ and the
multi-epoch intra-CCD ``(γ_r − γ_z)`` terms. This runs it unchanged on a
patch's tiles and a run directory (the blitz's or the kit's collected
layout: ``shard_*/products``, ``shard_*/single_epoch``), with the patch's tile
list in place of the blitz manifest. Tiles without HSC z shapes are skipped
by the HSC z tests. ``--mode v2`` measures the v2.0.0 shapes the HSC z pilot
matched (v2.0.1 keeps those shapes and changes cuts and response).

    python -m scorecard.blitz --tiles T.txt --run-dir DIR --name stack-1 --out results/stack-1/<patch>
    python -m scorecard.blitz --tiles T.txt --mode v2 --name v2 --out results/v2.0.1/<patch>
"""

import argparse
import importlib.util
import shutil
import sys
from pathlib import Path

from . import catalogues

BLITZ = catalogues.UNIONS / "analyses/run2-hscz-blitz"


def load_benchmark():
    spec = importlib.util.spec_from_file_location("benchmark_wave", BLITZ / "scripts/benchmark_wave.py")
    bw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bw)
    return bw


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tiles", required=True)
    p.add_argument("--run-dir", default="")
    p.add_argument("--mode", choices=["shapepipe", "v2"], default="shapepipe")
    p.add_argument("--name", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--nrot-harm", type=int, default=50)
    p.add_argument("--nrot-cfg", type=int, default=30)
    a = p.parse_args(argv)

    bw = load_benchmark()
    tids = catalogues.read_tiles(a.tiles)
    have = [t for t in tids if (bw.HSC_DIR / "results/tiles" / f"{t}.npz").exists()]
    print(f"{len(have)} of {len(tids)} tiles have HSC z shapes", flush=True)
    tints = sorted(int(t.split(".")[0]) * 1000 + int(t.split(".")[1]) for t in tids)
    ra, dec = catalogues.patch_points(tids)
    man = {"tiles": {t: {} for t in tids},
           "summary": {"area_full_deg2": 0.2439 * len(tids),
                       "ra_range": [float(ra.min()), float(ra.max())],
                       "dec_range": [float(dec.min()), float(dec.max())]}}
    bw.load_patch_manifest = lambda: (man, tids, tints)
    load_hsc = bw.load_hscz_reference
    bw.load_hscz_reference = lambda _tids: load_hsc(have)
    out = Path(a.out)
    bw.HERE = out
    (out / "results").mkdir(parents=True, exist_ok=True)
    sys.argv = ["benchmark_wave", "--wave", a.name, "--mode", a.mode, "--run-dir", a.run_dir,
                "--threads", str(a.threads), "--nrot-harm", str(a.nrot_harm), "--nrot-cfg", str(a.nrot_cfg)]
    bw.main()
    shutil.move(out / "results" / f"scorecard_{a.name}.json", out / f"blitz_{a.name}.json")
    (out / "results").rmdir()


if __name__ == "__main__":
    main()
