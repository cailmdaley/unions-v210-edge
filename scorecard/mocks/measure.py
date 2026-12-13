"""Provisional twin measurement: fine-grid ξ±, object-wise α and mean shear.

    run.sh measure.py <geometry.npz> <name> <seed> [--variant clean|alpha|bmode]

Until the scorecard publishes its catalogue-in, data-vectors-out function, this
measures what checks the twins themselves: per sample (tomographic bins and
the whole patch) the weighted mean shear is subtracted, as cosmo_val does, and
ξ± go on the release's integration grid (0.08-300', 1000 log bins), from which
COSEBIs and pure E/B are fixed linear maps (``sp_validation.b_modes``). The
object-wise leakage is ``α = Re Σ w e conj(e_PSF) / Σ w |e_PSF|²``.

Variants add to the clean twin ``alpha * e_PSF`` (``ALPHA``) or the sky's pure
B field times ``B_SCALE`` (``twins.compose``).
"""

import argparse
import time

import numpy as np
from twins import ROOT, compose, load_geometry

ALPHA = 0.03
B_SCALE = 0.3
VARIANTS = {"clean": {}, "alpha": {"alpha": ALPHA}, "bmode": {"b_scale": B_SCALE}}
GRID = dict(min_sep=0.08, max_sep=300.0, nbins=1000)


def samples(tom):
    """Index arrays of each tomographic bin present, then of the whole patch."""
    out = {f"bin{b}": np.flatnonzero(tom == b) for b in np.unique(tom) if b > 0}
    out["all"] = np.arange(len(tom))
    return out


def measure(geo, e1, e2, threads):
    import treecorr

    result = {}
    for name, idx in samples(geo["tom_bin"]).items():
        w = geo["w"][idx]
        g1, g2 = e1[idx], e2[idx]
        mean = np.average(g1, weights=w), np.average(g2, weights=w)
        p = geo["e1_psf"][idx] + 1j * geo["e2_psf"][idx]
        e = g1 + 1j * g2
        cat = treecorr.Catalog(
            ra=geo["ra"][idx],
            dec=geo["dec"][idx],
            w=w,
            g1=g1 - mean[0],
            g2=g2 - mean[1],
            ra_units="deg",
            dec_units="deg",
        )
        gg = treecorr.GGCorrelation(
            **GRID, sep_units="arcmin", bin_slop=1.0, num_threads=threads
        )
        gg.process(cat)
        result[name] = dict(
            xip=gg.xip,
            xim=gg.xim,
            weight=gg.weight,
            meanr=gg.meanr,
            alpha=np.sum(w * (e * np.conj(p)).real) / np.sum(w * np.abs(p) ** 2),
            mean_e1=mean[0],
            mean_e2=mean[1],
        )
    return result


if __name__ == "__main__":
    import os

    parser = argparse.ArgumentParser()
    parser.add_argument("geometry")
    parser.add_argument("name")
    parser.add_argument("seed", type=int)
    parser.add_argument("--variant", default="clean", choices=VARIANTS)
    args = parser.parse_args()
    threads = int(os.environ.get("OMP_NUM_THREADS", 1))
    start = time.perf_counter()
    geo = load_geometry(args.geometry)
    with np.load(ROOT / "twins" / args.name / f"sky_{args.seed:04d}.npz") as saved:
        twin = {key: saved[key] for key in ("e1", "e2", "b1", "b2")}
    per = []
    for k in range(len(twin["e1"])):
        per.append(measure(geo, *compose(geo, twin, k, **VARIANTS[args.variant]), threads))
        print(f"[{time.perf_counter() - start:6.0f}s] placement {k}", flush=True)
    out = ROOT / "measured" / args.name / args.variant
    out.mkdir(parents=True, exist_ok=True)
    arrays = {
        f"{sample}_{key}": np.array([p[sample][key] for p in per])
        for sample in per[0]
        for key in per[0][sample]
    }
    np.savez(out / f"sky_{args.seed:04d}.npz", **arrays)
