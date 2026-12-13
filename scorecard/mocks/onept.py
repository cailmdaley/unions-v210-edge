"""One-point PSF leakage of pure-E twins, per HEALPix order-3 pixel.

    run.sh onept.py <release_dir> <seed> --placements N [--pixels P ...] [--out NAME]

The one-point slope of calibrated galaxy shape on the PSF ellipticity at the
galaxy, in one order-3 NESTED pixel (by galaxy position), is

    α = Σ w (x1 y1 + x2 y2) / Σ w (x1² + x2²),

with x = e_PSF and y = e, each minus its weighted mean over the pixel (the
estimator of ``stack2-candidates/scripts/04_1pt_vs_2pt_and_sky_alpha.py``).
A twin keeps the real positions, weights and PSF ellipticities and replaces
each shape with its real calibrated |e| turned to a random angle and sheared by
a GLASS sky (``twins.py``): no leakage, so its α scatters around zero by shape
noise and by chance alignment of cosmic shear with the PSF pattern. Each sky is
read at ``N`` rotated placements of each pixel (``twins.placements``).

Writes ``onept/<NAME>/sky_<seed>.npz``: ``pixels``, the data's α per pixel
(``data``), and the twins' α as ``(pixel, placement)`` (``twins``), with the
noise-only part (``noise``, same angles and no shear) beside it.
"""

import argparse
import time
from pathlib import Path

import healpy as hp
import numpy as np
import pyarrow.dataset as ds
from twins import POL_FACTOR, ROOT, placements

COLUMNS = ["RA", "Dec", "e1", "e2", "w_des", "e1_PSF", "e2_PSF", "TOM_BIN_ID"]


def alpha(w, e1, e2, p1, p2):
    """Weighted one-point slope of e on e_PSF, both centred; arrays may be 2D
    ``(realisation, galaxy)`` for ``e``."""
    sw = w.sum()
    x1 = p1 - np.sum(w * p1) / sw
    x2 = p2 - np.sum(w * p2) / sw
    num = np.sum(w * x1 * e1, axis=-1) + np.sum(w * x2 * e2, axis=-1)
    # Centring e changes nothing once x is centred: Σ w x ē = ē Σ w x = 0.
    return num / np.sum(w * (x1**2 + x2**2))


def load(release):
    table = ds.dataset(Path(release) / "catalogs/calibrated/dataset", format="parquet",
                       partitioning="hive").to_table(columns=COLUMNS)
    cat = {c: table[c].to_numpy() for c in COLUMNS}
    cat["pix"] = hp.ang2pix(8, cat["RA"], cat["Dec"], lonlat=True, nest=True)
    return cat


def pixel_twins(cat, sels, pixels, alm, seed, n, threads):
    """Data, twin and noise-only α of each pixel in ``pixels`` (galaxy
    indices ``sels``), reading the sky for all of them in one synthesis per
    tomographic bin."""
    from sp_validation.mocks.painted import evaluate_alm, rotate_positions, shear_alm

    ra_r, dec_r, turn, rows = [], [], [], []
    for sel, pixel in zip(sels, pixels):
        ra, dec = cat["RA"][sel].astype(float), cat["Dec"][sel].astype(float)
        # Pixels are diamonds, so their bounding caps overlap: a 4° gap suffices here.
        rotations, _ = placements(ra, dec, n, seed * 1000 + pixel, gap=4.0)
        for r in rotations:
            m = rotate_positions(ra, dec, r)
            ra_r.append(m[0])
            dec_r.append(m[1])
            turn.append(np.exp(-2j * m[2]))
        tom = cat["TOM_BIN_ID"][sel]
        rows.append(np.tile(np.where(tom > 0, tom - 1, 4), n))
    ra_r, dec_r, turn, rows = (np.concatenate(x) for x in (ra_r, dec_r, turn, rows))
    s = np.zeros(len(rows), complex)
    for r in np.unique(rows):
        pick = rows == r
        elm = shear_alm(alm[r])
        g = evaluate_alm(np.stack([elm, np.zeros_like(elm)]), ra_r[pick], dec_r[pick],
                         nthreads=threads)
        s[pick] = (g[0] + 1j * g[1]) * turn[pick]
    del ra_r, dec_r, turn, rows
    s = s.real + 1j * POL_FACTOR * s.imag
    out, start = [], 0
    for sel, pixel in zip(sels, pixels):
        size = len(sel)
        sp = s[start:start + size * n].reshape(n, size)
        start += size * n
        w = cat["w_des"][sel].astype(float)
        p1, p2 = cat["e1_PSF"][sel].astype(float), cat["e2_PSF"][sel].astype(float)
        rng = np.random.default_rng(np.random.SeedSequence([seed, pixel], spawn_key=(3,)))
        noise = np.hypot(cat["e1"][sel], cat["e2"][sel]).astype(float) * np.exp(
            2j * rng.uniform(0, np.pi, (n, size)))
        e = (sp + noise) / (1 + np.conj(sp) * noise)
        data = alpha(w, cat["e1"][sel].astype(float), cat["e2"][sel].astype(float), p1, p2)
        out.append((data, alpha(w, e.real, e.imag, p1, p2), alpha(w, noise.real, noise.imag, p1, p2)))
    return out


if __name__ == "__main__":
    import os

    parser = argparse.ArgumentParser()
    parser.add_argument("release")
    parser.add_argument("seed", type=int)
    parser.add_argument("--placements", type=int, default=10)
    parser.add_argument("--pixels", type=int, nargs="*")
    parser.add_argument("--min-galaxies", type=int, default=200_000)
    parser.add_argument("--out", default="all")
    parser.add_argument("--batch", type=int, default=150_000_000)
    args = parser.parse_args()
    threads = int(os.environ.get("OMP_NUM_THREADS", 1))
    start = time.perf_counter()
    cat = load(args.release)
    order = np.argsort(cat["pix"], kind="stable")
    counts = np.bincount(cat["pix"], minlength=768)
    edges = np.concatenate([[0], np.cumsum(counts)])
    pixels = args.pixels or [p for p in range(768) if counts[p] >= args.min_galaxies]
    print(f"[{time.perf_counter() - start:6.0f}s] {len(cat['pix'])} galaxies, {len(pixels)} pixels",
          flush=True)
    with np.load(ROOT / "skies" / f"sky_{args.seed:04d}.npz") as saved:
        alm = saved["alm"]
    data, twins, noise = [], [], []
    # Group pixels so each synthesis covers ~args.batch galaxy placements.
    groups, cur = [], []
    for p in pixels:
        cur.append(p)
        if sum(counts[q] for q in cur) * args.placements >= args.batch:
            groups.append(cur)
            cur = []
    groups += [cur] if cur else []
    for group in groups:
        sels = [order[edges[p]:edges[p + 1]] for p in group]
        for p, sel, (d, t, n) in zip(group, sels, pixel_twins(cat, sels, group, alm, args.seed,
                                                              args.placements, threads)):
            data.append(d)
            twins.append(t)
            noise.append(n)
            print(f"[{time.perf_counter() - start:6.0f}s] pixel {p}: {len(sel)} gal, data "
                  f"{d:+.4f}, twins {t.mean():+.4f} ± {t.std():.4f}", flush=True)
    out = ROOT / "onept" / args.out
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"sky_{args.seed:04d}.npz", pixels=np.array(pixels), n_gal=counts[pixels],
             data=np.array(data), twins=np.array(twins), noise=np.array(noise))
