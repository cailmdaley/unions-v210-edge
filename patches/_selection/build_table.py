"""Assemble pixels.csv from pixel_stats.npz, tau_loo.npz and the tile sets."""

from collections import Counter
from pathlib import Path

import healpy as hp
import numpy as np
import pandas as pd

from tiles import blitz, centre, hscz, p3_rows_277_296, pix8, snapshot

D = Path(__file__).parent
s = dict(np.load(D / "pixel_stats.npz"))
pixels = np.flatnonzero(s["n_gal"] > 0)
ra, dec = hp.pix2ang(8, pixels, nest=True, lonlat=True)
l, b = hp.Rotator(coord=["C", "G"])(ra, dec, lonlat=True)

snap = snapshot()
keys = set(s["tile_keys_with_galaxies"].tolist())
with_gal = [t for t in snap if int(t.replace(".", "")) in keys]
tra, tdec = centre(snap)
canary = [t for t, r, d in zip(snap, tra, tdec) if 330 <= r <= 334 and 25 <= d <= 27]


def count(tiles):
    c = Counter(pix8(tiles).tolist())
    return [c.get(p, 0) for p in pixels]


area = s["area"][pixels]
arcmin2 = area * 3600
t = pd.DataFrame({
    "pix_nest": pixels,
    "pix_ring": hp.nest2ring(8, pixels),
    "ra_c": ra.round(3),
    "dec_c": dec.round(3),
    "gal_b": b.round(2),
    "n_tiles_snap": count(snap),
    "n_tiles_v201": count(with_gal),
    "area_deg2": area.round(2),
    "frac_tomo": (s["area_tomo"][pixels] / area).round(3),
    "n_tiles_hscz": count(hscz()),
    "n_tiles_blitz72": count(blitz()),
    "n_tiles_calum_superset": count(p3_rows_277_296()),
    "n_tiles_canary_box": count(canary),
    "fwhm_p50": s["fwhm_p50"][pixels].round(3),
    "fwhm_p10": s["fwhm_p10"][pixels].round(3),
    "fwhm_p90": s["fwhm_p90"][pixels].round(3),
    "psf_stars_per_deg2": (s["n_psf_stars"][pixels] / area).round(1),
    "n_gal": s["n_gal"][pixels],
    "n_gal_per_arcmin2": (s["n_gal"][pixels] / arcmin2).round(3),
    "n_eff": (s["sum_w"][pixels] ** 2 / s["sum_w2"][pixels] / arcmin2).round(3),
    "n_eff_tomo": (s["sum_w_tomo"][pixels] ** 2 / np.maximum(s["sum_w2_tomo"][pixels], 1e-30)
                   / np.maximum(s["area_tomo"][pixels] * 3600, 1e-30)).round(3),
    "n_gal_b4": s["n_gal_b4"][pixels],
    "alpha": s["alpha"][pixels].round(4),
    "alpha_err": s["alpha_err"][pixels].round(4),
    "alpha_b4": s["alpha_b4"][pixels].round(4),
    "alpha_b4_err": s["alpha_b4_err"][pixels].round(4),
    "rms_psf_e": s["rms_psf_e"][pixels].round(4),
})
t.loc[t.area_deg2 == 0, ["frac_tomo", "psf_stars_per_deg2", "n_gal_per_arcmin2", "n_eff"]] = np.nan
t.loc[t.n_gal_b4 < 1000, ["alpha_b4", "alpha_b4_err"]] = np.nan

# Leave-one-out tau: per pixel, its share of the jackknife variance (averaged over
# the 20 theta bins, each bin normalised to its total) and its pull
# (tau_full - tau_without_pixel) / sigma_JK averaged over theta.
if (D / "tau_loo.npz").exists():
    tl = dict(np.load(D / "tau_loo.npz"))
    idx = np.searchsorted(tl["pixels"], pixels)
    ok = tl["pixels"][np.minimum(idx, len(tl["pixels"]) - 1)] == pixels
    n = len(tl["pixels"])
    for k in ("all_tau0", "all_tau2", "b4_tau0", "b4_tau2"):
        A = tl[f"{k}_loo"]
        dev = A - A.mean(0)
        sq = dev**2
        sigma = np.sqrt((n - 1) / n * sq.sum(0))
        share = (sq / sq.sum(0)).mean(1)
        pull = ((tl[k] - A) / sigma).mean(1)
        t[f"{k}_jkvar_share"] = np.where(ok, share[np.minimum(idx, n - 1)], np.nan).round(4)
        t[f"{k}_pull"] = np.where(ok, pull[np.minimum(idx, n - 1)], np.nan).round(3)

t.to_csv(D / "pixels.csv", index=False)
print(t.to_string(max_rows=300))
print("total area", t.area_deg2.sum(), "tomo", (t.area_deg2 * t.frac_tomo).sum(),
      "tiles snap", t.n_tiles_snap.sum(), "v201", t.n_tiles_v201.sum(), "gal", t.n_gal.sum())
