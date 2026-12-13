"""Per-HEALPix-order-3 (nside 8, NESTED) statistics of the UNIONS v2.0.1 release.

Reads the calibrated galaxy, star and PSF HATS catalogues and the footprint
masks, and writes `pixel_stats.npz`: per pixel galaxy counts, n_eff, the
one-point PSF leakage slope alpha (all galaxies and tomographic bin 4), PSF
FWHM percentiles from the reserve stars, and PSF-star counts.

alpha is the weighted least-squares slope of calibrated galaxy e on PSF e at
the galaxy, both components stacked with a free intercept per component; its
error is the heteroscedastic (sandwich) error from the residuals. No E-mode
statistic is computed.
"""

import glob
import json
import sys

import healpy as hp
import numpy as np
import pandas as pd

REL = "/project/rrg-kyi/cdaley/unions/data/v2.x/v2.0.1"
OUT = sys.argv[1]
NSIDE = 8
NPIX = hp.nside2npix(NSIDE)


def pix8(ra, dec):
    return hp.ang2pix(NSIDE, ra, dec, lonlat=True, nest=True)


def read(cat, cols):
    files = sorted(glob.glob(f"{REL}/catalogs/{cat}/dataset/Norder=*/Dir=*/*.parquet"))
    return pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)


def alpha_fit(pix, w, e1, e2, p1, p2):
    """Per-pixel one-point leakage slope, both components stacked."""
    sw = np.bincount(pix, w, NPIX)
    num = np.zeros(NPIX)
    den = np.zeros(NPIX)
    xt, yt = [], []
    for e, p in ((e1, p1), (e2, p2)):
        x = p - (np.bincount(pix, w * p, NPIX) / sw)[pix]
        y = e - (np.bincount(pix, w * e, NPIX) / sw)[pix]
        num += np.bincount(pix, w * x * y, NPIX)
        den += np.bincount(pix, w * x * x, NPIX)
        xt.append(x)
        yt.append(y)
    alpha = num / den
    var = np.zeros(NPIX)
    for x, y in zip(xt, yt):
        r = y - alpha[pix] * x
        var += np.bincount(pix, (w * x * r) ** 2, NPIX)
    return alpha, np.sqrt(var) / den


out = {}

# Footprint areas (nside 4096 RING -> parent order-3 NESTED pixel).
for name, fn in (("area", "footprint"), ("area_tomo", "footprint-tomo")):
    m = hp.read_map(f"{REL}/masks/{fn}-nside4096-ring.fits", dtype=np.float64)
    ipix = np.flatnonzero(m > 0)
    parent = hp.ring2nest(4096, ipix) >> (2 * (12 - 3))
    out[name] = np.bincount(parent, m[ipix], NPIX) * hp.nside2pixarea(4096, degrees=True)
print("area", out["area"].sum(), "tomo", out["area_tomo"].sum(), flush=True)

# Galaxies.
resp = json.load(open(f"{REL}/catalogs/response.json"))
R_all = np.array(resp["R"])
R_4 = np.array(resp["bins"]["records"]["4"]["R"])
g = read("calibrated", ["RA", "Dec", "e1", "e2", "w_des", "e1_PSF", "e2_PSF", "TOM_BIN_ID", "TILE_KEY"])
print("galaxies", len(g), flush=True)
pix = pix8(g.RA.to_numpy(), g.Dec.to_numpy())
w = g.w_des.to_numpy()
e1, e2 = g.e1.to_numpy(), g.e2.to_numpy()
p1, p2 = g.e1_PSF.to_numpy(), g.e2_PSF.to_numpy()
tb = g.TOM_BIN_ID.to_numpy()
out["n_gal"] = np.bincount(pix, minlength=NPIX)
out["sum_w"] = np.bincount(pix, w, NPIX)
out["sum_w2"] = np.bincount(pix, w * w, NPIX)
tomo = tb > 0
out["n_gal_tomo"] = np.bincount(pix[tomo], minlength=NPIX)
out["sum_w_tomo"] = np.bincount(pix[tomo], w[tomo], NPIX)
out["sum_w2_tomo"] = np.bincount(pix[tomo], w[tomo] ** 2, NPIX)
out["alpha"], out["alpha_err"] = alpha_fit(pix, w, e1, e2, p1, p2)
a, b = np.linalg.solve(R_4, R_all) @ np.vstack([e1, e2])  # bin-4 shear: R_4^-1 R_all e
s = tb == 4
out["n_gal_b4"] = np.bincount(pix[s], minlength=NPIX)
out["alpha_b4"], out["alpha_b4_err"] = alpha_fit(pix[s], w[s], a[s], b[s], p1[s], p2[s])
out["mean_psf_e1"] = np.bincount(pix, w * p1, NPIX) / out["sum_w"]
out["mean_psf_e2"] = np.bincount(pix, w * p2, NPIX) / out["sum_w"]
out["rms_psf_e"] = np.sqrt(np.bincount(pix, w * (p1**2 + p2**2), NPIX) / out["sum_w"])
# Whole-sample checks against the release's objectwise numbers.
out["alpha_global"] = alpha_fit(np.zeros(len(w), int), w, e1, e2, p1, p2)[0][0]
out["alpha_b4_global"] = alpha_fit(np.zeros(s.sum(), int), w[s], a[s], b[s], p1[s], p2[s])[0][0]
print("global alpha", out["alpha_global"], "bin4", out["alpha_b4_global"], flush=True)
keys, idx = np.unique(g.TILE_KEY.to_numpy(), return_index=True)
out["tile_keys_with_galaxies"] = keys
del g, e1, e2, p1, p2, a, b, w, tb, pix

# Reserve stars: PSF FWHM (arcsec) from HSM T_PSF (arcsec^2), FWHM = 2.3548 sqrt(T/2).
st = read("stars", ["RA", "DEC", "HSM_T_PSF", "HSM_FLAG_PSF", "HSM_FLAG_STAR"])
st = st[(st.HSM_FLAG_PSF == 0) & (st.HSM_FLAG_STAR == 0)]
spix = pix8(st.RA.to_numpy(), st.DEC.to_numpy())
fwhm = 2.3548 * np.sqrt(st.HSM_T_PSF.to_numpy() / 2)
out["n_star_entries"] = np.bincount(spix, minlength=NPIX)
for q in (10, 50, 90):
    out[f"fwhm_p{q}"] = np.full(NPIX, np.nan)
order = np.argsort(spix, kind="stable")
bounds = np.searchsorted(spix[order], np.arange(NPIX + 1))
for k in range(NPIX):
    v = fwhm[order[bounds[k] : bounds[k + 1]]]
    if len(v):
        for q in (10, 50, 90):
            out[f"fwhm_p{q}"][k] = np.percentile(v, q)
print("stars", len(st), "median fwhm", np.median(fwhm), flush=True)
del st

# Unique PSF stars.
ps = read("psf", ["RA", "Dec"])
out["n_psf_stars"] = np.bincount(pix8(ps.RA.to_numpy(), ps.Dec.to_numpy()), minlength=NPIX)
print("psf stars", len(ps), flush=True)

np.savez(OUT, **out)
