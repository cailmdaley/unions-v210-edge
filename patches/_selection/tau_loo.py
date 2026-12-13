"""Leave-one-out tau_0 / tau_2 of v2.0.1 with HEALPix order-3 pixels as jackknife patches.

tau_0 = <e_gal e_psf>, tau_2 = <e_gal (e_star - e_psf)> (xi_+ of the galaxy x
reserve-star cross-correlation; shear_psf_leakage conventions), for all
calibrated galaxies and for tomographic bin 4. Each order-3 NESTED pixel is one
TreeCorr patch, so the jackknife design matrix holds tau with that pixel left
out. Writes `tau_loo.npz`. Galaxy x star correlations only: no E-mode statistic.
"""

import glob
import json
import os
import sys

import healpy as hp
import numpy as np
import pandas as pd
import treecorr

REL = "/project/rrg-kyi/cdaley/unions/data/v2.x/v2.0.1"
OUT = sys.argv[1]
THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", 16))
CFG = dict(min_sep=1.0, max_sep=250.0, nbins=20, sep_units="arcmin", bin_slop=0.5,
           num_threads=THREADS, var_method="jackknife")


def read(cat, cols):
    files = sorted(glob.glob(f"{REL}/catalogs/{cat}/dataset/Norder=*/Dir=*/*.parquet"))
    return pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)


def pix8(ra, dec):
    return hp.ang2pix(8, ra, dec, lonlat=True, nest=True)


g = read("calibrated", ["RA", "Dec", "e1", "e2", "w_des", "TOM_BIN_ID"])
st = read("stars", ["RA", "DEC", "HSM_G1_PSF", "HSM_G2_PSF", "HSM_G1_STAR", "HSM_G2_STAR",
                    "HSM_T_PSF", "HSM_T_STAR", "HSM_FLAG_PSF", "HSM_FLAG_STAR"])
st = st[(st.HSM_FLAG_PSF == 0) & (st.HSM_FLAG_STAR == 0)
        & (np.abs(1 - st.HSM_T_PSF / st.HSM_T_STAR) < 0.3)]
gpix = pix8(g.RA.to_numpy(), g.Dec.to_numpy())
spix = pix8(st.RA.to_numpy(), st.DEC.to_numpy())
pixels = np.union1d(gpix, spix)
print("galaxies", len(g), "stars", len(st), "patches", len(pixels), flush=True)

resp = json.load(open(f"{REL}/catalogs/response.json"))
R_all = np.array(resp["R"])
R_4 = np.array(resp["bins"]["records"]["4"]["R"])

star_kw = dict(ra=st.RA.to_numpy(), dec=st.DEC.to_numpy(), ra_units="deg", dec_units="deg",
               patch=np.searchsorted(pixels, spix), npatch=len(pixels))
psf = treecorr.Catalog(g1=st.HSM_G1_PSF.to_numpy(), g2=st.HSM_G2_PSF.to_numpy(), **star_kw)
err = treecorr.Catalog(g1=(st.HSM_G1_STAR - st.HSM_G1_PSF).to_numpy(),
                       g2=(st.HSM_G2_STAR - st.HSM_G2_PSF).to_numpy(), **star_kw)
del st

out = {"pixels": pixels}
for name, sel, R in (("all", np.ones(len(g), bool), np.eye(2)), ("b4", g.TOM_BIN_ID.to_numpy() == 4, np.linalg.solve(R_4, R_all))):
    w = g.w_des.to_numpy()[sel]
    e = R @ np.vstack([g.e1.to_numpy()[sel], g.e2.to_numpy()[sel]])
    e -= (e * w).sum(1, keepdims=True) / w.sum()
    gal = treecorr.Catalog(ra=g.RA.to_numpy()[sel], dec=g.Dec.to_numpy()[sel], ra_units="deg",
                           dec_units="deg", g1=e[0], g2=e[1], w=w,
                           patch=np.searchsorted(pixels, gpix[sel]), npatch=len(pixels))
    for tau, stars in (("tau0", psf), ("tau2", err)):
        gg = treecorr.GGCorrelation(**CFG)
        gg.process(gal, stars)
        A, _ = gg.build_cov_design_matrix("jackknife", func=lambda c: c.xip)
        out[f"{name}_{tau}"] = gg.xip
        out[f"{name}_{tau}_loo"] = A
        out["theta"] = gg.meanr
        print(name, tau, "done", flush=True)
    del gal

np.savez(OUT, **out)
