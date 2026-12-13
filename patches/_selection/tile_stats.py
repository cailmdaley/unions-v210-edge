"""Per-tile v2.0.1 numbers used to shape custom tile blocks: `tile_stats.csv`.

Galaxy and tomographic-galaxy counts by TILE_KEY, and reserve-star PSF FWHM
percentiles with each star assigned to the tile whose centre grid cell holds it
(shapepipe.utilities.cfis.get_tile_number_from_coord).
"""

import glob
import sys

import numpy as np
import pandas as pd

REL = "/project/rrg-kyi/cdaley/unions/data/v2.x/v2.0.1"


def read(cat, cols):
    files = sorted(glob.glob(f"{REL}/catalogs/{cat}/dataset/Norder=*/Dir=*/*.parquet"))
    return pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)


g = read("calibrated", ["TILE_KEY", "TOM_BIN_ID"])
gal = g.groupby("TILE_KEY").agg(n_gal=("TOM_BIN_ID", "size"), n_tomo=("TOM_BIN_ID", lambda b: (b > 0).sum()))
del g

st = read("stars", ["RA", "DEC", "HSM_T_PSF", "HSM_FLAG_PSF", "HSM_FLAG_STAR"])
st = st[(st.HSM_FLAG_PSF == 0) & (st.HSM_FLAG_STAR == 0)]
yi = np.rint((st.DEC.to_numpy() + 90) * 2).astype(int)
xi = np.rint(st.RA.to_numpy() * np.cos(np.radians(st.DEC.to_numpy())) * 2).astype(int) % 720
st = pd.DataFrame({"TILE_KEY": xi * 1000 + yi, "fwhm": 2.3548 * np.sqrt(st.HSM_T_PSF.to_numpy() / 2)})
fw = st.groupby("TILE_KEY").fwhm.agg(n_star="size", fwhm_p10=lambda f: np.percentile(f, 10),
                                     fwhm_p50="median")
t = gal.join(fw, how="outer").reset_index()
t.insert(0, "tile", [f"{k // 1000:03d}.{k % 1000:03d}" for k in t.TILE_KEY])
t.drop(columns="TILE_KEY").to_csv(sys.argv[1], index=False, float_format="%.4g")
