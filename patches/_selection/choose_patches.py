"""Write patches/<name>/tiles.txt for the proposed first patches.

A pixel patch is every v2.0.1 tile (a tile holding calibrated galaxies) whose
centre falls in the order-3 NESTED pixel. A custom block grows from seed tiles:
`buffer` adds the tiles nearest the seed set; `sharp` grows contiguously, each
step adding the frontier tile (centre within 0.75 deg of the block) with the
smallest median PSF FWHM.
"""

from pathlib import Path

import healpy as hp
import numpy as np
import pandas as pd

from tiles import blitz, centre, pix8

D = Path(__file__).parent
ts = pd.read_csv(D / "tile_stats.csv", dtype={"tile": str})
ts = ts[ts.n_gal > 0].reset_index(drop=True)
ra, dec = centre(ts.tile)
vec = hp.ang2vec(ra, dec, lonlat=True)
pix = pix8(ts.tile)
N = 215


def pixel(p):
    return list(ts.tile[pix == p])


def dist_to(seed):
    s = vec[ts.tile.isin(seed).to_numpy()]
    return np.degrees(np.arccos(np.clip(vec @ s.T, -1, 1))).min(1)


def buffer(seed, n=N):
    return list(ts.tile[np.argsort(dist_to(seed), kind="stable")[:n]])


def sharp(seed, n=N):
    near = np.flatnonzero(dist_to(seed) < 8)
    fwhm = ts.fwhm_p50.fillna(9).to_numpy()[near]
    d = np.degrees(np.arccos(np.clip(vec[near] @ vec[near].T, -1, 1)))
    inb = ts.tile.iloc[near].isin(seed).to_numpy().copy()
    while inb.sum() < n:
        front = np.flatnonzero(~inb & (d[:, inb].min(1) < 0.75))
        inb[front[np.argmin(fwhm[front])]] = True
    return list(ts.tile.iloc[near[inb]])


canary_box = list(ts.tile[(ra >= 330) & (ra <= 334) & (dec >= 25) & (dec <= 27)])

PATCHES = {
    "hscz-blitz": buffer(blitz()),
    "canary-sharp": sharp(canary_box),
    "calum-p178": pixel(178),
    "leak-p182": pixel(182),
    "stars-p148": pixel(148),
    "seeing-p125": pixel(125),
    "leak-p174": pixel(174),
    "leak-p180": pixel(180),
    "negalpha-p85": pixel(85),
    "negalpha-p165": pixel(165),
    "sharp-p151": pixel(151),
    "south-p40": pixel(40),
    "clean-p172": pixel(172),
    "negalpha-p87": pixel(87),
    "hscz-p92": pixel(92),
}

if __name__ == "__main__":
    for name, tiles in PATCHES.items():
        out = D.parent / name
        out.mkdir(exist_ok=True)
        (out / "tiles.txt").write_text("".join(f"{t}\n" for t in sorted(tiles)))
        s = ts[ts.tile.isin(tiles)]
        r, d = centre(s.tile)
        print(f"{name:16s} n={len(tiles):3d} RA {r.min():.1f}-{r.max():.1f} Dec {d.min():.1f}-{d.max():.1f} "
              f"fwhm med {s.fwhm_p50.median():.3f} tomo-tile frac {(s.n_tomo > 0).mean():.2f} "
              f"pixels {sorted(set(pix8(s.tile).tolist()))}")
