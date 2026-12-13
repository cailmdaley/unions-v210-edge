"""selection.png: order-3 pixels coloured by median PSF FWHM, with the selection overlays."""

from pathlib import Path

import healpy as hp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle

from tiles import blitz, centre, hscz, p3_rows_277_296

D = Path(__file__).parent
PATCHES = D.parent
t = pd.read_csv(D / "pixels.csv")

tomo = hp.read_map("/project/rrg-kyi/cdaley/unions/data/v2.x/v2.0.1/masks/footprint-tomo-nside4096-ring.fits")
tomo = hp.ud_grade(np.where(tomo > 0, 1.0, 0.0), 128)
gra, gdec = np.meshgrid(np.linspace(0, 360, 1441), np.linspace(-10, 90, 401))
tgrid = tomo[hp.ang2pix(128, gra, gdec, lonlat=True)]

caps = {"North cap": (95, 275, 20, 85), "South cap": (-45, 50, -5, 45)}  # RA, wrapped for the south
fig, axes = plt.subplots(2, 1, figsize=(16, 15), gridspec_kw={"height_ratios": [1.15, 1]})
norm = plt.Normalize(0.55, 0.9)
cmap = plt.get_cmap("viridis_r")


def wrap(ra, lo):
    return np.where(ra < lo, ra + 360, ra) if lo >= 0 else np.where(ra > 180, ra - 360, ra)


patches = sorted(p for p in PATCHES.iterdir() if (p / "tiles.txt").exists())
for ax, (title, (r0, r1, d0, d1)) in zip(axes, caps.items()):
    polys, cols = [], []
    for _, row in t.iterrows():
        v = hp.boundaries(8, int(row.pix_nest), step=8, nest=True)
        pra, pdec = hp.vec2ang(v.T, lonlat=True)
        pra = wrap(pra, r0)
        if pra.max() - pra.min() > 180:
            continue
        polys.append(np.c_[pra, pdec])
        cols.append(cmap(norm(row.fwhm_p50)))
        c = wrap(np.array([row.ra_c]), r0)[0]
        if r0 <= c <= r1 and d0 <= row.dec_c <= d1:
            ax.text(c, row.dec_c, int(row.pix_nest), ha="center", va="center", fontsize=6.5,
                    color="k" if norm(row.fwhm_p50) < 0.6 else "w")
    ax.add_collection(PolyCollection(polys, facecolors=cols, edgecolors="0.6", lw=0.4, alpha=0.9))
    ax.contour(wrap(gra, r0) if r0 >= 0 else gra, gdec, tgrid, levels=[0.5], colors="red", linewidths=1.0)
    if r0 < 0:  # draw the wrapped half too
        ax.contour(gra - 360, gdec, tgrid, levels=[0.5], colors="red", linewidths=1.0)
    for tiles, kw in ((hscz(), dict(s=3, c="orange", label="HSC-z tiles (526)")),
                      (blitz(), dict(s=6, c="magenta", label="blitz 72 tiles")),
                      (p3_rows_277_296(), dict(s=2, c="cyan", label="Calum region superset: P3 rows 277-296"))):
        ra, dec = centre(tiles)
        ax.scatter(wrap(ra, r0), dec, marker="s", lw=0, **kw)
    ax.add_patch(Rectangle((wrap(np.array([330.0]), r0)[0], 25), 4, 2, fill=False, ec="red", lw=2, ls="--"))
    ax.plot([210.8], [54.35], "r*", ms=10) if r0 >= 0 else None
    for p in patches:
        ids = [x.strip() for x in open(p / "tiles.txt") if x.strip()]
        ra, dec = centre(ids)
        ra = wrap(ra, r0)
        if not ((ra > r0) & (ra < r1)).any():
            continue
        ax.scatter(ra, dec, s=1.5, c="k", marker=".", lw=0)
        ax.text(np.median(ra), dec.max() + 0.8, p.name, ha="center", fontsize=8, weight="bold",
                bbox=dict(fc="w", ec="k", lw=0.5, pad=1))
    ax.set_xlim(r1, r0)
    ax.set_ylim(d0, d1)
    ax.set_xlabel("RA [deg]" + (" (negative = RA - 360)" if r0 < 0 else ""))
    ax.set_ylabel("Dec [deg]")
    ax.set_title(f"{title}: HEALPix order-3 (nside 8, NESTED ids) coloured by median PSF FWHM; "
                 "red line = v2.0.1 tomographic footprint; dashed box = South Cap canary; star = M101")
    ax.set_aspect(1 / np.cos(np.radians((d0 + d1) / 2)))
axes[0].legend(loc="lower left", markerscale=4, fontsize=9)
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
fig.colorbar(sm, ax=axes, shrink=0.6, label="median PSF FWHM of reserve stars [arcsec]")
fig.savefig(D / "selection.png", dpi=110, bbox_inches="tight")
