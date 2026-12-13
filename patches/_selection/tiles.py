"""CFIS r tile grid and the tile sets used for patch selection.

A tile `XXX.YYY` is 0.5 deg x 0.5 deg centred on Dec = YYY/2 - 90,
RA = XXX/2 / cos(Dec) (shapepipe.utilities.cfis.get_tile_coord_from_nixy).
"""

import glob
import json
from pathlib import Path

import healpy as hp
import numpy as np

U = Path("/project/rrg-kyi/cdaley/unions")
NSIDE = 8


def centre(tiles):
    x = np.array([int(t.split(".")[0]) for t in tiles])
    y = np.array([int(t.split(".")[1]) for t in tiles])
    dec = y / 2 - 90
    return x / 2 / np.cos(np.radians(dec)), dec


def pix8(tiles):
    ra, dec = centre(tiles)
    return hp.ang2pix(NSIDE, ra, dec, lonlat=True, nest=True)


def snapshot():
    """The 22,901 run-1 tiles v2.0.x was built from (run1-snap3)."""
    return sorted(json.load(open(U / "data/v2.x/run1-snap3/MANIFEST.json"))["tiles"])


def hscz():
    return sorted(Path(f).stem for f in glob.glob(str(U / "analyses/hsc-z-pilot/results/tiles/*.npz")))


def blitz():
    return [t.strip() for t in open(U / "analyses/run2-hscz-blitz/manifests/tiles_72.txt") if t.strip()]


def p3_rows_277_296():
    """Superset of Calum's p3ab400 region: P3 tiles in IDdec rows 277-296."""
    p3 = [t.strip() for t in open(U / "code/shapepipe/auxdir/CFIS/tiles_202510/tiles_P3.txt") if t.strip()]
    return [t for t in p3 if 277 <= int(t.split(".")[1]) <= 296]
