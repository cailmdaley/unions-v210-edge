"""A patch catalogue cut from a released v2.0.x HATS catalogue, in a sky box.

    run.sh release_patch.py <release_dir> <out_dir> RA0 RA1 DEC0 DEC1

Writes ``galaxies.parquet`` and ``stars.parquet`` in the scorecard's columns
(``scorecard/README.md``), so twins and their measurement can be exercised on
any released sky before a stack's patch exists. ``e1``, ``e2`` are the
release's (whole-sample response); ``g1``, ``g2`` are calibrated with each
tomographic bin's own response with the bin's weighted mean removed (bin 0
with the whole sample's), as ``sp_validation.response.calibrated_shear`` does
for the release data vector. The tile cut of the scorecard's own ``old``
catalogue is not applied: a box is enough for twins.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds


def box_filter(ra_col, dec_col, box):
    ra0, ra1, dec0, dec1 = box
    return (
        (ds.field(ra_col) >= ra0)
        & (ds.field(ra_col) < ra1)
        & (ds.field(dec_col) >= dec0)
        & (ds.field(dec_col) < dec1)
    )


def read(path, columns, ra_col, dec_col, box):
    table = ds.dataset(Path(path) / "dataset", format="parquet", partitioning="hive")
    return table.to_table(columns=columns, filter=box_filter(ra_col, dec_col, box)).to_pandas()


def main(release, out, box):
    from sp_validation.response import calibrated_shear, sample_response

    release = Path(release) / "catalogs"
    record = json.loads((release / "response.json").read_text())
    gal = read(
        release / "calibrated",
        ["RA", "Dec", "e1", "e2", "w_des", "e1_PSF", "e2_PSF", "SIZE_RATIO", "SNR",
         "N_EPOCH", "TOM_BIN_ID", "TILE_KEY"],
        "RA", "Dec", box,
    ).rename(columns={"w_des": "w"})
    tom = gal["TOM_BIN_ID"].to_numpy()
    g = np.empty((2, len(gal)))
    for b in np.unique(tom):
        sel = tom == b
        e = gal.loc[sel, ["e1", "e2"]].to_numpy(float).T
        response = sample_response(record, *(("TOM_BIN_ID", b) if b > 0 else ()))
        g[:, sel] = calibrated_shear(e, gal["w"].to_numpy()[sel], response, np.array(record["R"]))
    gal["g1"], gal["g2"] = g
    gal["OBJECT_ID"] = -1
    stars = read(
        release / "stars",
        ["RA", "DEC", "X", "Y", "EXPOSURE", "CCD_NB", "MAG", "SNR",
         *[f"HSM_{q}_{w}" for q in ("G1", "G2", "T", "M4_1", "M4_2", "RHO4") for w in ("STAR", "PSF")],
         "HSM_FLAG_STAR", "HSM_FLAG_PSF"],
        "RA", "DEC", box,
    )
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    gal.to_parquet(out / "galaxies.parquet")
    stars.to_parquet(out / "stars.parquet")
    meta = dict(release=str(release), box=box, n_galaxies=len(gal), n_stars=len(stars),
                bins={int(b): int(n) for b, n in zip(*np.unique(tom, return_counts=True))})
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(meta)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [float(x) for x in sys.argv[3:7]])
