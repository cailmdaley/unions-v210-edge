"""What every twin shares with a patch catalogue, written once per catalogue.

    run.sh geometry.py release <hats_dir> <out.npz> --box RA0 RA1 DEC0 DEC1
    run.sh geometry.py calibrated <catalogue> <out.npz> [--columns ...]

``release`` reads a released calibrated HATS catalogue (v2.0.x) inside a box
and calibrates each galaxy with its own tomographic bin's response, as the
release data vector does (bin 0, outside the tomographic sample, with the whole
sample's). ``calibrated`` reads a catalogue whose shapes are already calibrated,
the scorecard's patch catalogues. Either way the npz holds ``ra, dec, w,
abs_e, tom_bin, e1_psf, e2_psf``: only the modulus of each calibrated shape
leaves this script, so no real shear reaches a twin.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def summary(geo, area_deg2):
    """n_eff and sigma_e per bin, as release survey records define them."""
    out = {}
    for b in [None, *np.unique(geo["tom_bin"])]:
        sel = slice(None) if b is None else geo["tom_bin"] == b
        w, e = geo["w"][sel], geo["abs_e"][sel]
        sw, sw2 = w.sum(), (w**2).sum()
        out["all" if b is None else f"bin{b}"] = dict(
            n=int(w.size),
            n_eff=float(sw**2 / sw2 / (area_deg2 * 3600)),
            sigma_e=float(np.sqrt(np.sum(w**2 * e**2) / (2 * sw2))),
        )
    return out


def release(path, box):
    import pyarrow.dataset as ds

    from sp_validation.response import calibrated_shear, sample_response

    ra0, ra1, dec0, dec1 = box
    path = Path(path)
    record = json.loads((path.parent / "response.json").read_text())
    table = ds.dataset(path / "dataset", format="parquet", partitioning="hive")
    f = (
        (ds.field("RA") >= ra0)
        & (ds.field("RA") < ra1)
        & (ds.field("Dec") >= dec0)
        & (ds.field("Dec") < dec1)
    )
    cols = ["RA", "Dec", "w_des", "e1", "e2", "e1_PSF", "e2_PSF", "TOM_BIN_ID"]
    rows = table.to_table(columns=cols, filter=f).to_pydict()
    rows = {k: np.asarray(v) for k, v in rows.items()}
    tom = rows["TOM_BIN_ID"].astype(int)
    abs_e = np.empty(len(tom))
    for b in np.unique(tom):
        sel = tom == b
        e = np.array([rows["e1"][sel], rows["e2"][sel]], float)
        response = sample_response(record, *(("TOM_BIN_ID", b) if b > 0 else ()))
        g = calibrated_shear(e, rows["w_des"][sel], response, np.array(record["R"]))
        abs_e[sel] = np.hypot(*g)
    return dict(
        ra=rows["RA"],
        dec=rows["Dec"],
        w=rows["w_des"].astype(float),
        abs_e=abs_e,
        tom_bin=tom,
        e1_psf=rows["e1_PSF"].astype(float),
        e2_psf=rows["e2_PSF"].astype(float),
    )


def calibrated(path, columns):
    from sp_validation.io import read_catalogue

    names = dict(zip(("ra", "dec", "w", "e1", "e2", "e1_psf", "e2_psf", "tom_bin"), columns))
    rows = read_catalogue(path)
    geo = {k: np.asarray(rows[v], float) for k, v in names.items() if k != "tom_bin"}
    geo["abs_e"] = np.hypot(geo.pop("e1"), geo.pop("e2"))
    geo["tom_bin"] = (
        np.asarray(rows[names["tom_bin"]], int)
        if names["tom_bin"] in rows.dtype.names
        else np.zeros(len(geo["ra"]), int)
    )
    return geo


def area(ra, dec, nside=4096):
    """Area covered by the galaxies, in deg^2, at HEALPix resolution ``nside``."""
    import healpy as hp

    pix = np.unique(hp.ang2pix(nside, ra, dec, lonlat=True))
    return len(pix) * hp.nside2pixarea(nside, degrees=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("release", "calibrated"))
    parser.add_argument("catalogue")
    parser.add_argument("out")
    parser.add_argument("--box", type=float, nargs=4)
    parser.add_argument(
        "--columns",
        nargs=8,
        default=("RA", "Dec", "w_des", "e1", "e2", "e1_PSF", "e2_PSF", "TOM_BIN_ID"),
        help="ra dec w e1 e2 e1_psf e2_psf tom_bin, shapes calibrated",
    )
    args = parser.parse_args()
    if args.kind == "release":
        geo = release(args.catalogue, args.box)
    else:
        geo = calibrated(args.catalogue, args.columns)
    np.savez(args.out, **geo)
    a = area(geo["ra"], geo["dec"])
    record = dict(catalogue=args.catalogue, box=args.box, area_deg2_nside4096=a)
    record["samples"] = summary(geo, a)
    Path(args.out).with_suffix(".json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record, indent=1))
