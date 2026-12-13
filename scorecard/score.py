"""Score a patch: v2.0.1 and a stack's catalogue on the same tiles, side by side.

    python -m scorecard.score --old OLD_DIR --new NEW_DIR --out results/<stack>/<patch>

Both catalogue directories are :mod:`scorecard.catalogues` products. Each is
measured by :func:`scorecard.measure.measure` with the release n(z) theory and
the same jackknife regions count; then the galaxies present in both (same
``OBJECT_ID``) give the paired view, in which shape noise cancels:
``Δe = e_new − e_old`` and its response to the PSF. Writes
``scorecard.json`` (blind-safe) under ``--out``. Each catalogue's measurement
is kept beside it as ``measured.json`` and reused while the jackknife regions,
rotations, parts and row counts match, so v2.0.1 on a patch is measured once
for every stack scored there. Jackknife regions number one per deg² of the
v2.0.1 patch.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from . import catalogues, measure

BLIND_FORBIDDEN = ("xip", "xim", "En", "cov_En", "cl_ee", "xip_E", "xim_E", "xi")


def assert_blind(obj, path=""):
    """No E-mode key anywhere in a blind scorecard (ρ/τ/ξ_B keys are named
    otherwise)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in BLIND_FORBIDDEN and not path.startswith(("stars.rho", "leakage")) and "tau" not in path:
                raise AssertionError(f"blind scorecard holds {path}{k}")
            assert_blind(v, f"{path}{k}.")


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return float(obj) if math.isfinite(obj) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def paired(old, new):
    """Matched galaxies: counts, mean and rms of Δe, and the regression of Δe
    on the PSF ellipticity (Δα), with tile jackknife errors."""
    o = old.set_index("OBJECT_ID")
    n = new[new["OBJECT_ID"] >= 0].set_index("OBJECT_ID")
    ids = o.index.intersection(n.index)
    o, n = o.loc[ids], n.loc[ids]
    w = np.sqrt(o["w"].to_numpy() * n["w"].to_numpy())
    d = np.array([n["e1"] - o["e1"], n["e2"] - o["e2"]], float)
    p = np.array([o["e1_PSF"], o["e2_PSF"]], float)
    _, g = np.unique(o["TILE_KEY"].to_numpy(), return_inverse=True)

    def alpha(m):
        pc = p[:, m] - np.average(p[:, m], axis=1, weights=w[m])[:, None]
        dc = d[:, m] - np.average(d[:, m], axis=1, weights=w[m])[:, None]
        return np.sum(w[m] * (pc * dc)) / np.sum(w[m] * (pc * pc))

    a = alpha(np.ones(len(w), bool))
    loo = np.array([alpha(g != k) for k in range(g.max() + 1)])
    k = len(loo)
    out = dict(
        n_old=int(len(old)), n_new=int(len(new)), n_matched=int(len(ids)),
        new_only=int(len(new) - len(ids)), old_only=int(len(old) - len(ids)),
        mean_de1=float(np.average(d[0], weights=w)), mean_de2=float(np.average(d[1], weights=w)),
        rms_de=float(math.sqrt(0.5 * np.average(d[0] ** 2 + d[1] ** 2, weights=w))),
        delta_alpha=float(a), sigma_delta_alpha=float(math.sqrt((k - 1) / k * np.sum((loo - loo.mean()) ** 2))),
        corr_e1=float(np.corrcoef(o["e1"], n["e1"])[0, 1]),
    )
    tb_o, tb_n = o["TOM_BIN_ID"].to_numpy(), n["TOM_BIN_ID"].to_numpy()
    out["bin_agreement"] = float(np.mean(tb_o == tb_n))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--old", required=True)
    p.add_argument("--new", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--nrot", type=int, default=20)
    p.add_argument("--parts", default="shear,stars,leakage,bmodes")
    a = p.parse_args(argv)
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cats = {k: catalogues.load(d) for k, d in (("old", a.old), ("new", a.new))}
    theory = measure.release_theory(catalogues.V201 / "nz", None)
    npatch = max(20, int(round(cats["old"][3]["area_deg2"])))
    parts = tuple(a.parts.split(","))
    score = dict(meta=dict(old=a.old, new=a.new, npatch=npatch))
    for k, (gal, st, rec, meta) in cats.items():
        cached = Path(a.old if k == "old" else a.new) / "measured.json"
        key = dict(npatch=npatch, nrot=a.nrot, parts=list(parts), n_gal=len(gal), n_stars=len(st))
        if cached.exists() and json.loads(cached.read_text())["key"] == key:
            print(f"[{time.time()-t0:.0f}s] {k}: reusing {cached}", flush=True)
            score[k] = json.loads(cached.read_text())["measured"]
        else:
            print(f"[{time.time()-t0:.0f}s] measuring {k}: {len(gal):,} galaxies, {len(st):,} stars", flush=True)
            score[k] = clean(measure.measure(gal, st, theory, area_deg2=meta["area_deg2"], threads=a.threads,
                                             npatch=npatch, nrot=a.nrot, parts=parts))
            assert_blind(score[k])
            cached.write_text(json.dumps(dict(key=key, measured=score[k])) + "\n")
        score[k]["catalogue"] = meta
        score[k]["response"] = dict(
            R=rec["R"], c_e=rec.get("c_e"), estimator=rec.get("estimator", "total"),
            bins={b: r["R"] for b, r in rec.get("bins", {}).get("records", {}).items()},
        )
        assert_blind(score)
        (out / "scorecard.json").write_text(json.dumps(clean(score), indent=1) + "\n")
    score["paired"] = paired(cats["old"][0], cats["new"][0])
    score = clean(score)
    assert_blind(score)
    (out / "scorecard.json").write_text(json.dumps(score, indent=1) + "\n")
    print(f"[{time.time()-t0:.0f}s] wrote {out / 'scorecard.json'}", flush=True)


if __name__ == "__main__":
    main()
