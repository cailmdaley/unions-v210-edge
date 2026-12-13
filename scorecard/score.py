"""Score a patch: v2.0.1 and a stack's catalogue on the same tiles, side by side.

    python -m scorecard.score --old OLD_DIR --new NEW_DIR --out results/<stack>/<patch>

Both catalogue directories are :mod:`scorecard.catalogues` products. Each is
measured by :func:`scorecard.measure.measure` with the release n(z) theory and
the same jackknife regions count; then the galaxies present in both (same
``OBJECT_ID``) give the paired view, in which shape noise cancels:
``Δe = e_new − e_old`` and its response to the PSF. Writes
``scorecard.json`` (blind-safe) under ``--out``. Each catalogue's measurement
is kept beside it as ``measured.json`` and reused while the jackknife regions,
rotations, parts, row counts and `measure.py` source match, so v2.0.1 on a patch is measured once
for every stack scored there; the τ-fit inputs go beside it as
``leakage_inputs.npz`` (``sp_validation.leakage_fit`` layout). Jackknife regions number one per deg² of the
v2.0.1 patch.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from . import catalogues, measure

BLIND_FORBIDDEN = ("xip", "xim", "En", "cov_En", "cl_ee", "xip_E", "xim_E", "xi")


def assert_blind(obj, path=""):
    """No galaxy E-mode key anywhere in a blind scorecard. ρ statistics (star
    × star) and the τ fit (galaxy × star) are exempt wherever they sit."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            star_side = any(f"{x}." in f".{path}" for x in ("stars.rho", "leakage"))
            if k in BLIND_FORBIDDEN and not star_side:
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
    """Matched galaxies (same OBJECT_ID): counts, and per sample (``all`` on
    ``e``, ``binK`` on ``g`` of the galaxies v2.0.1 puts in bin K) the mean and
    rms of Δ = new − old and the one-point leakage slope of Δ on the PSF
    ellipticity (Δα, on v2.0.1's PSF at the galaxy), and the amplitude (slope
    of new shear on old), with tile jackknife errors. Shape noise cancels in Δ."""
    o = old.set_index("OBJECT_ID")
    n = new[new["OBJECT_ID"] >= 0].set_index("OBJECT_ID")
    ids = o.index.intersection(n.index)
    o, n = o.loc[ids], n.loc[ids]
    tb_o, tb_n = o["TOM_BIN_ID"].to_numpy(), n["TOM_BIN_ID"].to_numpy()
    out = dict(n_old=int(len(old)), n_new=int(len(new)), n_matched=int(len(ids)),
               new_only=int(len(new) - len(ids)), old_only=int(len(old) - len(ids)),
               bin_agreement=float(np.mean(tb_o == tb_n)), samples={})
    w = np.sqrt(o["w"].to_numpy() * n["w"].to_numpy())
    for name in measure.SAMPLES:
        c = ("e1", "e2") if name == "all" else ("g1", "g2")
        m = np.ones(len(ids), bool) if name == "all" else tb_o == int(name[3:])
        if not m.any():
            continue
        d = np.array([n[c[0]].to_numpy()[m] - o[c[0]].to_numpy()[m], n[c[1]].to_numpy()[m] - o[c[1]].to_numpy()[m]], float)
        p = np.array([o["e1_PSF"].to_numpy()[m], o["e2_PSF"].to_numpy()[m]], float)
        wm = w[m]
        tiles = o["TILE_KEY"].to_numpy()[m]
        r = measure.one_point_alpha(d, p, wm, tiles)
        eo = np.array([o[c[0]].to_numpy()[m], o[c[1]].to_numpy()[m]], float)
        en = np.array([n[c[0]].to_numpy()[m], n[c[1]].to_numpy()[m]], float)
        amp = measure.one_point_alpha(en, eo, wm, tiles)
        out["samples"][name] = dict(
            n=int(m.sum()), delta_alpha=r["alpha"], sigma_delta_alpha=r["sigma_alpha"],
            mean_d1=float(np.average(d[0], weights=wm)), mean_d2=float(np.average(d[1], weights=wm)),
            rms_d=float(math.sqrt(0.5 * np.average(d[0] ** 2 + d[1] ** 2, weights=wm))),
            corr_1=float(np.corrcoef(o[c[0]].to_numpy()[m], n[c[0]].to_numpy()[m])[0, 1]),
            amplitude=amp["alpha"], sigma_amplitude=amp["sigma_alpha"],
        )
    return out


def corrections(score):
    """Read the paired Δα through the star-side terms: with v2.0.1's
    full-survey β, η, ``Δα_corr = Δα − β Δs_de|p − η Δs_q|p`` (Δ = new − old
    of each catalogue's own reserve-star slopes). Also the ratio of mean
    responses (trace) per sample."""
    for name, v in score["paired"]["samples"].items():
        so = (score["old"].get("leakage") or {}).get(name, {}).get("one_point")
        sn = (score["new"].get("leakage") or {}).get(name, {}).get("one_point")
        if so and sn and name in measure.BETA_ETA_V201:
            beta, eta = measure.BETA_ETA_V201[name]
            v["delta_alpha_corr"] = v["delta_alpha"] - beta * (sn["s_de_p"] - so["s_de_p"]) - eta * (sn["s_q_p"] - so["s_q_p"])
            v["sigma_delta_alpha_corr"] = math.sqrt(v["sigma_delta_alpha"] ** 2 + sum(
                (c * sn[f"sigma_{k}"]) ** 2 + (c * so[f"sigma_{k}"]) ** 2 for c, k in ((beta, "s_de_p"), (eta, "s_q_p"))))
        ro, rn = (np.array(score[k]["response"]["R"] if name == "all" else score[k]["response"]["bins"][name[3:]])
                  for k in ("old", "new"))
        v["response_ratio"] = float(np.trace(rn) / np.trace(ro))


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
    code = hashlib.sha1(Path(measure.__file__).read_bytes()).hexdigest()[:12]
    score = dict(meta=dict(old=a.old, new=a.new, npatch=npatch))
    for k, (gal, st, rec, meta) in cats.items():
        cached = Path(a.old if k == "old" else a.new) / "measured.json"
        key = dict(npatch=npatch, nrot=a.nrot, parts=list(parts), n_gal=len(gal), n_stars=len(st), code=code)
        if cached.exists() and json.loads(cached.read_text())["key"] == key:
            print(f"[{time.time()-t0:.0f}s] {k}: reusing {cached}", flush=True)
            score[k] = json.loads(cached.read_text())["measured"]
        else:
            print(f"[{time.time()-t0:.0f}s] measuring {k}: {len(gal):,} galaxies, {len(st):,} stars", flush=True)
            m = measure.measure(gal, st, theory, area_deg2=meta["area_deg2"], threads=a.threads,
                                npatch=npatch, nrot=a.nrot, parts=parts, keep_inputs=True)
            inputs = {f"{s}__{f}": v for s, r in m.get("leakage", {}).items() for f, v in r.pop("inputs").items()}
            np.savez(cached.with_name("leakage_inputs.npz"), **inputs)
            score[k] = clean(m)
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
    corrections(score)
    score = clean(score)
    assert_blind(score)
    (out / "scorecard.json").write_text(json.dumps(score, indent=1) + "\n")
    print(f"[{time.time()-t0:.0f}s] wrote {out / 'scorecard.json'}", flush=True)


if __name__ == "__main__":
    main()
