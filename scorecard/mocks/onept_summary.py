"""Summarise ``onept.py``: pixel 87's twin distribution and the survey χ².

    run.sh onept_summary.py [pixels.json]

``pixels.json`` maps pixel → {alpha, offset, sigma_jk} (v2.0.1, from
``stack2-candidates``); without it the v2.0.0 values are used.

Pixel 87 (``onept/p87``): mean, standard deviation and quantiles of twin α,
the noise-only part, and P(α ≤ −0.047) (v2.0.1's value) and P(α ≤ data).
Every pixel (``onept/all``): per-pixel twin σ, the data's χ² of α about the
weighted survey mean with those σ, and the same χ² over survey realisations
built from twins (placement k of every pixel), so the data χ² is judged
against mocks. Writes ``onept/summary.json`` and ``onept/p87.png``.
"""

import json

import numpy as np
from twins import ROOT

V201_P87 = -0.047


def stack(name):
    files = sorted((ROOT / "onept" / name).glob("sky_*.npz"))
    parts = [dict(np.load(f)) for f in files]
    return dict(
        pixels=parts[0]["pixels"], data=parts[0]["data"], n_gal=parts[0]["n_gal"],
        twins=np.concatenate([p["twins"] for p in parts], axis=1),
        noise=np.concatenate([p["noise"] for p in parts], axis=1), n_skies=len(parts),
    )


def chi2(alpha, sigma):
    w = 1 / sigma**2
    mean = np.sum(w * alpha, axis=-1, keepdims=True) / np.sum(w)
    return np.sum(((alpha - mean) / sigma) ** 2, axis=-1)


def survey(a, table):
    """Every pixel against the twins. The data α per pixel is v2.0.1's from
    ``table`` (pixel → alpha, offset β s_de|p + η s_q|p, jackknife σ) where
    given, else v2.0.0's with the offset taken as the survey's weighted mean.
    ``z = (α − offset − m) / σ_twin`` with ``m`` the weighted mean of
    ``α − offset`` over the survey (reported); a twin survey is placement k of every
    pixel, centred on its own weighted mean, so the look-elsewhere test is
    the fraction of twin surveys whose most negative z is at or below the
    data's."""
    sigma = a["twins"].std(axis=1, ddof=1)
    tw = a["twins"].T
    tw_z = (tw - np.sum(tw / sigma**2, axis=1, keepdims=True) / np.sum(1 / sigma**2)) / sigma
    if table:
        have = np.array([int(px) in table for px in a["pixels"]])
        data = np.array([table[int(px)]["alpha"] if h else np.nan for px, h in zip(a["pixels"], have)])
        offset = np.array([table[int(px)]["offset"] if h else np.nan for px, h in zip(a["pixels"], have)])
        jk = np.array([table[int(px)].get("sigma_jk", np.nan) if h else np.nan for px, h in zip(a["pixels"], have)])
        source = "v2.0.1 alpha with per-pixel offset beta*s_de|p + eta*s_q|p"
    else:
        have = np.ones(len(sigma), bool)
        data, jk = a["data"], np.full(len(sigma), np.nan)
        offset = np.full(len(sigma), np.sum(data / sigma**2) / np.sum(1 / sigma**2))
        source = "v2.0.0 alpha with the survey weighted mean as global offset"
    r = data - offset
    mean_residual = float(np.nansum((r / sigma**2)[have]) / np.sum(1 / sigma[have] ** 2))
    z = (r - mean_residual) / sigma
    zmin = float(np.nanmin(z[have]))
    twin_min = tw_z[:, have].min(axis=1)
    data_chi2 = float(np.nansum(z[have] ** 2))
    twin_chi2 = np.sum(tw_z[:, have] ** 2, axis=1)
    return dict(
        data_source=source, n_pixels=int(have.sum()), n_realisations=int(tw.shape[0]),
        data_chi2=data_chi2, twin_chi2_mean=float(twin_chi2.mean()), twin_chi2_std=float(twin_chi2.std(ddof=1)),
        p_twin_chi2_ge_data=float(np.mean(twin_chi2 >= data_chi2)),
        mean_residual=mean_residual,
        data_min_z=zmin, data_min_z_pixel=int(a["pixels"][have][np.nanargmin(z[have])]),
        p_twin_min_z_le_data=float(np.mean(twin_min <= zmin)),
        twin_mean_alpha_over_sigma=float(np.mean(a["twins"].mean(1) / sigma)),
        twin_over_jackknife_median=float(np.nanmedian(sigma / jk)) if np.isfinite(jk).any() else None,
        jackknife_chi2_data=float(np.nansum(((r - mean_residual) / jk)[have] ** 2)) if np.isfinite(jk).any() else None,
        per_pixel=[dict(pixel=int(px), n_gal=int(ng), alpha=float(dv), offset=float(of), z=float(zz),
                        twin_std=float(sg), noise_std=float(ns), sigma_jk=float(j))
                   for px, ng, dv, of, zz, sg, ns, j in zip(a["pixels"], a["n_gal"], data, offset, z, sigma,
                                                             a["noise"].std(axis=1, ddof=1), jk)],
    )


def main(table=None):
    import matplotlib.pyplot as plt

    out = {}
    p = stack("p87")
    t, n, d = p["twins"][0], p["noise"][0], float(p["data"][0])
    out["p87"] = dict(
        release="v2.0.0 (Rorqual); v2.0.1 differs by the 606-CCD cut",
        n_gal=int(p["n_gal"][0]), n_twins=int(t.size), n_skies=p["n_skies"],
        data_alpha_v200=d, twin_mean=float(t.mean()), twin_std=float(t.std(ddof=1)),
        noise_only_std=float(n.std(ddof=1)),
        cosmic_shear_std=float(np.sqrt(max(t.var(ddof=1) - n.var(ddof=1), 0))),
        jackknife_error_v201=0.011, twin_std_over_jackknife=float(t.std(ddof=1) / 0.011),
        p_le_v201=float(np.mean(t <= V201_P87)), p_le_data=float(np.mean(t <= d)),
        sigma_v201=float((V201_P87 - t.mean()) / t.std(ddof=1)),
        quantiles={q: float(np.quantile(t, q)) for q in (0.001, 0.01, 0.05, 0.5, 0.95, 0.99)},
    )
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.hist(t, bins=40, color="0.6", label=f"{t.size} pure-E twins")
    ax.hist(n, bins=40, histtype="step", color="k", label="noise only")
    ax.axvline(V201_P87, color="C3", label="v2.0.1 −0.047")
    ax.axvline(d, color="C0", ls="--", label=f"v2.0.0 {d:+.3f}")
    ax.set_xlabel("one-point α, pixel 87")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "onept" / "p87.png", dpi=120)
    if (ROOT / "onept" / "all").exists():
        out["all"] = survey(stack("all"), table)
    (ROOT / "onept" / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_pixel"} for k, v in out.items()},
                     indent=1))


if __name__ == "__main__":
    import sys

    table = None
    if len(sys.argv) > 1:
        table = {int(k): v for k, v in json.loads(open(sys.argv[1]).read()).items()}
    main(table)
