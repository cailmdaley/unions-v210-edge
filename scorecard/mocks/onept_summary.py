"""Summarise ``onept.py``: pixel 87's twin distribution and the survey χ².

    run.sh onept_summary.py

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


def main():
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
        a = stack("all")
        sigma = a["twins"].std(axis=1, ddof=1)
        twin_chi2 = chi2(a["twins"].T, sigma)
        data_chi2 = float(chi2(a["data"], sigma))
        out["all"] = dict(
            n_pixels=int(len(a["pixels"])), n_realisations=int(a["twins"].shape[1]),
            data_chi2=data_chi2, dof=int(len(a["pixels"]) - 1),
            twin_chi2_mean=float(twin_chi2.mean()), twin_chi2_std=float(twin_chi2.std(ddof=1)),
            p_twin_chi2_ge_data=float(np.mean(twin_chi2 >= data_chi2)),
            twin_mean_alpha_over_sigma=float(np.mean(a["twins"].mean(1) / sigma)),
            per_pixel=[dict(pixel=int(px), n_gal=int(ng), data=float(dv), twin_std=float(s),
                            noise_std=float(ns))
                       for px, ng, dv, s, ns in zip(a["pixels"], a["n_gal"], a["data"], sigma,
                                                     a["noise"].std(axis=1, ddof=1))],
        )
    (ROOT / "onept" / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_pixel"} for k, v in out.items()},
                     indent=1))


if __name__ == "__main__":
    main()
