"""What a twin ensemble says: theory recovery, B-mode nulls, injected α and B.

    run.sh ensemble.py <name>

Reads every ``measured/<name>/<variant>/sky_*.npz``, forms COSEBIs (12-83',
modes 1-6) and pure-mode ξ_B from the fine ξ± with ``sp_validation.b_modes``'s
operators, and writes ``ensemble/<name>.json`` and figures: per sample, the
ensemble mean of ξ+ against the sky's theory, the COSEBI B scatter and the χ²
of each twin against the ensemble covariance, and the recovered α and B.
"""

import json
import sys
from pathlib import Path

import numpy as np
from twins import LMAX, ROOT

SCALE_CUT = (12.0, 83.0)
NMODES = 6
REPORT = np.geomspace(1.0, 250.0, 21)


def load(name, variant):
    files = sorted((ROOT / "measured" / name / variant).glob("sky_*.npz"))
    parts = [dict(np.load(f)) for f in files]
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    data["sky"] = np.concatenate(
        [np.full(len(p["all_alpha"]), int(f.stem[4:])) for f, p in zip(files, parts)]
    )
    return data


def edges():
    return np.geomspace(0.08, 300.0, 1001)


def operators(weight):
    from sp_validation.b_modes import cosebis_operator, pure_eb_operator

    e = edges()
    centres = np.sqrt(e[:-1] * e[1:])
    cos = cosebis_operator(centres, e[:-1], e[1:], SCALE_CUT, NMODES)
    eb, _, report = pure_eb_operator(weight, e, REPORT)
    return cos, eb, report


def theory_xi(cl_ee, theta_arcmin):
    """Flat-sky ξ± of an E-mode spectrum (``ell = 0..lmax``)."""
    from scipy.special import jv

    ell = np.arange(len(cl_ee))
    t = np.radians(np.asarray(theta_arcmin) / 60)[:, None]
    k = ell * cl_ee / (2 * np.pi)
    return (k * jv(0, ell * t)).sum(1), (k * jv(4, ell * t)).sum(1)


def chi2_stats(vectors):
    """χ² of each vector against the others' mean and covariance, with Hartlap."""
    n, d = vectors.shape
    mean = vectors.mean(0)
    cov = np.cov(vectors, rowvar=False)
    inv = np.linalg.inv(cov) * (n - d - 2) / (n - 1)
    r = vectors - mean
    return np.einsum("ij,jk,ik->i", r, inv, r), mean, cov


def main(name):
    import matplotlib.pyplot as plt

    out = ROOT / "ensemble"
    out.mkdir(exist_ok=True)
    variants = [v.name for v in (ROOT / "measured" / name).iterdir()]
    data = {v: load(name, v) for v in variants}
    clean = data["clean"]
    samples = sorted({k.split("_")[0] for k in clean if k.endswith("_xip")})
    with np.load(next((ROOT / "skies").glob("sky_*.npz"))) as sky:
        theory_kk = sky["theory_kk"]
    ell = np.arange(LMAX + 1, dtype=float)
    spin = np.zeros_like(ell)
    spin[2:] = (ell[2:] + 2) * (ell[2:] - 1) / (ell[2:] * (ell[2:] + 1))
    report = {"n_twins": int(len(clean["sky"])), "n_skies": int(len(set(clean["sky"])))}
    fig, axes = plt.subplots(2, len(samples), figsize=(3.2 * len(samples), 6))
    for j, s in enumerate(samples):
        row = 4 if s == "all" else int(s[3:]) - 1
        weight = clean[f"{s}_weight"].mean(0)
        cos, eb, rep = operators(weight)
        stats = {}
        for v, d in data.items():
            xi = np.hstack([d[f"{s}_xip"], d[f"{s}_xim"]])
            cosebis = xi @ cos.T
            pure = xi @ eb.T
            nrep = len(rep) - 1
            xi_b = pure[:, 2 * nrep : 4 * nrep]
            stats[v] = dict(
                En_mean=cosebis[:, :NMODES].mean(0).tolist(),
                Bn_mean=cosebis[:, NMODES:].mean(0).tolist(),
                Bn_std=cosebis[:, NMODES:].std(0, ddof=1).tolist(),
                xiB_mean=xi_b.mean(0).tolist(),
                xiB_std=xi_b.std(0, ddof=1).tolist(),
                alpha_mean=float(d[f"{s}_alpha"].mean()),
                alpha_std=float(d[f"{s}_alpha"].std(ddof=1)),
            )
            if v == "clean":
                chi2, _, _ = chi2_stats(cosebis[:, NMODES:])
                stats[v]["Bn_chi2_mean_over_dof"] = float(chi2.mean() / NMODES)
        report[s] = stats
        theta = clean[f"{s}_meanr"].mean(0)
        xip_t, _ = theory_xi(theory_kk[row] * spin, theta)
        xip = clean[f"{s}_xip"]
        ax = axes[0, j]
        coarse = np.searchsorted(edges(), REPORT) - 1
        binned = np.add.reduceat(xip * clean[f"{s}_weight"], coarse[:-1], axis=1) / np.add.reduceat(
            clean[f"{s}_weight"], coarse[:-1], axis=1
        )
        tb = np.add.reduceat(xip_t * weight, coarse[:-1]) / np.add.reduceat(weight, coarse[:-1])
        r = np.sqrt(REPORT[:-1] * REPORT[1:])
        ax.errorbar(r, r * binned.mean(0), r * binned.std(0, ddof=1) / np.sqrt(len(xip)), fmt="o", ms=3, label="twin mean")
        ax.fill_between(r, r * (binned.mean(0) - binned.std(0)), r * (binned.mean(0) + binned.std(0)), alpha=0.2, label="1 twin")
        ax.plot(r, r * tb, "k-", label="theory")
        ax.set_xscale("log")
        ax.set_title(s)
        ax.set_xlabel("θ [arcmin]")
        if j == 0:
            ax.set_ylabel("θ ξ+")
            ax.legend(fontsize=7)
        report[s]["xip_mean_over_theory_12_83"] = float(
            np.sum((binned.mean(0) * (r > 12) * (r < 83))) / np.sum(tb * (r > 12) * (r < 83))
        )
        ax = axes[1, j]
        n = np.arange(1, NMODES + 1)
        for v, d in stats.items():
            ax.errorbar(n + 0.1 * variants.index(v), d["Bn_mean"], d["Bn_std"], fmt="o", ms=3, label=v)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("COSEBI n")
        if j == 0:
            ax.set_ylabel("B_n (mean ± 1 twin)")
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=120)
    (out / f"{name}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
