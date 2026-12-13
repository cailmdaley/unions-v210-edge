"""What a twin ensemble says about a patch's statistics, and the data's PTEs.

    run.sh ensemble.py <name> [--data data.json ...] [--nz DIR]

Reads ``measured/<name>/<variant>/*.json`` (``measure_twins.py``) and writes
``ensemble/<name>/summary.json`` and figures:

- **null calibration** (``clean``): for every χ²-type B-mode statistic the
  scorecard reports (COSEBIs over 12–83′ and 1–250′, pure-mode ξ_B, pseudo-Cℓ
  BB) the distribution of the scorecard's own PTE over pure-E twins, which is
  uniform when its error model is right, and the twin scatter of each element
  against the scorecard's quoted error;
- **leakage**: α (lsq and gls) on clean twins, true α = 0, and on α-injected
  twins, true α = ``ALPHA``: bias, scatter, and the coverage of the quoted
  1σ error;
- **B injection**: mean recovered pseudo-Cℓ BB against the injected spectrum;
- **E sanity**: twin mean ξ+ against the release theory of each sample;
- each ``--data`` file (a blinded ``measure`` output of the real patch) gets
  empirical PTEs: the fraction of clean twins with a χ² at least the data's,
  and the twin-scatter significance of its α.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from measure_twins import ALPHA, B_SCALE, NZ
from twins import B_AMPLITUDE, ROOT

STATS = {
    "cosebis_12_83": lambda b: b["cosebis"]["12_83"],
    "cosebis_1_250": lambda b: b["cosebis"]["1_250"],
    "pure_eb": lambda b: b["pure_eb"],
}


def load(name, variant):
    files = sorted((ROOT / "measured" / name / variant).glob("sky_*.json"))
    return [dict(json.loads(f.read_text()), twin=f.stem) for f in files]


def chi2_of(stat):
    """χ² and PTE of a B-mode block as the scorecard reports them."""
    if "chi2_B" in stat:
        return stat["chi2_B"], stat["pte_B"]
    return stat["chi2_noise_only"], stat["pte_noise_only"]


def b_stats(result, sample):
    b = result["bmodes"][sample]
    out = {k: chi2_of(f(b)) for k, f in STATS.items()}
    if "pseudo_cl" in b:
        out["pseudo_cl_bb"] = chi2_of(b["pseudo_cl"])
    return out


FITS = ("ml", "gls", "lsq")


def leak(result, sample, fit):
    """(α, σ_α) of one leakage fit; NaN where it failed: lsq absent, or the
    ML fit ending where V(θ) is not positive definite (χ² < 0, σ ≈ 0)."""
    lk = result["leakage"][sample]
    if fit == "ml":
        ok = lk["chi2"] is not None and lk["chi2"] > 0 and lk["sigma_alpha"] > 1e-6
        return (lk["alpha"], lk["sigma_alpha"]) if ok else (np.nan, np.nan)
    return tuple(lk[fit]["alpha"]) if lk[fit] else (np.nan, np.nan)


def leak_stats(a, e, truth):
    ok = np.isfinite(a) & np.isfinite(e)
    a, e = a[ok], e[ok]
    if not len(a):
        return dict(n=0)
    mad = 1.4826 * np.median(np.abs(a - np.median(a)))
    return dict(n=int(ok.sum()), failed_frac=float(1 - ok.mean()), truth=truth, mean=float(a.mean()),
                median=float(np.median(a)), bias=float(np.median(a) - truth), twin_std=float(a.std(ddof=1)),
                twin_mad_sigma=float(mad), quoted_sigma_median=float(np.median(e)),
                coverage_1sigma=float(np.mean(np.abs(a - truth) < e)))


def summarise(name, datas):
    import matplotlib.pyplot as plt

    clean = load(name, "clean")
    samples = clean[0]["meta"]["samples"]
    summary = dict(name=name, n_clean=len(clean), area_deg2=clean[0]["meta"]["area_deg2"])
    variants = {v: load(name, v) for v in ("alpha", "bmode")}
    summary.update({f"n_{v}": len(r) for v, r in variants.items()})
    keys = list(b_stats(clean[0], samples[0]))
    fig, axes = plt.subplots(len(keys), len(samples), figsize=(2.6 * len(samples), 2.2 * len(keys)),
                             sharex=True, squeeze=False)
    for j, s in enumerate(samples):
        per = {k: np.array([b_stats(r, s)[k] for r in clean]) for k in keys}
        block = {}
        for i, k in enumerate(keys):
            chi2, pte = per[k].T
            block[k] = dict(
                pte_frac_below_0p05=float(np.mean(pte < 0.05)),
                pte_frac_below_0p01=float(np.mean(pte < 0.01)),
                pte_median=float(np.median(pte)),
                chi2_mean=float(chi2.mean()),
                chi2_p95=float(np.percentile(chi2, 95)),
            )
            ax = axes[i, j]
            ax.hist(pte, bins=np.linspace(0, 1, 11), color="0.5")
            ax.axhline(len(pte) / 10, color="k", lw=0.8)
            ax.set_title(f"{s} {k}", fontsize=7)
        b0 = clean[0]["bmodes"][s]
        for cut in ("12_83", "1_250"):
            bn = np.array([r["bmodes"][s]["cosebis"][cut]["Bn"] for r in clean])
            sig = np.array([r["bmodes"][s]["cosebis"][cut]["sigma_Bn"] for r in clean])
            block[f"cosebis_{cut}"]["twin_std_over_quoted_sigma"] = (bn.std(0, ddof=1) / sig.mean(0)).tolist()
        if "pseudo_cl" in b0:
            cl = np.array([r["bmodes"][s]["pseudo_cl"]["cl_bb"] for r in clean])
            sig = np.array([r["bmodes"][s]["pseudo_cl"]["sigma_noise_only"] for r in clean])
            block["pseudo_cl_bb"]["twin_std_over_quoted_sigma"] = (cl.std(0, ddof=1) / sig.mean(0)).tolist()
            block["pseudo_cl_bb"]["twin_mean_over_std"] = (cl.mean(0) / cl.std(0, ddof=1) * np.sqrt(len(cl))).tolist()
            if variants["bmode"]:
                ell = np.array(b0["pseudo_cl"]["ell"])
                injected = B_SCALE**2 * B_AMPLITUDE * np.exp(-((ell / 2000) ** 2))
                got = np.array([r["bmodes"][s]["pseudo_cl"]["cl_bb"] for r in variants["bmode"]])
                block["bmode_injection"] = dict(
                    ell=ell.tolist(), injected=injected.tolist(),
                    recovered_over_injected=(got.mean(0) / injected).tolist(),
                    error_of_ratio=(got.std(0, ddof=1) / np.sqrt(len(got)) / injected).tolist(),
                    detection_chi2_median=float(np.median([chi2_of(r["bmodes"][s]["pseudo_cl"])[0] for r in variants["bmode"]])),
                    cosebis_12_83_pte_median=float(np.median([r["bmodes"][s]["cosebis"]["12_83"]["pte_B"] for r in variants["bmode"]])),
                )
        if "leakage" in clean[0]:
            by_name = {r["twin"]: r for r in clean}
            for fit in FITS:
                for v, truth, runs in (("clean", 0.0, clean), ("alpha", ALPHA, variants["alpha"])):
                    if runs:
                        a, e = np.array([leak(r, s, fit) for r in runs]).T
                        block[f"alpha_{fit}_{v}"] = leak_stats(a, e, truth)
                pairs = [(leak(r, s, fit)[0], leak(by_name[r["twin"]], s, fit)[0])
                         for r in variants["alpha"] if r["twin"] in by_name]
                d = np.array([x - y for x, y in pairs if np.isfinite(x - y)]) / ALPHA
                if len(d):
                    block[f"alpha_{fit}_response"] = dict(n=len(d), median=float(np.median(d)),
                                                          mean=float(d.mean()), err=float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None)
        xip = np.array([r["bmodes"][s]["xi"]["xip"] for r in clean])
        theta = np.array(clean[0]["bmodes"][s]["xi"]["theta"])
        block["xip_twin_mean"] = dict(theta=theta, xip=xip.mean(0), err=xip.std(0, ddof=1) / np.sqrt(len(xip)))
        for label, data in datas.items():
            ds = b_stats(data, s)
            emp = {k: float(np.mean(per[k][:, 0] >= ds[k][0])) for k in keys}
            row = dict(empirical_pte=emp, quoted_pte={k: ds[k][1] for k in keys})
            if "leakage" in data:
                for fit in FITS:
                    a = leak(data, s, fit)[0]
                    tw = np.array([leak(r, s, fit)[0] for r in clean])
                    tw = tw[np.isfinite(tw)]
                    row[f"alpha_{fit}"] = dict(value=a, twin_std=float(tw.std(ddof=1)),
                                               sigma_from_twins=float((a - np.median(tw)) / tw.std(ddof=1)),
                                               empirical_pte_two_sided=float(np.mean(np.abs(tw - np.median(tw)) >= abs(a - np.median(tw)))))
            block.setdefault("data", {})[label] = row
        summary[s] = block
    out = ROOT / "ensemble" / name
    out.mkdir(parents=True, exist_ok=True)
    fig.supxlabel("scorecard PTE on pure-E twins (flat if its errors are right)")
    fig.tight_layout()
    fig.savefig(out / "null_ptes.png", dpi=110)
    xi_figure(summary, samples, out)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=lambda o: np.asarray(o).tolist()))
    return summary


def xi_figure(summary, samples, out):
    import matplotlib.pyplot as plt

    from scorecard import measure

    theory = measure.release_theory(NZ, None)
    fig, axes = plt.subplots(1, len(samples), figsize=(2.8 * len(samples), 2.6), squeeze=False)
    for ax, s in zip(axes[0], samples):
        x = summary[s]["xip_twin_mean"]
        t = x["theta"]
        keep = (t > 1) & (t < 250)
        coarse = np.geomspace(1, 250, 16)
        idx = np.digitize(t[keep], coarse)
        tb = np.array([t[keep][idx == i].mean() for i in range(1, len(coarse))])
        xb = np.array([x["xip"][keep][idx == i].mean() for i in range(1, len(coarse))])
        eb = np.array([np.sqrt(np.mean(x["err"][keep][idx == i] ** 2) / max(1, (idx == i).sum())) for i in range(1, len(coarse))])
        ax.errorbar(tb, tb * xb * 1e4, tb * eb * 1e4, fmt="o", ms=3, label="twin mean")
        th, xp = theory[s][0]
        ax.plot(th, th * np.asarray(xp) * 1e4, "k-", lw=1, label="release theory")
        ax.set_xscale("log")
        ax.set_title(s, fontsize=8)
        ax.set_xlabel("θ [arcmin]")
    axes[0, 0].set_ylabel(r"$\theta\,\xi_+ \times 10^4$")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "xip_vs_theory.png", dpi=110)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--data", nargs="*", default=[])
    args = parser.parse_args()
    datas = {Path(p).stem: json.loads(Path(p).read_text()) for p in args.data}
    summary = summarise(args.name, datas)
    print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, dict) or "xip_twin_mean" not in v}, indent=1))
    for s in summary:
        if isinstance(summary[s], dict) and "xip_twin_mean" in summary[s]:
            print(s, json.dumps({k: v for k, v in summary[s].items() if k != "xip_twin_mean"}, indent=1, default=lambda o: np.asarray(o).tolist()))
