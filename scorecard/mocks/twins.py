"""Mock twins of a patch catalogue: GLASS shear on its real galaxies.

A twin keeps everything about a patch catalogue except the shear: positions,
weights, PSF columns, tomographic bins, stars and the modulus of each
calibrated shape are the real ones; each shape is turned to a random angle and
a lognormal GLASS shear is composed onto it. Twins are pure E mode and carry no
PSF leakage, by construction.

One sky serves many twins. ``sky`` draws a full-sky convergence alm for each
release n(z) (four tomographic bins, then the whole sample). ``paint`` reads
that sky at the patch's positions moved by ``n`` rotations whose images lie far
apart on the sphere (``sp_validation.mocks.painted.rotate_positions``), turning
each shear back into the galaxy's own frame, so each placement is an
independent stretch of the same isotropic sky seen through the patch. Each
placement draws its own noise angles and carries a pure-B Gaussian field for
the B-injected variant.

    run.sh twins.py sky <seed>
    run.sh twins.py paint <patch_dir> <name> <seed> [--placements N]

``paint`` writes ``<ROOT>/twins/<name>/sky_<seed>.npz``; ``compose`` turns one
placement into the patch catalogue the scorecard measures, optionally with
``alpha * e_PSF`` and a scaled B field added.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path("/scratch/cdaley/v2-1-0-edge/mock-twins")
NZ = ROOT / "nz_tomo_plus_all.txt"  # release z, bins 1-4, whole sample
LMAX = 8192
NSIDE = 4096
POL_FACTOR = -1  # catalogue e2 = -HEALPix gamma2, as in cosmo_val


def glass_config(seed):
    """The release-matched ensemble's sky: analysis cosmology, 120 Mpc shells."""
    from sp_validation.mocks.glass import GlassMockConfig

    return GlassMockConfig(
        nside=NSIDE,
        harmonic_lmax=LMAX,
        seed=seed,
        dx=120.0,
        zmax=3.0,
        limber=True,
        nbins=5,
        nz_path=str(NZ),
    )


def sky(seed, threads):
    """Convergence alm of every n(z) column for one seed, as (5, nalm)."""
    import healpy as hp

    from sp_validation.mocks.painted import draw_convergence, prepare_lensing_spectra

    start = time.perf_counter()
    config = glass_config(seed)
    pars, shells, spectra, cache = prepare_lensing_spectra(
        config, ROOT / "cache", workers=threads
    )
    kappa = draw_convergence(config, pars, shells, spectra)
    alm = np.array([hp.map2alm(k, lmax=LMAX, pol=False, iter=3) for k in kappa])
    del kappa
    out = ROOT / "skies"
    out.mkdir(parents=True, exist_ok=True)
    temporary = out / f".sky_{seed:04d}.npz"
    np.savez(
        temporary,
        alm=alm,
        realization_kk=np.array([hp.alm2cl(a) for a in alm]),
        theory_kk=np.array([spectra["cl_kk"][i, i] for i in range(len(alm))]),
    )
    temporary.replace(out / f"sky_{seed:04d}.npz")
    meta = dict(
        seed=seed,
        cache=str(cache),
        solver_residual=float(spectra["solver_residual"]),
        seconds=time.perf_counter() - start,
    )
    (out / f"sky_{seed:04d}.json").write_text(json.dumps(meta, indent=1))
    print(meta, flush=True)


def placements(ra, dec, n, seed, gap=10.0):
    """``n`` rotations whose images of the patch are at least ``gap`` degrees apart.

    The patch is the cap around its mean direction that holds every galaxy;
    rotations are drawn uniformly and kept when the rotated cap clears every
    cap kept before it.
    """
    from scipy.spatial.transform import Rotation

    from sp_validation.mocks.painted import _unit_vectors

    vec, _, _ = _unit_vectors(ra, dec)
    centre = vec.mean(0)
    centre /= np.linalg.norm(centre)
    radius = np.degrees(np.arccos(np.clip(vec @ centre, -1, 1)).max())
    min_sep = np.radians(2 * radius + gap)
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(7,)))
    kept, centres = [], []
    for _ in range(100_000):
        rotation = Rotation.random(random_state=rng).as_matrix()
        c = rotation @ centre
        if all(np.arccos(np.clip(c @ o, -1, 1)) >= min_sep for o in centres):
            kept.append(rotation)
            centres.append(c)
            if len(kept) == n:
                return np.array(kept), radius
    raise ValueError(f"Only {len(kept)} placements of radius {radius:.1f} deg fit")


def load_patch(patch):
    """A patch catalogue's galaxies (``scorecard/README.md`` columns)."""
    import pandas as pd

    return pd.read_parquet(Path(patch) / "galaxies.parquet")


def paint(patch, name, seed, n, threads):
    """Shear, noise angles and a B field of ``n`` placements on sky ``seed``.

    Saves float32 ``(placement, galaxy)`` arrays: the sky's shear ``s1, s2``
    and the B field ``b1, b2`` in catalogue convention, and the noise angle
    ``phi`` that turns each galaxy's real calibrated shape (``compose``).
    """
    from sp_validation.mocks.painted import evaluate_alm, rotate_positions, shear_alm

    start = time.perf_counter()
    gal = load_patch(patch)
    ra, dec = gal["RA"].to_numpy(float), gal["Dec"].to_numpy(float)
    tom = gal["TOM_BIN_ID"].to_numpy(int)
    size = len(ra)
    rotations, radius = placements(ra, dec, n, seed)
    moved = [rotate_positions(ra, dec, r) for r in rotations]
    ra_r = np.concatenate([m[0] for m in moved])
    dec_r = np.concatenate([m[1] for m in moved])
    turn = np.exp(-2j * np.concatenate([m[2] for m in moved]))
    del moved
    with np.load(ROOT / "skies" / f"sky_{seed:04d}.npz") as saved:
        alm = saved["alm"]
    # Galaxies without a tomographic bin (0) read the whole-sample sky (row 4).
    rows = np.tile(np.where(tom > 0, tom - 1, 4), n)
    gamma = np.zeros(size * n, complex)
    for r in np.unique(rows):
        sel = rows == r
        elm = shear_alm(alm[r])
        g = evaluate_alm(
            np.stack([elm, np.zeros_like(elm)]), ra_r[sel], dec_r[sel], nthreads=threads
        )
        gamma[sel] = (g[0] + 1j * g[1]) * turn[sel]
        print(f"[{time.perf_counter() - start:6.0f}s] sky row {r}", flush=True)
    del alm
    b_alm = draw_b(seed)
    b = evaluate_alm(np.stack([np.zeros_like(b_alm), b_alm]), ra_r, dec_r, nthreads=threads)
    b = (b[0] + 1j * b[1]) * turn
    del b_alm, ra_r, dec_r, turn
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
    phi = rng.uniform(0, np.pi, (n, size)).astype(np.float32)
    out = ROOT / "twins" / name
    out.mkdir(parents=True, exist_ok=True)
    temporary = out / f".sky_{seed:04d}.npz"
    np.savez(
        temporary,
        s1=gamma.real.reshape(n, size).astype(np.float32),
        s2=(POL_FACTOR * gamma.imag).reshape(n, size).astype(np.float32),
        b1=b.real.reshape(n, size).astype(np.float32),
        b2=(POL_FACTOR * b.imag).reshape(n, size).astype(np.float32),
        phi=phi,
        rotations=rotations,
        b_amplitude=B_AMPLITUDE,
        patch=str(patch),
    )
    temporary.replace(out / f"sky_{seed:04d}.npz")
    print(
        f"[{time.perf_counter() - start:6.0f}s] {n} twins of {size} galaxies, "
        f"patch radius {radius:.2f} deg",
        flush=True,
    )


B_AMPLITUDE = 1e-9


def draw_b(seed):
    """The pure-B field's alm for sky ``seed``: ``B_AMPLITUDE exp[-(l/2000)^2]``."""
    from sp_validation.mocks.painted import b_mode_cl, draw_b_mode_alm

    return draw_b_mode_alm(b_mode_cl(LMAX, B_AMPLITUDE), seed + 100_000)


def compose(gal, twin, k, alpha=0.0, b_scale=0.0):
    """The patch catalogue of placement ``k``, shapes replaced by its twin's.

    Each galaxy's real ``|e|`` and ``|g|`` are turned by the same angle and
    composed with the sky's shear, ``(s + n) / (1 + conj(s) n)``; then
    ``alpha * e_PSF`` and ``b_scale`` times the B field are added (``b_scale``
    scales the amplitude, C_BB its square). ``g`` keeps the catalogue's
    convention: each bin's weighted mean removed.
    """
    s = twin["s1"][k] + 1j * twin["s2"][k].astype(float)
    turn = np.exp(2j * twin["phi"][k].astype(float))
    added = alpha * (gal["e1_PSF"].to_numpy() + 1j * gal["e2_PSF"].to_numpy())
    added = added + b_scale * (twin["b1"][k] + 1j * twin["b2"][k].astype(float))
    out = gal.copy()
    w, tom = gal["w"].to_numpy(), gal["TOM_BIN_ID"].to_numpy()
    for name in ("e", "g"):
        noise = np.hypot(gal[f"{name}1"], gal[f"{name}2"]).to_numpy() * turn
        shape = (s + noise) / (1 + np.conj(s) * noise) + added
        if name == "g":
            for b in np.unique(tom):
                sel = tom == b
                shape[sel] -= np.average(shape[sel], weights=w[sel])
        out[f"{name}1"], out[f"{name}2"] = shape.real, shape.imag
    return out


def load_twin(name, seed):
    with np.load(ROOT / "twins" / name / f"sky_{seed:04d}.npz") as saved:
        return {k: saved[k] for k in ("s1", "s2", "b1", "b2", "phi")}


if __name__ == "__main__":
    import os

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("sky")
    p.add_argument("seed", type=int)
    p = sub.add_parser("paint")
    p.add_argument("patch")
    p.add_argument("name")
    p.add_argument("seed", type=int)
    p.add_argument("--placements", type=int, default=40)
    args = parser.parse_args()
    threads = int(os.environ.get("OMP_NUM_THREADS", 1))
    if args.command == "sky":
        sky(args.seed, threads)
    else:
        paint(args.patch, args.name, args.seed, args.placements, threads)
