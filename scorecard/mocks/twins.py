"""Mock twins of a patch catalogue: GLASS shear on its real galaxies.

A twin keeps everything about a calibrated patch catalogue except the shear:
positions, weights, PSF columns, tomographic bins and the modulus of each
calibrated ellipticity are the real ones; the ellipticity is turned to a random
angle and a lognormal GLASS shear is composed onto it. Twins are pure E mode
and carry no PSF leakage, by construction.

One sky serves many twins. ``sky`` draws a full-sky convergence alm for each
release n(z) (four tomographic bins, then the whole sample). ``paint`` reads
that sky at the patch's positions moved by ``n`` rotations whose images lie far
apart on the sphere (``sp_validation.mocks.painted.evaluate_rotated``), so each
placement is an independent stretch of the same isotropic sky, seen in the
patch's own frame. Every placement also gets its own shape-noise angles, and a
pure-B Gaussian field for the B-injected variant.

    run.sh twins.py sky <seed>
    run.sh twins.py paint <catalogue> <name> <seed> [--placements N]

``paint`` writes ``<ROOT>/twins/<name>/sky_<seed>.npz``: float32 arrays
``(placement, galaxy)`` of the clean twin shapes ``e1, e2`` (catalogue
convention) and the B field ``b1, b2``, plus the rotations. ``compose`` turns
one of them into the catalogue the scorecard measures, with an injected
leakage ``alpha * e_PSF`` and a scaled B field added on top.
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


def load_geometry(catalogue):
    """What every twin shares with the patch: an npz written by ``geometry.py``."""
    with np.load(catalogue) as saved:
        return {key: saved[key] for key in saved.files}


def paint(catalogue, name, seed, n, threads):
    """Clean twin shapes and a B field for ``n`` placements on sky ``seed``."""
    from sp_validation.mocks.painted import (
        evaluate_alm,
        paint_shear,
        rotate_positions,
        shear_alm,
    )

    start = time.perf_counter()
    geo = load_geometry(catalogue)
    ra, dec, tom = geo["ra"], geo["dec"], geo["tom_bin"]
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
    row = np.where(tom > 0, tom - 1, 4)
    rows = np.tile(row, n)
    gamma = np.zeros(size * n, complex)
    for r in np.unique(row):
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
    e = np.empty((2, n, size), np.float32)
    bb = np.empty((2, n, size), np.float32)
    for k in range(n):
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1, k)))
        part = slice(k * size, (k + 1) * size)
        painted = paint_shear(
            geo["abs_e"],
            np.zeros(size),
            (np.zeros(size), gamma[part].real, gamma[part].imag),
            rng,
            pol_factor=POL_FACTOR,
        )
        e[0, k], e[1, k] = painted["e1"], painted["e2"]
        bb[0, k], bb[1, k] = b[part].real, POL_FACTOR * b[part].imag
    out = ROOT / "twins" / name
    out.mkdir(parents=True, exist_ok=True)
    temporary = out / f".sky_{seed:04d}.npz"
    np.savez(
        temporary,
        e1=e[0],
        e2=e[1],
        b1=bb[0],
        b2=bb[1],
        rotations=rotations,
        b_amplitude=B_AMPLITUDE,
        catalogue=str(catalogue),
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


def compose(geo, twin, k, alpha=0.0, b_scale=0.0):
    """Shapes of placement ``k``: clean twin + alpha e_PSF + b_scale * B field.

    ``b_scale`` multiplies the field's amplitude, so C_BB scales by its square.
    """
    e1 = twin["e1"][k].astype(float) + alpha * geo["e1_psf"] + b_scale * twin["b1"][k]
    e2 = twin["e2"][k].astype(float) + alpha * geo["e2_psf"] + b_scale * twin["b2"][k]
    return e1, e2


if __name__ == "__main__":
    import os

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("sky")
    p.add_argument("seed", type=int)
    p = sub.add_parser("paint")
    p.add_argument("catalogue")
    p.add_argument("name")
    p.add_argument("seed", type=int)
    p.add_argument("--placements", type=int, default=40)
    args = parser.parse_args()
    threads = int(os.environ.get("OMP_NUM_THREADS", 1))
    if args.command == "sky":
        sky(args.seed, threads)
    else:
        paint(args.catalogue, args.name, args.seed, args.placements, threads)
