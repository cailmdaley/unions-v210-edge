# Mock twins

Mock twins give each patch statistic an ensemble to compare against: the
patch catalogue with its real positions, weights, PSF columns, tomographic
bins and calibrated |e|, each shape turned to a random angle and sheared by a
GLASS sky (release n(z), analysis cosmology, 120 Mpc shells, ℓ ≤ 8192). Twins
are pure E mode with no PSF leakage, so a twin statistic's scatter is the
null distribution, and a twin with an injected α or B field checks that an
estimator recovers a known input. Twins carry no blind; they never see a real
shape beyond its modulus.

Made on Rorqual under `/scratch/cdaley/v2-1-0-edge/mock-twins/` (purged
scratch; skies are cheap to remake).

| step | script | product |
|---|---|---|
| sky | `twins.py sky <seed>` (`sky.sbatch`, array) | `skies/sky_<seed>.npz`: convergence alm for bins 1–4 and the whole sample, ~3 GB |
| geometry | `geometry.py release\|calibrated ...` | `geometry/<name>.npz`: ra, dec, w, abs_e, tom_bin, e1_psf, e2_psf |
| paint | `twins.py paint <geometry> <name> <seed>` | `twins/<name>/sky_<seed>.npz`: clean shapes and a pure-B field, `(placement, galaxy)` |
| measure | `measure.py <geometry> <name> <seed> --variant ...` | `measured/<name>/<variant>/sky_<seed>.npz` |

**One sky, many twins.** A sky is read at the patch's positions moved by a
rotation, with each spin-2 value turned back into the galaxy's own frame
(`sp_validation.mocks.painted.evaluate_rotated`, tested equal to rotating the
alm). Each sky gives N placements whose rotated patches lie at least 10° apart
beyond their own radius, so placements are independent stretches of sky; each
also draws its own noise angles. Galaxies with tomographic bin 0 read the
whole-sample sky.

**Variants** are composed at measurement time from one painting
(`twins.compose`): `clean`, `alpha` (+0.03 e_PSF, near v2.0.1's bin-4 α₄ =
0.028) and `bmode` (+0.3 × a Gaussian pure-B field with C_BB = 10⁻⁹
exp[−(ℓ/2000)²]).

**Measurement.** `measure.py` is a stand-in for the scorecard's function
(fine-grid ξ±, object-wise α, mean shear) and is replaced by it once that is
published in `scorecard/README.md`.

Run everything through `run.sh` (the sp_validation image, with the
`mock-twins` branch of sp_validation on the path).
