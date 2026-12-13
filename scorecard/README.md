# Scorecard

Each patch is scored twice on the same tiles: the released v2.0.1 catalogue cut
to the patch, and a stack's ShapePipe run calibrated the way the release is.
Both go through one measurement, and so do the mock twins (`mocks/`).

| module | does |
|---|---|
| `catalogues.py` | builds a **patch catalogue** directory: `new` from a stack's `final_cat`/`full_starcat` files, `old` from v2.0.1 |
| `measure.py` | `measure(gal, stars, theory, ...)`: one patch catalogue in, its data vectors out; no file I/O |
| `score.py` | measures old and new, adds the matched-galaxy (paired) view, writes `scorecard.json` |
| `run.sh` | runs any of these in the sp_validation container with the `edge` checkouts on `PYTHONPATH` |

## The patch catalogue

A directory with `galaxies.parquet`, `stars.parquet`, `record.json` (the
calibration record in the release layout: `R`, `c_e`, per-bin `R` under
`bins`, weight table) and `meta.json` (tiles, area, cut flow, bin counts).

`galaxies.parquet`, one row per selected galaxy:

| column | meaning |
|---|---|
| `RA`, `Dec` | degrees |
| `e1`, `e2` | shear calibrated with the whole sample's response and `c_e` (the release's `e1`, `e2`) |
| `g1`, `g2` | shear calibrated with the galaxy's own tomographic bin's response, bin's weighted mean removed (bin 0: the whole sample's) |
| `w` | DES weight (`w_des`) |
| `e1_PSF`, `e2_PSF` | PSF ellipticity at the galaxy (`NGMIX_G*_PSF_ORIG_NOSHEAR`) |
| `SIZE_RATIO`, `SNR` | metacal no-shear T/T_PSF and S/N |
| `N_EPOCH` | epochs |
| `TOM_BIN_ID` | 0–4 by the release's n(z) assignment (DR6 BPZ + SOM model of v2.0.1); 0 = no bin |
| `OBJECT_ID` | DR6 object ID (−1 when none), the key of the paired view |
| `TILE_KEY` | tile as an integer (194248 for 194.248): the jackknife unit of one-point errors |

`stars.parquet`, one row per PSF star per exposure: `RA`, `DEC`, `X`, `Y`,
`EXPOSURE`, `CCD_NB`, `MAG`, `SNR`, `HSM_{G1,G2,T}_{STAR,PSF}`, the fourth
moments `HSM_{M4_1,M4_2,RHO4}_{STAR,PSF}` and `HSM_FLAG_{STAR,PSF}`.
`measure` keeps stars with both flags zero and |1 − T_PSF/T_star| < 0.3,
the v2.0.1 leakage selection.

Galaxies belong to the tile whose unique area holds them (the release's
overlap cut against every run-1 tile), so a tile list defines the same sky
for both catalogues.

**New-stack calibration** (`catalogues.py new`): v2.0.1's `config_mask.yaml`
with `gal_rel_size_min: 0.4` (stack 1's `T/T_PSF > 0.4`, `S/N > 10`) and
without the run-1 broken-PSF CCD list (the stack's per-CCD PSF gate replaces
it); a DES weight table, response and `c_e` fitted on the patch with
`sp_validation.response`; the **joint** response `R_joint` (FusionFilter);
per-bin responses with the table held fixed, as `sample.bins` does. Objects
take `Z_B` and GAaP magnitudes from the run-1 collection's PhotoPipe
extension by `OBJECT_ID`; `meta.json` reports the fraction without them.

## `measure`

```python
from scorecard import measure
out = measure.measure(gal, stars, theory, area_deg2=None, samples=measure.SAMPLES,
                      blind=True, threads=32, npatch=None, nrot=20, lmax=4096,
                      parts=("shear", "stars", "leakage", "bmodes"))
theory = measure.release_theory(".../v2.0.1/nz", None)   # {sample: ((θ, ξ+), (θ, ξ-))}
```

`gal` and `stars` are pandas DataFrames in the columns above (`stars=None`
skips the star and leakage parts). Samples are `all` (reads `e1`, `e2`) and
`bin1`…`bin4` (read `g1`, `g2` of that bin). A mock twin replaces `e1`,
`e2`, `g1`, `g2` and keeps everything else.

Returns, per sample where it applies:

- `shear`: `n_gal`, `n_eff`, `sigma_e`, `information` (n_eff/σ_e²), mean
  shear with tile-jackknife errors, mean S/N and size ratio;
- `stars`: counts (stars, exposures, CCDs, stars per CCD), PSF residuals
  (δe, δT/T, −⟨P·δe⟩) overall, at CCD edges and interiors, against
  magnitude, edge distance and seeing, fourth moments, and `rho`: ρ₀–ρ₅ with
  star weights matched to the galaxies' sky and jackknife errors;
- `leakage`: τ₀, τ₂, τ₅ with analytic errors, the `lsq` fit of α, β, η, c₁,
  c₂ (`sp_validation.leakage_fit`), χ²/PTE, and ξ_sys/ξ₊ per θ and averaged
  over 12–83′ and 1–250′, against the theory ξ₊ of the sample's n(z);
- `bmodes`: COSEBIs B_n (6 modes; 1–250′ and 12–83′) with jackknife
  covariance and PTE, pure-mode ξ_B± in 6 bins over 1–250′ with PTE, and
  pseudo-Cℓ BB (NaMaster catalogue field, ℓ ≤ 4096, 12 log bands) with its
  shape-noise bias and noise-only scatter from `nrot` random rotations.

**Blinding.** `blind=True` is the default and data always use it: no galaxy
E-mode statistic leaves `measure`. ξ± are formed inside `bmodes` only to
derive B-mode statistics; COSEBIs E_n are discarded on return from the
transform; pseudo-Cℓ keep BB alone. B-mode statistics are unchanged by the
UNIONS blind, which shifts E-type theory rows only. ξ_sys/ξ₊ is a ratio to
*theory* ξ₊. `blind=False` (mocks only) also returns ξ± (`bmodes.<s>.xi`),
COSEBIs `En`, pure-mode ξ_E and pseudo-Cℓ EE.

## Running

```bash
S=/scratch/cdaley/v2-1-0-edge/calibrated
scorecard/run.sh scorecard.catalogues old --tiles patches/hscz72/tiles.txt --out $S/v2.0.1/hscz72
scorecard/run.sh scorecard.catalogues new --tiles patches/hscz72/tiles.txt \
    --runs /scratch/cdaley/v2-1-0-edge/collected/stack-1/hscz72 --out $S/stack-1/hscz72
scorecard/run.sh scorecard.score --old $S/v2.0.1/hscz72 --new $S/stack-1/hscz72 \
    --out results/stack-1/hscz72
```

Each under Slurm, never on a login node. `jobs/patch.sbatch <stack> <patch>`
does all three for one patch (v2.0.1 is built once per patch and its
measurement is cached as `measured.json` beside it). Patch catalogues live on Fir under `/scratch/cdaley/v2-1-0-edge/calibrated/<stack>/<patch>/`.
