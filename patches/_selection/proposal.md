# First v2.1.0-edge patches: proposal

Fifteen patches of ~215 CFIS r tiles (~50 deg²) each, chosen from the per-pixel v2.0.1 table `pixels.csv`. Pixels are HEALPix order 3 (nside 8), **NESTED** ids (`pix_ring` gives the RING id). A pixel patch is every tile that holds v2.0.1 galaxies and whose centre falls in the pixel. Tile lists are in `patches/<name>/tiles.txt`; `choose_patches.py` writes them. The map is `selection.png`.

## The ten that go first

| # | name | built as | centre (RA, Dec) | tiles | condition | key numbers |
|---|---|---|---|---:|---|---|
| 1 | `hscz-blitz` | custom block: the 72 blitz tiles plus the 143 tiles nearest them | ~149, 48 | 215 | (i) tomographic + HSC z, on Fir | all 72 blitz tiles, 173 HSC-z tiles, 100% tomographic tiles; overlaps pixels 91 (69 blitz), 89 (3 blitz), 92, 94, 113 |
| 2 | `canary-sharp` | custom block: the 29 tiles of the canary box (RA 330–334, Dec 25–27), grown one contiguous tile at a time choosing the sharpest neighbour | ~335, 23 | 215 | (ii) sharp-seeing South Cap canary | block median FWHM 0.585″ (box alone 0.526″); spans RA 328.8–342.3, Dec 18.5–27.0; overlaps pixels 197, 199, 208, 210, 314; outside the tomographic footprint |
| 3 | `leak-p182` | pixel 182 | 236.3, 66.4 | 214 | (iii) leakage, bin 4 | α₄ = +0.063 ± 0.021 (largest bin-4 α of the full pixels); FWHM 0.79″ |
| 4 | `leak-p180` | pixel 180 | 243.0, 60.4 | 217 | (iii) | α₄ = +0.054 ± 0.021 |
| 5 | `leak-p174` | pixel 174 | 187.5, 54.3 | 216 | (iii) | α₄ = +0.041 ± 0.015, α(all) = +0.014 ± 0.007 |
| 6 | `stars-p148` | pixel 148 | 258.8, 35.7 | 213 | (iv) high star density | 2,057 PSF stars/deg² (densest full tomographic pixel), b = 34° |
| 7 | `seeing-p125` | pixel 125 | 157.5, 78.3 | 201 | (iv) poor seeing | worst median FWHM, 0.906″ (p10 0.78″); 71% tomographic; α = +0.019 ± 0.008 |
| 8 | `calum-p178` | pixel 178 | 217.5, 54.3 | 217 | (v) Calum's region | contains M101 and 203 of the 884 tiles of P3 rows 277–296 that hold Calum's region (see below); α₄ = +0.029 ± 0.015 |
| 9 | `negalpha-p85` | pixel 85 | 174.4, 41.8 | 214 | contrast to (iii) | α₄ = −0.041 ± 0.018 |
| 10 | `negalpha-p165` | pixel 165 | 219.4, 41.8 | 214 | contrast to (iii) | α₄ = −0.041 ± 0.019 |

Patches 9 and 10 give the leakage patches a negative-α control: if a pixel-level α₄ of ±0.04 is noise, the new stack should move all five toward the same value.

## Five more for diversity, inside the tomographic footprint

| name | pixel | centre | tiles | why |
|---|---|---|---:|---|
| `negalpha-p87` | 87 | 173.6, 48.1 | 214 | the strongest one-point α outlier of all galaxies: α = −0.047 ± 0.010 (4.6σ from the mean) |
| `sharp-p151` | 151 | 263.6, 48.1 | 217 | sharpest full tomographic pixel (FWHM 0.62″, p10 0.53″) at low latitude (b = 32°, 1,679 stars/deg²): the canary's stress inside the footprint |
| `clean-p172` | 172 | 199.3, 48.1 | 213 | baseline: highest n_eff of the full pixels (8.10 arcmin⁻²), b = 68°, α consistent with zero |
| `south-p40` | 40 | 11.3, 35.7 | 169 | the South Cap's tomographic strip (100% tomographic, 38.8 deg²; the strip is too narrow for a full 215-tile pixel) |
| `hscz-p92` | 92 | 160.7, 48.1 | 216 | second HSC-z pixel (61 HSC-z tiles), α₄ = +0.031 ± 0.016 |

## How the numbers were made

- **Area and footprint:** v2.0.1 `footprint-nside4096-ring.fits` and `footprint-tomo-nside4096-ring.fits` summed into parent order-3 pixels. Total 5,209.56 deg² and 4,573.76 deg² tomographic, equal to the release README.
- **Tiles:** the 22,901 run1-snap3 tiles (`data/v2.x/run1-snap3/MANIFEST.json`) placed by centre (Dec = YYY/2 − 90, RA = XXX/2 / cos Dec); 22,199 of them hold v2.0.1 galaxies, the release's number.
- **Seeing:** PSF FWHM = 2.3548 √(T_PSF/2) from HSM `T_PSF` (arcsec²) of the v2.0.1 reserve stars (both HSM flags 0); median, 10th and 90th percentile over star entries in the pixel. Survey median 0.719″, matching the per-exposure seeing table (0.729″).
- **Star density:** unique PSF stars (`catalogs/psf`, 5.40 M) per deg² of v2.0.1 area.
- **n_eff:** (Σw)²/Σw² per arcmin² of v2.0.1 area with `w_des`, the release's definition; `n_eff_tomo` uses tomographic galaxies over tomographic area.
- **α:** one-point leakage slope, weighted least squares of calibrated galaxy e on the PSF e at the galaxy (`e1_PSF`, `e2_PSF`), the two components stacked with a free intercept each, weights `w_des`. `e` is the catalogue's calibrated `e1`, `e2` (whole-sample response R_all); for bin 4 the shear is R₄⁻¹ R_all e with R₄ from `response.json`. The error is the heteroscedastic (sandwich) error from the residuals, which is shape-noise dominated. Whole-sample check: α = 0.0014 (release objectwise ⟨a_ii⟩ = 0.0012 ± 0.0007); bin 4 α₄(1-pt) = 0.014.
- **Calum's region:** `p3ab400`, now 383 tiles: IDdec rows 277–296 (Dec 48.5–58.0°) inside the 617 P3a+P3b tiles, minus 17 tiles around M101 (exposures at RA 210–212°, Dec 53.9–54.8°). Source: `pando/.felt/unions/unions-analysis-lead/unions-deep-push/prepare-and-run-the-100-deg/prepare-and-run-the-100-deg.md` (Status, 13 Dec) and its `ledger.md`. The tile list itself (`/project/6001537/cmurray/psf_improved/regions/p3ab400.txt`) is on Nibi, not on Fir, so the table marks the superset, P3 tiles (`shapepipe/auxdir/CFIS/tiles_202510/tiles_P3.txt`) in rows 277–296: 884 tiles, RA 190–230°. Pixel 178 holds M101; the region's exact RA span is inferred (from the Nibi campaign notes, p3a/p3b sit at RA ~205–228°), so `calum-p178`'s overlap is probable but not verified tile by tile.

## What the per-pixel leakage map says

- Per-pixel α scatters more than its errors: χ² = 189 for 121 pixels over 10 deg² (all galaxies), 149 for 114 (bin 4). The all-galaxy excess is carried by a few pixels: 87 (−0.047 ± 0.010), 250 (+0.028 ± 0.011), 238 (+0.039 ± 0.016), 125 (+0.019 ± 0.008). Bin 4 has no pixel beyond 3σ.
- The one-point α₄ = 0.014 over the whole sample is half the two-point α₄ = 0.028 ± 0.006 of `bin-4-leakage-is-alpha`; single pixels cannot measure α₄ to better than ±0.015, so patches 3–5 are picked on 2–3σ excesses and are as likely to show regression to the mean as a real hot spot. That is why the negative-α controls are in the first ten.
- The canary is sharp only in the box: stars inside RA 330–334°, Dec 25–27° have median FWHM 0.526″, while the order-3 pixels around it are ordinary (210: 0.753″, 208: 0.648″). A full pixel would dilute the canary, hence the custom block.
- `tau_loo.npz` (each pixel's leave-one-out shift of the full-sample and bin-4 τ₀, τ₂ and its share of their jackknife variance) is computed by `tau_loo.py`; when it lands, `build_table.py` adds `*_jkvar_share` and `*_pull` columns to `pixels.csv`, which may move the leakage picks.
