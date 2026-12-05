# Goal 3 pilot: nuclear point source + Sersic fits to HST images (`scripts/nuclear_fit.py`)

Status: pilot, run once on 44 targets (2026-11-10/11). Code works end-to-end. Validation shows what the
method can and cannot separate yet (see "Validation" and "Limitations"). Nothing in the repo was
modified; outputs are in `data/nuclear_fit/`.

## What it does

For each target galaxy, for up to 2 instrument/filter "groups" with the most HST visits (plus, for the
sparse survivors, the filter with the HCV flare), capped at 30 visits per group:

1. **Cutouts.** HLA `fitscut` cutouts of each visit, 12.5" on a side. Existing cutouts in
   `data/candidate_review/<id>/` (survivors) and the meeting folder (Abell 370) are reused. New ones go
   to `data/nuclear_fit/cutouts/`.
2. **PSF per target × group** (column `psf_type`):
   - Stars come from 60" cutouts (90" for WFC3/IR) of the 3 deepest visits.
   - A star must satisfy four tests:
     - it sits on the concentration (c14, c48) stellar locus;
     - it is isolated;
     - it has S/N > 30;
     - its peak/flux ratio is 0.6–1.6× that of a Moffat with the instrument's nominal HLA-drizzled FWHM. This rejects compact cluster galaxies, which otherwise dominated the WFC3/IR selection, and cosmic rays.
   - `epsf` (≥5 stars): own numpy ePSF stack — spline sub-pixel registration, 3σ-clipped mean, 2 recentring iterations. photutils could not be installed.
   - `moffat_fit` (1–4 stars): Moffat (FWHM, β) fitted to the stars.
   - `epsf_pooled` (0 stars): the ePSF of the same instrument/filter from another target.
   - `moffat_nominal`: not needed in this run.
   - Used per group: 56 `epsf`, 33 `moffat_fit`, 5 `epsf_pooled`.
3. **Model.**
   - data = Sersic ⊗ PSF + point source (PSF) + sky, fitted by weighted least squares (`scipy.optimize.least_squares`, trf).
   - The Sersic is sampled on a 3× finer grid, convolved with the interpolated ePSF, and then *sampled* at pixel centres. The ePSF already contains the pixel response.
   - The point source is free within 0.3" of the Sersic centre.
   - Noise per pixel: σ² = σ_bg² + signal/t_exp, with t_exp from the HSC `ExposureTime`.
   - Flux errors are scaled by:
     - κ, the correlated-noise factor of drizzled images, measured from PSF-weighted fluxes at blank-sky positions in the large cutouts (median κ = 1.45, range 1.2–2.4);
     - √max(χ²_ν, 1).
4. **Masking.**
   - Fit window radius: 2–3" (deep fields, scaled to the galaxy isophote) or 2.5" (nearby galaxies).
   - Neighbours: steepest-ascent basins of significant peaks are masked.
   - Then twice: positive residuals > 5σ (smoothed) outside 0.4" are masked.
   - Never masked: inside 0.4".
5. **Joint fit per group.**
   - Shared across visits: Sersic (centre, I_e, r_e, n, q, PA) and the point-source offset.
   - Free per visit: a registration shift (±4 px), the sky and the point flux.
   - Solution: sparse-Jacobian least squares, with the point flux and sky solved exactly per visit; full covariance from JᵀJ.
   - Outputs:
     - (a) the GLS mean point flux, its S/N, and the central point fraction = F_pt·EE(0.5") / (F_pt·EE + Sersic flux inside 0.5");
     - (b) χ² of a constant point flux using the full point-flux covariance.
6. **Single-visit fit.** Every visit is also fitted on its own (all 9 nonlinear parameters free, started from the joint solution). These are the `single_*` columns: the single-epoch answer to (a).
7. **Summary.** See "Verdict rules" below.

Run: `import sys; sys.path.insert(0,'scripts'); import nuclear_fit; nuclear_fit.main()`. Stages are
`--stage fit|summary|all`. The fit stage caches one pickle per target × group in
`data/nuclear_fit/cache/fit_v5__*.pkl`, so a rerun resumes. Bump `CACHE_VERSION` to refit. Wall time was
51 min for 95 groups (12 threads in the persistent kernel).

## Outputs (`data/nuclear_fit/`)

- **`fits.parquet`**: 1336 rows, one per target × group × visit. 1276 visits were fitted. 60 were excluded: 32 `saturated core`, 28 `blank pixels at centre`; they are listed with an `excluded` reason. Columns include:
  - PSF type, star count, κ;
  - Sersic n, r_e, q, PA, magnitude;
  - point flux, error, S/N, point fractions, χ²_ν;
  - convergence and bound flags;
  - single-visit fit values;
  - the HCV magnitude of that visit;
  - `hla_header_wcs_offset_arcsec`.
- **`groups.parquet`**: per target × group. 95 groups, 94 fitted; NGC3972 F350LP had no usable visit. Columns: joint statistics, `chi2_var`, `chi2_var_floor`, `p_var_floor`, `degenerate`, `point_sig`, `variable`, `hcv_track_r` / `hcv_track_spearman` / `flare_visit_dev_sigma`.
- **`summary.csv`**: per target (44): significance, point fraction, variability, HCV tracking, verdict.
- `summary_thresholds.json`, `targets.csv`, `psf/*.npz` (PSF stamps), `run.log`.
- Figures: `fig_image_model_residual.png`, `fig_point_vs_hcv.png`.

## Verdict rules (summary stage)

- **Point source.** All of: joint S/N ≥ 5, median single-visit S/N ≥ 3, central point fraction ≥ 0.5 (fixed: the point dominates the central light), and a non-degenerate fit.
  - A fit is degenerate if r_e < 1.5 × PSF FWHM or n is at a bound (0.3 or 8): the Sersic has collapsed into a point and the split is meaningless.
  - S/N alone is useless: almost every galaxy has S/N ≫ 5 (controls 5–460), because real centres are cuspier than a Sersic.
- **Variability.** p(constant) < 10⁻³ with a systematic per-visit floor ε × (central flux).
  - ε is calibrated per regime on the *control* groups, so that their median χ²_ν is 1: ε = 1.4% (deep), 1.0% (nearby).
  - Results report whether variability is seen in one filter or in two or more.
- **HCV tracking (deep field only).** Pearson and Spearman correlation between the per-visit point flux and the HCV flux of the same visit, plus the point-flux deviation at the HCV-brightest visit.
  - In nearby galaxies the HCV source is not the nucleus (novae and Cepheid-field stars 1–5" away), so tracking is not meaningful there.

## Validation (real data only)

Known AGN (9 non-dwarf targets):

| target | result |
|---|---|
| MACS1149 AGN (HCV 48661867) | dominant point (frac 0.74–0.75), variable in both IR filters (p ≈ 0), point flux tracks HCV (r = 0.99, ρ = 0.96) → **variable nuclear point source** ✓ |
| GOODS-N Sy1 (72278579) | point S/N 33–140 but frac 0.10–0.12; variable in F850LP (p ≈ 0), tracks HCV (r = 0.99, ρ = 0.95) ✓ (variable nucleus) |
| Abell 370 AGN (100412836) | dominant point (frac 0.52–0.53, S/N 113–192); statistically variable in F160W (χ² 59/14) but not after the 1.4% floor → "constant nuclear point source" (partial ✓) |
| NGC 3314 (SIMBAD Sy1) | variable in F475W and F606W (p ≈ 0), frac 0.23–0.46 ✓ (variable nucleus) |
| NGC 7250 (SIMBAD AG?) | variable in 2 filters, but r_e at bound and χ²_ν 29–117 (poor fit) — weak |
| M87 (NGC 4486) | 2005–06 nova-survey visits (prog. 10543) have **saturated cores**: 25/28 F606W and 15/29 F814W visits excluded. F814W (14 visits): point S/N 103, frac 0.22, variable (p ≈ 0). M87's flat core is badly described by one Sersic (χ²_ν ≈ 200, ring residual in the figure), so this is not a clean detection |
| GOODS-S AGN 66521697 | point S/N 63–100, frac 0.11–0.23, constant, r_e at bound ✗ |
| GOODS-S AGN 50440472 | **negative** point flux (S/N −40 to −49): the Sersic over-predicts the cusp; failed ✗ |
| UGCA 166 = I Zw 18 (SIMBAD "AGN") | no point source — expected, since I Zw 18 is a blue compact dwarf, not a known AGN |

Controls (no catalogued AGN; HCV "galaxy" class; deep fields 8 targets / 16 groups, nearby SH0ES-type spirals 7 targets / 10 reliable groups):

- **Deep-field control groups.** 2 of 16 pass the point-source rule. 4 of 16 are "variable": 23288998 F850LP, 52455928 in both filters, 84546446 F160W. HCV 52455928 behaves like an AGN: frac 0.94, variable in 2 filters, tracks HCV with ρ = 0.91. It may be an uncatalogued AGN; all controls are HCV-flagged variables, so they are not guaranteed-constant galaxies.
- **Nearby control groups.** 1 of 10 passes the point-source rule (UGC 9391 F814W, a single visit). 2 of 10 are variable (NGC 1309 F555W, NGC 5917 F350LP); both are probably PSF systematics, given a 1-star Moffat PSF for NGC 1309.
- **Local Group dwarfs** (6) resolve into stars and get "not applicable"; their fits are degenerate, as expected.

Reading: the method recovers the strongest real AGN (MACS1149, GOODS-N Sy1, NGC 3314, A370 partly) and the
point flux tracks the HCV photometry for the deep-field AGN. However:
- the point fraction does not cleanly separate AGN from non-AGN in this sample;
- 2 of 5 deep-field AGN fail;
- 20–25% of control groups show "variability" at p < 10⁻³ even after the floor.

All rates are **provisional** (small samples: 16 + 10 control groups).

## Sparse-flare survivors (14)

The key column is whether the nuclear point flux rises in the visit(s) where the HCV source flared:

| survivor | HCV tracking (group) | flare-visit deviation | notes |
|---|---|---|---|
| **67315167** (COSMOS, z = 0.75) | r = 1.00, ρ = 0.93 (F814W), also F606W r = 1.00 | +33σ | point flux ×5 when HCV flux ×1.6; variable in 2 filters; frac (median) 0.08 → a nuclear, point-like flare on a resolved host. **Strongest nuclear-transient candidate** |
| 73791979 (GOODS-N, z = 0.87) | r = 0.93, ρ = 0.98 (F775W); F814W r = 0.99 | +7.4σ | frac 0.38–0.47 |
| 46901548 (SPT0205 field) | r = 0.96, ρ = 0.77 (F105W) | +12.7σ | point ×4.7 at HCV ×1.19; but fits degenerate (compact host) |
| 37418393 (MACS1149, z = 1.09) | r = 0.96, ρ = 0.96 (F814W) | +3.1σ | degenerate (n = 8, r_e 0.07") — host barely resolved |
| 80971393 | r = 0.98, ρ = 1.00 (F140W, 7 visits) | +2.3σ | degenerate |
| 4366879 (MACS0416, z = 0.40) | r = 0.67, ρ = 0.90 (F814W) | +4.1σ | frac 0.05 |
| 34733209, 96798914 | ρ = 0.65 | < 1σ | weak |
| 95023299, 100529660, 56646908, 71786315, 14414002, 19468554 | ρ between −0.63 and 0.26 in the group with most HCV-matched visits | < 2σ | flare not seen as a nuclear point-flux change (95023299 F814W shows r = 0.85 / ρ = 0.78 but p(const) = 0.7: correlated scatter, no significant variation) |

Tracking means the varying light is point-like and at the centre. It does not by itself say TDE rather
than AGN: the deep-field AGN track just as well.

## Important side finding: HLA cutout header WCS is unreliable

HLA `fitscut` cutouts are centred correctly on the requested RA/Dec: the galaxy/nucleus peak lies within
0.5 px of the cutout centre in all checked visits. However, the WCS written into the cutout header is off
by a median of 0.40" (mean 0.63", maximum 3.2") over the 1276 fitted visits, and differs from visit to
visit. `nuclear_fit.py` therefore places the target at the cutout centre.
**`scripts/photocenter_movies.py` uses the header WCS (`world_to_pixel`) for the HCV-source and HyperLEDA
markers, so the markers in the existing movies/summary PNGs may be misplaced by up to a few arcsec.**
That file was not changed.

## Limitations

- **Masking.** Positive-residual masking is aggressive around bright cores. It removes annuli of model mismatch outside 0.4" (A370, MACS1149 in the figure), so the Sersic is then constrained by outer pixels and extrapolated inward. A Sersic + PSF split of a cuspy, non-Sersic centre is inherently model-dependent.
- **Negative point fluxes** are allowed and unconstrained. They signal an over-cuspy Sersic (50440472, NGC 5917 F160W).
- **PSFs.** One PSF per group, not per visit. 33/94 groups rely on a Moffat fitted to 1–4 stars. In M87 the "stars" are mostly globular clusters (102 accepted). There is no PSF focus/breathing model, which likely drives part of the control "variability".
- **Saturation.** Detected by a plateau rule (≥5 connected pixels within 3.5% of the maximum, or blank pixels within 0.5"). Partially saturated cores below that rule can survive.
- **Fit limits.** Registration shifts are bounded at ±4 px. The single-visit fits hit `max_nfev` = 40 in 187/1276 visits (`single_conv1` = False); the joint fits failed to converge in 4 groups (30/1276 visit rows: ESO594-4 F814W, HCV80971393 F105W, NGC3370 F555W, NGC4424 F350LP).
- **Cosmic rays.** HLA combined images are assumed CR-clean. A CR inside 0.4" of the centre in a single visit would look like a flare.

## Next steps

1. **Masking.** Mask only *compact* positive residuals (area-limited), not whole annuli. Try Sersic + exponential (bulge + disc) or core-Sersic for nearby early types (M87).
2. **Per-visit PSF.** Build per-visit (or focus-matched) PSFs. Use the STScI empirical PSF library for ACS/WFC3 (needs a new domain approved) where fields have no stars.
3. **Survivors.** Look at 67315167, 73791979 and 46901548 visit by visit (`fits.parquet`, `single_*` columns). Check that the flare visits are not edge or CR artefacts, then look for AGN evidence (X-ray, mid-IR colours, spectra).
4. **Controls.** Enlarge the control set with galaxies that are *not* HCV-flagged variables (HSC sources in the same images). This gives a clean false-positive rate, which the present controls cannot.
5. **Photocentre markers.** Fix the WCS issue in `photocenter_movies.py` (use the cutout centre or recompute from HSC `XImage`/`YImage`).
