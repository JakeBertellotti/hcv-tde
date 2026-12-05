# Our own HCV from HSC v3 — GOODS-North pilot (goal 2)

Script: `scripts/hsc_variables.py` (run `main()` then `make_figures(res)` inside the persistent
kernel of env `hcvtde`). Outputs: `data/hsc_hcv/` (git-ignored). No existing repo file was modified.

## 1. Data access route (no CasJobs needed for one field)

* The public MAST catalogs API serves HSC v3 per-image photometry via cone search:
  `GET https://catalogs.mast.stsci.edu/api/v0.1/hsc/v3/detailed.csv?ra=..&dec=..&radius=<deg>&pagesize=500000`
  (column list: `.../hsc/v3/detailed/metadata.json`). `summary/magaper2.csv` takes the same cone and
  returns `NumImages` plus per-filter median/MAD/N. `pagesize` above about 1e6 gives HTTP 422; 500000 works.
* The cone selects on the **match** position, so every detection of a MatchID arrives in one response.
  The field box (RA 188.80–189.60, Dec 62.05–62.40) is cut into 121 square cells of 0.035° in Dec.
  Each cell is queried with a circumscribing cone, and only the MatchIDs whose MatchRA/Dec fall inside
  the cell are kept, so no paging is needed. The largest single response was 29,498 rows. The download
  took 88 s with 4 threads, and the tiles are cached per cell in `data/hsc_hcv/tiles/`, so a rerun resumes.
* **Pitfall found:** `ImageID`/`SourceID` belong to the white-light *detection* image and are shared by the
  per-filter measurements. Deduplicating on them silently deletes ~28 % of the rows. The unique row key
  is `CatID` (= MatchID + MemID).
* Completeness: 96,026 summary MatchIDs and 698,838 detailed rows. 95,929 MatchIDs have exactly
  `NumImages` detailed rows; 97 have 1–6 extra rows. The detailed table also holds 2,076 MatchIDs that
  are absent from the summary table, all with a single detection and so irrelevant here
  (`completeness.json`). All 170 HCV GOODS-N sources (HSC group 1084534) are in the download.
* The API does **not** serve `MagerrAper2` or SExtractor flags, which the HCV used. See the deviations below.

## 2. Method (adapted from Bonanos et al. 2019, A&A 630, A92, Sects. 3–4)

Light curve (LC) = one MatchID in one instrument+filter (HCV naming `ACS_F814W`, `WFC3_F160W`, ...).
The field is a single HSC group, so the HCV "subgroup" here is simply the instrument+filter.

1. Cuts: CI<5, MagAper2<31, MagAuto<35, Flags<4, no nulls (698,838 → 688,121 detections).
2. Magnitude-dependent scatter σ(m) per filter = running median of 1.4826·MAD over all LCs with n≥5.
3. "Potential outliers" (the HCV synthetic-error idea): a point is rejected when its astrometric offset D
   is >5σ above its (filter, 0.5-mag bin) distribution, or when its CI and its Aper2−Auto deviation from
   the LC median are *both* >10σ. This rule was **calibrated on real data**: the raw HSC points that the
   published HCV light curves omit. Of points with D z>5, 99 % had also been removed by the HCV. CI or
   Aper2−Auto flags at 5σ agreed with the HCV only ~20 % of the time, and using them cost 37 HCV variables.
4. Bad images: an image is dropped when >20 % of its ≥10 multi-epoch sources deviate by >3σ(m).
   58 of 1,829 images were dropped.
5. Local zero point: each point is corrected by the median residual of ≥5 clean neighbours within
   20″ in the same image. This applied to 91 % of detections.
6. Variability: MAD vs median magnitude, with 20 overlapping equal-count bins (30 % overlap) after dropping
   the 0.5 mag brightest and 0.2 mag faintest. A LC is variable if MAD > median + 5·σ_clip(MAD) in its
   bin **and** χ²_red > 3, where χ² uses σ(m) as the per-point error. The thresholding is done
   separately for n≥5 (the HCV rule) and for n = 2, 3 and 4 (the sparse extension), because the MAD
   distribution depends on n. A source is an MFVC if it is variable in >1 filter, otherwise an SFVC.
   `epoch_class` = 5+ if any variable LC has n≥5, else 2-4.
7. The HCV's 3σ self-outlier clipping is **off** by default. In GOODS-N it hit mostly points the HCV kept
   (21 % agreement), recovery was unchanged with or without it (53 vs 54 SFVC in the first
   configuration), and it deletes single-point flares.
8. Vetting columns (no extra cut): `n_cand_same_image` / `image_flag`, set when ≥5 variable LCs have their
   brightest point in the same image. Some WFC3/IR F160W images from program 12444 host up to 20 such
   peaks; persistence or calibration problems are possible but unchecked. `peak_sig` / `n_bright3` give the
   brightest-point significance and the number of >3σ-bright points.

## 3. Comparison with the published HCV (170 GOODS-N sources; HCV AutoClass 2 = MFVC, 1 = SFVC)

| HCV sources | MFVC (29) | SFVC (141) | total |
|---|---|---|---|
| recovered, ≥5 epochs | 29 | 97 | **126 (74 %)** |
| recovered only as a 2–4-epoch variable (points removed by our cleaning) | 0 | 6 | 6 |
| missed: MAD < 5σ | 0 | 23 | 23 |
| missed: MAD passes, χ²_red ≤ 3 | 0 | 13 | 13 |
| missed: <5 points left after cleaning, not variable | 0 | 2 | 2 |

* All HCV multi-filter variables are recovered. The misses are all single-filter HCV candidates near
  the threshold; the paper itself rates SFVCs as less reliable. The χ² misses are expected because we
  lack SExtractor errors, and our σ(m) is the median scatter, which is larger.
* Our magnitudes reproduce the HCV light-curve magnitudes (σ of HCV − raw MagAper2 = 0.0065 mag;
  100 % of HCV points match an HSC detection at mid-exposure MJD).
* **New candidates** (not in the HCV): **224 with ≥5 epochs** (85 MFVC; 207 without the image flag) and
  **725 with only 2–4 epochs** (422 / 217 / 86 with n = 2 / 3 / 4; 71 MFVC; 566 without the image flag).
  Our full list has 350 (≥5) + 731 (2–4) sources. The new ≥5-epoch candidates have not been visually
  vetted, so treat them as candidates; the HCV paper reports ≥80 % purity *after* its own visual QC.
* TDE-relevant caveat: of the 9 earlier sparse-TDE shortlist sources in GOODS-N, the MAD selection
  recovers 4 and misses 5. The 5 missed sources have peak significance 11–34σ and χ²_red 19–161 but
  MAD significance < 5. MAD is robust by design and ignores 1–2 flared points in a long LC, so a
  TDE search must not rely on MAD alone (see `peak_sig`). As a provisional, uncalibrated count, 494
  sources with n≥5 have ≥2 points >3σ bright and a peak >5σ.

Examples (`example_lightcurves.png`): 45886448 (recovered HCV MFVC, 24 epochs), 34733209 (HCV, missed
at 4.4σ; an earlier same-night bad-visit suspect), 11320884 (new, ≥5 epochs, 6 filters), 51274709 (new,
2 epochs, fades 1.2 mag in F775W/F850LP within 50 d), 65609246 (new, 3 epochs), 67478810 (new, 4 epochs).

## 4. Files in data/hsc_hcv/

`hsc_detailed_goodsn.parquet` (all 698,838 HSC detections), `hsc_summary_goodsn.parquet`, `tiles/`,
`download_log.csv`, `completeness.json`, `hsc_cleaned_photometry.parquet` (flags, ZP, σ(m)),
`variability_per_lc.parquet` (92k LCs: n, m0, MAD, thr, mad_sig, chi2_red, peak_sig, var),
`our_variables.csv` (1,081 sources, `in_hcv`, `epoch_class`, `class`, `image_flag`),
`hcv_comparison.csv` (per HCV source: status and reason), `hcv_comparison_per_lc.csv`, `bad_images.csv`,
`run_log.json`, `hsc_hcv_comparison.png`, `example_lightcurves.png`.

## 5. Scaling to the whole HSC

* HSC v3 has 542 M measurements of 108 M sources, so GOODS-N (0.70 M) is ~0.13 % of it. At the
  pilot's rate (~8k rows/s, 4 threads) a full download is roughly 19 h and ~30 GB of parquet. This is
  feasible through the public API without CasJobs, provided the tiling is **adaptive**: dense fields
  (LMC/SMC, bulge, globular clusters, M31) need smaller cones, sized from the `summary` counts first.
  Responses should also stay well below 500k rows. CasJobs (account required) would be faster for
  bulk SQL, but it is not required.
* Processing took ~90 s for 0.7 M detections in one kernel, so ~20 h serial for the whole HSC. HSC
  groups are independent, so per-group runs parallelise trivially. The local-ZP neighbour loop is the
  hot spot.
* Required generalisation: loop over HSC `GroupID` (not served in the detailed table; use the HCV's group
  list or derive groups from overlapping images), keep the per-(group, filter) thresholds, and keep the
  HCV's ≥300-source minimum per subgroup.

## Deviations from the HCV method

No MagerrAper2 or SE_flags in the API, so the MagerrAper2 and SE_flags cuts were skipped and χ² uses
σ(m). The potential-outlier rule was calibrated on the HCV's own kept/dropped points in this field
(mild circularity). The constant-median model replaces the HCV's weighted linear fit, and self-clipping
is off. No visual validation stage was run. The field box is not restricted to HSC group 1084534, because
GroupID is not served by the API tables, so membership was not checked.
