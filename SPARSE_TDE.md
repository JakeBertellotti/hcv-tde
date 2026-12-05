# Sparse-light-curve TDE search (hand-off, 2026-11-08)

The LightGBM classifier and the funnel's light-curve checks (1–4) need well-sampled light curves.
`hcv_tde.sparse` scores light curves with any number of points (≥ 2) by Bayesian model comparison, so
HCV sources with only a handful of flare points can still be found and passed to the funnel's
host and catalogue checks.

## Method (`src/hcv_tde/sparse.py`)

Each class is a generative model, compared through its evidence (marginal likelihood) in flux space:

- **Flare classes** TDE, SNIa, SNII, OtherSN: `F_i = c_b + A · s_T(t_i − t0, λ_b)`. The templates `s_T` are
  the real ZTF light curves from `transfer.py` (`ZTFTemplate`, HST colours from the blackbody that matches
  ZTF g − r). The model integrates out:
  - the peak time `t0`: uniform over every epoch at which the flare could touch the data;
  - the amplitude `A`: log-uniform, or a luminosity function when a host distance is given;
  - the template `T`: uniform over the class library.
- **Stochastic**: a damped random walk (AGN, sparsely sampled variable stars, excess jitter); amplitude and
  timescale are log-uniform.
- **Constant**.
- The per-filter level `c_b` is integrated analytically under a flat prior (`free_offset=True`, the default,
  for HCV total = host + transient) or fixed at 0 (`free_offset=False`, for difference photometry).
  For fixed `T` and `t0`, the log-likelihood ratio against a constant source is
  `A·b − A²·a/2`, with `a = sᵀPs`, `b = sᵀPF` and `P` the weighted projection that removes each filter's mean.
- A `t0` that puts the whole flare between visits contributes a likelihood ratio of exactly 1. This is the
  built-in Occam penalty for sparse sampling.

Outputs per source:
- `lnB_<class>`: log Bayes factor against constant.
- `P_<class>`: posterior with equal priors.
- `lnB_flare_vs_null`: the flare classes against constant and random walk.
- `lnB_TDE_vs_rest`: TDE against the mean of the other classes.
- `TDE_t0_map`, `TDE_peak_mag_map`: the best-fitting TDE peak time and peak magnitude.

`LUMINOSITY_PRIOR` holds the peak absolute magnitudes of the ZTF templates, measured with TNS redshifts:
TDE −19.58 ± 1.33 (n = 101), SNIa −18.99 ± 0.53, SNII −17.77 ± 1.15, OtherSN −18.57 ± 1.74.

## Scripts

| script | what it does | output (`data/sparse/`, git-ignored) |
|---|---|---|
| `scripts/run_sparse_hcv.py [n_jobs]` | Full HCV in two stages. Stage 1 uses TDE templates + random walk on every source with span ≥ 30 d and ≥ 1 point > 3σ and > 0.1 mag above its filter median. Stage 2 runs all classes where `lnB_TDE_vs_null > 0`. Chunked and resumable. | `hcv_sparse_scores.parquet` |
| `scripts/sparse_real_eval.py [n_jobs]` | Validation on **real data only**: real ZTF TDEs and SNe cut to k = 2/3/5/8 real detections, scored against templates from other objects; real catalogued HCV sources as false alarms. | `real_eval_ztf.parquet`, `real_eval_summary.json` |
| `scripts/sparse_eval.py [n_jobs]` | Injection test: real ZTF templates on real HCV cadences plus a host; compared with funnel checks 1–4. | `eval_results.parquet` |
| `scripts/candidate_review.py` | Review bundle per candidate: HST per-visit cutouts, GIF movies, DS9 blink `.bat` files, light curve, SIMBAD/NED/VizieR context, Legacy Survey image. | `data/candidate_review/` |
| `tests/test_sparse.py` | Numerical checks with real ZTF templates; skipped without `ztf/data`. | |

`candidate_review.py` needs network access to `mast.stsci.edu`, `catalogs.mast.stsci.edu`, `hla.stsci.edu`,
`ned.ipac.caltech.edu`, `www.legacysurvey.org` and VizieR/SIMBAD. CDS Strasbourg was offline in November 2026,
so the script uses the official CfA mirrors (`VIZIER_SERVER`, `SIMBAD_SERVER` at the top). Switch back when CDS returns.

## Results so far

**Full HCV** (81,816 sources; 27 min on 22 cores):
- 46,801 sources scored.
- 880 have `lnB_flare_vs_null > 3.29`, the threshold that lets through 1% of simulated AGN, periodic and
  constant sources.
- 539 of those prefer TDE.
- 513 of the 539 are in crowded fields: Milky Way plane, Magellanic Clouds, or more than 5 HCV variables
  within 30″ (`pipeline.crowding`).
- 26 are uncrowded (`sparse_tde_shortlist.csv`). The review bundle for these is in `data/candidate_review/`.

**Catalogue matches among the 26** (position only):
- Known SNe: 62506427 = SN 2010lw, 95204373 = SCP 15C1, 13756539 = "Hawk SN", 9002868 = SN FM26 (possible SN).
- Variable stars: 86437200 = Cepheid; 28768771 = long-period variable.
- AGN: 100769890.
- 72403285 lies 2.5″ from SN 2012ht in NGC 3447 (~20 Mpc). Its HCV magnitude, ~21.2, gives
  M ≈ −10, far fainter than a TDE; it is probably the SN's late tail or a bright variable star.
- 94804237 is in the M4 globular-cluster field.

**Real-data validation** (ROC AUC, TDE vs SN; 120 real ZTF TDEs, 283 real SNe, 2 subsamples each):

| real detections kept | 2 | 3 | 5 | 8 |
|---|---|---|---|---|
| free baseline (what the HCV run uses) | 0.48 | 0.43 | 0.52 | 0.62 |
| known baseline | 0.65 | 0.75 | 0.85 | 0.87 |
| known baseline + TNS distance | 0.71 | 0.78 | 0.87 | 0.88 |

Real catalogued HCV sources passing the flare threshold:
- Periodic variables: 0 of 165.
- Novae and CVs: 0 of 3.
- SNe II: 0 of 3.
- SNe Ia: 2 of 6.
- AGN: 2 of 84.

TDE-preferred among those: 1 AGN and 1 SN Ia.

So the flare detection is reliable. Class discrimination is good **when the baseline is known** and is lost
when every filter's level is free: with 2–3 points split over filters, a filter's lone point is absorbed by
its own offset.

### Where an HCV source sits between the "free" and "known" rows

No change to the model is needed. With a flat prior on `c_b`, that filter's quiet points already pin the
host level inside the likelihood. n quiet points at known flux are exactly equivalent to a Gaussian prior on
`c_b` with variance σ²/n, and a prior estimated from the same points would count them twice. A source with
many quiet points in every flare filter therefore behaves like the "known" row; one with none behaves like
the "free" row. `scripts/sparse_funnel.py` reports this as `n_quiet_min`, the fewest quiet points in any
flare filter.

## Funnel checks 5–8 on the sparse flares (`scripts/sparse_funnel.py`)

All 880 sparse flares (`lnB_flare_vs_null > 3.29`) went through the funnel's evidence checks, with the sparse
evidence standing in for checks 1–4. Outputs:
- `data/sparse/sparse_funnel_verdicts.parquet` / `.csv` and `sparse_funnel_summary.csv`
- `data/sparse/shortlist_luminosity.csv` for the 26 shortlisted sources

Result:
- 876 ruled out at check 5 as "point-like in HST and not at a catalogued galaxy centre".
- 1 cannot be judged (crowded field).
- 3 are off-nucleus in a galaxy disk (NGC 3314, NGC 1015, one unnamed).

**Caveat: check 5 does not work in deep fields.**
- HyperLEDA lists nearby galaxies only, so none of the 880 sources has a centre within 3″.
- Galaxies at z ≈ 1 are compact: HSC CI is 1.1–2.2, below the 2.26 star/nucleus threshold.
- 14 of the 26 shortlisted sources are within 0.7″ of a NED galaxy, yet all were called "stars".
- GLADE+ is local, so it gives no distance either.

Using the nearest NED galaxy's redshift instead (some are photometric; no K-correction), the flare
amplitude, which is host-free (`funnel.flare_magnitude` takes the flux difference), gives
M ≈ −18 to −21 for 10 deep-field candidates. That is the luminosity range of TDEs and also of SNe Ia.
Two nearby ones are far too faint: 72403285 (M = −10.2, NGC 3447) and 28768771 (M = −6.0).

### With the deep-field nucleus test (NED), 2026-11-08

`sparse_funnel.py` now treats three things as evidence:
- a NED galaxy (types G/GPair/GTrpl/GGroup) within 0.7″ as nuclear, when HyperLEDA has no match;
- a NED QSO within 1″ as an AGN;
- the NED redshift as the distance (Planck18 plus a (1+z) bandwidth term) when GLADE+ and Cosmicflows-4 have none.

The NED cones are cached in `data/cache/ned_hosts/`. Only the 41 uncrowded sources are queried.

Result for the 880 sparse flares:

| outcome | n |
|---|---|
| ruled out, point-like and not on a galaxy | 851 |
| ruled out, off-nucleus in a nearby galaxy disk | 3 |
| cannot judge, crowded | 1 |
| ruled out, known AGN (Milliquas) | 2 |
| ruled out, known SN Ia (Asiago) | 1 |
| ruled out, flare fainter than M = −16 | 3 |
| **not excluded** | **15** |
| **not excluded, no distance** | **4** |

`data/sparse/sparse_funnel_survivors.csv` lists the 19 survivors: 12 from the shortlist and 7 new flares
that did not prefer the TDE templates. All 19 have folders in `data/candidate_review/`, and `index.csv`
there has a `funnel_verdict` column.

Three survivors are already catalogued, because the funnel does not consult SIMBAD:
- 13756539: Hawk SN
- 56366156: SN? [KBC2008]
- 15566305: NED supernova TKRS 13613

A fourth, 86437200, has a Cepheid 0.12″ away (field near NGC 4258).

NED redshift flags in this sample are PUN, UUN, SUN, SLS and PSE. These codes are not decoded here; the first
letter looks like P(hotometric), S(pectroscopic) or U(nknown), but check NED's documentation before using them.

### With the SIMBAD/NED known-object check, 2026-11-08

A source counts as the same object as a catalogue entry within 1″ (`KNOWN_RADIUS`) when that entry is
- a SIMBAD supernova (`SN*`, `SN?`) or variable star (Cepheid, RR Lyrae, LPV, `V*`, …),
- a SIMBAD AGN or QSO,
- a NED `SN` or `QSO`.

SIMBAD queries go to the CfA mirror, and results are cached in `data/cache/simbad_known/`.

Five survivors drop out:
- 13756539: Hawk SN / HST04Haw
- 56366156: HST05Ton
- 15566305: HST04Cum
- 61078852: HST04Cay
- 86437200: Cepheid [HM2015] C092

**14 remain not excluded** (`data/sparse/sparse_funnel_survivors.csv`):
- 12 have a distance: M_flare from −18.1 to −20.3, all on NED galaxies at z = 0.40–1.30.
- 2 have no distance: 80971393 and 46901548.
- 9 of the 14 are in the original shortlist.

## Next steps

1. **Transient catalogues for the deep fields.** The HST04/HST05 names are SNe from the GOODS HST SN search.
   The remaining GOODS-N/CDF-S survivors may be unpublished SNe from the same campaigns; check the published
   candidate tables (e.g. Strolger et al. 2004; CANDELS/CLASH SN papers).
2. **Same check for the funnel's point-like rejects.** SCP 15C1 and SN FM26 were ruled out earlier, at check 5,
   so the known-object check never saw them; nothing in the current 14 depends on this.
3. Visual vetting of the 14 survivors (and the rest of the 33) in `data/candidate_review/`; the decision
   is made by eye.
4. Optional: add `hcv-tde sparse` and `hcv-tde review` CLI subcommands (`cli.py` was left untouched).
