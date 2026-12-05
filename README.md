# hcv-tde

Rank Hubble Catalog of Variables (HCV) sources by how closely they resemble a tidal
disruption event light curve.

```
download → prefilter (+ nucleus flag) → TDE template fit ─┐
                       simulate (on real cadences) → LightGBM ─┴→ score → ranked CSV + top-50 PNGs
```

## Status / pick up here (as of 2026-10-14)

- **Done:** the full pipeline is built and tested (85 tests pass). It ran end to end on demo
  data: the classifier reached 81% validation accuracy, and the tuned cuts kept 90% of
  simulated TDEs while letting through 1–7% of each contaminant class.
- **Real data:** the catalog (84,428 HCV sources; 81,816 after dropping expert-flagged
  artifacts) is in `data/`. The light-curve download is resumable and runs in its own
  PowerShell window (82 chunks, about 2 h). If that window was closed, or it reports an
  error, run it again; finished chunks are kept:

  ```powershell
  .\.venv\Scripts\python.exe -W ignore -m hcv_tde download --data data
  ```

  It is finished when the window prints `Light curves: N points for N sources` and
  `data\hcv_lightcurves.parquet` exists.
- **Next, on the real data** (each step caches its output in `data/`):

  ```powershell
  .\.venv\Scripts\python.exe -W ignore -m hcv_tde prefilter --data data
  .\.venv\Scripts\python.exe -W ignore -m hcv_tde fit       --data data
  .\.venv\Scripts\python.exe -W ignore -m hcv_tde simulate  --data data
  .\.venv\Scripts\python.exe -W ignore -m hcv_tde labels    --data data   # real labels: VSX, Milliquas, Asiago SN
  .\.venv\Scripts\python.exe -W ignore -m hcv_tde transfer  --data data   # real ZTF light curves (see below)
  .\.venv\Scripts\python.exe -W ignore -m hcv_tde transfer-eval --data data
  .\.venv\Scripts\python.exe -W ignore -m hcv_tde train     --data data   # prints live progress
  .\.venv\Scripts\python.exe -W ignore -m hcv_tde optimize  --data data   # tunes the TDE cuts
  .\.venv\Scripts\python.exe -W ignore -m hcv_tde score     --data data   # ranked CSV + top-50 PNGs
  ```

- **Python environment:** `.venv` uses Python 3.15. To rebuild it, delete `.venv` and run
  `python -m venv .venv` then `.\.venv\Scripts\python.exe -m pip install -e ".[dev]"`.
- **Things learned about MAST:** `page=` paging duplicates and skips rows, so the code walks
  MatchID ranges instead. Multi-ID filters (`MatchID=1,2` and `.in`) don't work; `.in` is
  silently ignored, so light curves are fetched one ID at a time (4 parallel connections;
  8 triggered rate limiting).

## Install & run

```bash
pip install -e ".[dev]"
pytest
hcv-tde demo --data demo_data      # offline end-to-end run on synthetic sources
hcv-tde all --data data            # real HCV: download, prefilter, fit, simulate, train, score
hcv-tde cuts --data data           # how each TDE cut treats each simulated class
```

Stages can also be run one at a time (`download`, `prefilter`, `fit`, `simulate`, `train`,
`score`, `cuts`); each one caches its output in `--data`.

| Step | Module | Notes |
|---|---|---|
| 1. Data | `data.py` | MAST catalogs API `hsc/v3/hcvsummary` (catalog) and `hsc/v3/hcv` (light curves), paged and cached per page so you can resume. `--source vizier` takes the source list from J/A+A/630/A92 instead; light curves always come from MAST. Uses `CorrMag`. |
| 2. Pre-filter | `prefilter.py` | Amplitude > 1 mag in some filter (and > 5σ). Single peak: a weighted unimodal (isotonic) fit to the filter-aligned light curve with R² ≥ 0.75, ≤ 1 significant reversal, and post-peak fading ≥ 50% of the amplitude. Nucleus flag: nearest HyperLEDA galaxy within 2″ (`near_nucleus`, plus `host_offset_r25`). |
| 3–5. Template | `template.py` | Gaussian or exponential rise, then the power law `((t−t_peak+τ)/τ)^p`. Gaussian prior on `p` of −5/3 ± 0.5. Per-filter magnitude offsets relative to the best-sampled filter (an offset is fixed when its filter has only one point). Multi-start bounded least squares. Saves `chi2`, `chi2_red`, `index`±err, `t_peak`±err, `delta_bic` against a constant. |
| 6–7. Simulations | `simulator.py` | TDE, SN Ia (Bazin + tail, cooling), SN II (plateau + drop + ⁵⁶Co tail), AGN (exact DRW, bluer when brighter), periodic (Fourier series, P = 0.2–600 d). Uses real HCV epochs and filters. Errors are scaled from the real errors as `σ·10^{0.4Δm}`, and points with σ > 0.5 count as non-detections and are dropped. By default the training set keeps only simulated light curves that pass the same pre-filter. |
| 8. Classifier | `features.py`, `classifier.py` | About 35 features: shape, power-law vs. linear decline, colour and colour evolution, Lomb–Scargle. Template parameters are left out on purpose so the two scores stay independent. Multiclass LightGBM with early stopping; validation report written to `lgbm_model.json`. |
| 9–10. Score | `pipeline.py`, `plotting.py` | `score = 0.6·P(TDE) + 0.25·exp(−max(0,χ²ᵥ−1)/3) + 0.15·N(p; −5/3, 0.5)`, ×1.1 if near a nucleus, ×0.5 if it fails the TDE cuts. Writes `ranked_candidates.csv` and `plots/rankNNN_<MatchID>.png`. |

## Transfer training from ZTF (`transfer.py`)

The simulator invents TDE and supernova light curves from analytic models, so a classifier
trained only on simulations is only as good as those models. `transfer` replaces them with
**real, spectroscopically classified ZTF light curves** from [`ztf/`](ztf/README.md) (the tdeclf
project: BTS + TNS labels, ALeRCE photometry), observed through real HCV cadences.

```powershell
.\.venv\Scripts\python.exe -W ignore -m hcv_tde simulate      --data data   # baseline + AGN/periodic
.\.venv\Scripts\python.exe -W ignore -m hcv_tde transfer      --data data   # ZTF light curves on HCV cadences
.\.venv\Scripts\python.exe -W ignore -m hcv_tde transfer-eval --data data   # transfer vs simulation-only
.\.venv\Scripts\python.exe -W ignore -m hcv_tde train         --data data   # trains on the transfer set
```

1. **Templates.** Each ZTF object's g and r detections are binned nightly, smoothed over
   3 days and kept from 150 d before to 400 d after peak. The decline is extended past the
   last detection by the object's own late-time power law. A template needs ≥ 10 detections
   and ≥ 5 days of pre-peak data; without rise data the source would "switch on" at peak.
2. **Colour in HST filters.** At each epoch, the ZTF g − r sets a blackbody temperature, and
   `bb_color` predicts the magnitude in any HST filter.
3. **Observation.** Each template is placed on a random real HCV cadence with the
   simulator's own placement and error model (`simulator.draw_peak`, `simulator.observe`).
   Its peak is scaled to the field's depth, so brightness carries no class information.
4. **Classes.** TDE, SNIa, SNII and OtherSN (Ib/c, SLSN) come from ZTF, `n_per_class` (2,000)
   each. That means ~20 copies of each of the 105 TDE templates, and about one per supernova.
   AGN and Periodic have no labelled ZTF examples, so they stay simulated.
5. **Honest evaluation.** Copies of one ZTF object share a `group`. Every split (the
   classifier's validation split, `optimize`'s out-of-fold P(TDE) and its tune/hold-out halves,
   `transfer-eval`'s folds) keeps a group on one side.

`transfer-eval` writes `transfer_report.json`. It reports TDE metrics for the transfer model
(out-of-fold) and for a simulation-only model, both measured on ZTF-based light curves the
simulation-only model never saw. When `labels` has been run, it adds a fully real check: the
share of real catalogued HCV sources (VSX variables, Milliquas AGN, Asiago SNe) that each
model calls TDE-like, i.e. false alarms.

**Caveats.**
- The light curves are real, but their HST observation is still simulated. Only real
  labelled HCV sources are a fully real test, and they include no known TDEs.
- ZTF g − r gives TDE temperatures of ~8,000–10,000 K, cooler than the 15,000–40,000 K the
  simulator assumes. Blackbody g − r saturates at high T, so UV filters (F336W and bluer)
  are the least certain part of the mapping.
- Templates are transient-only (difference photometry) and rest-frame (no K-correction or
  time dilation), like the simulations. HCV magnitudes include host light.

## Global TDE funnel (`funnel.py`)

The funnel gives every HCV source a verdict (ruled out / cannot judge / not excluded) and the
reason for it. It uses evidence beyond the light curve: where the source sits, what is known
about it, and how luminous its flare is.

```powershell
.\.venv\Scripts\python.exe -W ignore -m hcv_tde nuclei     --data data   # HyperLEDA galaxy centres within 3"
.\.venv\Scripts\python.exe -W ignore -m hcv_tde morphology --data data   # HSC concentration index (MAST)
.\.venv\Scripts\python.exe -W ignore -m hcv_tde funnel     --data data   # verdicts + ranked survivors
```

The checks run in order, and the first that applies sets the verdict:

1. Too few good points: cannot judge.
2. No real flare: the light curve changes by less than 0.3 mag, or by no more than 5σ.
3. Periodic.
4. Not a single flare, or changes faster than 0.5 mag/day. The rate is outlier-robust, and
   all 125 real ZTF TDEs stay below it.
5. Not nuclear. A source is nuclear if it is within 3″ of a HyperLEDA galaxy centre, or
   extended in HST (CI above the 99th percentile of catalogued variable stars). Extended
   sources are trusted only away from crowded fields (the Magellanic Clouds, |b| < 10°, or
   more than 5 HCV variables within 30″) and away from catalogued galaxy disks, where they
   are clusters or star-forming regions.
6. Known AGN (Milliquas, a GLADE+ quasar, or WISE W1 − W2 ≥ 0.8).
7. Known SN, nova or variable star (TNS, Asiago, VSX).
8. Flare fainter than M = −16 at the host's distance (GLADE+, else Cosmicflows-4).

External catalogues are queried only for the sources that pass the light-curve checks. The
outputs are `funnel_verdicts.parquet` (every source, with its evidence), `funnel_summary.csv`,
`funnel_settings.json` and `nuclear_candidates.csv`.

**Result on the full HCV (81,816 sources):** 0 not excluded, 132 cannot judge (crowded
fields), and the rest ruled out with a stated reason. The HCV's repeat observations target
stars (Cepheid galaxies, the Magellanic Clouds, clusters), and its deep fields were monitored
over days, not the months a TDE needs.

## Recommended TDE cuts (`cuts.py`)

These are starting values. They come from the optical TDE population and from how each
contaminant behaves in the simulator, not from fitting real HCV data. By default they
flag sources and lower their score; `--strict-cuts` drops failing sources instead. Run
`hcv-tde cuts` to see what fraction of each simulated class survives each cut, then
tighten any cut that keeps nearly all TDEs and loosen any that loses them.

| Cut | Keep if | Rejects |
|---|---|---|
| Decay index `p` | −3.0 ≤ p ≤ −0.8 | SN exponential tails (forced steep), plateaus and AGN (flat) |
| Rise width σ | 5–150 d | SNe II and fast transients (days), slow AGN wanders |
| Decay timescale τ | ≤ 400 d | Slow AGN trends |
| χ²ᵥ of template | ≤ 5 | Shapes the template can't follow (HCV errors run a little small, hence the loose limit) |
| ΔBIC (TDE − constant) | ≥ 10 | Noise-driven "variability" |
| Unimodal R² / reversals | ≥ 0.8 / ≤ 1 | AGN, periodic variables, re-brightenings |
| Post-peak baseline | ≥ 20 d | Too little decline to measure an index |
| Decline shape | linear-in-log(t) fits at least as well as linear-in-t | SN Ia/II exponential and radioactive declines |
| Colour (when 2 filters overlap) | m_blue − m_red ≤ −1.0 mag per dex of λ (T ≳ 12 kK) | SNe after peak, red periodic variables (Miras) |
| Colour evolution | reddening ≤ 0.5 mag / 100 d | SNe (redden 1–2 mag in ~100 d); TDEs keep a nearly constant colour |
| Lomb–Scargle peak power | ≤ 0.6 | Periodic variables |
| Host offset (soft) | `near_nucleus` or `host_offset_r25` < 0.1 | Off-nuclear SNe. This is a score bonus, not a cut, because HyperLEDA positions are only good to about 1–2″ |

### Tuning the cuts automatically (`hcv-tde optimize`)

[optimize.py](src/hcv_tde/optimize.py) replaces the hand-set values with thresholds tuned on
the simulated set:

1. Every simulation gets an out-of-fold LightGBM P(TDE) from 5-fold cross-validation, so
   P(TDE) can act as a cut too.
2. Coordinate ascent: each pass scans every cut over a quantile grid, including "off", and
   keeps any change that raises class-balanced contaminant rejection while TDE retention
   stays ≥ `--target-retention` (default 0.9). Passes repeat until one finds no improvement.
   `--restarts` sets how many random starting points are tried.
3. The cuts are tuned on half of the simulations and reported on the other, held-out half,
   next to the hand-set defaults.

The thresholds go to `optimized_cuts.json`, and `score` uses them automatically when that
file exists. They are optimal for the simulations, so re-run `simulate` → `optimize` after
any change to the class models, and on real HCV cadences before trusting the numbers.

Not implemented, but worth adding: a peak absolute magnitude cut (TDEs have M ≈ −18 to −21)
using host distances from HyperLEDA/NED. It is probably the strongest single cut against
novae and other faint transients in nearby galaxies.

## Caveats

- The MAST endpoints and column names were checked against the live API in October 2026.
  The full download has not been run: the `hcv` table holds millions of rows (about 100
  pages of 50k).
- With a real catalog the HyperLEDA cross-match makes one VizieR query per 0.05° tile. Use
  `--no-nuclei` to skip it.
- The simulations use rest-frame templates with no K-corrections. That is fine for the
  nearby galaxies HST targets, but not for high-z fields.

## What this repository holds

Code, tests and method notes only. Downloaded catalogs, light curves, trained models,
candidate lists, progress notes and meeting materials stay out of git (see `.gitignore`);
`hcv-tde download` and `hcv-tde demo` re-create the data. The `ztf/` folder holds the
separate ZTF classifier (`tdeclf`) with its own README and tests.
