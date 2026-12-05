# tdeclf — TDE classification on ZTF light curves

Binary classifier (TDE vs. everything else) on ZTF g/r light curves, labelled with the
Bright Transient Survey plus TNS-confirmed TDEs.

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; source .venv/bin/activate elsewhere
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
pip install -e ".[dev]"
```

Put two files in `data/` (paths are set in `config.yaml`):

- `bts.csv`: export from the [BTS Sample Explorer](https://sites.astro.caltech.edu/ztf/bts/explorer.php).
  It needs the `ZTFID, RA, Dec, type` columns (`IAUID` is optional but helps matching).
- `tns_public_objects.csv`: the TNS public-objects dump. The timestamp line above the header is handled.

## Pipeline

```bash
tdeclf labels      # BTS + TNS TDEs  -> data/work/labels.parquet
tdeclf download    # ALeRCE g/r detections, cached in data/cache/lightcurves/<oid>.parquet
tdeclf features    # per-band fits    -> data/work/features.parquet
tdeclf train       # nested CV, all models (or: tdeclf train -m lgbm mlp)
tdeclf report      # metrics + plots  -> outputs/
tdeclf all         # everything
```

`download` only fetches objects that aren't cached yet. Failed downloads are not cached, so you can rerun it to retry them.

### Labels (`labels.py`)
TNS TDEs are matched to BTS rows by ZTF internal name, then IAU name, then position (2″).
A match marks the BTS object as a TDE. If BTS had already classified it as something else,
that conflict is logged and resolved by `conflict_policy`. TNS TDEs with no BTS counterpart
are added as new positives. If they have no ZTF internal name, an ALeRCE cone search finds
their ZTF ID. Unclassified BTS objects are dropped.

### Features (`features.py`)
Each band is fit in flux space with a Gaussian rise and a power-law decay
(van Velzen et al. 2021). The fit uses a soft-L1 robust loss and is restricted to the main
flare (−150 d to +400 d around the brightest point).

| feature | definition |
|---|---|
| `{g,r}_rise_time` | half-max to peak, σ·√(2 ln 2) [d] |
| `{g,r}_decay_index` | p in ((t−tp+t0)/t0)^−p; TDEs ≈ 5/3 |
| `{g,r}_peak_mag` | model peak, difference-image AB mag |
| `peak_gr` | g − r of the two band models at the g-band peak |
| `color_slope` | slope of g−r from same-night pairs, 0–100 d after peak [mag/100 d]; falls back to the models when there are under 3 pairs |
| `host_offset` | median ZTF `distnr` [″]; TDEs are nuclear |

`t0` is fixed at 30 d by default (`features.decay_t0_days`). On sparse data p and t0 are
strongly degenerate, and fitting both lets p run to its bound.

### Models (`models/`)
- **LightGBM**: the baseline. Handles missing features natively. Class weighting via `scale_pos_weight`.
- **MLP** (PyTorch): median imputation, standardisation and missingness indicators, fit on the training fold only.
- **Transformer** (PyTorch): reads the raw detections, not the features. Each detection is
  one token: projected flux/err/mag, plus a band embedding and a sinusoidal encoding of its
  irregular timestamp. Classification comes from a [CLS] token. Training uses random
  observation dropout as augmentation.

Both PyTorch models use `BCEWithLogitsLoss(pos_weight = n_neg/n_pos)`.

### Evaluation (`cv.py`)
Nested CV. The outer loop is a 5-fold `GroupKFold` that produces the reported out-of-fold
predictions. Inside each outer training set, Optuna (TPE with median pruning) tunes on an
inner 3-fold `GroupKFold`, maximising average precision. No reported score is computed on
data that influenced tuning.

`cv.group_by: oid` treats each object as its own group. `sky` groups objects by 2° sky
cell, which is stricter.

### Outputs (`outputs/`)
- `metrics.json`: precision, recall, confusion matrix at `cv.threshold`, precision@50, average precision, ROC AUC, per-fold AP
- `confusion_<model>.png`, `pr_curves.png`
- `false_positives/<model>/NN_<oid>.png`: light curves of the highest-scoring non-TDEs, with the model fits overlaid; `top_false_positives_<model>.csv`
- `oof_<model>.parquet`, `best_params_<model>.json`

## Caveats
- **Selection bias.** TNS-only TDEs weren't selected by BTS and can be fainter. If they
  were kept, a model could learn "faint ⇒ TDE". `dataset.max_peak_mag: 18.5` applies the
  BTS-like cut to every object.
- **Small positive class.** There are only tens of TDEs, so per-fold metrics are noisy.
  Look at `per_fold_average_precision`, not just the pooled number.
- **Threshold.** With class weighting, 0.5 is a reasonable default, but it isn't tuned.
  For follow-up planning, precision@k is the more relevant number.
- `peak_mag` is a difference-image magnitude, not host-subtracted total light. That's fine
  for ranking, but it isn't the same as a forced-photometry peak.

## Tests
```bash
pytest
```
The tests run offline on synthetic light curves. They cover the label merge, the
caching, fit recovery, nested CV for all three models, and the CLI's train + report steps.

## Searching unclassified ZTF transients (`search.py`)

Applies the trained classifier to ZTF transients that never got a spectrum.

```bash
python scripts/search_download.py   # pool + test light curves (ALeRCE, cached, resumable)
python scripts/search_rank.py       # final model, faint-regime test, ranked candidates + plots
python scripts/search_veto.py       # AGN veto (Milliquas + WISE W1-W2), vetted shortlist
```

- **Pool:** ALeRCE objects whose top-level class is "Transient" in its BHRF forced-photometry
  classifier, with at least 10 detections (19,766). The 17,434 not classified on TNS are the
  candidates. ALeRCE serves no light curves for many 2025-26 objects, so coverage is mostly
  2018-2024.
- **Honest test:** TNS-classified transients the model never trained on, mostly fainter than
  BTS (2,586 after quality cuts, 40 TDEs). Before the AGN veto: AP 0.36 (random 0.015),
  precision@20 0.40. After the veto: AP 0.48, precision@20 0.60, and false alarms at the
  threshold fall from 37 to 20. The veto removed no real TDEs.
- **Final model:** LightGBM on the full labelled set (81 TDEs), using the median of the
  per-fold Optuna settings and the median tuned threshold (0.83).
- **Outputs** in `data/search/`: `candidates_vetted.csv` (all scored), `shortlist.csv`
  (above threshold, nuclear ≤ 1″, not a known AGN; tiered A/B/C by light-curve quality and
  ALeRCE agreement), `plots/`, `test_report.json`, `veto_report.json`.

## Rubin Observatory transfer (`rubin.py`)

Resamples labelled ZTF light curves onto **real Rubin cadences** from the Fink broker's public
API, the same transfer used for Hubble.

```bash
python scripts/rubin_fetch.py    # Fink: extragalactic + TNS-matched Rubin objects (Feb-Oct 2026)
python scripts/rubin_train.py    # resample, grouped CV, real-Rubin test, ranking
```

Result (Oct 2026), on Rubin-resampled ZTF light curves:
- **With host offset:** AP 0.84.
- **Light curve only:** AP 0.58, with per-object AP about 3x random.
- **Untouched ZTF model:** AP 0.81, and it ranks objects better per object; the transfer
  mostly recalibrates.

Early Rubin alert light curves are too short to apply this yet. Cadences have a median of 8
detections across 4+ bands. The 169 TNS-classified Rubin objects (3 TDEs) have a median of 3
detections, and only 7 reach the 5 g/r points the features need, so the real test and the
candidate list aren't meaningful yet. Next: Rubin forced photometry (Fink), features using all
Rubin bands, and host offsets from a galaxy-catalogue match.
