# Temperature term in the sparse TDE model (2026-11-11)

## What was added
The model now includes temperature. Previously, each ZTF template's colour at any wavelength came from a
blackbody fixed by its g-r, so HST filters at z ~ 1, which sample the rest-frame UV, were extrapolated.
Real Swift UVOT data show that extrapolation is wrong in opposite directions (median, -15..+60 rest d):

| class (objects) | U (~350 nm) | UVW1 (~260 nm) | UVM2 (~225 nm) |
|---|---|---|---|
| TDE (49, manyTDE, host-subtracted) | -0.20 | -0.50 | -0.80 |
| SN Ia (238, SOUSA) | +0.73 | +2.05 | +3.48 |
| SN II (79) | +0.25 | +0.53 | +0.50 |
| other SN (103) | +0.14 | +0.21 | -0.09 |

(mag relative to the blackbody fixed by the object's own optical colour; + = fainter; UVW2 not used: red leak)

`src/hcv_tde/uvcolour.py`: every ZTF template is paired with the measured, phase-dependent UV departure curve
of a real Swift object of the same class (TDE templates stay hot and UV-bright; SN Ia templates are
UV-suppressed). Applies only below 433 nm rest. Use `run_sparse_hcv.library(uv=True)` with
`sparse.score(..., z=host z)`.  Data: `scripts/uv_colours.py` -> `data/uvot/uv_departures.parquet`.
Figure: `data/uvot/uv_temperature_term.png`.

## Validation on real data
1. **Held-out Swift objects** (`scripts/uv_eval.py`). 84 TDEs and 300 SNe are sampled as 1-3 two-filter visits,
   with the UV curves taken only from the other half. TDE-vs-SN AUC, blackbody -> UV term (with distance):
   U+B 0.81->0.89, 0.85->0.91, 0.89->0.92 for 1/2/3 visits; UVW1+U 0.85->0.90, 0.88->0.88, 0.90->0.90.
   Without distance, U+B 1 visit: 0.77->0.89.
2. **Original ZTF test** (rest-optical) is unchanged: AUC 0.741->0.745 (k=2) and 0.852->0.854 (k=5).
3. **Thresholds** from held-out Swift draws: ln B(TDE vs rest) > 1.47 gives a 2% SN false-positive rate
   ("TDE candidate"); 0.71-1.47 gives 5% ("weak"). At 2%, TDE recovery is 0% from 1 visit, 7-14% from 2 and
   34-54% from 3, so purity costs completeness with sparse data.

## Final classifier (`scripts/tde_classify.py`)
The gates (known object, same-visit artifact, single image, galaxy centre, cool/non-continuum colour,
DRW-dominated) are applied first, then the UV-aware TDE score. Applied to the 31 galaxy-hosted HCV flares:

| label | n |
|---|---|
| artifact | 8 |
| known SN | 8 |
| untested (single image / filter) | 3 |
| off-centre | 3 |
| known AGN | 2 |
| SN-like (model) | 2 |
| SN-like (cool flare) | 1 |
| not a continuum (colour) | 1 |
| weak TDE candidate | 1 |
| TDE candidate | 1 |
| weak TDE candidate (no redshift) | 1 |

- **TDE candidate:** 19468554 (UDF 9947, z 1.10, ln B 2.65, P_TDE 0.74). Caveats from SETTLE.md: one filter
  (F105W) only; it rose 0.44 mag in < 0.8 d (fast for a TDE); 13% of neighbours are also bright in 2 of 3 images.
- **Weak:** 37418393 (program-dependent F160W systematic, per SETTLE.md); 80971393 (no z; XMM source 3.7").
- **Blind test on known objects** (known-object gate off): 7 of 8 known SNe are rejected (2 cool, 3 by the
  model, 2 off-centre); HST04Cum is a false TDE candidate. Both known AGN would be TDE candidates, so AGN
  rejection relies on the catalogue / X-ray gates, not on colour.
