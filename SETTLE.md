# Settling the 14 sparse-flare funnel survivors

Script: `scripts/settle_candidates.py` (outputs in `data/settle/`). Run 2026-11-11.

## Checks
1. **Per-image artifact check** (HSC v3 detailed photometry, 40" cone): each image's zero-point offset is
   measured from neighbours and removed; noise for the candidate comes from neighbours of similar
   brightness (the candidate's own scatter is inflated by the flare); flare epochs within 2 d are one event.
2. **Flare colour** (`flare_colours`): for every visit with ≥2 filters, the colour of the *added* flux,
   compared with a 1.5–4×10⁴ K blackbody at the host redshift (optical TDEs). A spike in one filter while a
   filter taken minutes earlier/later in the same visit is flat gives a colour bluer than the Rayleigh–Jeans
   limit, i.e. not a continuum source.
3. **AGN evidence**: HEASARC (CSC 2.2, 5XMM-DR15, CDF-S 7Ms, ECDF-S, CDF-N 2Ms, C-COSMOS, XMM-COSMOS,
   NuSTAR-COSMOS, VLA GOODS-N/COSMOS/ECDF-S/CDF-S, Milliquas, AllWISE AGN), IRSA AllWISE W1−W2, Spitzer IRAC.
4. **Published SN lists**: VizieR/CDS still unavailable; See Change (Hayden+2021, arXiv:2103.13285) table read
   directly.

## Verdicts
| HCV MatchID | z | verdict | evidence |
|---|---|---|---|
| 46901548 | – | ruled out: known SN Ia | = SCP15A03 (See Change gold SN Ia, spec z 1.3395, discovered 2015-03-27; Hayden+2021 Table); sep 0.59"; HSC: flat 2 yr, rise <33 d, fade ~70 d in F105W+F140W, M_F105W~-19.5 |
| 67315167 | 0.7503 | real nuclear transient, colour disfavours TDE | 6/6 images in 3 visits (12440_28/29/32) bright in F606W+F814W, F814W 12-13 sigma; no X-ray (C-COSMOS, XMM-COSMOS, NuSTAR), no VLA 3GHz, IRAC falling; flare F606W-F814W 1.9-2.3 AB (T_bb~4000 K at z 0.75) vs hot TDE -0.50..-0.11 -> red: SN (late/reddened Ia) more likely |
| 80971393 | – | real flare, AGN likely | 4/4 images in 2 visits (13459_39/40) bright in F105W+F140W; flare colour -0.6..-0.8 (blue, near Rayleigh-Jeans limit); 5XMM-DR15 source 3.7" away; no redshift |
| 4366879 | 0.3996 | unconfirmed single image | only F435W 12459_b0 -0.86 mag; simultaneous F625W -0.08 (noise ~0.08); flare colour -0.6 (+0.8/-0.8) consistent with hot BB but one image; flat 25 d later; earlier summary missed it (band with few epochs) |
| 19468554 | 1.095317 | doubtful: rise too fast | F105W -0.44 at 56168.84 from 0.00 at 56168.06 (rise <0.8 d obs, <0.4 d rest), plateau 6 d, single band; 13% of neighbours also bright in 2 of 3 images; no X-ray in CDF-S 7Ms |
| 37418393 | 1.09 | systematic (program-dependent) | F160W bright only in program 14041 images (3/3, -0.25..-0.46), interleaved program 13504 F160W images flat (6, median +0.03) 0.9 d later; not SN Refsdal (103" away) |
| 56646908 | 0.84942 | unverifiable single image | one WFPC2 F606W image (08013_43) -1.06 mag, no simultaneous second filter; CR-prone camera |
| 96798914 | 0.97462 | artifact: single-filter spike | F775W -0.35 vs same-visit F850LP -0.10: flare colour -1.15, bluer than Rayleigh-Jeans limit -0.35 (marginal) |
| 73791979 | 0.868 | artifact: single-filter spike | F775W -0.34 vs same-visit F606W -0.10, F850LP -0.04: peaks in middle filter only, not a continuum |
| 14414002 | 0.9109 | artifact: single-filter spike | F775W -0.87 vs same-visit F606W 0.00, F850LP -0.04 |
| 71786315 | 0.7776 | artifact: single-filter spike | F606W -1.10 vs same-visit F775W -0.01, F850LP -0.02 |
| 34733209 | 0.65 | artifact: single-filter spike | F775W -1.67 and -0.55 in two visits, same-visit F850LP +0.01/+0.07 |
| 100529660 | 1.048 | artifact: single-filter spike | F775W -1.79 and -1.05 in two visits, same-visit F850LP flat (-0.04/-0.03); flare colour -4.7/-3.8 (impossible for any blackbody) |
| 95023299 | 1.298 | artifact: single-filter spike | F775W -0.86 vs same-visit F850LP +0.05; also CDF-N 2Ms X-ray source 0.8" (log L_X 42.2 -> AGN host) |

## Summary
- No survivor remains a good TDE candidate.
- 46901548 recovers a published spectroscopic SN Ia (SCP15A03), which validates the sparse flare finder on
  a real transient. It was missed by the SIMBAD/NED known-object check because See Change SNe are not in those
  databases → published HST SN tables (See Change, CANDELS/CLASH, GOODS) should be added to the funnel.
- 7 GOODS-N/CDF-S survivors are single-filter spikes in one image (ACS F775W/F606W) with the
  same-visit second filter flat. The funnel should require brightening in ≥2 filters of a visit or ≥2 images
  (when available), and the flare-colour test should become a funnel step.
- 67315167 is a real nuclear brightening (3 visits, 2 filters) without AGN evidence, but its flare is red
  (T≈4000 K), so a SN past peak or a reddened transient is more likely than a TDE.
- 80971393 is real and blue but has an XMM counterpart and no redshift → probably AGN variability.
- Caveats: HSC aperture magnitudes (MagAper2) without per-point errors; noise from neighbours;
  colours ignore aperture-correction differences between filters (small within one camera); single-image
  flares cannot be tested; the 3.7" XMM match is within XMM positional errors but not certain.
