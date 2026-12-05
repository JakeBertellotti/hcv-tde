# Re-screen of galaxy-hosted sparse flares, redshift-aware templates, fade test (2026-11-11)

Scripts: `scripts/rescreen_flares.py` (outputs `data/rescreen/`), `src/hcv_tde/sparse.py` (new opt-in `z=`),
`tests/test_sparse.py` (6 pass). Known-SN table: `data/known/seechange_sne.csv` (54 See Change SNe, Hayden+2021).

## 1. Which flares can be TDEs
Of the 880 sparse flares (lnB_flare_vs_null > 3.29), only **31** lie on / near a galaxy in deep fields
(24 on galaxy, 2 near, 5 no host match); none is at a nearby-galaxy nucleus. The rest are Milky Way stars
(682) or nearby-galaxy disks (~160). Of the 539 shape-TDE-preferred flares, only 17 are on/near galaxies;
SCP15A03 and 67315167 were not TDE-preferred, so all 31 were screened, not only the 539.

The 31 include **8 known SNe** (HST04Haw, SN 2010lw, HST05Ton, HST04Cum, HST04Cay, See Change SCP15A03,
SCP15C01, SCP15E04) and **2 known AGN**, which serve as a real-data check of every test below.

## 2. Per-image re-screen (HSC v3)
| verdict | n |
|---|---|
| artifact: single-filter spike | 8 |
| known SN | 8 |
| confirmed, cool (SN-like) | 3 |
| confirmed, colour ambiguous | 3 |
| confirmed, colour untested (one filter) | 3 |
| known AGN | 2 |
| unconfirmed (single image) | 2 |
| untested: single image / single filter | 1 |
| confirmed, colour bluer than any blackbody | 1 |

**No unidentified flare is confirmed hot (> 15 kK at 2 sigma) at a galaxy centre.**
Strict "hot" test on known SNe: 1 of 7 with colour pairs has a hot visit (SCP15C01, spec SN Ia z 0.97, ~24 kK).
Remaining non-rejected objects for inspection by eye: 71325825 (z 0.116, F105W/F140W, ambiguous colour),
34636494 (z 0.23, F814W only, 3 images), 56955337 (0.9" from galaxy, ambiguous), 80971393 (XMM source),
4366879 / 70610970 (single image).

## 3. Temperature in the model (redshift-aware templates)
`sparse.score(..., z=)` evaluates each ZTF template at rest time dt/(1+z) and rest wavelength lam/(1+z), and
adds the 2.5 log(1+z) bandwidth term to the luminosity prior. Default (no z) is unchanged.
Real HST check: TDE-leaning known SNe with a host z: 3 of 7 without z, 3 of 7 with z + distance (different
objects: SCP15E04 moves to SN Ia, HST04Cum moves to TDE). Both known AGN move to TDE (P_TDE 0.95, 1.00).
**Cause:** at z ~ 1 HST optical filters sample rest UV (~300-450 nm), where the ZTF templates' blackbody
extrapolation is wrong (real SNe, especially Ia, are UV-suppressed; AGN are blue). ZTF validation cannot see this.
Kept as opt-in only.

## 4. Fade test
ln BF(TDE vs SN) from the excess flux left at the first later epoch, against real ZTF templates:
all |ln BF| < 1.93; 5 of 8 known SNe lean TDE (some were still rising at the "flare" epoch). One later epoch
is not enough to separate classes at HST cadence.

## Next steps
1. Real rest-UV templates: Swift/UVOT light curves of TDEs and SNe (Ia, II) to replace blackbody extrapolation
   below ~400 nm; re-run sections 3-4.
2. Widen the input beyond the HCV: the HSC-built variable catalogue (goal 2) finds 2-4-epoch deep-field
   variables the HCV lacks; apply this re-screen to them.
3. Add published HST SN lists (CANDELS/CLASH, GOODS) to the known-object check.
