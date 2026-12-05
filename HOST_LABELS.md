# Host galaxy for every HCV source (hand-off, 2026-11-09)

`scripts/host_labels.py` writes `data/classify/hcv_hosts.parquet` (+ `.csv`, `hcv_hosts_summary.csv`).
It complements `data/classify/hcv_classes.parquet` from `scripts/classify_hcv.py`, which says *what* a source
is. This table says *where* it is: host galaxy, distance, and position relative to the host.

## How hosts are assigned

| field type (`field_types.py`) | host |
|---|---|
| Milky Way field / globular cluster | Milky Way |
| Magellanic Clouds | LMC or SMC by nearest centre (49.6 / 62.2 kpc) |
| Local Group / nearby galaxy | HyperLEDA galaxy whose D25 ellipse contains the source (2 VizieR queries per HST pointing); otherwise the SIMBAD galaxy whose size ellipse contains it (dwarfs without a HyperLEDA D25); without a SIMBAD size, within 3′ of its centre |
| Deep field / galaxy cluster | HyperLEDA as above for big cluster members, otherwise the nearest NED galaxy within 2″ |

**Distances.** In order of preference:
1. Cosmicflows-4, by PGC number;
2. the median published non-redshift distance in SIMBAD `mesDistance`;
3. for deep fields, the NED redshift (Planck18).

Each row also gives the offset in arcsec, kpc and `r_ell`, where `r_ell` is the elliptical radius in
units of the semi-major axis.

**`relation` column:**
- `nucleus`: within 3″ of a HyperLEDA centre.
- `disk`: `r_ell ≤ 1`.
- `outskirts`: `1 < r_ell ≤ 2`.
- `in dwarf (size unknown)`: assigned to a dwarf galaxy without a catalogued size.
- `on galaxy` / `near galaxy`: NED galaxy within 0.7″ / within 2″.
- `Milky Way`.
- `none`.

## Result (81,816 sources)

| relation | n |
|---|---|
| Milky Way | 52,916 |
| disk | 24,704 |
| outskirts | 1,903 |
| on galaxy (deep fields) | 555 |
| near galaxy (deep fields) | 198 |
| in dwarf (size unknown) | 156 |
| nucleus | 36 |
| none | 1,348 |

Distances are available for 99% of Local Group sources with a galaxy host, 97% in nearby galaxies and
69% in deep fields. The 36 nuclear sources are in `data/classify/hcv_nuclear_sources.csv`; 3 are at the
centre of M87 (NGC 4486).

## Known issues

- **`field_types.py` labels the NGC 1851 pointing (548 sources) as "Local Group galaxy".** The regex
  `NGC-?0?185` (for NGC 185) has no word boundary and matches "NGC-1851". The Local Group rule is checked before
  the globular-cluster rule, so it wins. Fix: `NGC-?0?185\b`, then re-run `field_types.py` and
  `classify_hcv.py`. In the host table these sources correctly get no galaxy host.
- **Hosts not found:**
  - Tucana (63 sources);
  - the far M31 halo fields (NGC224-35KPC*, NGC224-22KPC; beyond 2 R25);
  - 574 deep-field sources with no NED galaxy within 2″.
- **Leo P** is matched to SIMBAD's "Leo P HII Region" entry, which has no distance.
- **No distance** for NGC 3314, NGC 4321 and a few unnamed hosts.
- **`[RC2]A0043+37` is Andromeda I** under its RC2 designation.
- **Services.** CDS (VizieR, SIMBAD) was offline in November 2026. VizieR used the CfA mirror, which then also
  failed (database errors) on 2026-11-09, so its results come from caches in `data/cache/hosts/`. SIMBAD uses
  the CfA TAP mirror `simbad.harvard.edu`.

## Next steps

1. Use `hcv_hosts.parquet` in the TDE funnel (`sparse_funnel.py` and `pipeline.stage_funnel`):
   - `relation` replaces the nucleus test;
   - `host_dist_mpc` replaces the GLADE+/CF4 lookup.

   Also add `offset_kpc` and `r_ell` as classifier features.
2. Add the hosts to `hcv_galaxies.csv` / the global catalogue: one row per host galaxy with its HCV sources.
