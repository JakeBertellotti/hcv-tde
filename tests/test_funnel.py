import numpy as np
import pandas as pd
import pytest

from hcv_tde.funnel import (CANNOT_JUDGE, NOT_EXCLUDED, RULED_OUT, FunnelConfig, abs_mag,
                            flare_magnitude, verdicts)
from hcv_tde.lightcurve import LightCurve


def test_flare_magnitude_cancels_host_light():
    # Host of 18 mag plus a transient that reaches 20 mag at peak: total brightest - faintest
    # flux equals the transient's flux, whatever the host contributes.
    host, peak = 10 ** (-0.4 * 18.0), 10 ** (-0.4 * 20.0)
    flux = host + peak * np.array([0.0, 1.0, 0.5, 0.2, 0.0])
    lc = LightCurve(np.arange(5.0), -2.5 * np.log10(flux), np.full(5, 0.01), np.array(["ACS_F606W"] * 5))
    m, f = flare_magnitude(lc)
    assert m == pytest.approx(20.0, abs=1e-6) and f == "ACS_F606W"


def test_flare_magnitude_needs_two_points():
    lc = LightCurve(np.arange(3.0), np.array([20.0, 21.0, 22.0]), np.full(3, 0.01),
                    np.array(["ACS_F606W", "ACS_F814W", "WFC3_F555W"]))
    assert np.isnan(flare_magnitude(lc)[0])


def test_abs_mag():
    assert abs_mag(20.0, 10.0) == pytest.approx(20.0 - 30.0)     # 10 Mpc: distance modulus 30


CI_THR = 1.5


def base_row(**kw):
    row = dict(n_good=20, amplitude=1.0, amplitude_sig=50.0, ls_power=0.2, unimodal_r2=0.95, reversals=0,
               decline_frac=0.9, nucleus_offset_arcsec=0.5, ci=1.2, known_agn=False, agn_evidence="",
               known_class=None, flare_abs_mag=-19.0, dist_mpc=50.0)
    row.update(kw)
    return row


@pytest.mark.parametrize("change,verdict,check", [
    (dict(), NOT_EXCLUDED, 9),
    (dict(n_good=3), CANNOT_JUDGE, 1),
    (dict(amplitude=0.12, amplitude_sig=40.0), RULED_OUT, 2),               # tiny but 'significant' wobble
    (dict(amplitude_sig=3.0), RULED_OUT, 2),
    (dict(ls_power=0.9), RULED_OUT, 3),
    (dict(unimodal_r2=0.3), RULED_OUT, 4),                                  # several peaks
    (dict(decline_frac=0.1), RULED_OUT, 4),                                 # never fades
    (dict(max_rate=0.9), RULED_OUT, 4),                                     # jumps faster than any TDE
    (dict(max_rate=0.3), NOT_EXCLUDED, 9),
    (dict(nucleus_offset_arcsec=8.0, ci=1.1), RULED_OUT, 5),               # point-like, off-nucleus: a star
    (dict(nucleus_offset_arcsec=np.nan, ci=np.nan), CANNOT_JUDGE, 5),     # no way to tell
    (dict(nucleus_offset_arcsec=np.nan, ci=2.0), NOT_EXCLUDED, 9),        # extended: an uncatalogued nucleus
    (dict(nucleus_offset_arcsec=np.nan, ci=2.0, crowded=True, crowd_reason="Magellanic Clouds"), CANNOT_JUDGE, 5),
    (dict(ci=2.0, crowded=True, crowd_reason="Magellanic Clouds"), NOT_EXCLUDED, 9),   # catalogued nucleus: crowding irrelevant
    (dict(nucleus_offset_arcsec=np.nan, ci=2.0, disk_name="NGC3351", disk_offset_arcsec=51.0), RULED_OUT, 5),
    (dict(ci=2.0, disk_name="NGC1559", disk_offset_arcsec=1.9), NOT_EXCLUDED, 9),      # at the centre: nuclear
    (dict(known_agn=True, agn_evidence="WISE W1-W2"), RULED_OUT, 6),
    (dict(known_class="SN II (TNS SN 2019abc)"), RULED_OUT, 7),
    (dict(flare_abs_mag=-11.0), RULED_OUT, 8),                             # nova-like luminosity
    (dict(flare_abs_mag=np.nan, dist_mpc=np.nan), NOT_EXCLUDED, 9),        # luminosity unknown
])
def test_verdicts(change, verdict, check):
    out = verdicts(pd.DataFrame([base_row(**change)]), FunnelConfig(), CI_THR)
    assert out["verdict"].iloc[0] == verdict and out["check"].iloc[0] == check
    assert out["reason"].iloc[0]


def test_first_failing_check_wins():
    out = verdicts(pd.DataFrame([base_row(amplitude=0.1, nucleus_offset_arcsec=9.0, known_agn=True)]),
                   FunnelConfig(), CI_THR)
    assert out["check"].iloc[0] == 2


def test_reasons_and_evidence_are_specific():
    out = verdicts(pd.DataFrame([base_row(known_agn=True, agn_evidence="Milliquas"),
                                 base_row(flare_abs_mag=-12.3),
                                 base_row(dist_mpc=np.nan, flare_abs_mag=np.nan),
                                 base_row(nucleus_offset_arcsec=np.nan, ci=2.04)]), FunnelConfig(), CI_THR)
    assert "Milliquas" in out["reason"][0]
    assert "-12.3" in out["reason"][1]
    assert "luminosity unknown" in out["reason"][2]
    assert "catalogued galaxy centre" in out["nuclear_evidence"][0]
    assert "extended in HST (CI 2.04)" == out["nuclear_evidence"][3]


def test_calibrate_ci():
    from hcv_tde.funnel import calibrate_ci
    rng = np.random.default_rng(0)
    stars = pd.Series(rng.normal(1.1, 0.05, 200))
    thr, how = calibrate_ci(stars, stars)
    assert 1.15 < thr < 1.3 and "catalogued variable stars" in how
    thr2, how2 = calibrate_ci(stars.head(5), pd.Series(rng.normal(1.1, 0.05, 5000)))   # too few stars
    assert 1.2 < thr2 < 1.3 and "stellar locus" in how2


def test_stage_funnel_end_to_end(tmp_path, monkeypatch):
    """Demo data, with the network lookups (HyperLEDA, HSC, GLADE+, WISE) replaced by fixed answers."""
    from hcv_tde import crossmatch, pipeline
    from hcv_tde.cli import make_demo_data
    from hcv_tde.config import Config, Paths
    from hcv_tde.funnel import FunnelConfig as FC

    cfg = Config(paths=Paths(tmp_path / "data"), n_jobs=1)
    cfg.sim.n_per_class = 40
    make_demo_data(cfg, n_sources=300)
    cat = pd.read_parquet(cfg.paths.catalog)
    truth = cat.set_index("match_id")["true_class"]
    # Demo TDEs sit on a catalogued nucleus; demo SNe are extended (uncatalogued hosts); the
    # rest are point-like stars. One SN is a WISE AGN. Hosts are 40 Mpc away.
    tde_ids = truth[truth == "TDE"].index
    sn_ids = truth[truth.isin(["SNIa", "SNII"])].index
    pd.DataFrame({"match_id": tde_ids, "host_pgc": 1, "nucleus_offset_arcsec": 0.5,
                  "host_d25_arcsec": 60.0}).to_parquet(cfg.paths.root / "nuclear_sources.parquet")
    pd.DataFrame({"match_id": cat["match_id"], "ci": np.where(cat["match_id"].isin(sn_ids), 2.0, 1.1),
                  "ci_sigma": 0.05, "kron_radius": 0.5, "num_images": 20}).to_parquet(cfg.paths.root / "hsc_morphology.parquet")
    monkeypatch.setattr(crossmatch, "enclosing_galaxy", lambda s, p: pd.DataFrame(
        columns=["match_id", "disk_pgc", "disk_name", "disk_offset_arcsec", "disk_radius_arcsec"]))
    monkeypatch.setattr(crossmatch, "host_properties", lambda s, p: pd.DataFrame({
        "match_id": s["match_id"], "glade_pgc": 1, "glade_sep_arcsec": 0.5, "dist_mpc": 40.0,
        "stellar_mass_1e10": 1.0, "glade_quasar": False}))
    agn_id = sn_ids[-1]
    monkeypatch.setattr(crossmatch, "wise_colours", lambda s, p: pd.DataFrame({
        "match_id": s["match_id"], "wise_w1_w2": np.where(s["match_id"] == agn_id, 1.2, 0.1),
        "wise_snr_ok": True}))
    pipeline.stage_simulate(cfg)
    pipeline.stage_train(cfg)
    table = pipeline.stage_funnel(cfg, FC(min_ci=1.5))

    assert len(table) == len(cat) and table["verdict"].isin([NOT_EXCLUDED, CANNOT_JUDGE, RULED_OUT]).all()
    t = table.set_index("match_id")
    stars = t.loc[~t.index.isin(tde_ids.union(sn_ids))]
    assert (stars["check"] <= 5).all()                                   # stars never pass the nuclear test
    assert (stars.loc[stars["check"] == 5, "verdict"] == RULED_OUT).all()
    assert t.loc[agn_id, "check"] in (1, 2, 3, 4, 6)                     # vetoed as AGN unless its light curve failed first
    assert (cfg.paths.root / "funnel_summary.csv").exists() and (cfg.paths.root / "funnel_settings.json").exists()


def test_crowding():
    from hcv_tde.pipeline import crowding
    rng = np.random.default_rng(0)
    # a dense clump of 30 variables at high latitude, one isolated source, one in 30 Doradus (LMC)
    clump = pd.DataFrame({"match_id": range(30), "ra": 150 + rng.normal(0, 2 / 3600, 30),
                          "dec": 40 + rng.normal(0, 2 / 3600, 30)})
    lone = pd.DataFrame({"match_id": [100], "ra": [160.0], "dec": [45.0]})
    lmc = pd.DataFrame({"match_id": [200], "ra": [84.64], "dec": [-69.18]})
    cat = pd.concat([clump, lone, lmc], ignore_index=True)
    out = crowding(cat.iloc[[0, 30, 31]], cat, FunnelConfig()).set_index("match_id")
    assert out.loc[0, "crowded"] and out.loc[0, "crowd_neighbours"] == 29
    assert not out.loc[100, "crowded"]
    assert out.loc[200, "crowded"] and out.loc[200, "crowd_reason"] == "Magellanic Clouds"


def _brute_force_rate(lc, gap=1.0):
    """Reference: drop each point in turn, take the plain fastest pair rate, keep the minimum."""
    def plain(x):
        best = 0.0
        for f in x.filters:
            s = x.filt == f
            t, m, e = x.t[s], x.mag[s], x.err[s]
            for i in range(len(t)):
                for j in range(i + 1, len(t)):
                    dt, dm = abs(t[j] - t[i]), abs(m[j] - m[i])
                    if dt >= gap and dm > 3 * np.hypot(e[i], e[j]):
                        best = max(best, dm / dt)
        return best
    n = len(lc)
    return min(plain(lc.select(np.arange(n) != i)) for i in range(n))


def test_change_rate_matches_brute_force():
    from hcv_tde.funnel import max_change_rate
    rng = np.random.default_rng(3)
    for _ in range(40):
        n = int(rng.integers(3, 15))
        lc = LightCurve(np.sort(rng.uniform(0, 30, n)), rng.normal(22, 0.6, n), np.full(n, 0.03),
                        rng.choice(["ACS_F606W", "ACS_F814W"], n))
        assert max_change_rate(lc) == pytest.approx(_brute_force_rate(lc))


def test_change_rate_ignores_one_outlier_but_not_a_jumpy_curve():
    from hcv_tde.funnel import max_change_rate
    t = np.arange(0.0, 60, 6)
    smooth = 20 + 0.02 * t                                       # TDE-like 0.02 mag/day fade
    one_bad = smooth.copy(); one_bad[4] -= 1.5                   # a single bad point
    jumpy = 20 + np.where(np.arange(len(t)) % 2, 1.5, 0.0)      # alternates by 1.5 mag every 6 days
    f, e = np.array(["ACS_F606W"] * len(t)), np.full(len(t), 0.02)
    assert max_change_rate(LightCurve(t, smooth, e, f)) == pytest.approx(0.02, abs=1e-9)
    assert max_change_rate(LightCurve(t, one_bad, e, f)) == pytest.approx(0.02, abs=1e-9)
    assert max_change_rate(LightCurve(t, jumpy, e, f)) == pytest.approx(0.25, abs=1e-9)


def test_distance_falls_back_to_cosmicflows(tmp_path, monkeypatch):
    """No GLADE+ distance: the host's Cosmicflows-4 distance is used, and labelled as such."""
    from hcv_tde import crossmatch, pipeline
    from hcv_tde.cli import make_demo_data
    from hcv_tde.config import Config, Paths
    from hcv_tde.funnel import FunnelConfig as FC

    cfg = Config(paths=Paths(tmp_path / "data"), n_jobs=1)
    cfg.sim.n_per_class = 40
    make_demo_data(cfg, n_sources=300)
    cat = pd.read_parquet(cfg.paths.catalog)
    ids = cat.loc[cat["true_class"] == "TDE", "match_id"]
    pd.DataFrame({"match_id": ids, "host_pgc": 777, "nucleus_offset_arcsec": 0.5,
                  "host_d25_arcsec": 60.0}).to_parquet(cfg.paths.root / "nuclear_sources.parquet")
    pd.DataFrame({"match_id": cat["match_id"], "ci": 1.1, "ci_sigma": 0.05, "kron_radius": 0.5,
                  "num_images": 20}).to_parquet(cfg.paths.root / "hsc_morphology.parquet")
    monkeypatch.setattr(crossmatch, "enclosing_galaxy", lambda s, p: pd.DataFrame(
        columns=["match_id", "disk_pgc", "disk_name", "disk_offset_arcsec", "disk_radius_arcsec"]))
    monkeypatch.setattr(crossmatch, "host_properties", lambda s, p: pd.DataFrame({
        "match_id": s["match_id"], "glade_pgc": np.nan, "glade_sep_arcsec": np.nan, "dist_mpc": np.nan,
        "stellar_mass_1e10": np.nan, "glade_quasar": False}))
    monkeypatch.setattr(crossmatch, "wise_colours", lambda s, p: pd.DataFrame(
        {"match_id": s["match_id"], "wise_w1_w2": 0.1, "wise_snr_ok": True}))
    monkeypatch.setattr(crossmatch, "cf4_distances", lambda pgcs, p: pd.DataFrame(
        {"pgc": [777], "cf4_dm": [30.0], "cf4_method": ["ceph"]}))
    pipeline.stage_simulate(cfg)
    pipeline.stage_train(cfg)
    t = pipeline.stage_funnel(cfg, FC(min_ci=1.5)).set_index("match_id")
    reached = t.loc[ids][t.loc[ids, "check"] >= 6]              # TDEs whose light curve passed checks 1-4
    assert len(reached)
    assert (reached["dist_mpc"].round(6) == 10.0).all()          # DM 30 -> 10 Mpc
    assert (reached["dist_source"] == "Cosmicflows-4 (ceph)").all()
