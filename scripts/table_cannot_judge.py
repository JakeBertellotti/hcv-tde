"""One table for the 132 'cannot judge' sources and the 7 last survivors of the funnel: each
object, its light curve and its epochs (visits).

    python scripts/table_cannot_judge.py
      -> data/cannot_judge_table.html   object | light curve | epochs
         data/cannot_judge_epochs.csv   every measurement, with its visit number and date
"""
import base64
import html
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from astropy.time import Time  # noqa: E402

VISIT_DAYS = 3.0
FIELDS = [((84.70, -69.09), 0.15, "30 Doradus (LMC)"), ((13.19, -72.83), 4, "SMC / 47 Tuc"),
          ((265.175, -53.674), 0.3, "NGC 6397"), ((201.697, -47.480), 0.5, "Omega Centauri"),
          ((138.013, -64.863), 0.3, "NGC 2808"), ((248.133, -13.054), 0.3, "M107"),
          ((350.85, 58.815), 0.1, "Cassiopeia A"), ((109.398, 37.745), 0.1, "MACS J0717.5+3745"),
          ((64.038, -24.067), 0.1, "MACS J0416.1-2403")]


def field_name(ra, dec, fallback):
    for (r0, d0), rad, name in FIELDS:
        if np.hypot((ra - r0) * np.cos(np.radians(dec)), dec - d0) < rad:
            return name
    return fallback


def thumb(lc):
    fig, ax = plt.subplots(figsize=(3.6, 1.9), dpi=90)
    for f, g in lc.groupby("filter"):
        g = g.sort_values("mjd")
        ax.errorbar(g["mjd"], g["mag"], g["mag_err"], fmt="o-", ms=2.5, lw=0.7, label=f.split("_")[-1])
    ax.invert_yaxis()
    ax.tick_params(labelsize=6)
    ax.set_xlabel("MJD", fontsize=6)
    ax.legend(fontsize=5, frameon=False, ncol=3)
    ax.grid(alpha=0.3)
    fig.tight_layout(pad=0.3)
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def main():
    v = pd.read_parquet("data/funnel_v1_backup/funnel_verdicts.parquet")
    s = v[(v["verdict"] == "cannot judge") | (v["check"] == 8)].copy()
    s["group"] = np.where(s["check"] == 8, "last 7 (too faint)", "cannot judge")
    lc = pd.read_parquet("data/hcv_lightcurves.parquet")
    lc = lc[lc["match_id"].isin(s["match_id"])].sort_values(["match_id", "mjd"]).copy()
    lc["visit"] = lc.groupby("match_id")["mjd"].transform(lambda t: np.cumsum(np.r_[0, np.diff(t) > VISIT_DAYS]) + 1)
    lc["date"] = Time(lc["mjd"].to_numpy(), format="mjd").iso
    lc["date"] = lc["date"].str[:10]
    lc.to_csv("data/cannot_judge_epochs.csv", index=False)

    rows = []
    s = s.sort_values(["check", "crowd_neighbours"], ascending=[False, True])
    for r in s.itertuples():
        l = lc[lc["match_id"] == r.match_id]
        # Peak epoch: the visit where the source is brightest relative to its median in that filter.
        dm = l["mag"] - l.groupby("filter")["mag"].transform("median")
        peak = l.loc[dm.idxmin()]
        visits = l.groupby("visit").agg(date=("date", "first"), filters=("filter", lambda x: ", ".join(sorted({f.split("_")[-1] for f in x}))),
                                        n=("mag", "size"))
        vis_html = "<br>".join(f"{k}. {html.escape(x.date)} ({x.filters}, {x.n})" for k, x in visits.iterrows())
        fld = field_name(r.ra, r.dec, r.crowd_reason if isinstance(r.crowd_reason, str) and r.crowd_reason else "")
        info = (f"<b>HCV {r.match_id}</b><br>{r.ra:.4f}, {r.dec:+.4f}<br>{html.escape(fld)}"
                f"<br>{html.escape(r.group)}<br>CI {r.ci:.2f}" + (f"<br>M = {r.flare_abs_mag:.1f}" if np.isfinite(r.flare_abs_mag) else ""))
        epochs = (f"<b>peak:</b> {peak['date']} ({peak['filter'].split('_')[-1]}, {-dm.min():.2f} mag brighter)"
                  f"<br><b>{len(visits)} visits</b>, {l['date'].iloc[0]} to {l['date'].iloc[-1]}"
                  f"<details><summary>all visits</summary>{vis_html}</details>")
        rows.append(f"<tr><td>{info}</td><td><img src='data:image/png;base64,{thumb(l)}'></td><td>{epochs}</td></tr>")

    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>HCV unjudged and last 7</title>
<style>body{{font:13px system-ui,sans-serif;margin:16px;background:#fff;color:#222}}
table{{border-collapse:collapse}}td,th{{border-bottom:1px solid #ddd;padding:6px 10px;vertical-align:top}}
th{{text-align:left;background:#f4f4f2;position:sticky;top:0}}details{{margin-top:4px}}</style></head><body>
<h2>HCV funnel: the 132 'cannot judge' sources and the 7 last survivors</h2>
<p>A visit groups measurements taken within {VISIT_DAYS:g} days. Peak = the visit where the source is brightest relative to its median in that filter.
Every measurement is in data/cannot_judge_epochs.csv.</p>
<table><tr><th>Object</th><th>Light curve</th><th>Epochs</th></tr>{''.join(rows)}</table></body></html>"""
    with open("data/cannot_judge_table.html", "w", encoding="utf-8") as f:
        f.write(page)
    print(len(rows), "rows")


if __name__ == "__main__":
    main()
