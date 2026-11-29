"""Reported-event prior features and label-refinement flags for every alert. See PREREGISTRATION_priors_and_labels.md.

    python scripts/build_event_prior.py        # writes data/prior/{main,forward,south,luhansk,south_fwd,zap,azov,mykolaiv}.csv

Prior (UCDP GED events, Ukraine, location precision <= 2, exact day, from 2020-01-01), per alert at its cell centre on day d, windows of 30 days:
  primary  [d-37, d-7]        ev10_n, ev25_n, ev50_n, ev_dmin
  lag 30   [d-60, d-30]       l30_ev10_n, l30_ev25_n, l30_ev50_n, l30_ev_dmin
  placebo  [d-402, d-372]     pl_ev10_n, pl_ev25_n, pl_ev50_n, pl_ev_dmin
Label flags: ev_match = a precise (precision 1) exact-day event within 5 km and +-1 day of the alert exists; ev_explosive = one of them mentions an explosive-weapon term.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
SETS = {"main": "data/real_alerts_shape.csv", "forward": "data/forward/real_alerts.csv", "south": "data/zap/real_alerts.csv", "luhansk": "data/luhansk/real_alerts.csv",
        "south_fwd": "data/south_fwd/real_alerts.csv", "zap": "data/confirm/zap/alerts.csv", "azov": "data/confirm/azov/alerts.csv", "mykolaiv": "data/confirm/mykolaiv/alerts.csv"}
TERMS = re.compile(r"shell|missile|rocket|artillery|strike|drone|bomb|explos|mortar|grad|himars|shahed|kalibr|iskander")
WINDOWS = {"": (7, 37), "l30_": (30, 60), "pl_": (372, 402)}

g = pd.read_csv(ROOT / "data/ucdp_ged.csv", low_memory=False)
g = g[g["country"].astype(str).str.contains("Ukraine") & (g["date_prec"] == 1) & (g["where_prec"] <= 2)].copy()
g["day"] = pd.to_datetime(g["date_start"])
g = g[g["day"] >= "2020-01-01"].reset_index(drop=True)
kx, ky = 111.32 * np.cos(np.radians(48.5)), 110.57
ex, ey = g["longitude"].to_numpy() * kx, g["latitude"].to_numpy() * ky
edn = (g["day"] - pd.Timestamp("2000-01-01")).dt.days.to_numpy()
prec1 = (g["where_prec"] == 1).to_numpy()
text = (g["source_headline"].fillna("") + " " + g["where_description"].fillna("") + " " + g["source_article"].fillna("")).str.lower()
expl = text.apply(lambda t: bool(TERMS.search(t))).to_numpy()
tree = cKDTree(np.c_[ex, ey])
print(f"{len(g)} UCDP events (precision <= 2, exact day) from {g.day.min().date()} to {g.day.max().date()}; {prec1.sum()} precise; {expl.mean():.0%} mention an explosive-weapon term")
(ROOT / "data/prior").mkdir(exist_ok=True)
for name, path in SETS.items():
    al = pd.read_csv(ROOT / path, usecols=["alert_id", "date", "lon", "lat"])
    adn = (pd.to_datetime(al["date"]) - pd.Timestamp("2000-01-01")).dt.days.to_numpy()
    ax, ay = al["lon"].to_numpy() * kx, al["lat"].to_numpy() * ky
    rows = []
    for i in range(len(al)):
        idx = np.asarray(tree.query_ball_point([ax[i], ay[i]], 50.0), dtype=int)
        row = {"alert_id": al["alert_id"].iat[i]}
        if len(idx):
            off = adn[i] - edn[idx]
            d = np.hypot(ex[idx] - ax[i], ey[idx] - ay[i])
        for pre, (lo, hi) in WINDOWS.items():
            if len(idx):
                m = (off >= lo) & (off <= hi)
                dd = d[m]
                row[f"{pre}ev10_n"], row[f"{pre}ev25_n"], row[f"{pre}ev50_n"] = float((dd <= 10).sum()), float((dd <= 25).sum()), float(len(dd))
                row[f"{pre}ev_dmin"] = float(dd.min()) if len(dd) else 100.0
            else:
                row.update({f"{pre}ev10_n": 0.0, f"{pre}ev25_n": 0.0, f"{pre}ev50_n": 0.0, f"{pre}ev_dmin": 100.0})
        if len(idx):
            mt = prec1[idx] & (d <= 5.0) & (np.abs(off) <= 1)
            row["ev_match"], row["ev_explosive"] = float(mt.any()), float(expl[idx][mt].any()) if mt.any() else 0.0
        else:
            row["ev_match"] = row["ev_explosive"] = 0.0
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "data/prior" / f"{name}.csv", index=False)
    print(f"{name}: {len(out)} alerts; mean ev25_n {out.ev25_n.mean():.2f}; with a matched precise event {out.ev_match.mean():.1%}; explosive among matched {out.ev_explosive.sum() / max(out.ev_match.sum(), 1):.0%}")
