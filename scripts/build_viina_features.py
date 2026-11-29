"""VIINA events and per-alert VIINA features. See PREREGISTRATION_viina.md. Never reads labels.

    python scripts/build_viina_features.py      # writes data/viina/events.csv and data/viina_feat/{main,forward,south,luhansk,south_fwd,zap,azov,mykolaiv}.csv

Usable events: GEO_PRECISION in (ADM3, STREET); kinetic: t_artillery_b or t_airstrike_b or t_uav_b or t_ied_b equals 1.
Per alert (cell centre, day d): v5 = a VIINA event within 5 km and +-1 day; v25 = any within 25 km and +-3 days;
prior features ev10_n, ev25_n, ev50_n, ev_dmin over [d-37, d-7] (same definitions as build_event_prior.py).
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SETS = {"main": "data/real_alerts_shape.csv", "forward": "data/forward/real_alerts.csv", "south": "data/zap/real_alerts.csv", "luhansk": "data/luhansk/real_alerts.csv",
        "south_fwd": "data/south_fwd/real_alerts.csv", "zap": "data/confirm/zap/alerts.csv", "azov": "data/confirm/azov/alerts.csv", "mykolaiv": "data/confirm/mykolaiv/alerts.csv"}
KIN = ["t_artillery_b", "t_airstrike_b", "t_uav_b", "t_ied_b"]

raw = pd.concat([pd.read_csv(f, low_memory=False) for f in sorted(glob.glob(str(ROOT / "data/viina/raw_20*/*.csv")))], ignore_index=True)
raw["day"] = pd.to_datetime(raw["date"].astype(str), format="%Y%m%d")
n_all = len(raw)
raw = raw[raw["GEO_PRECISION"].isin(["ADM3", "STREET"])]
n_prec = len(raw)
ev = raw[raw[KIN].fillna(0).sum(axis=1) > 0][["day", "longitude", "latitude", "GEO_PRECISION"] + KIN].sort_values("day").reset_index(drop=True)
ev.to_csv(ROOT / "data/viina/events.csv", index=False)
print(f"{n_all} VIINA rows; {n_prec} with settlement or street precision; {len(ev)} kinetic (artillery, airstrike, UAV or IED); {ev.day.min().date()} to {ev.day.max().date()}")

kx, ky = 111.32 * np.cos(np.radians(48.5)), 110.57
ex, ey = ev["longitude"].to_numpy() * kx, ev["latitude"].to_numpy() * ky
edn = (ev["day"] - pd.Timestamp("2000-01-01")).dt.days.to_numpy()      # sorted ascending
(ROOT / "data/viina_feat").mkdir(exist_ok=True)
for name, path in SETS.items():
    al = pd.read_csv(ROOT / path, usecols=["alert_id", "date", "lon", "lat"])
    adn = (pd.to_datetime(al["date"]) - pd.Timestamp("2000-01-01")).dt.days.to_numpy()
    ax, ay = al["lon"].to_numpy() * kx, al["lat"].to_numpy() * ky
    rows = []
    for i in range(len(al)):
        lo, hi = np.searchsorted(edn, adn[i] - 37, "left"), np.searchsorted(edn, adn[i] + 3, "right")
        off = adn[i] - edn[lo:hi]
        d = np.hypot(ex[lo:hi] - ax[i], ey[lo:hi] - ay[i])
        m5 = (np.abs(off) <= 1) & (d <= 5.0)
        m25 = (np.abs(off) <= 3) & (d <= 25.0)
        mp = (off >= 7) & (off <= 37) & (d <= 50.0)
        dd = d[mp]
        rows.append({"alert_id": al["alert_id"].iat[i], "v5": float(m5.any()), "v25": float(m25.any()),
                     "ev10_n": float((dd <= 10).sum()), "ev25_n": float((dd <= 25).sum()), "ev50_n": float(len(dd)), "ev_dmin": float(dd.min()) if len(dd) else 100.0})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "data/viina_feat" / f"{name}.csv", index=False)
    print(f"{name}: {len(out)} alerts; v5 {out.v5.mean():.1%}; v25 {out.v25.mean():.1%}; mean ev25_n {out.ev25_n.mean():.1f}", flush=True)
