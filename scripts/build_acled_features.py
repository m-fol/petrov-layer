"""ACLED event features per alert. See PREREGISTRATION_acled.md. Never reads labels.

    python scripts/build_acled_features.py [--events data/acled/ukraine_events.csv] [--out data/acled_feat]

Events used: ACLED event types Battles and Explosions/Remote violence (the registered set); a sensitivity set adds Violence against civilians (columns *_vac).
Precise events: geo_precision == 1 and time_precision == 1. Usable events (to clear negatives): geo_precision <= 2 and time_precision <= 2.
Per alert (cell centre, day d): a5 = a precise event within 5 km and +-1 day; a25 = any usable event within 25 km and +-3 days;
prior features ev10_n, ev25_n, ev50_n, ev_dmin over [d-37, d-7] from usable events (same definitions as build_event_prior.py);
in_range = the alert date is not after the last event date of the export (the Research level excludes the most recent 12 months).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--events", default="data/acled/ukraine_events.csv")
ap.add_argument("--out", default="data/acled_feat")
a = ap.parse_args()
SETS = {"main": "data/real_alerts_shape.csv", "forward": "data/forward/real_alerts.csv", "south": "data/zap/real_alerts.csv", "luhansk": "data/luhansk/real_alerts.csv",
        "south_fwd": "data/south_fwd/real_alerts.csv", "zap": "data/confirm/zap/alerts.csv", "azov": "data/confirm/azov/alerts.csv", "mykolaiv": "data/confirm/mykolaiv/alerts.csv"}
T_MAIN = ["Battles", "Explosions/Remote violence"]
T_VAC = T_MAIN + ["Violence against civilians"]

ev = pd.read_csv(ROOT / a.events, low_memory=False)
ev["day"] = pd.to_datetime(ev["event_date"])
for c in ("geo_precision", "time_precision", "latitude", "longitude"):
    ev[c] = pd.to_numeric(ev[c], errors="coerce")
ev = ev.dropna(subset=["day", "latitude", "longitude", "geo_precision", "time_precision"])
cutoff = ev["day"].max()
usable = ev[(ev.geo_precision <= 2) & (ev.time_precision <= 2) & ev.event_type.isin(T_VAC)].sort_values("day").reset_index(drop=True)
usable["precise"] = (usable.geo_precision == 1) & (usable.time_precision == 1)
usable["main_type"] = usable.event_type.isin(T_MAIN)
Path(ROOT / a.out).mkdir(parents=True, exist_ok=True)
(ROOT / "data/acled").mkdir(parents=True, exist_ok=True)
usable[["day", "longitude", "latitude", "event_type", "geo_precision", "time_precision", "precise", "main_type"]].to_csv(ROOT / "data/acled/events_usable.csv", index=False)
print(f"{len(ev)} ACLED events read, {ev.day.min().date()} to {cutoff.date()}; usable (precision <= 2) of the registered and sensitivity types: {len(usable)}; precise: {int(usable.precise.sum())}")

kx, ky = 111.32 * np.cos(np.radians(48.5)), 110.57
ex, ey = usable["longitude"].to_numpy() * kx, usable["latitude"].to_numpy() * ky
edn = (usable["day"] - pd.Timestamp("2000-01-01")).dt.days.to_numpy()
prec, mtype = usable["precise"].to_numpy(), usable["main_type"].to_numpy()
for name, path in SETS.items():
    al = pd.read_csv(ROOT / path, usecols=["alert_id", "date", "lon", "lat"])
    adn = (pd.to_datetime(al["date"]) - pd.Timestamp("2000-01-01")).dt.days.to_numpy()
    ax, ay = al["lon"].to_numpy() * kx, al["lat"].to_numpy() * ky
    rows = []
    for i in range(len(al)):
        lo, hi = np.searchsorted(edn, adn[i] - 37, "left"), np.searchsorted(edn, adn[i] + 3, "right")
        off = adn[i] - edn[lo:hi]
        d = np.hypot(ex[lo:hi] - ax[i], ey[lo:hi] - ay[i])
        pr, mt = prec[lo:hi], mtype[lo:hi]
        near5 = (np.abs(off) <= 1) & (d <= 5.0) & pr
        near25 = (np.abs(off) <= 3) & (d <= 25.0)
        mp = (off >= 7) & (off <= 37) & (d <= 50.0) & mt
        dd = d[mp]
        rows.append({"alert_id": al["alert_id"].iat[i], "a5": float((near5 & mt).any()), "a25": float((near25 & mt).any()),
                     "a5_vac": float(near5.any()), "a25_vac": float(near25.any()),
                     "ev10_n": float((dd <= 10).sum()), "ev25_n": float((dd <= 25).sum()), "ev50_n": float(len(dd)), "ev_dmin": float(dd.min()) if len(dd) else 100.0,
                     "in_range": float(pd.Timestamp("2000-01-01") + pd.Timedelta(days=int(adn[i])) <= cutoff)})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / a.out / f"{name}.csv", index=False)
    print(f"{name}: {len(out)} alerts, {int(out.in_range.sum())} in range; a5 {out[out.in_range > 0].a5.mean():.1%}; a25 {out[out.in_range > 0].a25.mean():.1%}", flush=True)
