"""Point list for the event-level Earth Engine export: UCDP events and matched placebo dates.

    python scripts/build_event_points.py --out data/events/event_points.csv

Events: precisely located (where_prec 1), exact-day (date_prec 1) UCDP events in the study box and period.
Placebo dates: the same place shifted by -28, -14, +14 and +28 days. Placebo points are kept only when the shifted
date lies inside the FIRMS coverage (2022-01-30 .. 2024-02-29), so detection rates are comparable.
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "data" / "events" / "event_points.csv"))
a = ap.parse_args()
BOX = (35.0, 47.5, 38.5, 50.0)
START, END = pd.Timestamp("2022-03-01"), pd.Timestamp("2024-02-29")
FIRMS_START, FIRMS_END = pd.Timestamp("2022-01-30"), pd.Timestamp("2024-02-29")
SHIFTS = [-28, -14, 14, 28]

g = pd.read_csv(ROOT / "data" / "ucdp_ged.csv", low_memory=False)
g = g[g["country"].str.contains("Ukraine") & (g["date_prec"] == 1) & (g["where_prec"] == 1)].copy()
g["date"] = pd.to_datetime(g["date_start"])
g = g[(g.date >= START) & (g.date <= END) & g.longitude.between(BOX[0], BOX[2]) & g.latitude.between(BOX[1], BOX[3])]
rows = []
for r in g.itertuples():
    rows.append({"point_id": f"E{r.id}", "event_id": r.id, "kind": "event", "shift": 0, "lat": r.latitude, "lon": r.longitude,
                 "date": r.date.strftime("%Y-%m-%d")})
    for s in SHIFTS:
        d = r.date + pd.Timedelta(days=s)
        if FIRMS_START <= d <= FIRMS_END:
            rows.append({"point_id": f"E{r.id}_p{s:+d}", "event_id": r.id, "kind": "placebo", "shift": s, "lat": r.latitude,
                         "lon": r.longitude, "date": d.strftime("%Y-%m-%d")})
out = pd.DataFrame(rows)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
out.to_csv(a.out, index=False)
print(f"{(out.kind == 'event').sum()} events, {(out.kind == 'placebo').sum()} placebo points -> {a.out}")
