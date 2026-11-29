"""Label audit, step 1: draw a stratified random sample of alerts and write the annotation sheets.

    python scripts/label_audit_sample.py --alerts data/real_alerts_shape.csv --ged data/ucdp_ged.csv --out label_audit

Outputs (in --out):
  sheet_A_annotator1.csv, sheet_A_annotator2.csv   blind sheets (no label, no model score); same alerts, different random order
  key.csv                                           alert_id -> label (DO NOT give to annotators)
  sheet_B_conflict.csv                              stage-B sheet: conflict-labelled alerts with the matched UCDP event text
Seed 0. Sampling is by label class, random within class.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

ap = argparse.ArgumentParser()
ap.add_argument("--alerts", default="data/real_alerts_shape.csv")
ap.add_argument("--ged", default="data/ucdp_ged.csv")
ap.add_argument("--out", default="label_audit")
ap.add_argument("--n-conflict", type=int, default=100)
ap.add_argument("--n-env", type=int, default=40)
ap.add_argument("--n-static", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

d = pd.read_csv(a.alerts, usecols=["alert_id", "date", "lon", "lat", "label", "viirs_count", "viirs_frp_max"])
lab = {"conflict_related": a.n_conflict, "environmental_fire": a.n_env, "static_or_artefact": a.n_static}
if d["label"].dtype != object:  # numeric codes: 0 static, 1 environmental, 2 conflict (as elsewhere in the project)
    d["label"] = d["label"].map({0: "static_or_artefact", 1: "environmental_fire", 2: "conflict_related"})
rng = np.random.default_rng(a.seed)
parts = []
for k, n in lab.items():
    g = d[d.label == k]
    parts.append(g.iloc[rng.choice(len(g), min(n, len(g)), replace=False)])
s = pd.concat(parts).reset_index(drop=True)
s["date"] = pd.to_datetime(s["date"])

# links for the annotators (Sentinel-2 and satellite basemap at the alert location)
def links(r):
    t0, t1 = r.date - pd.Timedelta(days=20), r.date + pd.Timedelta(days=15)
    eo = (f"https://browser.dataspace.copernicus.eu/?zoom=14&lat={r.lat:.5f}&lng={r.lon:.5f}&themeId=DEFAULT-THEME&datasetId=S2_L2A_CDAS"
          f"&fromTime={t0:%Y-%m-%d}T00%3A00%3A00.000Z&toTime={t1:%Y-%m-%d}T23%3A59%3A59.999Z&layerId=1_TRUE_COLOR&cloudCoverage=60")
    gm = f"https://www.google.com/maps/@{r.lat:.5f},{r.lon:.5f},700m/data=!3m1!1e3"
    return pd.Series({"eo_browser": eo, "satellite_map": gm})

s = pd.concat([s, s.apply(links, axis=1)], axis=1)
s["date"] = s["date"].dt.strftime("%Y-%m-%d")

cols_A = ["alert_id", "date", "lat", "lon", "eo_browser", "satellite_map"]
blank = ["fire_or_burn_visible", "land_context", "likely_cause", "confidence", "notes"]
for i, name in enumerate(["annotator1", "annotator2"], start=1):
    o = s.sample(frac=1, random_state=a.seed + i)[cols_A].copy()
    for c in blank:
        o[c] = ""
    o.to_csv(out / f"sheet_A_{name}.csv", index=False)
s[["alert_id", "label", "viirs_count", "viirs_frp_max"]].to_csv(out / "key.csv", index=False)

# stage B: matched UCDP event for the conflict-labelled alerts (nearest within 5 km and +-1 day, precise location, exact day)
g = pd.read_csv(a.ged, low_memory=False)
g = g[g["country"].astype(str).str.contains("Ukraine")]
g = g[(g["where_prec"] == 1) & (g["date_prec"] == 1)].copy()
g["day"] = pd.to_datetime(g["date_start"])
tree = BallTree(np.radians(g[["latitude", "longitude"]].to_numpy()), metric="haversine")
c = s[s.label == "conflict_related"].copy()
rows = []
for _, r in c.iterrows():
    idx, dist = tree.query_radius(np.radians([[r.lat, r.lon]]), r=25 / 6371.0, return_distance=True)
    idx, dist = idx[0], dist[0] * 6371.0
    ok = [(dd, i) for dd, i in zip(dist, idx) if abs((g.iloc[i].day - pd.Timestamp(r.date)).days) <= 1 and dd <= 5.0]
    if not ok:
        rows.append({"alert_id": r.alert_id, "ucdp_match": "none"})
        continue
    dd, i = min(ok)
    e = g.iloc[i]
    rows.append({"alert_id": r.alert_id, "ucdp_match": "yes", "km": round(dd, 2), "event_date": e.day.strftime("%Y-%m-%d"),
                 "where": e.where_description, "side_a": e.side_a, "side_b": e.side_b, "deaths_best": e.best,
                 "headline": e.source_headline, "source": e.source_article})
b = c[["alert_id", "date", "lat", "lon", "eo_browser"]].merge(pd.DataFrame(rows), on="alert_id")
for col in ["event_could_cause_fire", "confidence", "notes"]:
    b[col] = ""
b.sample(frac=1, random_state=a.seed + 9).to_csv(out / "sheet_B_conflict.csv", index=False)
print(s.label.value_counts().to_dict(), "->", out)
print("conflict alerts with a matching precise UCDP event:", int((b.ucdp_match == "yes").sum()), "of", len(b))
