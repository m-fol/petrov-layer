"""Graded positive control: do the optical and radar statistics respond to fires, and how big must a fire be?

    python scripts/frp_positive_control.py --out runs/frp_control

For every exported point (UCDP event or placebo date) we take the largest VIIRS fire radiative power (FRP, MW) among
non-static detections within R km and +-1 day, then ask how well dNBR, dNDVI and radar change separate points in each
FRP tier from points with no detection (AUROC; 0.5 = no response). If large fires move the statistic but events do not,
the null at events is about event size and not about the statistic.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import BallTree

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--radius-km", type=float, default=1.0, help="detection radius; 1 km matches the 1 km statistics")
ap.add_argument("--boot", type=int, default=500)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

p = pd.read_csv(ROOT / "runs" / "events_optical" / "points_optical.csv")       # has radar columns, det, optical columns
p["date"] = pd.to_datetime(p["date"])
frames = [pd.read_csv(q, low_memory=False) for q in sorted((ROOT / "data" / "firms").glob("*.csv"))]
allf = pd.concat([f for f in frames if len(f)], ignore_index=True)
v = allf[allf.bright_ti4.notna()]
v = v[v.type != 2].copy()
v["day"] = pd.to_datetime(v.acq_date).values.astype("datetime64[D]").astype(np.int64)
tree = BallTree(np.radians(v[["latitude", "longitude"]].values), metric="haversine")
vday, vfrp = v.day.values, v.frp.values
pday = p.date.values.astype("datetime64[D]").astype(np.int64)
hits = tree.query_radius(np.radians(p[["lat", "lon"]].values), r=a.radius_km / 6371.0)
frp = np.zeros(len(p))
for i, (h, d) in enumerate(zip(hits, pday)):
    if len(h):
        m = np.abs(vday[h] - d) <= 1
        if m.any():
            frp[i] = vfrp[h][m].max()
p["frp_max"] = frp
tiers = [("no detection", p.frp_max == 0), ("FRP < 5 MW", (p.frp_max > 0) & (p.frp_max < 5)),
         ("5-20 MW", (p.frp_max >= 5) & (p.frp_max < 20)), (">= 20 MW", p.frp_max >= 20)]
print(f"detections within {a.radius_km} km, +-1 day:  " + ", ".join(f"{n}: {int(m.sum())}" for n, m in tiers))
ev = p.kind.eq("event")
print("share of EVENTS in each tier: " + ", ".join(f"{n}: {float((m & ev).sum() / ev.sum()):.3f}" for n, m in tiers))
print("share of PLACEBO dates in each tier: " + ", ".join(f"{n}: {float((m & ~ev).sum() / (~ev).sum()):.3f}" for n, m in tiers))

p["radar_abs"] = p[["s1_dvv_1km", "s1_dvh_1km"]].abs().max(axis=1).where(p.radar_valid)
stats = {"dNBR (1 km)": p.s2_dnbr_1km.where(p.opt_valid), "dNDVI (1 km)": p.s2_dndvi_1km.where(p.opt_valid),
         "radar |change| (1 km)": p.radar_abs}
none = (p.frp_max == 0).to_numpy()
rows = []
ub = p.block_id.unique()
idx = {b: np.where(p.block_id.values == b)[0] for b in ub}
rng = np.random.default_rng(0)
draws = [np.concatenate([idx[b] for b in rng.choice(ub, len(ub))]) for _ in range(a.boot)]
for tname, tmask in tiers[1:]:
    tm = tmask.to_numpy()
    for sname, x in stats.items():
        k = x.notna().to_numpy() & (tm | none)
        y, s = tm[k], x.to_numpy()[k]
        auc = roc_auc_score(y, s)
        kk = np.where(k)[0]
        pos = {j: n for n, j in enumerate(kk)}
        bt = []
        for d in draws:
            d2 = [pos[j] for j in d if j in pos]
            if len(d2) and 5 < y[d2].sum() < len(d2) - 5:
                bt.append(roc_auc_score(y[d2], s[d2]))
        rows.append({"tier": tname, "statistic": sname, "n_fire": int(y.sum()), "n_none": int((~y).sum()), "auroc": auc,
                     "lo": float(np.percentile(bt, 2.5)) if bt else np.nan, "hi": float(np.percentile(bt, 97.5)) if bt else np.nan,
                     "median_in_tier": float(np.nanmedian(s[y])), "median_none": float(np.nanmedian(s[~y]))})
res = pd.DataFrame(rows)
res.to_csv(out / "frp_control.csv", index=False)
pd.set_option("display.width", 220)
print(res.round(3).to_string(index=False))

# what AUROC would events show if only the fire-linked events moved the statistic?
print("\nExpected AUROC at events if the statistic responded only through VIIRS-detected fires (>=5 MW tier response):")
for sname in stats:
    r = res[(res.statistic == sname) & (res.tier == "5-20 MW")].iloc[0]
    share = float(((p.frp_max >= 5) & ev).sum() / ev.sum()) - float(((p.frp_max >= 5) & ~ev).sum() / (~ev).sum())
    print(f"  {sname:22s} response AUROC {r.auroc:.3f}; excess share of events in >=5 MW tier {share:+.3f} -> expected event-vs-placebo AUROC ~ {0.5 + share * (r.auroc - 0.5):.3f}")
