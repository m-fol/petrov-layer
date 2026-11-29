"""Does the Sentinel-2 burn index (dNBR) tell UCDP event dates from placebo dates? Same design as the radar test.

    python scripts/analyse_events_optical.py --gee data/events/gee_optical --out runs/events_optical

Needs runs/events_gee/points_analysed.csv (scripts/analyse_events_gee.py) and the exported petrov_events_optical_*.csv.
Measured p of the optical sensor = P(a usable scene exists and dNBR exceeds the rule threshold at an event) minus the same
probability at placebo dates. A positive control checks that the statistic responds to fires that VIIRS actually detected.
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--gee", default=str(ROOT / "data" / "events" / "gee_optical"))
ap.add_argument("--points", default=str(ROOT / "runs" / "events_gee" / "points_analysed.csv"))
ap.add_argument("--out", required=True)
ap.add_argument("--thr", type=float, default=0.02, help="dNBR threshold of the corroboration rule (configs/real.json)")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--mock", action="store_true")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

p = pd.read_csv(a.points)
if a.mock:
    rng = np.random.default_rng(0)
    n = len(p)
    p["s2_dnbr_1km"] = rng.normal(0.03, 0.12, n)
    p["s2_dndvi_1km"] = rng.normal(0.0, 0.1, n)
    p["s2_dnbr_cell"] = p.s2_dnbr_1km + rng.normal(0, 0.02, n)
    p["s2_dndvi_cell"] = p.s2_dndvi_1km
    p["s2_clear_1km"] = rng.uniform(0, 1, n)
    p["s2_days_best"] = rng.choice([1, 3, 6, 9, 12, 99], n)
else:
    files = sorted(glob.glob(str(Path(a.gee) / "petrov_events_optical_*.csv")))
    if not files:
        raise SystemExit(f"no petrov_events_optical_*.csv files in {a.gee}")
    ex = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).drop_duplicates("point_id")
    print(f"{len(ex)} exported points in {len(files)} files")
    p = p.merge(ex, on="point_id", how="left")
    print(f"matched {p.s2_dnbr_1km.notna().mean():.3f} with a dNBR value")

ev = (p.kind == "event").to_numpy()
p["opt_valid"] = (p.s2_days_best <= 10) & ((1 - p.s2_clear_1km) <= 0.5) & p.s2_dnbr_1km.notna()
for t in (a.thr, 0.1):
    p[f"opt_flag_{t}"] = p.opt_valid & (p.s2_dnbr_1km > t)
p.to_csv(out / "points_optical.csv", index=False)

ub = p.block_id.unique()
idx = {b: np.where(p.block_id.values == b)[0] for b in ub}
rng = np.random.default_rng(0)
draws = [np.concatenate([idx[b] for b in rng.choice(ub, len(ub))]) for _ in range(a.boot)]


def excess(flag, mask):
    f, m = np.asarray(flag, float), np.asarray(mask)
    e, q = m & ev, m & ~ev
    bt = []
    for i in draws:
        mi = m[i]
        ei, qi = mi & ev[i], mi & ~ev[i]
        if ei.sum() >= 5 and qi.sum() >= 5:
            bt.append(f[i][ei].mean() - f[i][qi].mean())
    return {"events": int(e.sum()), "placebo": int(q.sum()), "event_rate": f[e].mean(), "placebo_rate": f[q].mean(),
            "excess": f[e].mean() - f[q].mean(), "lo": float(np.percentile(bt, 2.5)), "hi": float(np.percentile(bt, 97.5))}


rows = []
groups = {"all": np.ones(len(p), bool), "capacity low": (p.cap_bin == "low").to_numpy(), "capacity high": (p.cap_bin == "high").to_numpy(),
          "Mar-Oct": (p.season == "Mar-Oct").to_numpy(), "Nov-Feb": (p.season == "Nov-Feb").to_numpy()}
for name, flag in [("usable scene", p.opt_valid), (f"dNBR > {a.thr} (unconditional)", p[f"opt_flag_{a.thr}"]),
                   ("dNBR > 0.1 (unconditional)", p["opt_flag_0.1"]), ("VIIRS detection", p.det)]:
    for g, gm in groups.items():
        rows.append({"source": name, "group": g, **excess(flag, gm)})
for name, col in [(f"dNBR > {a.thr} | usable scene", f"opt_flag_{a.thr}")]:
    for g, gm in groups.items():
        rows.append({"source": name, "group": g, **excess(p[col], gm & p.opt_valid.to_numpy())})
res = pd.DataFrame(rows)
res.to_csv(out / "optical_p.csv", index=False)
pd.set_option("display.width", 230)
print(res.round(3).to_string(index=False))

v = p.opt_valid.to_numpy()
print("\nAUROC of dNBR / dNDVI, event vs placebo (usable scenes):")
for c in ["s2_dnbr_1km", "s2_dnbr_cell", "s2_dndvi_1km"]:
    k = v & p[c].notna().to_numpy()
    print(f"  {c:14s} {roc_auc_score(ev[k], p[c][k]):.3f}  (n={k.sum()})")
print("\nPOSITIVE CONTROL: does dNBR respond to fires VIIRS saw? AUROC detected vs not detected (usable scenes)")
det = p.det.to_numpy()
for c in ["s2_dnbr_1km", "s2_dnbr_cell", "s2_dndvi_1km"]:
    k = v & p[c].notna().to_numpy()
    print(f"  {c:14s} all {roc_auc_score(det[k], p[c][k]):.3f}   events only {roc_auc_score(det[k & ev], p[c][k & ev]):.3f}"
          f"   Mar-Oct {roc_auc_score(det[k & (p.season == 'Mar-Oct').to_numpy()], p[c][k & (p.season == 'Mar-Oct').to_numpy()]):.3f}")
print("\nusable scene share:", p.groupby("kind").opt_valid.mean().round(3).to_dict())
