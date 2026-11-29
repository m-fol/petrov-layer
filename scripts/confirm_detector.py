"""Confirmation of the lean detector on a fresh area. See PREREGISTRATION_detector_confirmation.md.

    python scripts/confirm_detector.py --areas zap,azov,mykolaiv --out runs/confirm

Needs, for every fresh box: data/confirm/<box>/{alerts,plus1,plus2,plus3}.csv (from scripts/confirm_prepare.py). The boxes are pooled; blocks keep their box.
Trains the FROZEN lean_gbt and a thermal-only baseline on the main-area alerts, sets area-calibrated 5% thresholds from a seeded 30% of the new area's blocks and scores the other 70%.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from petrov.data import load_table  # noqa: E402
from petrov.schema import CONFLICT, MODALITIES, enable_thermal_shape  # noqa: E402

enable_thermal_shape()
ap = argparse.ArgumentParser()
ap.add_argument("--area", default="data/confirm", help="folder with one sub-folder per box")
ap.add_argument("--areas", required=True, help="comma-separated box names, e.g. zap,azov,mykolaiv")
ap.add_argument("--out", required=True)
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--cal-share", type=float, default=0.30)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

F1 = [f"nbr{r}_{k}" for r in (5, 10, 25) for k in ("n0", "frp0", "p3")]
F23 = ["bt4_mean", "bt4_max", "bt5_mean", "bt45_delta", "pix_area", "rec30_days", "rec30_n", "rec30_night"]
F5 = ["rec365_days", "rec365_n", "rec365_months", "rec365_night", "rec_ly_n", "rec_ly_any", "rec365_days_5km"]
F4 = ["wc_built_500", "wc_crop_500", "wc_tree_500", "wc_grass_500", "wc_built_2km", "wc_built_5km"]
THERMAL = list(MODALITIES["thermal"])
LEAN = THERMAL + F1 + F23 + F5 + F4 + ["doy_sin", "doy_cos"]
BASE = THERMAL + F4 + ["doy_sin", "doy_cos"]           # thermal-only baseline with the same land-cover and season information
LOGS = set(F1 + ["rec30_n", "rec365_days", "rec365_n", "rec365_days_5km", "rec_ly_n", "pix_area", "viirs_count", "viirs_frp_sum", "viirs_frp_max", "modis_count",
                 "viirs_frp_mean", "viirs_prev3_count", "viirs_run_days"])


def design(df, cols):
    x = df[cols].copy()
    for c in cols:
        if c in LOGS:
            x[c] = np.log1p(x[c].clip(lower=0))
    return x.to_numpy(dtype=float)


def fit_gbt(df, cols):
    m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=100, early_stopping=True,
                                       validation_fraction=0.15, n_iter_no_change=15, class_weight="balanced", random_state=0)
    return m.fit(design(df, cols), df["label"])


def fit_lr(df, cols):
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    return m.fit(design(df, cols), df["label"])


def conformal(neg, alpha=0.05):
    s = np.sort(np.asarray(neg))
    k = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return float("inf") if k > len(s) else float(s[k - 1])


def inner_transfer(A):
    g = A.groupby("block_id").agg(n=("is_con", "size"), c=("is_con", "sum")).reset_index()
    g["neg"] = g.n - g.c
    g = g.sort_values("n", ascending=False)
    tc, tn = g.c.sum() / 5, g.neg.sum() / 5
    load_, fold_of = np.zeros((5, 2)), {}
    for b, c, ng in zip(g.block_id, g.c, g.neg):
        j = int(np.argmin(load_[:, 0] / tc + load_[:, 1] / tn))
        fold_of[b] = j
        load_[j] += (c, ng)
    return A["block_id"].map(fold_of)


# ---------------- frozen training on the main period (transfer split)
main = load_table(str(ROOT / "data/real_alerts_shape.csv")).reset_index(drop=True)
for folder in ("plus", "plus2", "plus3"):
    main = main.merge(pd.read_csv(ROOT / "data" / folder / "main.csv"), on="alert_id", how="left")
main["is_con"] = (main["label"] == CONFLICT).astype(int)
main["inner"] = inner_transfer(main)
it, iv = main[main.inner != 0].reset_index(drop=True), main[main.inner == 0].reset_index(drop=True)
lean, base = fit_gbt(it, LEAN), fit_lr(it, BASE)
sc = lambda d: (lean.predict_proba(design(d, LEAN))[:, 2], base.predict_proba(design(d, BASE))[:, 2])  # noqa: E731
neg_iv = iv["is_con"].to_numpy() == 0
s_iv = sc(iv)
main_thr = [conformal(s_iv[0][neg_iv]), conformal(s_iv[1][neg_iv])]
print("trained on", len(it), "main-area alerts; main-area thresholds:", np.round(main_thr, 4), flush=True)

# ---------------- the new area
parts = []
for bi, name in enumerate(a.areas.split(",")):
    bdir = Path(a.area) / name
    B = load_table(str(bdir / "alerts.csv")).reset_index(drop=True)
    for n in ("plus1", "plus2", "plus3"):
        p = pd.read_csv(bdir / f"{n}.csv")
        assert len(p) == len(B), (name, n, len(p), len(B))
        B = B.merge(p, on="alert_id", how="left")
    B["alert_id"] = name + ":" + B["alert_id"].astype(str)
    B["block_id"] = (bi + 1) * 1_000_000 + B["block_id"].astype(int)
    B["box"] = name
    print(f"  box {name}: {len(B)} alerts, {int((B.label == CONFLICT).sum())} conflict-related, {B.block_id.nunique()} blocks", flush=True)
    parts.append(B)
A = pd.concat(parts, ignore_index=True)
d = pd.to_datetime(A["date"])
doy = d.dt.dayofyear.to_numpy()
A["doy_sin"], A["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
A["is_con"] = (A["label"] == CONFLICT).astype(int)
S_lean, S_base = sc(A)
y = A["is_con"].to_numpy().astype(bool)
blocks = A["block_id"].to_numpy()
ub = np.sort(np.unique(blocks))
rng = np.random.default_rng(a.seed)
cal_blocks = set(rng.choice(ub, max(int(round(a.cal_share * len(ub))), 2), replace=False).tolist())
cal = np.isin(blocks, list(cal_blocks))
te = ~cal
print(f"new area: {len(A)} alerts ({int(y.sum())} conflict) in {len(ub)} blocks; calibration blocks {len(cal_blocks)} "
      f"({int((cal & ~y).sum())} non-conflict calibration alerts); test: {int((te & y).sum())} conflict, {int((te & ~y).sum())} non-conflict", flush=True)
thr = [conformal(S_lean[cal & ~y]), conformal(S_base[cal & ~y])]
E = [S_lean > thr[0], S_base > thr[1]]
Em = [S_lean > main_thr[0], S_base > main_thr[1]]

rows = []
rng2 = np.random.default_rng(1)


def report(name, mask):
    yy, bb = y[mask], blocks[mask]
    ubb = np.unique(bb)
    idx = {b: np.flatnonzero(bb == b) for b in ubb}
    draws = [np.concatenate([idx[b] for b in rng2.choice(ubb, len(ubb))]) for _ in range(a.boot)]
    draws = [i for i in draws if 0 < yy[i].sum() < len(i)]
    sl, sb = S_lean[mask], S_base[mask]
    r = {"subset": name, "n_conflict": int(yy.sum()), "n_nonconflict": int((~yy).sum()), "auroc_lean": roc_auc_score(yy, sl), "auroc_base": roc_auc_score(yy, sb)}
    d_auc = np.array([roc_auc_score(yy[i], sl[i]) - roc_auc_score(yy[i], sb[i]) for i in draws])
    r.update(auroc_diff=r["auroc_lean"] - r["auroc_base"], auroc_diff_lo=np.percentile(d_auc, 2.5), auroc_diff_hi=np.percentile(d_auc, 97.5))
    for tag, EE in (("area", E), ("main_thr", Em)):
        el, eb = EE[0][mask], EE[1][mask]
        r[f"far_lean_{tag}"], r[f"far_base_{tag}"] = el[~yy].mean(), eb[~yy].mean()
        r[f"recall_lean_{tag}"], r[f"recall_base_{tag}"] = el[yy].mean(), eb[yy].mean()
        d_r = np.array([el[i][yy[i]].mean() - eb[i][yy[i]].mean() for i in draws])
        r[f"recall_diff_{tag}"] = el[yy].mean() - eb[yy].mean()
        r[f"recall_diff_{tag}_lo"], r[f"recall_diff_{tag}_hi"] = np.percentile(d_r, 2.5), np.percentile(d_r, 97.5)
    rows.append(r)


report("test blocks (primary)", te)
report("test blocks, from 2024-03-01", te & (d >= "2024-03-01").to_numpy())
report("test blocks, before 2024-03-01", te & (d < "2024-03-01").to_numpy())
for box in sorted(A["box"].unique()):
    mk = te & (A["box"] == box).to_numpy()
    if (mk & y).sum() >= 10:
        report("test blocks, box " + box, mk)
res = pd.DataFrame(rows)
res.to_csv(out / "confirmation.csv", index=False)
pd.set_option("display.width", 250)
print(res.T.round(3).to_string())
p = res.iloc[0]
print("G1:", p.auroc_diff >= 0.03 and p.auroc_diff_lo > 0, "| G2:", p.recall_diff_area >= 0.05 and p.recall_diff_area_lo > 0, "| G3:", 0.03 <= p.far_lean_area <= 0.08,
      "| informative (>=100 conflict in test):", p.n_conflict >= 100)
