"""Side analysis: does distance to the front line add to the lean detector? (PREREGISTRATION_frontline.md; run once.)

    python scripts/detector_frontline.py --out runs/frontline
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from petrov.baselines import ThermalOnlyLR  # noqa: E402
from petrov.data import load_table  # noqa: E402
from petrov.schema import CONFLICT, MODALITIES, enable_thermal_shape  # noqa: E402

enable_thermal_shape()
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--folds", type=int, default=5)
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
FRONT = ["log_front", "front_inside"]
LOGS = set(F1 + ["rec30_n", "rec365_days", "rec365_n", "rec365_days_5km", "rec_ly_n", "pix_area", "viirs_count", "viirs_frp_sum", "viirs_frp_max", "modis_count",
                 "viirs_frp_mean", "viirs_prev3_count", "viirs_run_days"])
MODELS = ["thermal_only_lr", "lean_gbt", "lean_front_gbt", "front_gbt"]
COLS = {"lean_gbt": LEAN, "lean_front_gbt": LEAN + FRONT, "front_gbt": FRONT}


def design(df, cols):
    x = df[cols].copy()
    for c in cols:
        if c in LOGS:
            x[c] = np.log1p(x[c].clip(lower=0))
    return x.to_numpy(dtype=float)


class GBT:
    def __init__(self, cols):
        self.cols = cols

    def fit(self, df):
        self.m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=100, early_stopping=True,
                                                validation_fraction=0.15, n_iter_no_change=15, class_weight="balanced", random_state=0)
        self.m.fit(design(df, self.cols), df["label"])
        return self

    def score(self, df):
        return self.m.predict_proba(design(df, self.cols))[:, 2]


class Thermal:
    def fit(self, df):
        self.m = ThermalOnlyLR().fit(df)
        return self

    def score(self, df):
        return self.m.predict_proba(df)[:, 2]


FF = pd.read_csv(ROOT / "data" / "frontline" / "frontline_features.csv")


def load(alerts, key):
    d = load_table(str(ROOT / alerts)).reset_index(drop=True)
    for folder in ["plus", "plus2", "plus3"]:
        p = pd.read_csv(ROOT / "data" / folder / f"{key}.csv")
        assert len(p) == len(d)
        d = d.merge(p, on="alert_id", how="left")
    n0 = len(d)
    d = d.merge(FF[FF.setting == key][["alert_id", "front_dist_km", "front_inside"]], on="alert_id", how="inner")
    d["log_front"] = np.log1p(d["front_dist_km"])
    d["is_con"] = (d["label"] == CONFLICT).astype(int)
    print(f"[{key}] {n0} alerts, {len(d)} from 2024-07-08 with a front-line feature ({n0 - len(d)} left out), conflict {int(d.is_con.sum())}", flush=True)
    return d.reset_index(drop=True)


def lpt_folds(d, k, seed):
    g = d.groupby("block_id").agg(n=("is_con", "size"), c=("is_con", "sum")).reset_index()
    g["neg"] = g.n - g.c
    g["tie"] = np.random.default_rng(seed).random(len(g))
    g = g.sort_values(["n", "tie"], ascending=False)
    tc, tn = max(g.c.sum() / k, 1.0), max(g.neg.sum() / k, 1.0)
    load_, assign = np.zeros((k, 2)), {}
    for b, c, neg in zip(g.block_id, g.c, g.neg):
        j = int(np.argmin(load_[:, 0] / tc + load_[:, 1] / tn))
        assign[b] = j
        load_[j] += (c, neg)
    return assign


def conformal(neg, alpha=0.05):
    s = np.sort(np.asarray(neg))
    k = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return float("inf") if k > len(s) else float(s[k - 1])


def fit_models(it):
    ms = {"thermal_only_lr": Thermal().fit(it)}
    for n, c in COLS.items():
        ms[n] = GBT(c).fit(it)
    return ms


records = {}


def add(setting, d, ms, thr):
    r = records.setdefault(setting, dict(block=[], y=[], s={m: [] for m in MODELS}, e={m: [] for m in MODELS}))
    r["block"].append(d["block_id"].to_numpy())
    r["y"].append(d["is_con"].to_numpy().astype(bool))
    for m in MODELS:
        s = ms[m].score(d)
        r["s"][m].append(s)
        r["e"][m].append(s > thr[m])


fwd = load("data/forward/real_alerts.csv", "forward")
fwd["fold"] = fwd["block_id"].map(lpt_folds(fwd, a.folds, a.seed))
for f in range(a.folds):
    te = fwd[fwd.fold == f].reset_index(drop=True)
    trn = fwd[fwd.fold != f].reset_index(drop=True)
    trn["inner"] = trn["block_id"].map(lpt_folds(trn, a.folds, a.seed + 1 + f))
    iv, it = trn[trn.inner == 0].reset_index(drop=True), trn[trn.inner != 0].reset_index(drop=True)
    ms = fit_models(it)
    neg = iv["is_con"].to_numpy() == 0
    thr = {m: conformal(ms[m].score(iv)[neg]) for m in MODELS}
    add("cv_forward", te, ms, thr)
    print(f"[cv fold {f}] done", flush=True)

A = fwd.drop(columns=["fold"])
A["inner"] = A["block_id"].map(lpt_folds(A, 5, a.seed + 99))
iv, it = A[A.inner == 0].reset_index(drop=True), A[A.inner != 0].reset_index(drop=True)
ms = fit_models(it)
neg = iv["is_con"].to_numpy() == 0
thr = {m: conformal(ms[m].score(iv)[neg]) for m in MODELS}
B = load("data/south_fwd/real_alerts.csv", "south_fwd")
add("transfer_south_fwd", B, ms, thr)


def oracle_recall(s, y, fpr=0.05):
    t = np.quantile(s[~y], 1 - fpr)
    return float((s[y] > t).mean())


rng = np.random.default_rng(0)
rows, diffs = [], []
for setting, r in records.items():
    block = np.concatenate(r["block"])
    y = np.concatenate(r["y"])
    S = {m: np.concatenate(r["s"][m]) for m in MODELS}
    E = {m: np.concatenate(r["e"][m]) for m in MODELS}
    ub = np.unique(block)
    idx = {b: np.flatnonzero(block == b) for b in ub}
    draws = [np.concatenate([idx[b] for b in rng.choice(ub, len(ub))]) for _ in range(a.boot)]
    draws = [i for i in draws if 0 < y[i].sum() < len(i)]
    auc_b = {m: np.array([roc_auc_score(y[i], S[m][i]) for i in draws]) for m in MODELS}
    rec_b = {m: np.array([oracle_recall(S[m][i], y[i]) for i in draws]) for m in MODELS}
    for m in MODELS:
        rows.append(dict(setting=setting, model=m, n=len(y), n_pos=int(y.sum()), auroc=roc_auc_score(y, S[m]), far=E[m][~y].mean(), recall=E[m][y].mean(),
                         recall_at_5pct_fpr=oracle_recall(S[m], y)))
    for m1 in ("lean_front_gbt", "front_gbt", "thermal_only_lr"):
        d_ = auc_b[m1] - auc_b["lean_gbt"]
        dr = rec_b[m1] - rec_b["lean_gbt"]
        diffs.append(dict(setting=setting, model=m1, vs="lean_gbt", auc_diff=roc_auc_score(y, S[m1]) - roc_auc_score(y, S["lean_gbt"]), auc_lo=np.percentile(d_, 2.5), auc_hi=np.percentile(d_, 97.5),
                          rec_diff=oracle_recall(S[m1], y) - oracle_recall(S["lean_gbt"], y), rec_lo=np.percentile(dr, 2.5), rec_hi=np.percentile(dr, 97.5)))
res, dif = pd.DataFrame(rows), pd.DataFrame(diffs)
res.to_csv(out / "results.csv", index=False)
dif.to_csv(out / "paired_differences.csv", index=False)
pd.set_option("display.width", 250)
print(res.round(3).to_string(index=False))
print(dif.round(3).to_string(index=False))
get = lambda s, m, c: float(res[(res.setting == s) & (res.model == m)][c].iloc[0])  # noqa: E731
gd = lambda s, c: float(dif[(dif.setting == s) & (dif.model == "lean_front_gbt")][c].iloc[0])  # noqa: E731
p1 = gd("cv_forward", "auc_diff") >= 0.05 and gd("cv_forward", "auc_lo") > 0
p2 = get("cv_forward", "front_gbt", "auroc") >= 0.80
p3 = gd("cv_forward", "rec_diff") >= 0.05
p4 = gd("transfer_south_fwd", "auc_diff") >= 0.05
print("P1 (cv AUROC gain >= +0.05, interval excludes 0):", p1)
print("P2 (front-only cv AUROC >= 0.80):", p2)
print("P3 (cv recall at 5% FPR gain >= +0.05):", p3)
print("P4 (transfer AUROC gain >= +0.05):", p4)
