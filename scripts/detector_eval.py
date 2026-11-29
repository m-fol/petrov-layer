"""Detector test: do richer sensor/shape features improve conflict attribution? See PREREGISTRATION_detector_features.md.

    python scripts/build_extra_features.py ...   (once per data set; writes data/plus/{main,forward,south,luhansk,south_fwd}.csv)
    python scripts/detector_eval.py --out runs/detector

Models (same data and splits): thermal_only_lr, gbt_all (existing features), gbt_plus (existing + F1-F3), context_only_lr.
Settings: cross-validation on the main period (pooled out of fold) and the transfer recipe (train on the main period, calibrate on its fold 0)
on forward, south, luhansk and south_fwd.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from petrov.baselines import BASELINES, _X  # noqa: E402
from petrov.data import load_table  # noqa: E402
from petrov.schema import ALL_FEATURES, AVAIL_COLS, CONFLICT, OBSERVABILITY, enable_thermal_shape  # noqa: E402

enable_thermal_shape()
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

NEW = ([f"nbr{r}_{k}" for r in (5, 10, 25) for k in ("n0", "frp0", "p3")]
       + ["bt4_mean", "bt4_max", "bt5_mean", "bt45_delta", "pix_area"] + ["rec30_days", "rec30_n", "rec30_night"])
SETTINGS = {"forward": ("data/forward/real_alerts.csv", "data/plus/forward.csv"),
            "south": ("data/zap/real_alerts.csv", "data/plus/south.csv"),
            "luhansk": ("data/luhansk/real_alerts.csv", "data/plus/luhansk.csv"),
            "south_fwd": ("data/south_fwd/real_alerts.csv", "data/plus/south_fwd.csv")}
MODELS = ["thermal_only_lr", "context_only_lr", "gbt_all", "gbt_plus"]


class GBTPlus:
    name = "gbt_plus"
    cols = list(ALL_FEATURES + OBSERVABILITY + AVAIL_COLS + NEW)

    def fit(self, df):
        self.m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, class_weight="balanced", random_state=0)
        self.m.fit(_X(df, self.cols, fill=False), df["label"])
        return self

    def predict_proba(self, df):
        return self.m.predict_proba(_X(df, self.cols, fill=False))


def load(alerts, plus):
    d = load_table(str(ROOT / alerts)).reset_index(drop=True)
    p = pd.read_csv(ROOT / plus)
    d = d.merge(p, on="alert_id", how="left")
    assert len(d) == len(p) and d[NEW[0]].notna().all(), "feature merge problem"
    d["is_con"] = (d["label"] == CONFLICT).astype(int)
    return d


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


def conformal(neg, alpha=0.05):
    s = np.sort(np.asarray(neg))
    k = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return float("inf") if k > len(s) else float(s[k - 1])


def fit_models(it):
    ms = {B.name: B().fit(it) for B in BASELINES if B.name in MODELS}
    ms["gbt_plus"] = GBTPlus().fit(it)
    return ms


def score(ms, d):
    return {n: m.predict_proba(d)[:, 2] for n, m in ms.items()}


records = {}   # setting -> dict(block, y, scores{model}, esc{model})


def add(setting, d, S_te, thr):
    r = records.setdefault(setting, dict(block=[], y=[], s={m: [] for m in MODELS}, e={m: [] for m in MODELS}))
    r["block"].append(d["block_id"].to_numpy())
    r["y"].append(d["is_con"].to_numpy().astype(bool))
    for m in MODELS:
        r["s"][m].append(S_te[m])
        r["e"][m].append(S_te[m] > thr[m])


# ---------------- cross-validation on the main period
main = load("data/real_alerts_shape.csv", "data/plus/main.csv")
main["fold"] = main["block_id"].map(lpt_folds(main, a.folds, a.seed))
for f in range(a.folds):
    te = main[main.fold == f].reset_index(drop=True)
    trn = main[main.fold != f].reset_index(drop=True)
    trn["inner"] = trn["block_id"].map(lpt_folds(trn, a.folds, a.seed + 1 + f))
    iv, it = trn[trn.inner == 0].reset_index(drop=True), trn[trn.inner != 0].reset_index(drop=True)
    ms = fit_models(it)
    S_iv, S_te = score(ms, iv), score(ms, te)
    neg = iv["is_con"].to_numpy() == 0
    thr = {m: conformal(S_iv[m][neg]) for m in MODELS}
    add("cv", te, S_te, thr)
    print(f"[cv fold {f}] done", flush=True)

# ---------------- transfer settings: train on the whole main period, calibrate on its fold 0
A = main.copy()
A["inner"] = inner_transfer(A)
iv, it = A[A.inner == 0].reset_index(drop=True), A[A.inner != 0].reset_index(drop=True)
ms = fit_models(it)
S_iv = score(ms, iv)
neg = iv["is_con"].to_numpy() == 0
thr = {m: conformal(S_iv[m][neg]) for m in MODELS}
for name, (alerts, plus) in SETTINGS.items():
    B = load(alerts, plus)
    add(name, B, score(ms, B), thr)
    print(f"[{name}] scored {len(B)} alerts", flush=True)

# permutation importance of gbt_plus on the calibration fold (AUROC drop)
gp = ms["gbt_plus"]
Xv = _X(iv, gp.cols, fill=False)
pi = permutation_importance(gp.m, Xv, iv["is_con"].to_numpy(), scoring=lambda est, X, y: roc_auc_score(y, est.predict_proba(X)[:, 2]),
                            n_repeats=5, random_state=0, n_jobs=1)
imp = pd.DataFrame({"feature": gp.cols, "auroc_drop": pi.importances_mean}).sort_values("auroc_drop", ascending=False)
imp["new"] = imp.feature.isin(NEW)
imp.to_csv(out / "importance_gbt_plus.csv", index=False)
print(imp.head(15).round(4).to_string(index=False))

# ---------------- metrics with paired block bootstrap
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
    for m in MODELS:
        rows.append(dict(setting=setting, model=m, n_pos=int(y.sum()), n_neg=int((~y).sum()), auroc=roc_auc_score(y, S[m]),
                         auroc_lo=np.percentile(auc_b[m], 2.5), auroc_hi=np.percentile(auc_b[m], 97.5),
                         far=E[m][~y].mean(), recall=E[m][y].mean(),
                         recall_lo=np.percentile([E[m][i][y[i]].mean() for i in draws], 2.5),
                         recall_hi=np.percentile([E[m][i][y[i]].mean() for i in draws], 97.5)))
    for m1, m2 in (("gbt_plus", "thermal_only_lr"), ("gbt_plus", "gbt_all")):
        d_ = auc_b[m1] - auc_b[m2]
        diffs.append(dict(setting=setting, a=m1, b=m2, diff=roc_auc_score(y, S[m1]) - roc_auc_score(y, S[m2]),
                          lo=np.percentile(d_, 2.5), hi=np.percentile(d_, 97.5),
                          recall_diff=E[m1][y].mean() - E[m2][y].mean()))
res, dif = pd.DataFrame(rows), pd.DataFrame(diffs)
res.to_csv(out / "results.csv", index=False)
dif.to_csv(out / "paired_differences.csv", index=False)
pd.set_option("display.width", 250)
print(res.round(3).to_string(index=False))
print(dif.round(3).to_string(index=False))
