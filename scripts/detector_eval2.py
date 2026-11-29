"""Detector, round 2. See PREREGISTRATION_detector_round2.md.

    python scripts/detector_eval2.py --stage 1 --out runs/detector2/stage1     # + long-window recurrence (F5), regularised and stacked models
    python scripts/detector_eval2.py --stage 2 --out runs/detector2/stage2     # + pixel-level land-cover context (F4)

Needs data/plus/{main,forward,south,luhansk,south_fwd}.csv (round-1 features), data/plus2/*.csv (F5) and, for stage 2, data/plus3/*.csv (F4).
Models: thermal_only_lr and gbt_plus (references), M1 gbt_reg, M2 lr_all, M3 rank_avg (primary).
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
from petrov.baselines import ThermalOnlyLR, _X  # noqa: E402
from petrov.data import load_table  # noqa: E402
from petrov.schema import ALL_FEATURES, AVAIL_COLS, CONFLICT, OBSERVABILITY, enable_thermal_shape  # noqa: E402

enable_thermal_shape()
ap = argparse.ArgumentParser()
ap.add_argument("--stage", type=int, choices=[1, 2], required=True)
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
NEW = F1 + F23 + F5 + (F4 if a.stage == 2 else [])
LOGS = set(F1 + ["rec30_n", "rec365_days", "rec365_n", "rec365_days_5km", "rec_ly_n", "pix_area"])
SETTINGS = {"forward": "data/forward/real_alerts.csv", "south": "data/zap/real_alerts.csv",
            "luhansk": "data/luhansk/real_alerts.csv", "south_fwd": "data/south_fwd/real_alerts.csv"}
MODELS = ["thermal_only_lr", "gbt_plus", "gbt_reg", "lr_all", "rank_avg"]
ALLCOLS = list(ALL_FEATURES + OBSERVABILITY + AVAIL_COLS)
PREV_COLS = ALLCOLS + F1 + F23   # round-1 feature set


def design(df, cols, log_extra=True):
    x = df[cols].copy()
    for c in cols:
        if c in ("viirs_count", "viirs_frp_sum", "viirs_frp_max", "modis_count") or (log_extra and c in LOGS):
            x[c] = np.log1p(x[c].clip(lower=0))
    return x.to_numpy(dtype=float)


class GBTPlus:
    def fit(self, df):
        self.m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, class_weight="balanced", random_state=0)
        self.m.fit(_X(df, PREV_COLS, fill=False), df["label"])
        return self

    def score(self, df):
        return self.m.predict_proba(_X(df, PREV_COLS, fill=False))[:, 2]


class GBTReg:
    def fit(self, df):
        self.m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=100,
                                                early_stopping=True, validation_fraction=0.15, n_iter_no_change=15,
                                                class_weight="balanced", random_state=0)
        self.m.fit(design(df, ALLCOLS + NEW), df["label"])
        return self

    def score(self, df):
        return self.m.predict_proba(design(df, ALLCOLS + NEW))[:, 2]


class LRAll:
    def fit(self, df):
        self.m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
        self.m.fit(design(df, ALLCOLS + NEW), df["label"])
        return self

    def score(self, df):
        return self.m.predict_proba(design(df, ALLCOLS + NEW))[:, 2]


class Thermal:
    def fit(self, df):
        self.m = ThermalOnlyLR().fit(df)
        return self

    def score(self, df):
        return self.m.predict_proba(df)[:, 2]


def load(alerts, key):
    d = load_table(str(ROOT / alerts)).reset_index(drop=True)
    for folder in ["plus", "plus2"] + (["plus3"] if a.stage == 2 else []):
        p = pd.read_csv(ROOT / "data" / folder / f"{key}.csv")
        assert len(p) == len(d), (folder, key, len(p), len(d))
        d = d.merge(p, on="alert_id", how="left")
    miss = [c for c in NEW if c not in d]
    assert not miss, miss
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
    return {"thermal_only_lr": Thermal().fit(it), "gbt_plus": GBTPlus().fit(it), "gbt_reg": GBTReg().fit(it), "lr_all": LRAll().fit(it)}


def scores(ms, d, ecdf=None):
    S = {n: m.score(d) for n, m in ms.items()}
    if ecdf is None:  # the calibration fold defines the empirical CDFs of the two components of rank_avg
        ecdf = {n: np.sort(S[n]) for n in ("lr_all", "gbt_reg")}
        S["_ecdf"] = ecdf
    else:
        S["_ecdf"] = ecdf
    n = len(ecdf["lr_all"])
    S["rank_avg"] = 0.5 * (np.searchsorted(ecdf["lr_all"], S["lr_all"], side="right") / n) + 0.5 * (np.searchsorted(ecdf["gbt_reg"], S["gbt_reg"], side="right") / len(ecdf["gbt_reg"]))
    return S


records = {}


def add(setting, d, S, thr):
    r = records.setdefault(setting, dict(block=[], y=[], s={m: [] for m in MODELS}, e={m: [] for m in MODELS}))
    r["block"].append(d["block_id"].to_numpy())
    r["y"].append(d["is_con"].to_numpy().astype(bool))
    for m in MODELS:
        r["s"][m].append(S[m])
        r["e"][m].append(S[m] > thr[m])


main = load("data/real_alerts_shape.csv", "main")
main["fold"] = main["block_id"].map(lpt_folds(main, a.folds, a.seed))
for f in range(a.folds):
    te = main[main.fold == f].reset_index(drop=True)
    trn = main[main.fold != f].reset_index(drop=True)
    trn["inner"] = trn["block_id"].map(lpt_folds(trn, a.folds, a.seed + 1 + f))
    iv, it = trn[trn.inner == 0].reset_index(drop=True), trn[trn.inner != 0].reset_index(drop=True)
    ms = fit_models(it)
    S_iv = scores(ms, iv)
    S_te = scores(ms, te, S_iv["_ecdf"])
    neg = iv["is_con"].to_numpy() == 0
    thr = {m: conformal(S_iv[m][neg]) for m in MODELS}
    add("cv", te, S_te, thr)
    print(f"[cv fold {f}] done", flush=True)

A = main.copy()
A["inner"] = inner_transfer(A)
iv, it = A[A.inner == 0].reset_index(drop=True), A[A.inner != 0].reset_index(drop=True)
ms = fit_models(it)
S_iv = scores(ms, iv)
neg = iv["is_con"].to_numpy() == 0
thr = {m: conformal(S_iv[m][neg]) for m in MODELS}
for name, alerts in SETTINGS.items():
    B = load(alerts, name)
    add(name, B, scores(ms, B, S_iv["_ecdf"]), thr)
    print(f"[{name}] scored {len(B)} alerts", flush=True)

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
        rec_b = [E[m][i][y[i]].mean() for i in draws]
        rows.append(dict(setting=setting, model=m, n_pos=int(y.sum()), n_neg=int((~y).sum()), auroc=roc_auc_score(y, S[m]),
                         auroc_lo=np.percentile(auc_b[m], 2.5), auroc_hi=np.percentile(auc_b[m], 97.5),
                         far=E[m][~y].mean(), recall=E[m][y].mean(), recall_lo=np.percentile(rec_b, 2.5), recall_hi=np.percentile(rec_b, 97.5)))
    for m1 in ("rank_avg", "gbt_reg", "lr_all"):
        d_ = auc_b[m1] - auc_b["thermal_only_lr"]
        diffs.append(dict(setting=setting, model=m1, vs="thermal_only_lr", diff=roc_auc_score(y, S[m1]) - roc_auc_score(y, S["thermal_only_lr"]),
                          lo=np.percentile(d_, 2.5), hi=np.percentile(d_, 97.5), far=E[m1][~y].mean(), recall_diff=E[m1][y].mean() - E["thermal_only_lr"][y].mean()))
res, dif = pd.DataFrame(rows), pd.DataFrame(diffs)
res.to_csv(out / "results.csv", index=False)
dif.to_csv(out / "paired_differences.csv", index=False)
pd.set_option("display.width", 250)
print(res.round(3).to_string(index=False))
print(dif.round(3).to_string(index=False))
