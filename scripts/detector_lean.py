"""Step 1 of the confirmation plan: is a LEAN detector, built only from FIRMS fire detections, long-window recurrence, WorldCover land cover and the day of the year, as good as the
full model? (Exploratory design step on existing data; nothing here is a confirmatory result.)

    python scripts/detector_lean.py --out runs/detector_lean

Lean features: the thermal modality (FIRMS detection features of the cell-day, incl. same-day shape), F1 multi-scale neighbourhood, F2 radiometric shape, F3 30-day recurrence,
F5 365-day recurrence (all from FIRMS), F4 WorldCover land cover (local tiles) and doy_sin, doy_cos. No weather, optical, radar, atmosphere or Earth Engine feature is used.
Models: lean_lr (logistic regression), lean_gbt (regularised boosting, round-2 settings), lean_rank (rank average). References: thermal_only_lr and the full-feature rank_avg (stage 2).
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
from petrov.baselines import ThermalOnlyLR  # noqa: E402
from petrov.data import load_table  # noqa: E402
from petrov.schema import ALL_FEATURES, AVAIL_COLS, CONFLICT, MODALITIES, OBSERVABILITY, enable_thermal_shape  # noqa: E402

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
FULL = list(ALL_FEATURES + OBSERVABILITY + AVAIL_COLS) + F1 + F23 + F5 + F4
LOGS = set(F1 + ["rec30_n", "rec365_days", "rec365_n", "rec365_days_5km", "rec_ly_n", "pix_area", "viirs_count", "viirs_frp_sum", "viirs_frp_max", "modis_count",
                 "viirs_frp_mean", "viirs_prev3_count", "viirs_run_days"])
SETTINGS = {"forward": "data/forward/real_alerts.csv", "south": "data/zap/real_alerts.csv",
            "luhansk": "data/luhansk/real_alerts.csv", "south_fwd": "data/south_fwd/real_alerts.csv"}
MODELS = ["thermal_only_lr", "full_rank_avg", "lean_lr", "lean_gbt", "lean_rank"]


def design(df, cols):
    x = df[cols].copy()
    for c in cols:
        if c in LOGS:
            x[c] = np.log1p(x[c].clip(lower=0))
    return x.to_numpy(dtype=float)


class LR:
    def __init__(self, cols):
        self.cols = cols

    def fit(self, df):
        self.m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
        self.m.fit(design(df, self.cols), df["label"])
        return self

    def score(self, df):
        return self.m.predict_proba(design(df, self.cols))[:, 2]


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


def load(alerts, key):
    d = load_table(str(ROOT / alerts)).reset_index(drop=True)
    for folder in ["plus", "plus2", "plus3"]:
        p = pd.read_csv(ROOT / "data" / folder / f"{key}.csv")
        assert len(p) == len(d)
        d = d.merge(p, on="alert_id", how="left")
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
    return {"thermal_only_lr": Thermal().fit(it), "full_lr": LR(FULL).fit(it), "full_gbt": GBT(FULL).fit(it),
            "lean_lr": LR(LEAN).fit(it), "lean_gbt": GBT(LEAN).fit(it)}


def rank_scores(ms, d, ecdf=None):
    S = {n: m.score(d) for n, m in ms.items()}
    if ecdf is None:
        ecdf = {n: np.sort(S[n]) for n in ("full_lr", "full_gbt", "lean_lr", "lean_gbt")}
    r = lambda n: np.searchsorted(ecdf[n], S[n], side="right") / len(ecdf[n])  # noqa: E731
    S["full_rank_avg"] = 0.5 * r("full_lr") + 0.5 * r("full_gbt")
    S["lean_rank"] = 0.5 * r("lean_lr") + 0.5 * r("lean_gbt")
    return S, ecdf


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
    S_iv, ecdf = rank_scores(ms, iv)
    S_te, _ = rank_scores(ms, te, ecdf)
    neg = iv["is_con"].to_numpy() == 0
    add("cv", te, S_te, {m: conformal(S_iv[m][neg]) for m in MODELS})
    print(f"[cv fold {f}] done", flush=True)
A = main.copy()
A["inner"] = inner_transfer(A)
iv, it = A[A.inner == 0].reset_index(drop=True), A[A.inner != 0].reset_index(drop=True)
ms = fit_models(it)
S_iv, ecdf = rank_scores(ms, iv)
neg = iv["is_con"].to_numpy() == 0
thr = {m: conformal(S_iv[m][neg]) for m in MODELS}
for name, alerts in SETTINGS.items():
    B = load(alerts, name)
    S_b, _ = rank_scores(ms, B, ecdf)
    add(name, B, S_b, thr)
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
        rows.append(dict(setting=setting, model=m, n_pos=int(y.sum()), auroc=roc_auc_score(y, S[m]), far=E[m][~y].mean(), recall=E[m][y].mean()))
    for m1 in ("lean_lr", "lean_gbt", "lean_rank", "full_rank_avg"):
        d_ = auc_b[m1] - auc_b["thermal_only_lr"]
        diffs.append(dict(setting=setting, model=m1, diff=roc_auc_score(y, S[m1]) - roc_auc_score(y, S["thermal_only_lr"]), lo=np.percentile(d_, 2.5), hi=np.percentile(d_, 97.5),
                          far=E[m1][~y].mean(), recall_diff=E[m1][y].mean() - E["thermal_only_lr"][y].mean()))
pd.to_pickle({k: dict(block=np.concatenate(v["block"]), y=np.concatenate(v["y"]), s={m: np.concatenate(v["s"][m]) for m in MODELS}) for k, v in records.items()}, out / "records.pkl")
res, dif = pd.DataFrame(rows), pd.DataFrame(diffs)
res.to_csv(out / "results.csv", index=False)
dif.to_csv(out / "paired_differences.csv", index=False)
pd.set_option("display.width", 250)
print(res.pivot(index="setting", columns="model", values="auroc").round(3).to_string())
print(res.pivot(index="setting", columns="model", values="far").round(3).to_string())
print(res.pivot(index="setting", columns="model", values="recall").round(3).to_string())
print(dif.round(3).to_string(index=False))
print("mean AUROC over the five settings:", res.groupby("model").auroc.mean().round(3).to_dict())
