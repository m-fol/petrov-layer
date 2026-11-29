"""Reported-event prior (part A) and label refinement / noise-robust training (part B). See PREREGISTRATION_priors_and_labels.md.

    python scripts/build_event_prior.py
    python scripts/priors_labels_eval.py --out runs/priors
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
ap.add_argument("--clean-share", type=float, default=0.05)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

F1 = [f"nbr{r}_{k}" for r in (5, 10, 25) for k in ("n0", "frp0", "p3")]
F23 = ["bt4_mean", "bt4_max", "bt5_mean", "bt45_delta", "pix_area", "rec30_days", "rec30_n", "rec30_night"]
F5 = ["rec365_days", "rec365_n", "rec365_months", "rec365_night", "rec_ly_n", "rec_ly_any", "rec365_days_5km"]
F4 = ["wc_built_500", "wc_crop_500", "wc_tree_500", "wc_grass_500", "wc_built_2km", "wc_built_5km"]
SEASON = ["doy_sin", "doy_cos"]
THERMAL = list(MODALITIES["thermal"])
LEAN = THERMAL + F1 + F23 + F5 + F4 + SEASON
P = ["ev10_n", "ev25_n", "ev50_n", "ev_dmin"]
P30 = ["l30_" + c for c in P]
PL = ["pl_" + c for c in P]
SPECS = {"lean": LEAN, "lean_prior": LEAN + P, "prior_only": P + F4 + SEASON, "lean_prior_l30": LEAN + P30, "lean_placebo": LEAN + PL}
LOGS = set(F1 + ["rec30_n", "rec365_days", "rec365_n", "rec365_days_5km", "rec_ly_n", "pix_area", "viirs_count", "viirs_frp_sum", "viirs_frp_max", "modis_count",
                 "viirs_frp_mean", "viirs_prev3_count", "viirs_run_days", "ev10_n", "ev25_n", "ev50_n", "l30_ev10_n", "l30_ev25_n", "l30_ev50_n", "pl_ev10_n", "pl_ev25_n", "pl_ev50_n"])
SETTINGS = {"forward": ("data/forward/real_alerts.csv", "forward"), "south": ("data/zap/real_alerts.csv", "south"), "luhansk": ("data/luhansk/real_alerts.csv", "luhansk"),
            "south_fwd": ("data/south_fwd/real_alerts.csv", "south_fwd")}
BOXES = ["zap", "azov", "mykolaiv"]


def design(df, cols):
    x = df[cols].copy()
    for c in cols:
        if c in LOGS:
            x[c] = np.log1p(x[c].clip(lower=0))
    return x.to_numpy(dtype=float)


def gbt(df, cols):
    m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=100, early_stopping=True,
                                       validation_fraction=0.15, n_iter_no_change=15, class_weight="balanced", random_state=0)
    return m.fit(design(df, cols), df["label"])


def load_main_style(alerts, key):
    d = load_table(str(ROOT / alerts)).reset_index(drop=True)
    for folder in ("plus", "plus2", "plus3", "prior"):
        p = pd.read_csv(ROOT / "data" / folder / f"{key}.csv")
        assert len(p) == len(d), (folder, key)
        d = d.merge(p, on="alert_id", how="left")
    d["is_con"] = (d["label"] == CONFLICT).astype(int)
    return d


def load_fresh():
    parts = []
    for bi, name in enumerate(BOXES):
        b = ROOT / "data/confirm" / name
        B = load_table(str(b / "alerts.csv")).reset_index(drop=True)
        for n in ("plus1", "plus2", "plus3"):
            B = B.merge(pd.read_csv(b / f"{n}.csv"), on="alert_id", how="left")
        B = B.merge(pd.read_csv(ROOT / "data/prior" / f"{name}.csv"), on="alert_id", how="left")
        cx = pd.read_csv(ROOT / "data/ctx_local" / f"{name}.csv").rename(columns={"cropland_frac_l": "cropland_frac", "forest_frac_l": "forest_frac", "built_frac_l": "built_frac"})
        B = B.merge(cx, on="alert_id", how="left")   # local WorldCover equivalents of the Earth Engine context features, for the thermal-only baseline
        B["block_id"] = (bi + 1) * 1_000_000 + B["block_id"].astype(int)
        doy = pd.to_datetime(B["date"]).dt.dayofyear.to_numpy()
        B["doy_sin"], B["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
        parts.append(B)
    F = pd.concat(parts, ignore_index=True)
    F["is_con"] = (F["label"] == CONFLICT).astype(int)
    return F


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


def clean_training(it):
    """B2: cross-fit the lean detector on block folds, drop the top share of ENVIRONMENTAL-labelled alerts by cross-fitted conflict score."""
    f = lpt_folds(it, 5, 7)
    fold = it["block_id"].map(f).to_numpy()
    cf = np.zeros(len(it))
    for k in range(5):
        m = gbt(it[fold != k], LEAN)
        cf[fold == k] = m.predict_proba(design(it[fold == k], LEAN))[:, 2]
    env = (it["label"] == 1).to_numpy()
    cut = np.quantile(cf[env], 1 - a.clean_share)
    drop = env & (cf >= cut)
    return it[~drop].reset_index(drop=True), int(drop.sum())


def fit_all(it):
    ms = {n: gbt(it, c) for n, c in SPECS.items()}
    ms["thermal_only_lr"] = ThermalOnlyLR().fit(it)
    itc, nd = clean_training(it)
    ms["lean_clean"] = gbt(itc, LEAN)
    return ms, nd


def score(ms, d):
    S = {n: m.predict_proba(design(d, SPECS[n]))[:, 2] for n, m in ms.items() if n in SPECS}
    S["thermal_only_lr"] = ms["thermal_only_lr"].predict_proba(d)[:, 2]
    S["lean_clean"] = ms["lean_clean"].predict_proba(design(d, LEAN))[:, 2]
    return S


MODELS = list(SPECS) + ["thermal_only_lr", "lean_clean"]
rec = {}   # setting -> dict(block, y, refined_ok, S)


def add(setting, d, S):
    r = rec.setdefault(setting, dict(block=[], y=[], keep_ref=[], S={m: [] for m in MODELS}))
    y = d["is_con"].to_numpy().astype(bool)
    r["block"].append(d["block_id"].to_numpy())
    r["y"].append(y)
    r["keep_ref"].append((~y) | (d["ev_explosive"].fillna(0).to_numpy() > 0))   # refined evaluation: drop conflict alerts without an explosive-weapon event
    for m in MODELS:
        r["S"][m].append(S[m])


main = load_main_style("data/real_alerts_shape.csv", "main")
main["fold"] = main["block_id"].map(lpt_folds(main, a.folds, a.seed))
for f in range(a.folds):
    te = main[main.fold == f].reset_index(drop=True)
    trn = main[main.fold != f].reset_index(drop=True)
    trn["inner"] = trn["block_id"].map(lpt_folds(trn, a.folds, a.seed + 1 + f))
    it = trn[trn.inner != 0].reset_index(drop=True)
    ms, nd = fit_all(it)
    add("cv", te, score(ms, te))
    print(f"[cv fold {f}] done (cleaned {nd} suspected negatives)", flush=True)

A_ = main.copy()
A_["inner"] = inner_transfer(A_)
it = A_[A_.inner != 0].reset_index(drop=True)
ms, nd = fit_all(it)
print(f"transfer models trained on {len(it)} main-area alerts (cleaned {nd})", flush=True)
for name, (alerts, key) in SETTINGS.items():
    B = load_main_style(alerts, key)
    add(name, B, score(ms, B))
    print(f"[{name}] scored", flush=True)
F = load_fresh()
F["ev_explosive"] = F["ev_explosive"].fillna(0)
add("fresh", F, score(ms, F))
print("[fresh pooled] scored", flush=True)


def rfpr(s, y, fpr=0.05):
    t = np.quantile(s[~y], 1 - fpr)
    return (s[y] > t).mean()


rng = np.random.default_rng(0)
rows, diffs = [], []
for setting, r in rec.items():
    block = np.concatenate(r["block"])
    y = np.concatenate(r["y"])
    keep = np.concatenate(r["keep_ref"])
    S = {m: np.concatenate(r["S"][m]) for m in MODELS}
    ub = np.unique(block)
    idx = {b: np.flatnonzero(block == b) for b in ub}
    draws = [np.concatenate([idx[b] for b in rng.choice(ub, len(ub))]) for _ in range(a.boot)]
    for label_set, mask in (("original", np.ones(len(y), bool)), ("refined", keep)):
        yy, bb = y[mask], block[mask]
        dr = [d_[mask[d_]] for d_ in draws]
        # map draws to the masked arrays by resampling the masked indices of each drawn block
        sub_idx = np.flatnonzero(mask)
        pos = {g: i for i, g in enumerate(sub_idx)}
        dr = [np.array([pos[g] for g in d_ if mask[g]]) for d_ in draws]
        dr = [i for i in dr if len(i) and 0 < yy[i].sum() < len(i)]
        sc = {m: S[m][mask] for m in MODELS}
        auc_b = {m: np.array([roc_auc_score(yy[i], sc[m][i]) for i in dr]) for m in MODELS}
        rfp_b = {m: np.array([rfpr(sc[m][i], yy[i]) for i in dr]) for m in ("lean", "lean_prior", "thermal_only_lr")}
        for m in MODELS:
            rows.append(dict(setting=setting, labels=label_set, model=m, n_pos=int(yy.sum()), auroc=roc_auc_score(yy, sc[m]), recall_5fpr=rfpr(sc[m], yy)))
        for m1, m2 in (("lean_prior", "lean"), ("lean_prior_l30", "lean"), ("lean_placebo", "lean"), ("lean", "thermal_only_lr"), ("lean_clean", "lean"), ("lean_prior", "thermal_only_lr")):
            d_ = auc_b[m1] - auc_b[m2]
            r_ = {"setting": setting, "labels": label_set, "a": m1, "b": m2, "auroc_diff": roc_auc_score(yy, sc[m1]) - roc_auc_score(yy, sc[m2]),
                  "lo": np.percentile(d_, 2.5), "hi": np.percentile(d_, 97.5)}
            if m1 in rfp_b and m2 in rfp_b:
                dd = rfp_b[m1] - rfp_b[m2]
                r_.update(recall_diff=rfpr(sc[m1], yy) - rfpr(sc[m2], yy), r_lo=np.percentile(dd, 2.5), r_hi=np.percentile(dd, 97.5))
            diffs.append(r_)
res, dif = pd.DataFrame(rows), pd.DataFrame(diffs)
res.to_csv(out / "results.csv", index=False)
dif.to_csv(out / "paired_differences.csv", index=False)
pd.set_option("display.width", 260)
o = res[res.labels == "original"]
print(o.pivot(index="setting", columns="model", values="auroc").round(3).to_string())
print(o.pivot(index="setting", columns="model", values="recall_5fpr").round(3).to_string())
print(dif[(dif.labels == "original")].round(3).to_string(index=False))
print("--- refined labels")
print(res[res.labels == "refined"].pivot(index="setting", columns="model", values="auroc").round(3).to_string())
print(dif[(dif.labels == "refined")].round(3).to_string(index=False))
