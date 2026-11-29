"""Observability-conditioned (Mondrian) conformal calibration versus the single global threshold. See PREREGISTRATION_observability_calibration.md.

    python scripts/mondrian_eval.py cv --data data/real_alerts_shape.csv --obs data/real_cell_month_obs.csv --config configs/real.json --out runs/mondrian/cv
    python scripts/mondrian_eval.py forward --train data/real_alerts_shape.csv --target data/forward/real_alerts.csv \
        --obs data/forward/real_cell_month_obs.csv --config configs/real.json --out runs/mondrian/forward

Output results.csv: per setting, method (global / mondrian), stratum (all / low / mid / high) and alpha, with false-alarm rate, recall and 95% block-bootstrap intervals.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from petrov.audit import capacity_table  # noqa: E402
from petrov.calibration import fit_temperature  # noqa: E402
from petrov.data import Standardizer, class_weights, load_table, to_tensors  # noqa: E402
from petrov.model import Ensemble, train_member  # noqa: E402
from petrov.schema import CONFLICT, enable_thermal_shape  # noqa: E402

enable_thermal_shape()
ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["cv", "forward"])
ap.add_argument("--data")
ap.add_argument("--train")
ap.add_argument("--target")
ap.add_argument("--obs", required=True, help="cell-month observability table of the scored period")
ap.add_argument("--train-obs", default=None, help="forward mode: observability table of the training period")
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--min-cal", type=int, default=50)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
cfg = json.load(open(a.config))
ALPHAS = [0.02, 0.05, 0.10]
STRATA = ["low", "mid", "high"]


def stratum(cap):
    return np.where(cap < 2, "low", np.where(cap <= 2.5, "mid", "high"))


def attach_capacity(d, obs_path):
    cap = capacity_table(pd.read_csv(obs_path))[["cell_id", "month", "capacity"]]
    d = d.copy()
    d["month"] = d["date"].astype(str).str[:7]
    d = d.merge(cap, on=["cell_id", "month"], how="left")
    assert d["capacity"].notna().all(), f"{d['capacity'].isna().sum()} alerts without a capacity value"
    d["stratum"] = stratum(d["capacity"].to_numpy())
    return d


def lpt_folds(d, k, seed):
    g = d.groupby("block_id").agg(n=("is_con", "size"), c=("is_con", "sum")).reset_index()
    g["neg"] = g.n - g.c
    g["tie"] = np.random.default_rng(seed).random(len(g))
    g = g.sort_values(["n", "tie"], ascending=False)
    tc, tn = max(g.c.sum() / k, 1.0), max(g.neg.sum() / k, 1.0)
    load, assign = np.zeros((k, 2)), {}
    for b, c, neg in zip(g.block_id, g.c, g.neg):
        j = int(np.argmin(load[:, 0] / tc + load[:, 1] / tn))
        assign[b] = j
        load[j] += (c, neg)
    return assign


def conformal(neg, alpha):
    s = np.sort(np.asarray(neg))
    k = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return float("inf") if k > len(s) else float(s[k - 1])


def train_std(it, iv, member_seed):
    std = Standardizer.fit(it)
    Xt, Mt, Ot, Yt = to_tensors(std.transform(it), it)
    Xv, Mv, Ov, Yv = to_tensors(std.transform(iv), iv)
    w = class_weights(it["label"].to_numpy())
    ms = [train_member(Xt, Mt, Ot, Yt, Xv, Mv, Ov, Yv, cfg["train"], seed=member_seed * 100 + k, weights=w, log=lambda *x: None)
          for k in range(cfg["ensemble_size"])]
    e = Ensemble(ms)
    e.temperature = fit_temperature(e, Xv, Mv, Ov, Yv.numpy())
    return e, std


def pcon(ens, std, d):
    X, M, O, _ = to_tensors(std.transform(d), d)
    return ens.predict(X, M, O)["probs"][:, 2]


def thresholds(cal_p, cal_neg, cal_stratum, alpha, log):
    """Global threshold, and one per stratum (global as fallback when the stratum has too few non-conflict calibration alerts)."""
    g = conformal(cal_p[cal_neg], alpha)
    th = {}
    for st in STRATA:
        m = cal_neg & (cal_stratum == st)
        if m.sum() >= a.min_cal:
            th[st] = conformal(cal_p[m], alpha)
        else:
            th[st] = g
            log.append(dict(alpha=alpha, stratum=st, n_cal_neg=int(m.sum()), fallback=True))
    return g, th


store, fallbacks = [], []


def score_set(setting, ens, std, cal, te):
    p_cal, p_te = pcon(ens, std, cal), pcon(ens, std, te)
    neg_cal = (cal["label"].to_numpy() != CONFLICT)
    for al in ALPHAS:
        g, th = thresholds(p_cal, neg_cal, cal["stratum"].to_numpy(), al, fallbacks)
        esc_g = p_te > g
        esc_m = p_te > np.array([th[s_] for s_ in te["stratum"]])
        for meth, esc in (("global", esc_g), ("mondrian", esc_m)):
            store.append(dict(setting=setting, method=meth, alpha=al, block=te["block_id"].to_numpy(), y=(te["label"].to_numpy() == CONFLICT),
                              esc=esc, stratum=te["stratum"].to_numpy()))


if a.mode == "cv":
    df = load_table(a.data).reset_index(drop=True)
    df["is_con"] = (df["label"] == CONFLICT).astype(int)
    df = attach_capacity(df, a.obs)
    df["fold"] = df["block_id"].map(lpt_folds(df, a.folds, a.seed))
    for f in range(a.folds):
        t0 = time.time()
        te = df[df.fold == f].reset_index(drop=True)
        trn = df[df.fold != f].reset_index(drop=True)
        trn["inner"] = trn["block_id"].map(lpt_folds(trn, a.folds, a.seed + 1 + f))
        iv, it = trn[trn.inner == 0].reset_index(drop=True), trn[trn.inner != 0].reset_index(drop=True)
        ens, std = train_std(it, iv, a.seed * 10 + f + 1)
        score_set("cv", ens, std, iv, te)
        print(f"[fold {f}] test {len(te)} (conflict {int(te.is_con.sum())}); calibration strata {iv.stratum.value_counts().to_dict()}  t={time.time() - t0:.0f}s", flush=True)
else:
    A = load_table(a.train).reset_index(drop=True)
    A["is_con"] = (A["label"] == CONFLICT).astype(int)
    A = attach_capacity(A, a.train_obs or str(ROOT / "data/real_cell_month_obs.csv"))
    g = A.groupby("block_id").agg(n=("is_con", "size"), c=("is_con", "sum")).reset_index()
    g["neg"] = g.n - g.c
    g = g.sort_values("n", ascending=False)
    tc, tn = g.c.sum() / 5, g.neg.sum() / 5
    load, fold_of = np.zeros((5, 2)), {}
    for b, c, ng in zip(g.block_id, g.c, g.neg):
        j = int(np.argmin(load[:, 0] / tc + load[:, 1] / tn))
        fold_of[b] = j
        load[j] += (c, ng)
    A["inner"] = A["block_id"].map(fold_of)
    iv, it = A[A.inner == 0].reset_index(drop=True), A[A.inner != 0].reset_index(drop=True)
    ens, std = train_std(it, iv, 777)
    B = attach_capacity(load_table(a.target).reset_index(drop=True), a.obs)
    print(f"calibration strata {iv.stratum.value_counts().to_dict()}; forward strata {B.stratum.value_counts().to_dict()}", flush=True)
    score_set("forward", ens, std, iv, B)

# ---------------- summary with block bootstrap
rng = np.random.default_rng(0)
rows = []
for setting in sorted({r["setting"] for r in store}):
    for meth in ("global", "mondrian"):
        for al in ALPHAS:
            parts = [r for r in store if r["setting"] == setting and r["method"] == meth and r["alpha"] == al]
            block = np.concatenate([r["block"] for r in parts])
            y = np.concatenate([r["y"] for r in parts])
            esc = np.concatenate([r["esc"] for r in parts])
            st = np.concatenate([r["stratum"] for r in parts])
            ub = np.unique(block)
            idx = {b: np.flatnonzero(block == b) for b in ub}
            draws = [np.concatenate([idx[b] for b in rng.choice(ub, len(ub))]) for _ in range(a.boot)]
            for name in ["all"] + STRATA:
                sel = np.ones(len(y), bool) if name == "all" else (st == name)
                neg, pos = sel & ~y, sel & y
                r = dict(setting=setting, method=meth, alpha=al, stratum=name, n_neg=int(neg.sum()), n_pos=int(pos.sum()),
                         far=esc[neg].mean() if neg.any() else np.nan, recall=esc[pos].mean() if pos.any() else np.nan)
                bf = [esc[i][neg[i]].mean() for i in draws if neg[i].any()]
                br = [esc[i][pos[i]].mean() for i in draws if pos[i].any()]
                if bf:
                    r["far_lo"], r["far_hi"] = np.percentile(bf, 2.5), np.percentile(bf, 97.5)
                if br:
                    r["recall_lo"], r["recall_hi"] = np.percentile(br, 2.5), np.percentile(br, 97.5)
                rows.append(r)
res = pd.DataFrame(rows)
res.to_csv(out / "results.csv", index=False)
pd.DataFrame(fallbacks).to_csv(out / "fallbacks.csv", index=False)
pd.set_option("display.width", 250)
print(res[res.alpha == 0.05].round(3).to_string(index=False))
print("fallbacks:", len(fallbacks))
