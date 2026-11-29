"""Adversarial training versus standard training under the white-box feature attacker. See PREREGISTRATION_adversarial_training.md.

    # cross-validation on the main period (5 outer folds, same folds and seeds as scripts/cv_experiment.py)
    python scripts/adv_eval.py cv --data data/real_alerts_shape.csv --config configs/real.json --out runs/adv/cv

    # train on the whole main period (transfer recipe), score other settings without retuning
    python scripts/adv_eval.py settings --train data/real_alerts_shape.csv --config configs/real.json --out runs/adv/settings \
        --targets forward=data/forward/real_alerts.csv,south=data/zap/real_alerts.csv,luhansk=data/luhansk/real_alerts.csv,south_fwd=data/south_fwd/real_alerts.csv

Standard and adversarially trained (AT) ensembles use the same recipe, seeds and data; the only difference is the training objective.
Output: results.csv with, per setting, model (std / at), kind (clean or attack name) and alpha: far, recall, auroc and 95% block-bootstrap intervals.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from petrov.adversarial import build_attack_pool, candidate_frame, train_member_adv  # noqa: E402
from petrov.calibration import fit_temperature  # noqa: E402
from petrov.data import Standardizer, class_weights, load_table, to_tensors  # noqa: E402
from petrov.model import Ensemble, train_member  # noqa: E402
from petrov.schema import CONFLICT, enable_thermal_shape  # noqa: E402

enable_thermal_shape()
ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["cv", "settings"])
ap.add_argument("--data")
ap.add_argument("--train")
ap.add_argument("--targets", default="")
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--pool-k", type=int, default=32)
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--chunk", type=int, default=400, help="alerts per attack chunk")
ap.add_argument("--only-fold", type=int, default=None, help="development sanity check on one fold (not for results)")
ap.add_argument("--smoke", action="store_true", help="crash test only: 2 epochs, 2 members, 5 candidates (not for results)")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
cfg = json.load(open(a.config))
ALPHAS = [0.02, 0.05, 0.10]
# (name, controlled sensors, candidates per alert); the first three are the training distribution (fresh donors), the rest are held out
ATTACKS = [("adaptive_T", "T", 50), ("adaptive_TO", "TO", 50), ("adaptive_TOR", "TOR", 50),
           ("heldout_T200", "T", 200), ("heldout_TOR200", "TOR", 200),
           ("heldout_O", "O", 50), ("heldout_R", "R", 50), ("heldout_OR", "OR", 50)]


if a.smoke:
    cfg["train"]["epochs"], cfg["ensemble_size"] = 2, 2
    ATTACKS = [(n_, p_, min(k_, 5)) for n_, p_, k_ in ATTACKS]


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


def train_pair(it, iv, member_seed, log_prefix):
    """Standard and adversarially trained ensembles on the same data and seeds."""
    std = Standardizer.fit(it)
    Xt, Mt, Ot, Yt = to_tensors(std.transform(it), it)
    Xv, Mv, Ov, Yv = to_tensors(std.transform(iv), iv)
    w = class_weights(it["label"].to_numpy())
    t0 = time.time()
    std_members = [train_member(Xt, Mt, Ot, Yt, Xv, Mv, Ov, Yv, cfg["train"], seed=member_seed * 100 + k, weights=w, log=lambda *x: None)
                   for k in range(cfg["ensemble_size"])]
    print(f"  {log_prefix} standard trained in {time.time() - t0:.0f}s", flush=True)
    t0 = time.time()
    pool = build_attack_pool(it, std, a.pool_k, np.random.default_rng(member_seed + 5))
    at_members = [train_member_adv(Xt, Mt, Ot, Yt, Xv, Mv, Ov, Yv, cfg["train"], seed=member_seed * 100 + k, pool=pool, weights=w,
                                   log=lambda *x: None) for k in range(cfg["ensemble_size"])]
    print(f"  {log_prefix} adversarial trained in {time.time() - t0:.0f}s (pool {pool['n']} x {pool['k']})", flush=True)
    models = {}
    for name, ms in (("std", std_members), ("at", at_members)):
        e = Ensemble(ms)
        e.temperature = fit_temperature(e, Xv, Mv, Ov, Yv.numpy())
        models[name] = e
    return models, std


def pcon(ens, std, d):
    X, M, O, _ = to_tensors(std.transform(d), d)
    return ens.predict(X, M, O)["probs"][:, 2]


def attack_best(models, std, targets, donors, parts, k, rng):
    """Best-of-k conflict probability the attacker reaches per target alert, for every model, on the SAME candidates."""
    best = {m: np.empty(len(targets)) for m in models}
    for i in range(0, len(targets), a.chunk):
        sub = targets.iloc[i:i + a.chunk].reset_index(drop=True)
        cand = candidate_frame(sub, donors, parts, k, rng)
        X, M, O, _ = to_tensors(std.transform(cand), cand)
        for m, ens in models.items():
            p = ens.predict(X, M, O)["probs"][:, 2]
            best[m][i:i + len(sub)] = p.reshape(len(sub), k).max(1)
    return best


def evaluate(setting, models, std, thr, te, donors, rng, rows, store):
    """Clean metrics and attack false-alarm rates for one scored set; per-alert booleans are kept in `store` for the block bootstrap."""
    y = (te["label"].to_numpy() == CONFLICT)
    neg = ~y
    for m, ens in models.items():
        p = pcon(ens, std, te)
        for al in ALPHAS:
            store.append(dict(setting=setting, model=m, kind="clean", alpha=al, block=te.block_id.to_numpy(), y=y, esc=p > thr[(m, al)], score=p))
    targets = te[neg].reset_index(drop=True)
    for name, parts, k in ATTACKS:
        t0 = time.time()
        best = attack_best(models, std, targets, donors, parts, k, rng)
        for m in models:
            for al in ALPHAS:
                store.append(dict(setting=setting, model=m, kind=name, alpha=al, block=targets.block_id.to_numpy(),
                                  y=np.zeros(len(targets), bool), esc=best[m] > thr[(m, al)], score=best[m]))
        print(f"    {setting}: attack {name} done in {time.time() - t0:.0f}s", flush=True)


def summarise(store):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(store)
    rows = []
    for (setting, model, kind, al), g in df.groupby(["setting", "model", "kind", "alpha"]):
        block = np.concatenate(g.block.to_list())
        y = np.concatenate(g.y.to_list())
        esc = np.concatenate(g.esc.to_list())
        score = np.concatenate(g.score.to_list())
        ub = np.unique(block)
        idx = {b: np.flatnonzero(block == b) for b in ub}
        draws = [np.concatenate([idx[b] for b in rng.choice(ub, len(ub))]) for _ in range(a.boot)]
        far = esc[~y].mean() if (~y).any() else np.nan
        bf = [esc[i][~y[i]].mean() for i in draws if (~y[i]).any()]
        r = dict(setting=setting, model=model, kind=kind, alpha=al, n_neg=int((~y).sum()), far=far,
                 far_lo=np.percentile(bf, 2.5), far_hi=np.percentile(bf, 97.5))
        if kind == "clean" and y.any():
            r["n_pos"] = int(y.sum())
            r["recall"] = esc[y].mean()
            br = [esc[i][y[i]].mean() for i in draws if y[i].any()]
            r["recall_lo"], r["recall_hi"] = np.percentile(br, 2.5), np.percentile(br, 97.5)
            if al == ALPHAS[1]:
                r["auroc"] = roc_auc_score(y, score)
                ba = [roc_auc_score(y[i], score[i]) for i in draws if 0 < y[i].sum() < len(i)]
                r["auroc_lo"], r["auroc_hi"] = np.percentile(ba, 2.5), np.percentile(ba, 97.5)
        rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(out / "results.csv", index=False)
    pd.set_option("display.width", 250)
    print(res[res.alpha == 0.05].pivot_table(index=["setting", "kind"], columns="model", values="far").round(3).to_string())
    return res


store = []
if a.mode == "cv":
    df = load_table(a.data).reset_index(drop=True)
    df["is_con"] = (df["label"] == CONFLICT).astype(int)
    df["fold"] = df["block_id"].map(lpt_folds(df, a.folds, a.seed))
    for f in range(a.folds):
        if a.only_fold is not None and f != a.only_fold:
            continue
        t0 = time.time()
        te = df[df.fold == f].reset_index(drop=True)
        trn = df[df.fold != f].reset_index(drop=True)
        trn["inner"] = trn["block_id"].map(lpt_folds(trn, a.folds, a.seed + 1 + f))
        iv, it = trn[trn.inner == 0].reset_index(drop=True), trn[trn.inner != 0].reset_index(drop=True)
        print(f"[fold {f}] inner-train {len(it)} (conflict {int(it.is_con.sum())}), test {len(te)} (conflict {int(te.is_con.sum())})", flush=True)
        models, std = train_pair(it, iv, a.seed * 10 + f + 1, f"fold {f}")
        neg = iv["is_con"].to_numpy() == 0
        thr = {(m, al): conformal(pcon(e, std, iv)[neg], al) for m, e in models.items() for al in ALPHAS}
        donors = trn[trn.is_con == 1].reset_index(drop=True)
        evaluate("cv", models, std, thr, te, donors, np.random.default_rng(a.seed + 100 + f), rows=None, store=store)
        print(f"[fold {f}] done in {time.time() - t0:.0f}s", flush=True)
        pd.to_pickle(store, out / "store.pkl")
else:
    A = load_table(a.train).reset_index(drop=True)
    A["is_con"] = (A["label"] == CONFLICT).astype(int)
    # same recipe as scripts/transfer_south.py (no random tie-break): fold 0 is the calibration set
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
    models, std = train_pair(it, iv, 777, "all main")
    neg = iv["is_con"].to_numpy() == 0
    thr = {(m, al): conformal(pcon(e, std, iv)[neg], al) for m, e in models.items() for al in ALPHAS}
    donors = it[it.is_con == 1].reset_index(drop=True)
    for item in a.targets.split(","):
        name, path = item.split("=")
        B = load_table(path).reset_index(drop=True)
        print(f"[{name}] {len(B)} alerts", flush=True)
        evaluate(name, models, std, thr, B, donors, np.random.default_rng(11), rows=None, store=store)
        pd.to_pickle(store, out / "store.pkl")
res = summarise(store)
print("written", out / "results.csv")
