"""Forward test: train and calibrate on 2022-03..2024-02, score 2024-03..2025-12 with nothing re-tuned.

    python scripts/forward_test.py --train data/real_alerts_shape.csv --target data/forward/real_alerts.csv \
        --config configs/real.json --out runs/forward

Analysis plan: PREREGISTRATION_forward_test.md (written before any 2024-2025 result was seen).
Recipe: the same as scripts/transfer_south.py (whole blocks, one inner calibration fold, ensemble M=5, split-conformal thresholds
for every method), plus the adaptive white-box adversary of scripts/cv_experiment.py on the forward alerts. The target contains all
three classes, so the task is conflict-related versus the rest, as in the main cross-validation.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from petrov.baselines import BASELINES  # noqa: E402
from petrov.calibration import fit_temperature  # noqa: E402
from petrov.data import Standardizer, class_weights, load_table, to_tensors  # noqa: E402
from petrov.model import Ensemble, train_member  # noqa: E402
from petrov.rules import corroboration, observability_score  # noqa: E402
from petrov.schema import CONFLICT, MODALITIES, enable_thermal_shape  # noqa: E402

enable_thermal_shape()
ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True)
ap.add_argument("--target", required=True)
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--alphas", default="0.02,0.05,0.10")
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--donors", type=int, default=50)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
cfg = json.load(open(a.config))
D, R = cfg["decision"], cfg["rules"]
ALPHAS = [float(x) for x in a.alphas.split(",")]
rng = np.random.default_rng(0)

A = load_table(a.train).reset_index(drop=True)
B = load_table(a.target).reset_index(drop=True)
for d in (A, B):
    d["is_con"] = (d["label"] == CONFLICT).astype(int)

g = A.groupby("block_id").agg(n=("is_con", "size"), c=("is_con", "sum")).reset_index()
g["neg"] = g.n - g.c
g = g.sort_values("n", ascending=False)
tc, tn = g.c.sum() / 5, g.neg.sum() / 5
load, fold_of = np.zeros((5, 2)), {}
for b, c, ng in zip(g.block_id, g.c, g.neg):
    j = int(np.argmin(load[:, 0] / tc + load[:, 1] / tn))
    fold_of[b] = j
    load[j] += (c, ng)
A["inner"] = A.block_id.map(fold_of)
iv, it = A[A.inner == 0].reset_index(drop=True), A[A.inner != 0].reset_index(drop=True)
print(f"train {len(it)} (conflict {int(it.is_con.sum())}), calibration {len(iv)} (conflict {int(iv.is_con.sum())}), "
      f"forward target {len(B)} (conflict {int(B.is_con.sum())}), {B.date.min()} .. {B.date.max()}")

std = Standardizer.fit(it)
Xt, Mt, Ot, Yt = to_tensors(std.transform(it), it)
Xv, Mv, Ov, Yv = to_tensors(std.transform(iv), iv)
w = class_weights(it["label"].to_numpy())
ens = Ensemble([train_member(Xt, Mt, Ot, Yt, Xv, Mv, Ov, Yv, cfg["train"], seed=4242 * 100 + k, weights=w, log=lambda *x: None)
                for k in range(cfg["ensemble_size"])])
ens.temperature = fit_temperature(ens, Xv, Mv, Ov, Yv.numpy())


def petrov(d):
    X, M, O, _ = to_tensors(std.transform(d), d)
    pred = ens.predict(X, M, O)
    dep = ens.sensor_dependence(X, M, O)
    corr = corroboration(d, R)
    osc = observability_score(d)
    p = pred["probs"][:, 2]
    g_corr = corr["n_corroborating"].to_numpy() >= D["min_corroboration"]
    g_dep = dep.max(1) <= D["max_single_source_dependence"]
    g_obs = (osc >= D["min_observability"]) & (pred["epistemic"] <= D["max_epistemic"])
    sc = lambda g: np.where(g, p, -1.0)  # noqa: E731
    return {"petrov_layer": sc(g_corr & g_dep & g_obs), "petrov_no_gates": p, "petrov_corr_only": sc(g_corr),
            "petrov_dep_only": sc(g_dep), "petrov_obs_only": sc(g_obs)}


def conformal(neg, alpha):
    s = np.sort(neg)
    k = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return float("inf") if k > len(s) else float(s[k - 1])


base = {Bc.name: Bc().fit(it) for Bc in BASELINES}
S_cal, S_tgt = petrov(iv), petrov(B)
for n, b in base.items():
    S_cal[n], S_tgt[n] = b.predict_proba(iv)[:, 2], b.predict_proba(B)[:, 2]
neg_cal = iv.is_con.to_numpy() == 0
thr = {(m, al): conformal(S_cal[m][neg_cal], al) for m in S_cal for al in ALPHAS}

y = B.is_con.to_numpy().astype(bool)
blocks = B.block_id.to_numpy()
ub = np.unique(blocks)
idx = {b: np.where(blocks == b)[0] for b in ub}
brng = np.random.default_rng(1)
draws = [np.concatenate([idx[b] for b in brng.choice(ub, len(ub))]) for _ in range(a.boot)]
ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))  # noqa: E731

rows = []
for m in S_tgt:
    s = S_tgt[m] if m != "petrov_layer" else S_tgt["petrov_no_gates"]
    auc = roc_auc_score(y, s)
    bt = [roc_auc_score(y[i], s[i]) for i in draws if 0 < y[i].sum() < len(i)]
    for al in ALPHAS:
        e = S_tgt[m] > thr[(m, al)]
        bf = [e[i][~y[i]].mean() for i in draws if 0 < y[i].sum() < len(i)]
        br = [e[i][y[i]].mean() for i in draws if 0 < y[i].sum() < len(i)]
        rows.append({"method": m, "alpha": al, "auroc": auc, "auroc_lo": ci(bt)[0], "auroc_hi": ci(bt)[1], "far": e[~y].mean(),
                     "far_lo": ci(bf)[0], "far_hi": ci(bf)[1], "recall": e[y].mean(), "recall_lo": ci(br)[0], "recall_hi": ci(br)[1],
                     "precision": float(y[e].mean()) if e.any() else np.nan, "n_escalated": int(e.sum())})
res = pd.DataFrame(rows)
res.to_csv(out / "forward_results.csv", index=False)
d_auc = [roc_auc_score(y[i], S_tgt["petrov_no_gates"][i]) - roc_auc_score(y[i], S_tgt["thermal_only_lr"][i])
         for i in draws if 0 < y[i].sum() < len(i)]
pd.set_option("display.width", 220)
print(res[res.alpha == 0.05].round(3).to_string(index=False))
print(f"paired AUROC (Petrov score minus thermal-only): {np.mean(d_auc):+.3f} {ci(d_auc)}")

# ---- adaptive white-box adversary on the forward alerts (same definition as cv_experiment.py)
SENS = {"T": MODALITIES["thermal"], "O": ["s2_dnbr", "s2_dndvi", "avail_optical", "s2_cloud_frac", "s2_days_since_clear"],
        "R": ["s1_dvv", "s1_dvh", "avail_radar", "s1_days_since_obs"]}
targets = B[B.is_con == 0].reset_index(drop=True)
donors = A[A.is_con == 1].reset_index(drop=True)
arows = []
for atk, parts, k in [("random_T", "T", 1), ("adaptive_T", "T", a.donors), ("adaptive_TO", "TO", a.donors), ("adaptive_TOR", "TOR", a.donors)]:
    rep = targets.loc[targets.index.repeat(k)].reset_index(drop=True)
    pick = donors.iloc[rng.integers(0, len(donors), len(rep))].reset_index(drop=True)
    cols = [c for p_ in parts for c in SENS[p_]]
    rep[cols] = pick[cols].to_numpy()
    sc = petrov(rep)
    for n, b in base.items():
        sc[n] = b.predict_proba(rep)[:, 2]
    for m in sc:
        best = sc[m].reshape(len(targets), k).max(1)
        arows.append({"attack": atk, "method": m, "far_under_attack": float((best > thr[(m, 0.05)]).mean())})
atk = pd.DataFrame(arows)
atk.to_csv(out / "forward_attack.csv", index=False)
print("\nFAR under attack at alpha=0.05 (forward period):")
print(atk.pivot(index="attack", columns="method", values="far_under_attack").round(3).to_string())
