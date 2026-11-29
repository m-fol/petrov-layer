"""Transfer check: train and calibrate on the main study area, score a second, unseen area without retuning.

    python scripts/transfer_south.py --train data/real_alerts_shape.csv --target data/zap/real_alerts.csv \
        --config configs/real.json --out runs/transfer_south

The target area has no static-source class and only a random sample of its environmental alerts, so the test is
conflict-related versus environmental fire. The main-area reference numbers are computed on the same two classes
from the out-of-fold predictions in runs/cv.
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
from petrov.schema import CONFLICT, enable_thermal_shape  # noqa: E402

enable_thermal_shape()
ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True)
ap.add_argument("--target", required=True)
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--alphas", default="0.02,0.05,0.10")
ap.add_argument("--boot", type=int, default=1000)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
cfg = json.load(open(a.config))
D, R = cfg["decision"], cfg["rules"]
ALPHAS = [float(x) for x in a.alphas.split(",")]

A = load_table(a.train).reset_index(drop=True)
B = load_table(a.target).reset_index(drop=True)
for d in (A, B):
    d["is_con"] = (d["label"] == CONFLICT).astype(int)

# same inner split recipe as cv_experiment: whole blocks, balanced; fold 0 is the calibration set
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
      f"target {len(B)} (conflict {int(B.is_con.sum())})")

std = Standardizer.fit(it)
Xt, Mt, Ot, Yt = to_tensors(std.transform(it), it)
Xv, Mv, Ov, Yv = to_tensors(std.transform(iv), iv)
w = class_weights(it["label"].to_numpy())
ens = Ensemble([train_member(Xt, Mt, Ot, Yt, Xv, Mv, Ov, Yv, cfg["train"], seed=777 * 100 + k, weights=w, log=lambda *x: None)
                for k in range(cfg["ensemble_size"])])
ens.temperature = fit_temperature(ens, Xv, Mv, Ov, Yv.numpy())


def petrov(d):
    X, M, O, _ = to_tensors(std.transform(d), d)
    pred = ens.predict(X, M, O)
    dep = ens.sensor_dependence(X, M, O)
    corr = corroboration(d, R)
    gate = ((corr["n_corroborating"].to_numpy() >= D["min_corroboration"]) & (dep.max(1) <= D["max_single_source_dependence"])
            & (observability_score(d) >= D["min_observability"]) & (pred["epistemic"] <= D["max_epistemic"]))
    p = pred["probs"][:, 2]
    return {"petrov_layer": np.where(gate, p, -1.0), "petrov_no_gates": p}


def conformal(neg, alpha):
    s = np.sort(neg)
    k = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return float("inf") if k > len(s) else float(s[k - 1])


S_cal, S_tgt = petrov(iv), petrov(B)
for Bc in BASELINES:
    b = Bc().fit(it)
    S_cal[b.name], S_tgt[b.name] = b.predict_proba(iv)[:, 2], b.predict_proba(B)[:, 2]
neg_cal = iv.is_con.to_numpy() == 0
thr = {(m, al): conformal(S_cal[m][neg_cal], al) for m in S_cal for al in ALPHAS}

y = B.is_con.to_numpy().astype(bool)
blocks = B.block_id.to_numpy()
ub = np.unique(blocks)
idx = {b: np.where(blocks == b)[0] for b in ub}
rng = np.random.default_rng(0)
draws = [np.concatenate([idx[b] for b in rng.choice(ub, len(ub))]) for _ in range(a.boot)]
ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))  # noqa: E731

# main-area reference: same two classes (conflict vs environmental) from the out-of-fold predictions
oof = pd.read_csv(ROOT / "runs" / "cv" / "oof_predictions.csv")
ref = oof[oof.y.isin([1, 2])]
rows = []
for m in S_tgt:
    s = S_tgt[m]
    auc = roc_auc_score(y, s if m != "petrov_layer" else S_tgt["petrov_no_gates"])
    bt = [roc_auc_score(y[i], (s if m != "petrov_layer" else S_tgt["petrov_no_gates"])[i]) for i in draws if 0 < y[i].sum() < len(i)]
    rs = ref[f"score_{m}"]
    ref_auc = roc_auc_score(ref.is_con, ref.p_con if m == "petrov_layer" else rs)
    for al in ALPHAS:
        e = s > thr[(m, al)]
        bf = [e[i][~y[i]].mean() for i in draws if 0 < y[i].sum() < len(i)]
        br = [e[i][y[i]].mean() for i in draws if 0 < y[i].sum() < len(i)]
        re = ref[f"esc_{m}_{al}"].to_numpy()
        rows.append({"method": m, "alpha": al, "auroc": auc, "auroc_lo": ci(bt)[0], "auroc_hi": ci(bt)[1],
                     "far": e[~y].mean(), "far_lo": ci(bf)[0], "far_hi": ci(bf)[1], "recall": e[y].mean(),
                     "recall_lo": ci(br)[0], "recall_hi": ci(br)[1], "n_escalated": int(e.sum()),
                     "ref_auroc": ref_auc, "ref_far_env": re[ref.y.to_numpy() == 1].mean(),
                     "ref_recall": re[ref.y.to_numpy() == 2].mean()})
res = pd.DataFrame(rows)
res.to_csv(out / "transfer_results.csv", index=False)
pd.set_option("display.width", 220)
print(res[res.alpha == 0.05].round(3).to_string(index=False))
print(res[res.alpha != 0.05][["method", "alpha", "far", "recall", "ref_far_env", "ref_recall"]].round(3).to_string(index=False))
print(f"blocks in target: {len(ub)}")
# added after the Luhansk run (outputs only): paired AUROC difference layer vs thermal-only, and the target scores
_d = [roc_auc_score(y[i], S_tgt["petrov_no_gates"][i]) - roc_auc_score(y[i], S_tgt["thermal_only_lr"][i]) for i in draws if 0 < y[i].sum() < len(i)]
_pt = roc_auc_score(y, S_tgt["petrov_no_gates"]) - roc_auc_score(y, S_tgt["thermal_only_lr"])
print(f"paired AUROC difference, ungated layer minus thermal-only: {_pt:+.3f} ({np.percentile(_d, 2.5):+.3f} to {np.percentile(_d, 97.5):+.3f})")
pd.DataFrame({"alert_id": B["alert_id"], "y": y.astype(int), "block_id": blocks, **{m: S_tgt[m] for m in S_tgt}}).to_csv(out / "target_scores.csv", index=False)

