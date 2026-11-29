"""Why did the layer's false-alarm rate drift forward? Compare the gates on non-conflict alerts, calibration fold vs forward.

    python scripts/forward_gate_diagnostic.py --train data/real_alerts_shape.csv --target data/forward/real_alerts.csv \
        --config configs/real.json --out runs/forward_diag

Post-hoc analysis (not in PREREGISTRATION_forward_test.md). Retrains with exactly the recipe and seeds of scripts/forward_test.py.
For non-conflict alerts, FAR(layer) = P(pass all gates) * P(score > threshold | pass), so we report both factors, per gate and per
half-year, for the calibration fold and the forward period, plus the layer's threshold and the no-gates threshold.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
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
ap.add_argument("--alpha", type=float, default=0.05)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
cfg = json.load(open(a.config))
D, R = cfg["decision"], cfg["rules"]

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

std = Standardizer.fit(it)
Xt, Mt, Ot, Yt = to_tensors(std.transform(it), it)
Xv, Mv, Ov, Yv = to_tensors(std.transform(iv), iv)
w = class_weights(it["label"].to_numpy())
ens = Ensemble([train_member(Xt, Mt, Ot, Yt, Xv, Mv, Ov, Yv, cfg["train"], seed=4242 * 100 + k, weights=w, log=lambda *x: None)
                for k in range(cfg["ensemble_size"])])
ens.temperature = fit_temperature(ens, Xv, Mv, Ov, Yv.numpy())


def parts(d):
    X, M, O, _ = to_tensors(std.transform(d), d)
    pred = ens.predict(X, M, O)
    dep = ens.sensor_dependence(X, M, O)
    corr = corroboration(d, R)
    osc = observability_score(d)
    p = pred["probs"][:, 2]
    gc = corr["n_corroborating"].to_numpy() >= D["min_corroboration"]
    gd = dep.max(1) <= D["max_single_source_dependence"]
    go = np.asarray(osc >= D["min_observability"]) & (pred["epistemic"] <= D["max_epistemic"])
    return pd.DataFrame({"p": p, "g_corr": gc, "g_dep": gd, "g_obs": go, "g_all": gc & gd & go,
                         "obs_score": np.asarray(osc), "epistemic": pred["epistemic"], "dep_max": dep.max(1),
                         "n_corr": corr["n_corroborating"].to_numpy()}, index=d.index)


def conformal(neg, alpha):
    s = np.sort(neg)
    k = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return float("inf") if k > len(s) else float(s[k - 1])


PC, PB = parts(iv), parts(B)
PC["y"], PB["y"] = iv.is_con.to_numpy(), B.is_con.to_numpy()
PB["half"] = pd.to_datetime(B["date"]).dt.to_period("Q").dt.strftime("%Y-Q%q").to_numpy()
for P in (PC, PB):
    P["s_layer"] = np.where(P.g_all, P.p, -1.0)
neg = PC[PC.y == 0]
thr_layer = conformal(neg.s_layer.to_numpy(), a.alpha)
thr_nog = conformal(neg.p.to_numpy(), a.alpha)
print(f"alpha {a.alpha}: threshold layer (gated score) {thr_layer:.3f}, no-gates threshold {thr_nog:.3f}")


def line(label, P):
    n = P[P.y == 0]
    passed = n[n.g_all]
    return {"set": label, "n_nonconflict": len(n), "pass corr": n.g_corr.mean(), "pass dep": n.g_dep.mean(), "pass obs": n.g_obs.mean(),
            "pass all": n.g_all.mean(), "mean p | pass": passed.p.mean(), "P(p>thr | pass)": (passed.p > thr_layer).mean(),
            "FAR layer": (n.s_layer > thr_layer).mean(), "FAR no gates": (n.p > thr_nog).mean(),
            "mean p (all)": n.p.mean(), "mean n_corr": n.n_corr.mean(), "mean obs_score": n.obs_score.mean(),
            "mean epistemic": n.epistemic.mean(), "mean dep_max": n.dep_max.mean()}


rows = [line("calibration fold", PC), line("forward (all)", PB)] + [line(f"fwd {q}", PB[PB.half == q]) for q in sorted(PB.half.unique())]
res = pd.DataFrame(rows)
res.to_csv(out / "gate_diagnostic.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(res.round(3).T.to_string(header=False))

# counterfactual: forward false alarms if the gates passed the calibration pass rate, i.e. what drives the extra alarms?
n = PB[PB.y == 0]
print(f"\nforward non-conflict: FAR layer {(n.s_layer > thr_layer).mean():.3f}; "
      f"if every alert passed the gates and the no-gates threshold applied: {(n.p > thr_nog).mean():.3f}")
print(f"forward non-conflict that pass all gates AND exceed the layer threshold: {int(((n.s_layer > thr_layer)).sum())} of {len(n)}; "
      f"of those, p below the no-gates threshold: {int(((n.s_layer > thr_layer) & (n.p <= thr_nog)).sum())}")

PC.to_csv(out / "scores_calibration.csv", index=False)
PB.to_csv(out / "scores_forward.csv", index=False)

# ---- post-hoc idea: calibrate WITHIN the gate stratum (Mondrian / gate-conditional conformal).
# Escalate if every gate passes AND p exceeds a threshold calibrated on calibration non-conflict alerts that passed the gates.
# Its guarantee is conditional on passing, so it should not depend on how many alerts pass.
print("\nGate-conditional threshold (post-hoc):")
for al in (0.02, 0.05, 0.10):
    cp = PC[(PC.y == 0) & PC.g_all].p.to_numpy()
    t = conformal(cp, al)
    pf = PB[PB.g_all]
    e = (PB.g_all & (PB.p > t)).to_numpy()
    yb = PB.y.to_numpy().astype(bool)
    fp = pf[pf.y == 0]
    print(f"  alpha {al}: thr {t:.3f}; FAR among passers {(fp.p > t).mean():.3f}; overall FAR {e[~yb].mean():.3f}; recall {e[yb].mean():.3f}; "
          f"escalated {int(e.sum())}; precision {yb[e].mean():.3f}")
    for q in sorted(PB.half.unique()):
        m = (PB.half == q).to_numpy()
        print(f"      {q}: FAR {e[m & ~yb].mean():.3f}", end="")
    print()
