"""Nested blocked cross-validation with a conformal escalation threshold and an adaptive adversary.

    python scripts/cv_experiment.py --data data/real_alerts_shape.csv --config configs/real.json --out runs/cv

For each of K outer folds (whole spatial blocks held out):
  * the remaining blocks are split again into inner-train / inner-validation blocks;
  * the Petrov ensemble and every baseline are trained on inner-train only; the temperature and the escalation
    threshold are calibrated on inner-validation only;
  * the escalation threshold is a split-conformal quantile: with s the (gated) conflict score, escalate iff
    s > the ceil((n+1)(1-alpha))-th smallest score among the n NON-conflict inner-validation alerts. Under
    exchangeability, P(false escalation) <= alpha. Rule gates (corroboration, single-source dependence,
    observability, epistemic uncertainty) are folded into the score (gated-off alerts get score -1), so the
    guarantee covers the full procedure. Baselines get the same conformal threshold on p_conflict.
  * the held-out fold is scored once; out-of-fold predictions are pooled over all alerts.
An adaptive white-box adversary then tries to push non-conflict test alerts over each method's threshold by
pasting real conflict signatures for one, two or three sensors, choosing the best of K donors per alert.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from petrov.baselines import BASELINES  # noqa: E402
from petrov.calibration import fit_temperature  # noqa: E402
from petrov.data import Standardizer, class_weights, load_table, to_tensors  # noqa: E402
from petrov.faults import FAULTS  # noqa: E402
from petrov.model import Ensemble, train_member, EvidenceFusionNet  # noqa: E402
from petrov.rules import corroboration, observability_score  # noqa: E402
from petrov.schema import CONFLICT, MODALITIES, enable_thermal_shape  # noqa: E402

enable_thermal_shape()
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--alphas", default="0.02,0.05,0.10")
ap.add_argument("--donors", type=int, default=50, help="candidate signatures per attacked alert (adaptive attacker)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--noise", choices=["none", "fn", "fp"], default="none",
                help="label-noise simulation: fn = this share of conflict-related labels is wrong (should be environmental); "
                     "fp = this share of the OBSERVED conflict class is wrong (really environmental)")
ap.add_argument("--noise-rate", type=float, default=0.0)
ap.add_argument("--noise-where", choices=["train", "both"], default="both",
                help="train: corrupt training/calibration labels only and score on the original labels; both: corrupt everything")
ap.add_argument("--noise-seed", type=int, default=123)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
cfg = json.load(open(a.config))
R, D = cfg["rules"], cfg["decision"]
ALPHAS = [float(x) for x in a.alphas.split(",")]
rng = np.random.default_rng(a.seed)

df = load_table(a.data).reset_index(drop=True)
df["is_con"] = (df["label"] == CONFLICT).astype(int)

SENS = {
    "T": MODALITIES["thermal"],
    "O": ["s2_dnbr", "s2_dndvi", "avail_optical", "s2_cloud_frac", "s2_days_since_clear"],
    "R": ["s1_dvv", "s1_dvh", "avail_radar", "s1_days_since_obs"],
}
ATTACKS = {"random_T": "T", "adaptive_T": "T", "adaptive_TO": "TO", "adaptive_TOR": "TOR"}


def lpt_folds(d, k, seed):
    """Assign whole blocks to k folds so every fold has about the same number of conflict AND non-conflict
    alerts (greedy, largest block first, minimising squared deviation from the per-fold targets)."""
    g = d.groupby("block_id").agg(n=("is_con", "size"), c=("is_con", "sum")).reset_index()
    g["neg"] = g.n - g.c
    g["tie"] = np.random.default_rng(seed).random(len(g))
    g = g.sort_values(["n", "tie"], ascending=False)
    tc, tn = max(g.c.sum() / k, 1.0), max(g.neg.sum() / k, 1.0)
    load = np.zeros((k, 2))
    assign = {}
    for b, c, neg in zip(g.block_id, g.c, g.neg):
        j = int(np.argmin(load[:, 0] / tc + load[:, 1] / tn))      # lightest fold so far (normalised by class totals)
        assign[b] = j
        load[j] += (c, neg)
    return assign


def conformal_threshold(neg_scores, alpha):
    """(1-alpha) split-conformal quantile of non-conflict calibration scores; escalate iff score > threshold."""
    s = np.sort(np.asarray(neg_scores))
    k = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return float("inf") if k > len(s) else float(s[k - 1])


def petrov_scores(ens, std, d):
    """p_conflict, gated score (p_conflict if all gates pass else -1), and the pieces."""
    X, M, O, _ = to_tensors(std.transform(d), d)
    pred = ens.predict(X, M, O)
    dep = ens.sensor_dependence(X, M, O)
    corr = corroboration(d, R)
    osc = observability_score(d)
    p = pred["probs"]
    g_corr = corr["n_corroborating"].to_numpy() >= D["min_corroboration"]
    g_dep = dep.max(1) <= D["max_single_source_dependence"]
    g_obs = (osc >= D["min_observability"]) & (pred["epistemic"] <= D["max_epistemic"])
    gate = g_corr & g_dep & g_obs
    sc = lambda g: np.where(g, p[:, 2], -1.0)  # noqa: E731
    return {"p": p, "epi": pred["epistemic"], "dep": dep.max(1), "ncorr": corr["n_corroborating"].to_numpy(),
            "obs": osc, "gate": gate, "gated": sc(gate),
            "variants": {"petrov_layer": sc(gate), "petrov_no_gates": p[:, 2], "petrov_corr_only": sc(g_corr),
                         "petrov_dep_only": sc(g_dep), "petrov_obs_only": sc(g_obs)}}


def train_ensemble(tr, va, seed):
    std = Standardizer.fit(tr)
    Xtr, Mtr, Otr, Ytr = to_tensors(std.transform(tr), tr)
    Xva, Mva, Ova, Yva = to_tensors(std.transform(va), va)
    w = class_weights(tr["label"].to_numpy())
    ms = [train_member(Xtr, Mtr, Otr, Ytr, Xva, Mva, Ova, Yva, cfg["train"], seed=seed * 100 + k, weights=w,
                       log=lambda *x: None) for k in range(cfg["ensemble_size"])]
    ens = Ensemble(ms)
    ens.temperature = fit_temperature(ens, Xva, Mva, Ova, Yva.numpy())
    return ens, std


def donor_frame(targets, donors, parts, k):
    """For each target alert, k candidate versions with the chosen sensors' features replaced by real conflict donors."""
    rep = targets.loc[targets.index.repeat(k)].reset_index(drop=True)
    pick = donors.iloc[rng.integers(0, len(donors), len(rep))].reset_index(drop=True)
    cols = [c for p in parts for c in SENS[p]]
    rep[cols] = pick[cols].to_numpy()
    return rep


outer = lpt_folds(df, a.folds, a.seed)
df["fold"] = df["block_id"].map(outer)
df["label_true"], df["is_con_true"] = df["label"].copy(), df["is_con"].copy()
if a.noise != "none" and a.noise_rate > 0:
    _r = np.random.default_rng(a.noise_seed)
    _lab = df["label"].to_numpy().copy()
    _con, _env = np.where(_lab == CONFLICT)[0], np.where(_lab == 1)[0]
    if a.noise == "fn":      # a share of true conflict labels is missing (observed as environmental)
        _lab[_r.choice(_con, int(round(a.noise_rate * len(_con))), replace=False)] = 1
    else:                    # the observed conflict class contains `rate` false positives
        _lab[_r.choice(_env, int(round(a.noise_rate / (1 - a.noise_rate) * len(_con))), replace=False)] = CONFLICT
    df["label"] = _lab
    df["is_con"] = (df["label"] == CONFLICT).astype(int)
    print(f"label noise {a.noise} at {a.noise_rate:.0%} ({a.noise_where}): observed conflict labels {int(df.is_con.sum())} "
          f"(true {int(df.is_con_true.sum())}); labels changed {int((df.label != df.label_true).sum())}")
print("outer folds (alerts / conflict):", df.groupby("fold").agg(n=("is_con", "size"), c=("is_con", "sum")).to_dict("index"))

PETROV_V = ["petrov_layer", "petrov_no_gates", "petrov_corr_only", "petrov_dep_only", "petrov_obs_only"]
METHODS = PETROV_V + ["thermal_only_lr", "naive_fusion_lr", "gbt_all", "context_only_lr"]
oof, attack_rows, thr_rows, fault_rows = [], [], [], []
SENSOR_FAULTS = ["drop_optical", "drop_radar", "drop_atmos", "cloud_outage", "stale_radar", "sensor_noise"]
t0 = time.time()
for f in range(a.folds):
    te = df[df.fold == f].reset_index(drop=True)
    trn = df[df.fold != f].reset_index(drop=True)
    if a.noise_where == "train":      # score on the original labels, train and calibrate on the corrupted ones
        te = te.assign(label=te.label_true, is_con=te.is_con_true)
    inner = lpt_folds(trn, a.folds, a.seed + 1 + f)
    trn["inner"] = trn["block_id"].map(inner)
    iv, it = trn[trn.inner == 0].reset_index(drop=True), trn[trn.inner != 0].reset_index(drop=True)
    print(f"[fold {f}] inner-train {len(it)} (conflict {int(it.is_con.sum())}), inner-val {len(iv)} "
          f"(conflict {int(iv.is_con.sum())}), test {len(te)} (conflict {int(te.is_con.sum())})  t={time.time() - t0:.0f}s")
    ens, std = train_ensemble(it, iv, seed=a.seed * 10 + f + 1)
    P_iv, P_te = petrov_scores(ens, std, iv), petrov_scores(ens, std, te)
    base = {B.name: B().fit(it) for B in BASELINES}
    S_iv, S_te = dict(P_iv["variants"]), dict(P_te["variants"])
    for n, b in base.items():
        S_iv[n], S_te[n] = b.predict_proba(iv)[:, 2], b.predict_proba(te)[:, 2]
    neg = iv["is_con"].to_numpy() == 0
    thr = {(m, al): conformal_threshold(S_iv[m][neg], al) for m in METHODS for al in ALPHAS}
    for (m, al), t in thr.items():
        thr_rows.append({"fold": f, "method": m, "alpha": al, "threshold": t})
    rec = pd.DataFrame({"alert_id": te.alert_id, "block_id": te.block_id, "fold": f, "y": te.label, "is_con": te.is_con,
                        "p_art": P_te["p"][:, 0], "p_env": P_te["p"][:, 1], "p_con": P_te["p"][:, 2],
                        "epistemic": P_te["epi"], "dep_max": P_te["dep"], "n_corr": P_te["ncorr"],
                        "obs": P_te["obs"], "gate": P_te["gate"]})
    for m in METHODS:
        rec[f"score_{m}"] = S_te[m]
        for al in ALPHAS:
            rec[f"esc_{m}_{al}"] = S_te[m] > thr[(m, al)]
    oof.append(rec)

    # ---------------- sensor faults at the calibrated thresholds (no recalibration) ----------------
    frng = np.random.default_rng(a.seed + 100 + f)
    for fname in SENSOR_FAULTS:
        tf = FAULTS[fname](te, frng)
        Pf = petrov_scores(ens, std, tf)
        sf = dict(Pf["variants"])
        for n, b in base.items():
            sf[n] = b.predict_proba(tf)[:, 2]
        for m in METHODS:
            for al in ALPHAS:
                e = sf[m] > thr[(m, al)]
                fault_rows.append({"fold": f, "fault": fname, "method": m, "alpha": al,
                                   "n_neg": int((te.is_con == 0).sum()), "k_neg": int(e[(te.is_con == 0).to_numpy()].sum()),
                                   "n_pos": int((te.is_con == 1).sum()), "k_pos": int(e[(te.is_con == 1).to_numpy()].sum())})

    # ---------------- adaptive adversary: attack non-conflict test alerts, white-box per method ----------------
    targets = te[te.is_con == 0].reset_index(drop=True)
    donors = trn[trn.is_con == 1].reset_index(drop=True)
    for atk, parts in ATTACKS.items():
        k = 1 if atk.startswith("random") else a.donors
        cand = donor_frame(targets, donors, parts, k)
        Pc = petrov_scores(ens, std, cand)
        sc = dict(Pc["variants"])
        for n, b in base.items():
            sc[n] = b.predict_proba(cand)[:, 2]
        for m in METHODS:
            best = sc[m].reshape(len(targets), k).max(1)          # attacker keeps the most convincing candidate
            for al in ALPHAS:
                attack_rows.append({"fold": f, "attack": atk, "method": m, "alpha": al,
                                    "n_attacked": len(targets), "n_escalated": int((best > thr[(m, al)]).sum())})
    print(f"[fold {f}] done  t={time.time() - t0:.0f}s")

oof = pd.concat(oof, ignore_index=True)
oof.to_csv(out / "oof_predictions.csv", index=False)
pd.DataFrame(thr_rows).to_csv(out / "thresholds.csv", index=False)
atk = pd.DataFrame(attack_rows)
atk.to_csv(out / "attack_by_fold.csv", index=False)
fl = pd.DataFrame(fault_rows)
fl.to_csv(out / "fault_by_fold.csv", index=False)
fg = fl.groupby(["fault", "method", "alpha"]).agg(n_neg=("n_neg", "sum"), k_neg=("k_neg", "sum"), n_pos=("n_pos", "sum"),
                                                  k_pos=("k_pos", "sum")).reset_index()
fg["far"], fg["recall"] = fg.k_neg / fg.n_neg, fg.k_pos / fg.n_pos
fg.to_csv(out / "fault_results.csv", index=False)

# ---------------- pooled metrics with block-bootstrap intervals ----------------
y = oof.is_con.to_numpy().astype(bool)
blocks = oof.block_id.to_numpy()
ub = np.unique(blocks)
idx_by = {b: np.where(blocks == b)[0] for b in ub}
bs = np.random.default_rng(1)
draws = [np.concatenate([idx_by[b] for b in bs.choice(ub, len(ub))]) for _ in range(a.boot)]


def ci(v):
    v = np.asarray(v)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


rows = []
for m in METHODS:
    s = oof[f"score_{m}"].to_numpy()
    pt_auc = roc_auc_score(y, oof["p_con"] if m == "petrov_layer" else s)
    bt_auc = [roc_auc_score(y[i], (oof["p_con"] if m == "petrov_layer" else oof[f"score_{m}"]).to_numpy()[i]) for i in draws
              if 0 < y[i].sum() < len(i)]
    for al in ALPHAS:
        e = oof[f"esc_{m}_{al}"].to_numpy()
        far, rec_, prec = e[~y].mean(), e[y].mean(), (y[e].mean() if e.any() else np.nan)
        bf = [e[i][~y[i]].mean() for i in draws if 0 < y[i].sum() < len(i)]
        br = [e[i][y[i]].mean() for i in draws if 0 < y[i].sum() < len(i)]
        rows.append({"method": m, "alpha": al, "auroc": pt_auc, "auroc_lo": ci(bt_auc)[0], "auroc_hi": ci(bt_auc)[1],
                     "far": far, "far_lo": ci(bf)[0], "far_hi": ci(bf)[1], "recall": rec_, "recall_lo": ci(br)[0],
                     "recall_hi": ci(br)[1], "precision": prec, "n_escalated": int(e.sum())})
res = pd.DataFrame(rows)
res.to_csv(out / "cv_results.csv", index=False)

# paired AUROC difference: Petrov score vs thermal-only
d_auc = [roc_auc_score(y[i], oof.p_con.to_numpy()[i]) - roc_auc_score(y[i], oof.score_thermal_only_lr.to_numpy()[i])
         for i in draws if 0 < y[i].sum() < len(i)]
json.dump({"auroc_petrov_minus_thermal": float(np.mean(d_auc)), "ci": ci(d_auc), "n_alerts": len(oof),
           "n_conflict": int(y.sum()), "n_blocks": int(len(ub)), "seconds": time.time() - t0},
          open(out / "paired_auroc.json", "w"), indent=1)

ag = atk.groupby(["attack", "method", "alpha"]).agg(n=("n_attacked", "sum"), k=("n_escalated", "sum")).reset_index()
ag["far_under_attack"] = ag.k / ag.n
ag.to_csv(out / "attack_results.csv", index=False)
print(res[res.alpha == 0.05].round(3).to_string(index=False))
print(ag[ag.alpha == 0.05].pivot(index="attack", columns="method", values="far_under_attack").round(3).to_string())
print("done in", round(time.time() - t0), "s")
