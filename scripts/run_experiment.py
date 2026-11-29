"""Train the Petrov Layer + baselines, evaluate under every fault, write everything the paper needs.

Usage:
    python scripts/run_experiment.py --data data/synthetic_alerts.csv --out runs/synthetic
    python scripts/run_experiment.py --data data/real_alerts.csv --out runs/real_v1 --ablations
    # re-evaluate with new decision thresholds, no retraining:
    python scripts/run_experiment.py --data data/synthetic_alerts.csv --out runs/synthetic --load runs/synthetic/model.pt

Outputs in --out:
    metrics.json             all numbers (clean + per fault, every method)
    table_clean.csv          probabilistic + escalation metrics on clean test data
    table_faults.csv         the same for every injected fault
    operating_curves.csv     escalation false-alarm rate vs recall, sweeping the escalation threshold
    risk_coverage.csv        selective-prediction curve for the proposed layer
    reliability.json         reliability-diagram bins per method (inside metrics.json)
    attention_by_class.csv   mean modality attention per class
    evidence_records.jsonl   sample of evidence records (clean, spoofed, cloud outage)
    model.pt, standardizer.json, config_used.json, split.csv
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from petrov import evidence as ev  # noqa: E402
from petrov.baselines import BASELINES  # noqa: E402
from petrov.calibration import fit_temperature, prob_metrics, reliability_curve  # noqa: E402
from petrov.data import (Standardizer, block_split, class_weights, load_table,  # noqa: E402
                         to_tensors)
from petrov.faults import FAULTS  # noqa: E402
from petrov.model import Ensemble, EvidenceFusionNet, train_member  # noqa: E402
from petrov.rules import ESCALATE, confounders, corroboration, decide, observability_score  # noqa: E402
from petrov.schema import CLASSES, CONFLICT, MODALITIES, THERMAL_SHAPE, enable_thermal_shape  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "default.json"))
ap.add_argument("--out", required=True)
ap.add_argument("--load", default=None, help="reuse a trained model.pt instead of training")
ap.add_argument("--ablations", action="store_true", help="also train an ensemble without modality dropout")
ap.add_argument("--n-records", type=int, default=60)
ap.add_argument("--quiet", action="store_true")
ap.add_argument("--eval-split", choices=["test", "val"], default="test",
                help="evaluate on 'val' while tuning thresholds; switch to 'test' once, at the end")
a = ap.parse_args()

cfg = json.load(open(a.config))
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
t0 = time.time()
log = (lambda *x: None) if a.quiet else print

# ---------------------------------------------------------------- data
_tbl = load_table(a.data)
if set(THERMAL_SHAPE) <= set(_tbl.columns):
    enable_thermal_shape()
    print("thermal-shape features enabled:", THERMAL_SHAPE)
df = block_split(_tbl, seed=cfg["seed"], **cfg["split"]).reset_index(drop=True)
df[["alert_id", "block_id", "split"]].to_csv(out / "split.csv", index=False)
tr, va, te = (df[df.split == s].reset_index(drop=True) for s in ["train", "val", "test"])
print(f"rows: train {len(tr)}  val {len(va)}  test {len(te)}")
if a.eval_split == "val":
    te = va.copy()
    print("EVALUATING ON VALIDATION SPLIT (tuning mode) - not reportable as a test result")
print("test class balance:", te["label"].value_counts().sort_index().to_dict())
std = Standardizer.fit(tr)
import petrov.faults as _faults  # noqa: E402
if set(THERMAL_SHAPE) <= set(tr.columns):      # real-data run: spoof with real conflict thermal signatures
    _faults.SPOOF_REFERENCE = tr[tr["label"] == CONFLICT].reset_index(drop=True)
json.dump({"mean": std.mean, "std": std.std}, open(out / "standardizer.json", "w"), indent=1)


def tens(d):
    return to_tensors(std.transform(d), d)


Xtr, Mtr, Otr, Ytr = tens(tr)
Xva, Mva, Ova, Yva = tens(va)
w = class_weights(tr["label"].to_numpy())


def train_ensemble(train_cfg, tag):
    members = []
    for k in range(cfg["ensemble_size"]):
        print(f"  [{tag}] member {k + 1}/{cfg['ensemble_size']}")
        members.append(train_member(Xtr, Mtr, Otr, Ytr, Xva, Mva, Ova, Yva, train_cfg,
                                    seed=cfg.get("train_seed", cfg["seed"]) * 100 + k, weights=w, log=log))
    ens = Ensemble(members)
    ens.temperature = fit_temperature(ens, Xva, Mva, Ova, Yva.numpy())
    print(f"  [{tag}] temperature = {ens.temperature:.2f}")
    return ens


def load_ensemble(path):
    st = torch.load(path, weights_only=False)
    members = []
    for sd in st["members"]:
        m = EvidenceFusionNet(Otr.shape[1], hidden=cfg["train"]["hidden"], dropout=cfg["train"]["dropout"])
        m.load_state_dict(sd)
        m.eval()
        members.append(m)
    return Ensemble(members, st["temperature"])


if a.load:
    print(f"loading ensemble from {a.load}")
    ens = load_ensemble(a.load)
else:
    print("training Petrov Layer ensemble")
    ens = train_ensemble(cfg["train"], "petrov")
    torch.save(ens.state(), out / "model.pt")
ensembles = {"petrov_layer": ens}
if a.ablations:
    print("training ablation: no modality dropout")
    ensembles["ablation_no_moddrop"] = train_ensemble({**cfg["train"], "modality_dropout": 0.0}, "no-moddrop")

print("training baselines")
baselines = {B.name: B().fit(tr) for B in BASELINES}

provenance = {
    "model_sha256": ev.model_hash(ens),
    "config_sha256": ev.sha256_json(cfg),
    "code_sha256": ev.code_hash(),
    "dataset_sha256": ev.sha256_file(a.data),
    "dataset_path": str(a.data),
    "temperature": ens.temperature,
    "ensemble_size": cfg["ensemble_size"],
}

# ---------------------------------------------------------------- evaluation
R, D = cfg["rules"], cfg["decision"]
rng = np.random.default_rng(cfg["seed"] + 7)
results, fault_rows, records, curve_rows = {"reliability": {}}, [], [], []
y_te = te["label"].to_numpy()
is_con = y_te == CONFLICT
ones, zeros = np.ones(len(y_te)), np.zeros(len(y_te))
SWEEP = np.round(np.linspace(0.30, 0.95, 14), 3)


def esc_stats(status):
    esc = status == ESCALATE
    return {
        "escalation_false_alarm_rate": float(esc[~is_con].mean()),
        "escalation_recall": float(esc[is_con].mean()),
        "escalation_precision": float(is_con[esc].mean()) if esc.any() else float("nan"),
        "abstention_rate": float((status == "INSUFFICIENT_OBSERVABILITY").mean()),
        "n_escalated": int(esc.sum()),
    }


for fname, ffn in FAULTS.items():
    dft = ffn(te, rng)
    corr, conf = corroboration(dft, R), confounders(dft, R)
    osc = observability_score(dft)
    Xt, Mt, Ot, _ = tens(dft)
    res_f, variants = {}, {}
    for name, e in ensembles.items():
        pred = e.predict(Xt, Mt, Ot)
        dep = e.sensor_dependence(Xt, Mt, Ot)
        pm = prob_metrics(pred["probs"], y_te)
        full = lambda pe=None, p=pred, dp=dep: decide(p["probs"], p["epistemic"], corr, conf, osc, D,  # noqa: E731
                                                       dependence=dp, p_escalate=pe)
        status = full()
        res_f[name] = {**pm, **esc_stats(status), "mean_epistemic": float(pred["epistemic"].mean())}
        variants[name] = full
        if name == "petrov_layer":
            no_dep = lambda pe=None, p=pred: decide(p["probs"], p["epistemic"], corr, conf, osc, D,  # noqa: E731
                                                     p_escalate=pe)
            no_rules = lambda pe=None, p=pred: decide(p["probs"], zeros, corr, conf, ones, D,  # noqa: E731
                                                       use_corroboration=False, p_escalate=pe)
            res_f["ablation_no_dependence_check"] = {**pm, **esc_stats(no_dep())}
            res_f["ablation_no_rules"] = {**pm, **esc_stats(no_rules())}
            variants["ablation_no_dependence_check"], variants["ablation_no_rules"] = no_dep, no_rules
            if fname == "clean":
                clean_pred, clean_status = pred, status
                results["reliability"]["petrov_layer"] = reliability_curve(pred["probs"], y_te)
            if fname in ("clean", "spoof_thermal", "cloud_outage"):
                idx = np.argsort(-pred["probs"][:, CONFLICT])[: a.n_records // 3]
                for i in idx:
                    pi = {k: v[i] for k, v in pred.items()}
                    records.append(ev.build_record(dft.iloc[i], pi, corr.iloc[i], conf.iloc[i], osc[i],
                                                   status[i], provenance, fault=fname, dependence=dep[i]))
    for name, b in baselines.items():
        p = b.predict_proba(dft)
        bl = lambda pe=None, p=p: decide(p, zeros, corr, conf, ones, D, use_corroboration=False,  # noqa: E731
                                          p_escalate=pe)
        res_f[name] = {**prob_metrics(p, y_te), **esc_stats(bl())}
        variants[name] = bl
        if fname == "clean":
            results["reliability"][name] = reliability_curve(p, y_te)
    if fname in ("clean", "spoof_thermal", "cloud_outage", "sensor_noise"):
        for name, fn in variants.items():
            for pe in SWEEP:
                curve_rows.append({"fault": fname, "method": name, "p_escalate": pe, **esc_stats(fn(pe))})
    results[fname] = res_f
    for name, r in res_f.items():
        fault_rows.append({"fault": fname, "method": name, **r})
    print(f"  {fname:22s} " + "  ".join(
        f"{n}: FAR={r['escalation_false_alarm_rate']:.3f} rec={r['escalation_recall']:.3f}"
        for n, r in res_f.items() if n in ("petrov_layer", "thermal_only_lr", "gbt_all")))

# ---------------------------------------------------------------- tables
ft = pd.DataFrame(fault_rows)
ft.to_csv(out / "table_faults.csv", index=False)
ft[ft.fault == "clean"].drop(columns="fault").to_csv(out / "table_clean.csv", index=False)
pd.DataFrame(curve_rows).to_csv(out / "operating_curves.csv", index=False)

order = np.argsort(clean_pred["epistemic"])
correct = (clean_pred["probs"].argmax(1) == y_te)[order]
cov = np.arange(1, len(order) + 1) / len(order)
rc = pd.DataFrame({"coverage": cov, "accuracy": np.cumsum(correct) / np.arange(1, len(order) + 1)})
rc.iloc[:: max(1, len(rc) // 200)].to_csv(out / "risk_coverage.csv", index=False)

att = pd.DataFrame(clean_pred["attention"], columns=list(MODALITIES))
att["class"] = [CLASSES[k] for k in y_te]
att.groupby("class").mean().to_csv(out / "attention_by_class.csv")
pd.Series(clean_status).value_counts().rename_axis("status").to_csv(out / "status_counts_clean.csv")
if "label_true" in te:
    results["clean_vs_true_labels"] = prob_metrics(clean_pred["probs"], te["label_true"].to_numpy())

results["provenance"] = provenance
results["n"] = {"train": len(tr), "val": len(va), "test": len(te)}
results["runtime_s"] = round(time.time() - t0, 1)
json.dump(results, open(out / "metrics.json", "w"), indent=1, default=float)
json.dump(cfg, open(out / "config_used.json", "w"), indent=1)
ev.write_jsonl(records, out / "evidence_records.jsonl")
print(f"\ndone in {results['runtime_s']} s -> {out}")
cols = ["method", "macro_f1", "ece", "auroc_conflict", "escalation_false_alarm_rate", "escalation_recall"]
print(ft[ft.fault == "clean"][cols].to_string(index=False))
