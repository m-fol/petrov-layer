"""Summarise the label-noise runs (runs/noise/*) next to the clean cross-validation (runs/cv).

    python scripts/summarise_noise.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
runs = [("clean", "-", 0.0, ROOT / "runs" / "cv")]
for p in sorted((ROOT / "runs" / "noise").iterdir()):
    if p.is_dir() and (p / "cv_results.csv").exists():
        model, rate, where = p.name.split("_")
        runs.append((model, where, float(rate), p))
rows = []
for model, where, rate, p in runs:
    r = pd.read_csv(p / "cv_results.csv")
    r5 = r[r.alpha == 0.05].set_index("method")
    a = pd.read_csv(p / "attack_results.csv")
    a5 = a[a.alpha == 0.05].pivot(index="attack", columns="method", values="far_under_attack")
    row = {"noise": model, "where": where, "rate": rate,
           "AUROC petrov": r5.loc["petrov_layer", "auroc"], "AUROC thermal": r5.loc["thermal_only_lr", "auroc"],
           "AUROC gbt": r5.loc["gbt_all", "auroc"],
           "FAR petrov": r5.loc["petrov_layer", "far"], "FAR thermal": r5.loc["thermal_only_lr", "far"],
           "recall petrov": r5.loc["petrov_layer", "recall"], "recall thermal": r5.loc["thermal_only_lr", "recall"],
           "prec petrov": r5.loc["petrov_layer", "precision"],
           "adapt: petrov": a5.loc["adaptive_T", "petrov_layer"], "adapt: no gates": a5.loc["adaptive_T", "petrov_no_gates"],
           "adapt: corr only": a5.loc["adaptive_T", "petrov_corr_only"], "adapt: dep only": a5.loc["adaptive_T", "petrov_dep_only"],
           "adapt: thermal": a5.loc["adaptive_T", "thermal_only_lr"], "adapt: gbt": a5.loc["adaptive_T", "gbt_all"]}
    rows.append(row)
res = pd.DataFrame(rows)
res.to_csv(ROOT / "runs" / "noise" / "noise_summary.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print(res.round(3).to_string(index=False))
