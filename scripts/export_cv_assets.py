"""Write paper tables and the adversary figure from a runs/cv directory.

    python scripts/export_cv_assets.py --run runs/cv

Writes paper/tables/cv_clean.tex, cv_faults.tex, cv_attack.tex and paper/figures/cv_attack.pdf.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--alpha", type=float, default=0.05)
a = ap.parse_args()
run, AL = Path(a.run), a.alpha
tab, fig = ROOT / "paper" / "tables", ROOT / "paper" / "figures"
tab.mkdir(parents=True, exist_ok=True)
fig.mkdir(parents=True, exist_ok=True)

NAMES = {"petrov_layer": "\\quad + all gates (gated)", "petrov_no_gates": "Petrov Layer",
         "petrov_corr_only": "\\quad + corroboration gate only", "petrov_dep_only": "\\quad + dependence gate only",
         "petrov_obs_only": "\\quad + observability gate only", "thermal_only_lr": "Thermal only (LR)",
         "naive_fusion_lr": "Naive fusion (LR)", "gbt_all": "Gradient boosting", "context_only_lr": "Context only (LR)"}
res = pd.read_csv(run / "cv_results.csv")
atk = pd.read_csv(run / "attack_results.csv")
flt = pd.read_csv(run / "fault_results.csv")

# ---- clean table
rows = ["\\begin{tabular}{lccccc}", "\\toprule",
        "Method & AUROC (95\\% CI) & FAR & Rec@2\\% & Rec@5\\% (95\\% CI) & Rec@10\\% \\\\", "\\midrule"]
for m in ["petrov_no_gates", "petrov_layer", "thermal_only_lr", "naive_fusion_lr", "gbt_all", "context_only_lr"]:
    r = {al: res[(res.method == m) & (res.alpha == al)].iloc[0] for al in (0.02, 0.05, 0.10)}
    r5 = r[0.05]
    rows.append(f"{NAMES[m]} & {r5.auroc:.2f} ({r5.auroc_lo:.2f}--{r5.auroc_hi:.2f}) & {r5.far:.3f} & {r[0.02].recall:.2f} "
                f"& {r5.recall:.2f} ({r5.recall_lo:.2f}--{r5.recall_hi:.2f}) & {r[0.10].recall:.2f} \\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
(tab / "cv_clean.tex").write_text("\n".join(rows))

# ---- attack table (FAR at alpha)
ATT = {"random_T": "Random thermal spoof", "adaptive_T": "Adaptive, thermal", "adaptive_TO": "Adaptive, thermal+optical",
       "adaptive_TOR": "Adaptive, thermal+optical+radar"}
COLS = ["petrov_no_gates", "petrov_layer", "petrov_corr_only", "petrov_dep_only", "thermal_only_lr", "naive_fusion_lr",
        "gbt_all", "context_only_lr"]
SH = {"petrov_layer": "+ all gates", "petrov_no_gates": "Petrov", "petrov_corr_only": "+ corr.", "petrov_dep_only": "+ dep.",
      "thermal_only_lr": "Thermal", "naive_fusion_lr": "Naive", "gbt_all": "GBT", "context_only_lr": "Context"}
clean = {m: res[(res.method == m) & (res.alpha == AL)].iloc[0].far for m in COLS}
A = atk[atk.alpha == AL].pivot(index="attack", columns="method", values="far_under_attack")
rows = ["\\begin{tabular}{l" + "c" * len(COLS) + "}", "\\toprule", "Scenario & " + " & ".join(SH[m] for m in COLS) + " \\\\", "\\midrule"]
vals = {"No attack": clean, **{ATT[k]: {m: A.loc[k, m] for m in COLS} for k in ATT}}
for name, v in vals.items():
    best = min(v.values())
    rows.append(name + " & " + " & ".join((f"\\textbf{{{v[m]:.3f}}}" if v[m] == best else f"{v[m]:.3f}") for m in COLS) + " \\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
(tab / "cv_attack.tex").write_text("\n".join(rows))

# ---- fault table: FAR (recall) at alpha
FL = {"drop_optical": "No optical", "drop_radar": "No radar", "drop_atmos": "No atmosphere", "cloud_outage": "Cloud outage",
      "stale_radar": "Stale radar", "sensor_noise": "Sensor noise"}
FC = ["petrov_no_gates", "petrov_layer", "thermal_only_lr", "naive_fusion_lr", "gbt_all"]
F = flt[flt.alpha == AL].set_index(["fault", "method"])
rows = ["\\begin{tabular}{l" + "c" * len(FC) + "}", "\\toprule", "Fault & " + " & ".join(SH[m] for m in FC) + " \\\\", "\\midrule"]
c = {m: res[(res.method == m) & (res.alpha == AL)].iloc[0] for m in FC}
rows.append("None & " + " & ".join(f"{c[m].far:.3f} ({c[m].recall:.2f})" for m in FC) + " \\\\")
for k, nm in FL.items():
    rows.append(nm + " & " + " & ".join(f"{F.loc[(k, m), 'far']:.3f} ({F.loc[(k, m), 'recall']:.2f})" for m in FC) + " \\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
(tab / "cv_faults.tex").write_text("\n".join(rows))

# ---- figure: FAR under attack
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight"})
PM = ["petrov_layer", "petrov_no_gates", "petrov_dep_only", "thermal_only_lr", "gbt_all", "context_only_lr"]
COL = {"petrov_layer": "#2a78d6", "petrov_no_gates": "#8fb4e8", "petrov_dep_only": "#1d4f91", "thermal_only_lr": "#1baf7a",
       "gbt_all": "#eb6834", "context_only_lr": "#8a8a85"}
LBL = {"petrov_layer": "Petrov + all gates", "petrov_no_gates": "Petrov", "petrov_dep_only": "Petrov + dependence gate",
       "thermal_only_lr": "Thermal-only LR", "gbt_all": "Gradient boosting", "context_only_lr": "Context-only LR"}
scen = ["No attack"] + [ATT[k] for k in ATT]
x = np.arange(len(scen))
w = 0.8 / len(PM)
f, ax = plt.subplots(figsize=(7.0, 2.6))
for i, m in enumerate(PM):
    ax.bar(x + (i - (len(PM) - 1) / 2) * w, [vals[s][m] for s in scen], w, color=COL[m], label=LBL[m])
ax.axhline(AL, color=INK, lw=0.8, ls="--")
ax.text(len(scen) - 0.45, AL + 0.015, f"target {AL:.0%}", ha="right", fontsize=7, color=INK)
ax.set_xticks(x)
ax.set_xticklabels([s.replace(", ", ",\n", 1) if "Adaptive" in s else s for s in scen])
ax.set_ylabel("Escalation false-alarm rate")
ax.set_ylim(0, 1)
ax.legend(ncol=3, loc="upper left", frameon=False)
f.savefig(fig / "cv_attack.pdf")
f.savefig(run / "cv_attack.png", dpi=200)
print("wrote tables and", fig / "cv_attack.pdf")

# ---- transfer table (optional)
tr = run.parent / "transfer_south" / "transfer_results.csv"
if tr.exists():
    T = pd.read_csv(tr)
    T = T[T.alpha == AL].set_index("method")
    TM = ["petrov_no_gates", "petrov_layer", "thermal_only_lr", "naive_fusion_lr", "gbt_all", "context_only_lr"]
    rows = [r"\begin{tabular}{lccccc}", r"\toprule",
            r"Method & AUROC south (95\% CI) & AUROC main & FAR south & Rec south (95\% CI) & Rec main \\", r"\midrule"]
    for m in TM:
        r = T.loc[m]
        rows.append(f"{NAMES[m]} & {r.auroc:.2f} ({r.auroc_lo:.2f}--{r.auroc_hi:.2f}) & {r.ref_auroc:.2f} & {r.far:.3f} "
                    f"& {r.recall:.2f} ({r.recall_lo:.2f}--{r.recall_hi:.2f}) & {r.ref_recall:.2f} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (tab / "transfer.tex").write_text("\n".join(rows))
    print("wrote transfer table")
