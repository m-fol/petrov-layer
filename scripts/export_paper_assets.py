"""Copy figures and write LaTeX tables from a run into paper/.

    python scripts/export_paper_assets.py --run runs/synthetic --tag syn
    python scripts/export_paper_assets.py --run runs/real_v1  --tag real

Writes paper/figures/<tag>_*.pdf and paper/tables/<tag>_clean.tex, <tag>_faults.tex.
Re-run after every experiment so the paper never contains a hand-copied number.
"""
import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    "petrov_layer": "Petrov Layer (full)",
    "ablation_no_dependence_check": "\\quad -- single-source check",
    "ablation_no_rules": "\\quad -- all checks",
    "ablation_no_moddrop": "\\quad -- modality dropout",
    "gbt_all": "Gradient boosting",
    "naive_fusion_lr": "Naive fusion (LR)",
    "thermal_only_lr": "Thermal only (LR)",
    "context_only_lr": "Context only (LR)",
}
SHORT = {"petrov_layer": "Petrov", "ablation_no_dependence_check": "$-$dep.", "ablation_no_rules": "$-$checks",
         "ablation_no_moddrop": "$-$moddrop", "gbt_all": "GBT", "naive_fusion_lr": "Naive LR",
         "thermal_only_lr": "Thermal"}
FAULTS = {"clean": "Clean", "drop_optical": "No optical", "drop_radar": "No radar",
          "cloud_outage": "Cloud outage", "stale_radar": "Stale radar", "sensor_noise": "Sensor noise",
          "spoof_thermal": "Spoof thermal", "spoof_thermal_optical": "Spoof th.+opt."}

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--tag", required=True)
a = ap.parse_args()
run = Path(a.run)
fig_out, tab_out = ROOT / "paper" / "figures", ROOT / "paper" / "tables"
fig_out.mkdir(parents=True, exist_ok=True)
tab_out.mkdir(parents=True, exist_ok=True)
for p in (run / "figures").glob("*.pdf"):
    shutil.copy(p, fig_out / f"{a.tag}_{p.name}")

ft = pd.read_csv(run / "table_faults.csv")
methods = [m for m in NAMES if m in set(ft.method)]

c = ft[ft.fault == "clean"].set_index("method").loc[methods]
lines = ["\\begin{tabular}{lcccccc}", "\\toprule",
         "Method & F1$_\\mathrm{macro}$ & ECE$\\downarrow$ & Brier$\\downarrow$ & AUROC$_\\mathrm{c}$ "
         "& FAR$_\\mathrm{esc}\\downarrow$ & Rec$_\\mathrm{esc}$ \\\\", "\\midrule"]
for m, r in c.iterrows():
    lines.append(f"{NAMES[m]} & {r.macro_f1:.3f} & {r.ece:.3f} & {r.brier:.3f} & {r.auroc_conflict:.3f} "
                 f"& {r.escalation_false_alarm_rate:.3f} & {r.escalation_recall:.3f} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
(tab_out / f"{a.tag}_clean.tex").write_text("\n".join(lines))

show = ["petrov_layer", "ablation_no_dependence_check", "ablation_no_rules", "gbt_all", "thermal_only_lr"]
show = [m for m in show if m in methods]
piv = ft.pivot(index="fault", columns="method", values="escalation_false_alarm_rate").loc[list(FAULTS)]
lines = ["\\begin{tabular}{l" + "c" * len(show) + "}", "\\toprule",
         "Fault & " + " & ".join(SHORT[m] for m in show) + " \\\\", "\\midrule"]
for f, row in piv.iterrows():
    best = row[show].min()
    cells = [(f"\\textbf{{{row[m]:.3f}}}" if row[m] == best else f"{row[m]:.3f}") for m in show]
    lines.append(f"{FAULTS[f]} & " + " & ".join(cells) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
(tab_out / f"{a.tag}_faults.tex").write_text("\n".join(lines))

met = json.load(open(run / "metrics.json"))
print(f"wrote tables + {len(list((run / 'figures').glob('*.pdf')))} figures for tag '{a.tag}'")
print("provenance:", {k: (v[:12] + '...' if isinstance(v, str) and len(v) > 40 else v)
                      for k, v in met["provenance"].items()})
