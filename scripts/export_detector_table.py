"""LaTeX table of the companion detector: lean_gbt versus the thermal baseline, from runs/detector_lean and runs/confirm (no hand-typed numbers)."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
res = pd.read_csv(ROOT / "runs/detector_lean/results.csv")
dif = pd.read_csv(ROOT / "runs/detector_lean/paired_differences.csv")
conf = pd.read_csv(ROOT / "runs/confirm/confirmation.csv").iloc[0]
names = {"cv": "Main area, cross-validation", "forward": "Main area, forward 2024--25", "south": "South, trained on main", "luhansk": "Luhansk",
         "south_fwd": "South, forward 2024--25"}


def n(v):
    s = f"{int(v):,}"
    return s.replace(",", "{,}")


def cell(d, lo, hi):
    return f"${d:+.2f}$ (${lo:+.2f}$ to ${hi:+.2f}$)"


rows = []
for k, lab in names.items():
    a = res[(res.setting == k) & (res.model == "lean_gbt")].iloc[0]
    b = res[(res.setting == k) & (res.model == "thermal_only_lr")].iloc[0]
    d = dif[(dif.setting == k) & (dif.model == "lean_gbt")].iloc[0]
    rows.append(r"%s & %s & %.2f & %.2f & %s \\" % (lab, n(a.n_pos), a.auroc, b.auroc, cell(d["diff"], d.lo, d.hi)))
rows.append(r"\midrule")
ex = pd.read_csv(ROOT / "runs/confirm_extra/extra.csv")
for scope, lab in (("test blocks (pre-registered split)", "Fresh areas, test blocks, frozen detector"), ("all fresh blocks", "Fresh areas, all blocks, frozen detector")):
    f = ex[(ex.scope == scope) & ex.model.str.contains("faithful")].iloc[0]
    d = ex[(ex.scope == scope) & ex.model.str.contains("frozen")].iloc[0]
    rows.append(r"%s & %s & %.2f & %.2f & %s \\" % (lab, n(d.n_conflict), d.auroc, f.auroc, cell(f.auroc_gain_of_detector, f.gain_lo, f.gain_hi)))
head = "\\begin{tabular}{lcccc}\n\\toprule\nSetting & Conflict & AUROC detector & AUROC baseline & Difference (95\\% interval) \\\\\n\\midrule\n"
body = head + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
(ROOT / "paper/tables/detector.tex").write_text(body, encoding="utf-8")
print(body)
