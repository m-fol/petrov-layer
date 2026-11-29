"""Paper figures from a run directory (+ optional observability table).

    python scripts/make_figures.py --run runs/synthetic --obs data/synthetic_cell_month_obs.csv

Writes PDF (for LaTeX) and PNG (for checking) into <run>/figures/.
IEEE single column is ~3.5 in wide; figures are sized for that.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from petrov.audit import capacity_table, summarise  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--obs", default=None)
a = ap.parse_args()
run = Path(a.run)
fig_dir = run / "figures"
fig_dir.mkdir(exist_ok=True)

# Validated categorical order (blue, orange, aqua, yellow); markers + dashes as secondary encoding.
STYLE = {
    "petrov_layer":      dict(color="#2a78d6", marker="o", ls="-",  label="Petrov Layer (full)"),
    "gbt_all":           dict(color="#eb6834", marker="s", ls="--", label="Gradient boosting"),
    "thermal_only_lr":   dict(color="#1baf7a", marker="^", ls=":",  label="Thermal-only"),
    "ablation_no_rules": dict(color="#eda100", marker="D", ls="-.", label="Fusion, no checks"),
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.5, "lines.markersize": 4, "pdf.fonttype": 42, "savefig.bbox": "tight",
})


def save(fig, name):
    fig.savefig(fig_dir / f"{name}.pdf")
    fig.savefig(fig_dir / f"{name}.png", dpi=200)
    plt.close(fig)
    print("  wrote", fig_dir / f"{name}.pdf")


# 1. Operating curves: escalation false-alarm rate vs recall, clean and spoofed
oc = pd.read_csv(run / "operating_curves.csv")
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
for ax, fault, title in zip(axes, ["clean", "spoof_thermal"], ["(a) Clean test data", "(b) Spoofed thermal product"]):
    for m, s in STYLE.items():
        d = oc[(oc.fault == fault) & (oc.method == m)].sort_values("escalation_false_alarm_rate")
        if len(d):
            ax.plot(d.escalation_false_alarm_rate.clip(lower=0.003), d.escalation_recall, **s)
    ax.set_xscale("log")
    ax.set_xlim(0.003, 1)
    ax.set_title(title, loc="left")
    ax.set_xlabel("Escalation false-alarm rate (log)")
axes[0].set_ylabel("Escalation recall")
axes[0].legend(loc="lower right", frameon=False)
save(fig, "fig_operating_curves")

# 2. Escalation false-alarm rate per fault
ft = pd.read_csv(run / "table_faults.csv")
faults = ["clean", "drop_optical", "drop_radar", "cloud_outage", "stale_radar",
          "sensor_noise", "spoof_thermal", "spoof_thermal_optical"]
labels = ["clean", "no optical", "no radar", "cloud outage", "stale radar",
          "sensor noise", "spoof thermal", "spoof thermal\n+optical"]
fig, ax = plt.subplots(figsize=(7.0, 2.4))
methods = list(STYLE)
wbar = 0.8 / len(methods)
x = np.arange(len(faults))
for k, m in enumerate(methods):
    v = [ft[(ft.fault == f) & (ft.method == m)].escalation_false_alarm_rate.values[0] for f in faults]
    ax.bar(x + (k - (len(methods) - 1) / 2) * wbar, v, wbar * 0.9, color=STYLE[m]["color"],
           label=STYLE[m]["label"], edgecolor="white", linewidth=0.5,
           hatch=[None, "///", "...", "xxx"][k])
ax.set_xticks(x, labels)
ax.set_ylabel("Escalation false-alarm rate")
ax.set_yscale("symlog", linthresh=0.05)
ax.set_ylim(0, 1)
ax.legend(ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.18))
ax.grid(axis="x", visible=False)
save(fig, "fig_faults")

# 3. Reliability diagram
rel = json.load(open(run / "metrics.json"))["reliability"]
fig, ax = plt.subplots(figsize=(3.4, 2.8))
ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls="--", label="perfect calibration")
for m in ["petrov_layer", "gbt_all", "thermal_only_lr"]:
    b = np.array(rel[m])
    s = {k: v for k, v in STYLE[m].items()}
    ax.plot(b[:, 0], b[:, 1], **s)
ax.set_xlabel("Predicted confidence")
ax.set_ylabel("Observed accuracy")
ax.set_xlim(0.3, 1)
ax.set_ylim(0.3, 1)
ax.legend(frameon=False, loc="upper left")
save(fig, "fig_reliability")

# 4. Modality attention by class
att = pd.read_csv(run / "attention_by_class.csv", index_col=0)
fig, ax = plt.subplots(figsize=(3.4, 1.6))
im = ax.imshow(att.values, cmap="Blues", vmin=0, vmax=att.values.max(), aspect="auto")
ax.set_xticks(range(att.shape[1]), att.columns, rotation=30, ha="right")
ax.set_yticks(range(att.shape[0]), [c.replace("_", " ") for c in att.index])
ax.grid(False)
for i in range(att.shape[0]):
    for j in range(att.shape[1]):
        v = att.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                color="white" if v > 0.6 * att.values.max() else INK)
fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).set_label("mean attention")
save(fig, "fig_attention")

# 5. Risk-coverage
rc = pd.read_csv(run / "risk_coverage.csv")
fig, ax = plt.subplots(figsize=(3.4, 2.2))
ax.plot(rc.coverage, rc.accuracy, color=STYLE["petrov_layer"]["color"])
ax.set_xlabel("Coverage (fraction of alerts answered, least uncertain first)")
ax.set_ylabel("Accuracy")
save(fig, "fig_risk_coverage")

# 6. Observability audit
if a.obs:
    cap = capacity_table(pd.read_csv(a.obs))
    summ = summarise(cap)
    json.dump(summ, open(run / "observability_summary.json", "w"), indent=1)
    print("  observability:", summ)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1, 1.3]},
                             layout="constrained")
    per_cell = cap.groupby(["lat", "lon"])["capacity"].mean().unstack()
    sc = axes[0].pcolormesh(per_cell.columns, per_cell.index, per_cell.values, cmap="Blues",
                            shading="nearest")
    axes[0].set_title("(a) Mean corroboration capacity", loc="left")
    axes[0].set_xlabel("lon")
    axes[0].set_ylabel("lat")
    axes[0].set_aspect("equal")
    axes[0].grid(False)
    fig.colorbar(sc, ax=axes[0], shrink=0.9).set_label("expected sensors (0-4)")
    bm = cap.groupby("month")["capacity"].apply(lambda c: (c < 2).mean())
    axes[1].plot(range(len(bm)), bm.values, color=STYLE["petrov_layer"]["color"], marker="o")
    step = max(1, len(bm) // 8)
    axes[1].set_xticks(range(0, len(bm), step), bm.index[::step], rotation=30, ha="right")
    axes[1].set_ylabel("Share of area with < 2 sensors")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("(b) Area where corroboration was unlikely", loc="left")
    save(fig, "fig_observability")
