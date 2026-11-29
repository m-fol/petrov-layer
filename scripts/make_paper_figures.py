"""Two headline figures for the paper, drawn from saved result files only (no recomputation).

    python scripts/make_paper_figures.py

fig_audit_result.pdf  UCDP-event excess over placebo dates by audit capacity (main period, forward) and by season (main, forward, south)
fig_mechanism.pdf     corroboration pass rate by quarter (forward) and gated vs ungated false-alarm rate
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})
C1, C2, C3 = "#1b4f8a", "#d9731a", "#6a6a6a"  # main, forward, south (markers differ too, so it reads in grayscale)
EN = "–"

# ---------------- Figure 1: dose-response of event detection to audit capacity (three event sources, two periods)
RUNS = {"main": {"UCDP": "runs/audit_events", "VIINA": "runs/viina_audit_main", "ACLED": "runs/acled_audit_main"},
        "fwd": {"UCDP": "runs/audit_events_forward", "VIINA": "runs/viina_audit_forward", "ACLED": "runs/acled_audit_forward"}}
EDGES = [1.9, 2.2, 2.5, 2.8, 3.1]
COL = {"UCDP": "#1b4f8a", "VIINA": "#d9731a", "ACLED": "#1f9e89"}
MK = {"UCDP": "o", "VIINA": "s", "ACLED": "^"}


def curve(path, nboot=600, seed=0, min_n=60):
    g = pd.read_csv(ROOT / path / "events_with_audit.csv")
    ex = (g.det_event.astype(float) - g.det_placebo).to_numpy()
    k = np.digitize(g.capacity.to_numpy(), EDGES)
    nb = len(EDGES) + 1
    ub, inv = np.unique(g.block_id.to_numpy(), return_inverse=True)
    S, N, X = np.zeros((len(ub), nb)), np.zeros((len(ub), nb)), np.zeros((len(ub), nb))
    np.add.at(S, (inv, k), ex)
    np.add.at(N, (inv, k), 1)
    np.add.at(X, (inv, k), g.capacity.to_numpy())
    est = S.sum(0) / np.maximum(N.sum(0), 1)
    xc = X.sum(0) / np.maximum(N.sum(0), 1)
    rng = np.random.default_rng(seed)
    bs = np.array([(S[i].sum(0) / np.maximum(N[i].sum(0), 1)) for i in (rng.integers(0, len(ub), len(ub)) for _ in range(nboot))])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    ok = N.sum(0) >= min_n
    return xc[ok], est[ok] * 100, lo[ok] * 100, hi[ok] * 100


fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.05), sharey=True)
for ax, (key, title) in zip(axes, (("main", "(a) 2022" + EN + "24"), ("fwd", "(b) 2024" + EN + "25, forward"))):
    ax.axvspan(1.45, 2.0, color="#e9e9e9", zorder=0)
    ax.text(1.5, 23.2, "capacity < 2", fontsize=5.6, color="#666666", va="top")
    ax.axhline(0, color="k", lw=0.6, zorder=1)
    ax.grid(axis="y", color="#dddddd", lw=0.4, zorder=0)
    for src, path in RUNS[key].items():
        x, y, lo, hi = curve(path)
        ax.fill_between(x, lo, hi, color=COL[src], alpha=0.16, lw=0, zorder=2)
        ax.plot(x, y, "-", color=COL[src], lw=1.1, zorder=3)
        ax.plot(x, y, MK[src], color=COL[src], ms=2.6, zorder=4, label=src)
    ax.set_xlim(1.45, 3.5)
    ax.set_xticks([1.5, 2.0, 2.5, 3.0])
    ax.set_ylim(-9, 24)
    ax.set_title(title, fontsize=7)
    ax.tick_params(labelsize=6)
axes[0].set_ylabel("excess over placebo dates (points)", fontsize=6.5)
axes[0].legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.80), fontsize=5.8, handletextpad=0.2, borderaxespad=0.0, labelspacing=0.2)
fig.supxlabel("audit capacity of the event's block-month (expected independent sensors)", fontsize=6.5, y=0.0)
fig.tight_layout(pad=0.3, w_pad=0.6)
fig.savefig(OUT / "fig_audit_result.pdf", bbox_inches="tight", pad_inches=0.04)
plt.close(fig)

# ---------------- Figure 2: mechanism
g = pd.read_csv(ROOT / "runs/forward_diag/gate_diagnostic.csv")
cal = g[g["set"] == "calibration fold"].iloc[0]
q = g[g["set"].str.startswith("fwd 20")].copy()
q["lab"] = q["set"].map(lambda v: v.replace("fwd ", "").split("-")[1] + "\n" + v.replace("fwd ", "").split("-")[0])
x = np.arange(len(q))
fig, ax = plt.subplots(2, 1, figsize=(3.45, 2.35), sharex=True, gridspec_kw={"height_ratios": [1, 1], "hspace": 0.12})
a = ax[0]
a.bar(x, q["pass corr"] * 100, color=C2, width=0.62)
a.axhline(cal["pass corr"] * 100, color="k", lw=0.8, ls="--")
a.text(5.0, cal["pass corr"] * 100 + 3, "calibration fold: %.0f%%" % (cal["pass corr"] * 100), ha="center", fontsize=6)
a.set_ylabel("pass corroboration\n(non-conflict, %)")
a.set_ylim(0, 100)
b = ax[1]
b.plot(x, q["FAR layer"] * 100, "s-", color=C2, ms=3, lw=1, label="gated on corroboration (first design)")
b.plot(x, q["FAR no gates"] * 100, "o-", color=C1, ms=3, lw=1, label="conformal threshold on score")
b.axhline(5, color="k", lw=0.8, ls="--")
b.text(len(q) - 0.45, 5.6, "5% target", fontsize=6, ha="right")
b.set_ylabel("false alarms (%)")
b.set_ylim(0, 22)
b.legend(frameon=False, loc="upper left", fontsize=6, handletextpad=0.3, borderaxespad=0.1)
b.set_xticks(x)
b.set_xticklabels(q["lab"], fontsize=6.5)
b.set_xlabel("forward quarter")
fig.align_ylabels(ax)
fig.savefig(OUT / "fig_mechanism.pdf", bbox_inches="tight", pad_inches=0.05)
plt.close(fig)
# ---------------- Figure 3: observability audit, drawn at print size (text was too small when a 7-inch figure was shrunk)
import sys  # noqa: E402
sys.path.insert(0, str(ROOT))
from petrov.audit import capacity_table  # noqa: E402

cap = capacity_table(pd.read_csv(ROOT / "data/real_cell_month_obs.csv"))
per_cell = cap.groupby(["lat", "lon"])["capacity"].mean().unstack()
bm = cap.groupby("month")["capacity"].apply(lambda c: (c < 2).mean())
fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.15), gridspec_kw={"width_ratios": [1.0, 1.15]})
a = axes[0]
sc = a.pcolormesh(per_cell.columns, per_cell.index, per_cell.values, cmap="Blues", shading="nearest")
a.set_aspect("equal")
a.set_xlabel("longitude (°E)")
a.set_ylabel("latitude (°N)")
a.set_title("(a) mean capacity", fontsize=7)
cb = fig.colorbar(sc, ax=a, orientation="horizontal", pad=0.28, fraction=0.06)
cb.set_label("expected independent sensors", fontsize=6)
cb.ax.tick_params(labelsize=6)
a.tick_params(labelsize=6)
b = axes[1]
b.plot(range(len(bm)), bm.values * 100, color=C1, marker="o", ms=2.5, lw=1)
b.axhline(26, color="k", lw=0.6, ls="--")
b.text(len(bm) - 1, 29, "all cell-months: 26%", ha="right", fontsize=6)
step = 4
b.set_xticks(range(0, len(bm), step))
b.set_xticklabels(list(bm.index[::step]), rotation=45, ha="right", fontsize=6)
b.set_ylim(0, 100)
b.tick_params(axis="y", labelsize=6)
b.set_ylabel("area with <2 sensors (%)", fontsize=6.5)
b.set_title("(b) by month", fontsize=7)
fig.tight_layout(pad=0.3, w_pad=1.4)
fig.savefig(OUT / "fig_observability.pdf", bbox_inches="tight", pad_inches=0.04)
plt.close(fig)

# ---------------- Figure 3: the same place in the best- and worst-observed month (capacity raster + UCDP events, detected or not)
import sys  # noqa: E402
sys.path.insert(0, str(ROOT))
from matplotlib.lines import Line2D  # noqa: E402
from petrov.audit import capacity_table  # noqa: E402

cap = capacity_table(pd.read_csv(ROOT / "data/real_cell_month_obs.csv"))
cap["cx"], cap["cy"] = cap.cell_id // 10000, cap.cell_id % 10000
cap["block"] = (cap.cx // 8) * 1000 + (cap.cy // 8)
ev = pd.read_csv(ROOT / "runs/audit_events/events_with_audit.csv")
mo = pd.read_csv(ROOT / "runs/audit_events/monthly.csv")
cand = mo[mo.events >= 90]
best = cand[cand.blind_share == cand.blind_share.min()].sort_values("events").iloc[-1]["month"]     # most events among months with no low-capacity area
worst = cand.sort_values("blind_share").iloc[-1]["month"]                                           # highest low-capacity share (at least 90 events)
LON0, LAT0_, STEP = 35.00003, 47.5, 0.05
NX, NY = int(cap.cx.max()) + 1, int(cap.cy.max()) + 1


def raster(mth):
    c = cap[cap.month == mth]
    bmean = c.groupby("block").capacity.mean()
    Z = np.full((NY, NX), np.nan)
    for bx in range((NX + 7) // 8):
        for by in range((NY + 7) // 8):
            v = bmean.get(bx * 1000 + by)
            if v is not None:
                Z[by * 8:by * 8 + 8, bx * 8:bx * 8 + 8] = v
    Z[c.cy.to_numpy(), c.cx.to_numpy()] = c.capacity.to_numpy()      # real cell values where we have them
    return Z


fig = plt.figure(figsize=(3.45, 3.2))
gs = fig.add_gridspec(3, 2, height_ratios=[3.4, 0.12, 1.1], hspace=0.62, wspace=0.10)
cmap = plt.get_cmap("cividis")
for k, (mth, ttl) in enumerate(((best, "best observed"), (worst, "worst observed"))):
    ax = fig.add_subplot(gs[0, k])
    Z = raster(mth)
    im = ax.imshow(Z, origin="lower", extent=(LON0, LON0 + NX * STEP, LAT0_, LAT0_ + NY * STEP), cmap=cmap, vmin=1.0, vmax=3.9, interpolation="bilinear", aspect=1 / np.cos(np.radians(48.75)))
    e = ev[ev.month == mth]
    hit = e.det_event.astype(bool)
    ax.scatter(e.longitude[~hit], e.latitude[~hit], s=7, marker="x", color="#ff5a3c", linewidths=0.6, zorder=4)
    ax.scatter(e.longitude[hit], e.latitude[hit], s=9, marker="o", facecolor="white", edgecolor="#111111", linewidths=0.4, zorder=5)
    ax.set_xlim(35.0, 38.5)
    ax.set_ylim(47.5, 50.0)
    ax.set_xticks([36, 37, 38])
    ax.set_yticks([48, 49, 50])
    ax.set_xticklabels(["36°E", "37°E", "38°E"], fontsize=5.4)
    ax.set_yticklabels(["48°N", "49°N", "50°N"] if k == 0 else [], fontsize=5.4)
    ax.tick_params(length=2, width=0.4)
    for sp in ax.spines.values():
        sp.set_linewidth(0.5)
    ax.set_title(f"({'ab'[k]}) {pd.Timestamp(mth + '-01'):%b %Y}, {ttl}\n{len(e)} events, {100 * hit.mean():.0f}% detected", fontsize=6.0, pad=2.5, linespacing=1.25)
cax = fig.add_subplot(gs[1, :])
cb = fig.colorbar(im, cax=cax, orientation="horizontal")
cb.ax.tick_params(labelsize=5.4, length=1.5, width=0.4)
cb.set_label("audit capacity (expected independent sensors); darker = fewer", fontsize=5.6, labelpad=1.5)
cb.outline.set_linewidth(0.4)
h = [Line2D([], [], marker="o", ls="", mfc="white", mec="#111111", mew=0.4, ms=3.4, label="event with a VIIRS detection"),
     Line2D([], [], marker="x", ls="", color="#ff5a3c", mew=0.8, ms=3.4, label="event with no detection")]
fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, fontsize=5.6, handletextpad=0.1, columnspacing=1.2, bbox_to_anchor=(0.5, 1.045))
b = fig.add_subplot(gs[2, :])
x = np.arange(len(mo))
b.bar(x, mo.blind_share * 100, color="#b8c4d6", width=0.8)
for lab, mth in (("a", best), ("b", worst)):
    xi = int(np.where(mo.month == mth)[0][0])
    b.bar([xi], [max(float(mo.blind_share[xi]) * 100, 2.5)], color="#14527f", width=0.8)
    b.text(xi, 112, lab, ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#14527f")
b.set_ylabel("area <2 sensors (%)", fontsize=5.6)
b.set_ylim(0, 105)
b.set_yticks([0, 50, 100])
b.set_xticks(range(0, len(mo), 6))
b.set_xticklabels(list(mo.month[::6]), fontsize=5.2)
b.tick_params(axis="y", labelsize=5.4, length=2, width=0.4)
b.tick_params(axis="x", length=2, width=0.4)
b.spines["top"].set_visible(False)
b.spines["right"].set_visible(False)
fig.savefig(OUT / "fig_seasons.pdf", bbox_inches="tight", pad_inches=0.04)
plt.close(fig)

# ---------------- Figure: sensor availability barcode (why capacity collapses in winter) with event detection underneath
cap2 = capacity_table(pd.read_csv(ROOT / "data/real_cell_month_obs.csv"))
mm = cap2.groupby("month")[["p_thermal", "p_optical", "p_radar", "p_atmos", "capacity"]].mean()
mon_u = pd.read_csv(ROOT / "runs/audit_events/monthly.csv").set_index("month").reindex(mm.index)
rows = [("events detected", mon_u.det.to_numpy() * 100, "YlOrBr", (0, 65), "%"),
        ("capacity", mm.capacity.to_numpy(), "cividis", (1.0, 3.9), ""),
        ("VIIRS clear nights", mm.p_thermal.to_numpy(), "GnBu", (0, 1), ""),
        ("Sentinel-2 clear", mm.p_optical.to_numpy(), "GnBu", (0, 1), ""),
        ("Sentinel-5P valid", mm.p_atmos.to_numpy(), "GnBu", (0, 1), ""),
        ("Sentinel-1 radar", mm.p_radar.to_numpy(), "GnBu", (0, 1), "")]
fig, axs = plt.subplots(len(rows), 1, figsize=(3.45, 1.32), sharex=True, gridspec_kw={"hspace": 0.12})
for ax, (nm, v, cm, (lo, hi), unit) in zip(axs, rows):
    ax.imshow(v[None, :], aspect="auto", cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
    ax.set_yticks([])
    ax.set_ylabel(nm, rotation=0, ha="right", va="center", fontsize=5.8, labelpad=3)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(v), 1), minor=True)
    ax.grid(which="minor", axis="x", color="white", lw=0.5)
    ax.tick_params(which="both", length=0)
months = list(mm.index)
for lab, mth in (("a", best), ("b", worst)):
    xi = months.index(mth)
    for ax in axs:
        ax.add_patch(plt.Rectangle((xi - 0.5, -0.5), 1, 1, fill=False, ec="#d62728", lw=0.9, zorder=5, clip_on=False))
    axs[0].text(xi, -0.95, lab, ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#d62728")
axs[-1].set_xticks(range(0, len(months), 6))
axs[-1].set_xticklabels(months[::6], fontsize=5.4)
axs[-1].tick_params(axis="x", length=2, width=0.4)
fig.savefig(OUT / "fig_barcode.pdf", bbox_inches="tight", pad_inches=0.04)
plt.close(fig)

# ---------------- Figure 4: calibration across settings (numbers as in Table V of the paper)
names = ["CV", "South", "Forward", "Luhansk", "S. fwd"]
lay = np.array([3.8, 2.0, 4.5, 2.3, 2.8])
lay_ci = [(0.9, 6.7), None, (3.1, 6.1), (1.6, 3.3), (1.7, 4.2)]
gat = np.array([5.4, 5.6, 11.3, 10.9, 7.9])
gat_ci = [None, None, (9.4, 13.4), (7.4, 17.0), (5.7, 10.2)]
fig, a = plt.subplots(figsize=(3.45, 1.28))
x = np.arange(5)
for off, v, ci, col, mk, lab in ((-0.1, lay, lay_ci, C1, "o", "conformal threshold on score"), (0.1, gat, gat_ci, C2, "s", "gated on corroboration")):
    a.plot(x + off, v, mk, color=col, ms=3.4, label=lab)
    for i, c in enumerate(ci):
        if c:
            a.plot([x[i] + off] * 2, c, "-", color=col, lw=0.9)
a.axhline(5, color="k", lw=0.8, ls="--", label="5% target")
a.set_xticks(x)
a.set_xticklabels(names, fontsize=6.5)
a.set_ylabel("false alarms (%)")
a.set_ylim(0, 19)
a.legend(frameon=False, loc="upper left", fontsize=6, handletextpad=0.2, borderaxespad=0.1)
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "fig_calibration.pdf", bbox_inches="tight", pad_inches=0.04)
plt.close(fig)

# ---------------- Figure 5: human check, from the two answer sheets
A1 = pd.read_csv(ROOT / "label_audit/answers/sheet_A_annotator1.csv").set_index("alert_id").sort_index()
A2 = pd.read_csv(ROOT / "label_audit/answers/sheet_A_annotator2.csv").set_index("alert_id").sort_index()
cats = ["agricultural", "wildfire", "industrial_static", "military", "unclear"]
cols = ["#7a9e3b", "#d9731a", "#6a6a6a", "#b02a2a", "#d0d0d0"]
c3 = lambda v: "military" if v == "military" else ("unclear" if v == "unclear" else "other cause")  # noqa: E731
fig, ax = plt.subplots(1, 2, figsize=(3.45, 1.7), gridspec_kw={"width_ratios": [1.2, 1]})
a = ax[0]
for r, (nm, A) in enumerate((("annotator 1", A1), ("annotator 2", A2))):
    left = 0
    vc = A["likely_cause"].str.strip().str.lower().value_counts()
    for ct, col in zip(cats, cols):
        w = int(vc.get(ct, 0))
        a.barh(1 - r, w, left=left, color=col, edgecolor="white", linewidth=0.4, label=ct.replace("_", " ") if r == 0 else None)
        if w >= 6:
            a.text(left + w / 2, 1 - r, str(w), ha="center", va="center", fontsize=5.5, color="white" if ct not in ("unclear",) else "black")
        left += w
a.set_yticks([1, 0])
a.set_yticklabels(["annotator 1", "annotator 2"], fontsize=6.5)
a.set_title("(a) cause chosen (80 alerts)", fontsize=7)
a.legend(frameon=False, fontsize=5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12), handlelength=0.8, handletextpad=0.3, columnspacing=0.6)
b = ax[1]
lab3 = ["military", "other cause", "unclear"]
M = np.zeros((3, 3), int)
for u, v in zip(A1["likely_cause"].str.lower().map(c3), A2["likely_cause"].str.lower().map(c3)):
    M[lab3.index(u), lab3.index(v)] += 1
b.imshow(M, cmap="Blues", vmin=0, vmax=M.max())
for i in range(3):
    for j in range(3):
        b.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=6.5, color="white" if M[i, j] > M.max() * 0.55 else "black")
b.set_xticks(range(3))
b.set_xticklabels(["mil.", "other", "uncl."], fontsize=5.8, rotation=35, ha="right")
b.set_yticks(range(3))
b.set_yticklabels(["mil.", "other", "uncl."], fontsize=6)
b.set_xlabel("annotator 2", fontsize=6.5)
b.set_ylabel("annotator 1", fontsize=6.5)
b.set_title("(b) agreement ($\kappa$ = 0.13)", fontsize=7)
fig.tight_layout(pad=0.3, w_pad=0.8)
fig.savefig(OUT / "fig_human_check.pdf", bbox_inches="tight", pad_inches=0.04)
plt.close(fig)
print("figures written to", OUT)
