"""Add scale bars and a land-cover legend to the audit-viewer figure (the imagery itself is not changed).

    python scripts/annotate_viewer_figure.py
Needs paper/figures/fig_viewer.png, a screenshot from the audit viewer that is not in this repository.
Scale: the yellow ring has a 1 km radius (215.5 px in panels a-c, 64 px in panel d). Legend colours are the ESA WorldCover class colours.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Rectangle
from PIL import Image

D = Path(__file__).resolve().parents[1] / "paper" / "figures"
plt.rcParams.update({"font.family": "Times New Roman"})
im = Image.open(D / "fig_viewer.png").convert("RGB")
W, H = im.size
EXTRA, DPI = 66, 100
fig = plt.figure(figsize=(W / DPI, (H + EXTRA) / DPI), dpi=DPI)
ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
ax.imshow(im, extent=(0, W, H, 0), interpolation="none")
ax.set_xlim(0, W); ax.set_ylim(H + EXTRA, 0)
PT = 22   # about 7.5 pt once printed at a full column
halo = [pe.withStroke(linewidth=5, foreground="black")]
for x_right, y_bottom, px, label in ((527, 561, 215.5 / 2, "500 m"), (1055, 561, 215.5 / 2, "500 m"), (1055, 1123, 64 * 2, "2 km")):
    x0, y = x_right - 18 - px, y_bottom - 18
    ax.plot([x0, x0 + px], [y, y], color="white", lw=5, solid_capstyle="butt", path_effects=halo)
    ax.text(x0 + px / 2, y - 10, label, color="white", fontsize=PT, ha="center", va="bottom", path_effects=halo)
x = 14
for name, col in (("tree cover", "#006400"), ("grassland", "#ffff4c"), ("cropland", "#f096ff"), ("water", "#0064c8")):
    ax.add_patch(Rectangle((x, H + 16), 34, 34, fc=col, ec="black", lw=1))
    ax.text(x + 42, H + 33, name, fontsize=PT, va="center")
    x += 215 if name != "water" else 0
ax.text(W - 8, H + 33, "(c)", fontsize=PT, va="center", ha="right", style="italic")
fig.savefig(D / "fig_viewer_annotated.png", dpi=DPI)
print("written", D / "fig_viewer_annotated.png")
