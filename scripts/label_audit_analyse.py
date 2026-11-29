"""Label audit, step 3: agreement and label precision from the completed sheets.

    python scripts/label_audit_analyse.py --dir label_audit
Needs sheet_A_annotator{1,2}.csv and sheet_B_annotator{1,2}.csv filled in, and key.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="label_audit")
d = Path(ap.parse_args().dir)


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def kappa(x, y):
    m = x.notna() & y.notna()
    x, y = x[m], y[m]
    cats = sorted(set(x) | set(y))
    po = (x == y).mean()
    pe = sum((x == c).mean() * (y == c).mean() for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else np.nan, int(m.sum())


key = pd.read_csv(d / "key.csv")
A = [pd.read_csv(d / f"sheet_A_annotator{i}.csv").set_index("alert_id").sort_index() for i in (1, 2)]
for i, df in enumerate(A, 1):
    for c in ("fire_or_burn_visible", "likely_cause"):
        df[c] = df[c].astype(str).str.strip().str.lower().replace({"nan": np.nan, "": np.nan})
    df["mil"] = df["likely_cause"].map(lambda v: np.nan if pd.isna(v) else ("military" if v == "military" else ("unclear" if v == "unclear" else "other")))

print("== Stage A (blind to label)")
for c in ("fire_or_burn_visible", "likely_cause", "mil"):
    k, n = kappa(A[0][c], A[1][c])
    print(f"  Cohen kappa {c}: {k:.2f} (n={n}); raw agreement {(A[0][c] == A[1][c])[A[0][c].notna() & A[1][c].notna()].mean():.2f}")
# an alert counts as 'military' if both agree; ties and disagreements counted separately
both = A[0][["mil"]].join(A[1][["mil"]], lsuffix="1", rsuffix="2").join(key.set_index("alert_id"))
both["agree_mil"] = (both.mil1 == "military") & (both.mil2 == "military")
both["any_mil"] = (both.mil1 == "military") | (both.mil2 == "military")
print("  share rated military by both annotators / by at least one, per label class:")
for k, g in both.groupby("label"):
    a1, n1 = int(g.agree_mil.sum()), len(g)
    a2 = int(g.any_mil.sum())
    lo, hi = wilson(a1, n1)
    print(f"    {k}: n={n1}, both {a1/n1:.2f} ({lo:.2f}-{hi:.2f}), either {a2/n1:.2f}")

print("== Stage B (conflict-labelled alerts, UCDP event text shown)")
B = [pd.read_csv(d / f"sheet_B_annotator{i}.csv").set_index("alert_id").sort_index() for i in (1, 2)]
for df in B:
    df["v"] = df["event_could_cause_fire"].astype(str).str.strip().str.lower().replace({"nan": np.nan, "": np.nan})
k, n = kappa(B[0].v, B[1].v)
print(f"  Cohen kappa: {k:.2f} (n={n})")
v = B[0][["v"]].join(B[1][["v"]], lsuffix="1", rsuffix="2")
n = len(v)
yes2, yes1 = int(((v.v1 == "yes") & (v.v2 == "yes")).sum()), int(((v.v1 == "yes") | (v.v2 == "yes")).sum())
no2 = int(((v.v1 == "no") & (v.v2 == "no")).sum())
lo, hi = wilson(yes2, n)
print(f"  label precision (both say a fire is plausible): {yes2}/{n} = {yes2/n:.2f} ({lo:.2f}-{hi:.2f}); at least one: {yes1/n:.2f}; both say no: {no2}/{n}")
print("  Report precision as a range: 'both yes' (lower) to 'at least one yes' (upper).")
