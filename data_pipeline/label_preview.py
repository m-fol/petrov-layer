"""Step 2b - LABEL FIRST. See class counts before spending hours on Earth Engine.

    python data_pipeline/label_preview.py --candidates data/candidates.csv --acled data/acled_ukraine.csv

Needs only FIRMS candidates and ACLED, no Earth Engine. It prints how many alerts fall into each
class for several radius/time settings, and by month, then writes
data/candidates_labelled.csv (labelled alerts only, default settings).

WHY THIS MATTERS
  * The environmental-fire class requires NO conflict event within --r-clear km and +/- --dt-clear days.
    In an active war zone that can leave very few environmental alerts, and the ones that remain
    come from quiet places and quiet periods, so the classes can differ in geography and season
    rather than in the sensors. Check this before you freeze the study area.
  * Exporting features only for labelled alerts cuts the Earth Engine workload, often by half or more.
    Unlabelled alerts are never used for training or scoring.

Then run the Earth Engine export on the labelled file:
    python data_pipeline/gee_features.py alerts --project P --candidates data/candidates_labelled.csv
and pass the same file to assemble.py with --candidates data/candidates_labelled.csv.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from labels import load_acled, weak_labels  # noqa: E402

NAMES = {0: "static_or_artefact", 1: "environmental_fire", 2: "conflict_related", -1: "unlabelled"}

ap = argparse.ArgumentParser()
ap.add_argument("--candidates", default="data/candidates.csv")
ap.add_argument("--acled", required=True)
ap.add_argument("--out", default="data/candidates_labelled.csv")
ap.add_argument("--conflict-prec", type=int, default=1, help="max location-precision code for conflict POSITIVES (1 = specific place); the clear-window exclusion always uses precision <= 2")
ap.add_argument("--r-conflict", type=float, default=5.0)
ap.add_argument("--dt-conflict", type=int, default=1)
ap.add_argument("--r-clear", type=float, default=25.0)
ap.add_argument("--dt-clear", type=int, default=3)
a = ap.parse_args()

cand = pd.read_csv(a.candidates)
ac = load_acled(a.acled)
print(f"{len(cand)} candidates, {len(ac)} usable conflict events (precision <= 2; positives use precision <= {a.conflict_prec}) "
      f"(Explosions/Remote violence or Battles, geo_precision <= 2)\n")

settings = [(a.r_conflict, a.dt_conflict, a.r_clear, a.dt_clear), (10.0, 1, 25.0, 3), (5.0, 1, 10.0, 1), (5.0, 3, 25.0, 3)]
rows = []
for rc, dc, rl, dl in dict.fromkeys(settings):
    lab, _ = weak_labels(cand, ac, rc, dc, rl, dl, a.conflict_prec)
    vc = pd.Series(lab).map(NAMES).value_counts()
    rows.append({"r_conflict_km": rc, "dt_conflict_d": dc, "r_clear_km": rl, "dt_clear_d": dl,
                 **{n: int(vc.get(n, 0)) for n in NAMES.values()}})
print(pd.DataFrame(rows).to_string(index=False))

lab, rule = weak_labels(cand, ac, a.r_conflict, a.dt_conflict, a.r_clear, a.dt_clear, a.conflict_prec)
cand["label"], cand["label_rule"] = lab, rule
cand["month"] = cand["date"].str[:7]
print("\nLabelled alerts by month (default settings):")
print(cand[cand.label >= 0].assign(cls=lambda d: d.label.map(NAMES)).pivot_table(
    index="month", columns="cls", values="alert_id", aggfunc="count", fill_value=0).to_string())

n_env, n_con = int((lab == 1).sum()), int((lab == 2).sum())
if n_env < 500 or n_con < 500:
    print(f"\nWARNING: environmental_fire={n_env}, conflict_related={n_con}. Under about 500 in either class the "
          f"test split will be too small. Try a larger box, a longer period, or smaller --r-clear / --dt-clear "
          f"(and say so in the paper).")

keep = cand[cand.label >= 0].drop(columns=["month"])
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
keep.to_csv(a.out, index=False)
print(f"\nwrote {a.out}: {len(keep)} labelled of {len(cand)} candidates "
      f"({len(keep) / max(len(cand), 1):.0%}); export Earth Engine features for these only.")
