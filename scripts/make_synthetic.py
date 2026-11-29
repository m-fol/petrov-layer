"""Generate the synthetic candidate-alert table and the cell-month observability table."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from petrov.synthetic import generate  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=24000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--label-noise", type=float, default=0.06)
ap.add_argument("--out", default="data")
a = ap.parse_args()

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
alerts, obs = generate(n_alerts=a.n, seed=a.seed, label_noise=a.label_noise)
alerts.to_csv(out / "synthetic_alerts.csv", index=False)
obs.to_csv(out / "synthetic_cell_month_obs.csv", index=False)
print(f"alerts: {len(alerts)} rows -> {out / 'synthetic_alerts.csv'}")
print(alerts["label_name"].value_counts().to_string())
print("availability:", {c: round(alerts[c].mean(), 3) for c in alerts if c.startswith("avail_")})
print(f"cell-month obs: {len(obs)} rows -> {out / 'synthetic_cell_month_obs.csv'}")
