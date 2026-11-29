"""Exploratory checks on the frozen companion detector in the fresh areas (requested after the confirmation result; the pre-registered result stands as reported).
See PREREGISTRATION_detector_confirmation.md, section "Additional exploratory analyses".

    python scripts/confirm_extra.py --areas zap,azov,mykolaiv --out runs/confirm_extra

Questions: (1) Is the +0.28 AUROC an artefact of a weak baseline? A faithful thermal-only baseline (thermal features + cell-level land cover + season, as in the paper) and a same-model-class
baseline (the detector's own gradient boosting without any new feature) are added. (2) Is the gain recurrence? Ablations drop the 365-day recurrence (F5), and all recurrence (F5 + 30-day). (3) Is
the recall result only noisy? Recall at a fixed 5% false-alarm rate (threshold from each model's own negatives) and AUROC on ALL fresh blocks, which need no calibration split.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from petrov.data import load_table  # noqa: E402
from petrov.schema import CONFLICT, MODALITIES, enable_thermal_shape  # noqa: E402

enable_thermal_shape()
ap = argparse.ArgumentParser()
ap.add_argument("--areas", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--cal-share", type=float, default=0.30)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

F1 = [f"nbr{r}_{k}" for r in (5, 10, 25) for k in ("n0", "frp0", "p3")]
F2 = ["bt4_mean", "bt4_max", "bt5_mean", "bt45_delta", "pix_area"]
F3 = ["rec30_days", "rec30_n", "rec30_night"]
F5 = ["rec365_days", "rec365_n", "rec365_months", "rec365_night", "rec_ly_n", "rec_ly_any", "rec365_days_5km"]
F4 = ["wc_built_500", "wc_crop_500", "wc_tree_500", "wc_grass_500", "wc_built_2km", "wc_built_5km"]
CTX = ["cropland_frac_l", "forest_frac_l", "built_frac_l"]
THERMAL = list(MODALITIES["thermal"])
SEASON = ["doy_sin", "doy_cos"]
LEAN = THERMAL + F1 + F2 + F3 + F5 + F4 + SEASON
SPECS = {  # name: (kind, columns)
    "lean_gbt (frozen detector)": ("gbt", LEAN),
    "baseline, pre-registered (LR: thermal + 500 m land cover + season)": ("lr", THERMAL + F4 + SEASON),
    "baseline, faithful thermal-only (LR: thermal + cell land cover + season)": ("lr", THERMAL + CTX + SEASON),
    "same model class, no new feature (GBT: thermal + 500 m land cover + season)": ("gbt", THERMAL + F4 + SEASON),
    "detector without 365-day recurrence": ("gbt", [c for c in LEAN if c not in F5]),
    "detector without any recurrence (365-day and 30-day)": ("gbt", [c for c in LEAN if c not in F5 + F3]),
}
LOGS = set(F1 + ["rec30_n", "rec365_days", "rec365_n", "rec365_days_5km", "rec_ly_n", "pix_area", "viirs_count", "viirs_frp_sum", "viirs_frp_max", "modis_count",
                 "viirs_frp_mean", "viirs_prev3_count", "viirs_run_days"])


def design(df, cols):
    x = df[cols].copy()
    for c in cols:
        if c in LOGS:
            x[c] = np.log1p(x[c].clip(lower=0))
    return x.to_numpy(dtype=float)


def fit(kind, df, cols):
    if kind == "gbt":
        m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=100, early_stopping=True,
                                           validation_fraction=0.15, n_iter_no_change=15, class_weight="balanced", random_state=0)
    else:
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    return m.fit(design(df, cols), df["label"])


def conformal(neg, alpha=0.05):
    s = np.sort(np.asarray(neg))
    k = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return float("inf") if k > len(s) else float(s[k - 1])


def inner_transfer(A):
    g = A.groupby("block_id").agg(n=("is_con", "size"), c=("is_con", "sum")).reset_index()
    g["neg"] = g.n - g.c
    g = g.sort_values("n", ascending=False)
    tc, tn = g.c.sum() / 5, g.neg.sum() / 5
    load_, fold_of = np.zeros((5, 2)), {}
    for b, c, ng in zip(g.block_id, g.c, g.neg):
        j = int(np.argmin(load_[:, 0] / tc + load_[:, 1] / tn))
        fold_of[b] = j
        load_[j] += (c, ng)
    return A["block_id"].map(fold_of)


main = load_table(str(ROOT / "data/real_alerts_shape.csv")).reset_index(drop=True)
for folder in ("plus", "plus2", "plus3"):
    main = main.merge(pd.read_csv(ROOT / "data" / folder / "main.csv"), on="alert_id", how="left")
main = main.merge(pd.read_csv(ROOT / "data/ctx_local/main.csv"), on="alert_id", how="left")
main["is_con"] = (main["label"] == CONFLICT).astype(int)
main["inner"] = inner_transfer(main)
it = main[main.inner != 0].reset_index(drop=True)
models = {n: (fit(k, it, c), k, c) for n, (k, c) in SPECS.items()}
print("trained", len(models), "models on", len(it), "main-area alerts", flush=True)

parts = []
for bi, name in enumerate(a.areas.split(",")):
    bdir = ROOT / "data/confirm" / name
    B = load_table(str(bdir / "alerts.csv")).reset_index(drop=True)
    for n in ("plus1", "plus2", "plus3"):
        B = B.merge(pd.read_csv(bdir / f"{n}.csv"), on="alert_id", how="left")
    B = B.merge(pd.read_csv(ROOT / "data/ctx_local" / f"{name}.csv"), on="alert_id", how="left")
    B["alert_id"] = name + ":" + B["alert_id"].astype(str)
    B["block_id"] = (bi + 1) * 1_000_000 + B["block_id"].astype(int)
    B["box"] = name
    parts.append(B)
A = pd.concat(parts, ignore_index=True)
doy = pd.to_datetime(A["date"]).dt.dayofyear.to_numpy()
A["doy_sin"], A["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
y = (A["label"] == CONFLICT).to_numpy()
blocks = A["block_id"].to_numpy()
S = {n: m.predict_proba(design(A, c))[:, 2] for n, (m, k, c) in models.items()}

# the pre-registered split (identical to confirm_detector.py)
ub = np.sort(np.unique(blocks))
rng = np.random.default_rng(a.seed)
cal_blocks = set(rng.choice(ub, max(int(round(a.cal_share * len(ub))), 2), replace=False).tolist())
cal = np.isin(blocks, list(cal_blocks))
te = ~cal
names = list(SPECS)
LEANN = names[0]


def recall_at_fpr(s, yy, fpr=0.05):
    t = np.quantile(s[~yy], 1 - fpr)
    return (s[yy] > t).mean()


def boot_draws(mask, n):
    bb = blocks[mask]
    u = np.unique(bb)
    idx = {b: np.flatnonzero(bb == b) for b in u}
    rng2 = np.random.default_rng(1)
    d = [np.concatenate([idx[b] for b in rng2.choice(u, len(u))]) for _ in range(n)]
    return [i for i in d if 0 < y[mask][i].sum() < len(i)]


rows = []
for scope, mask in (("all fresh blocks", np.ones(len(y), bool)), ("test blocks (pre-registered split)", te)):
    yy = y[mask]
    draws = boot_draws(mask, a.boot)
    for n in names:
        s = S[n][mask]
        r = {"scope": scope, "model": n, "n_conflict": int(yy.sum()), "auroc": roc_auc_score(yy, s), "recall_at_5pct_fpr": recall_at_fpr(s, yy)}
        if n != LEANN:
            sl = S[LEANN][mask]
            dA = np.array([roc_auc_score(yy[i], sl[i]) - roc_auc_score(yy[i], s[i]) for i in draws])
            dR = np.array([recall_at_fpr(sl[i], yy[i]) - recall_at_fpr(s[i], yy[i]) for i in draws])
            r.update(auroc_gain_of_detector=roc_auc_score(yy, sl) - r["auroc"], gain_lo=np.percentile(dA, 2.5), gain_hi=np.percentile(dA, 97.5),
                     recall_gain_of_detector=recall_at_fpr(sl, yy) - r["recall_at_5pct_fpr"], recall_gain_lo=np.percentile(dR, 2.5), recall_gain_hi=np.percentile(dR, 97.5))
        rows.append(r)
res = pd.DataFrame(rows)
res.to_csv(out / "extra.csv", index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 80)
print(res.round(3).to_string(index=False))
