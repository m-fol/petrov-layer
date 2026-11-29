"""ACLED as an independent event source: Q1 agreement, Q3 label-set dependence, Q4 prior from ACLED. See PREREGISTRATION_acled.md. Run once.

    python scripts/build_acled_features.py
    python scripts/acled_eval.py --out runs/acled_eval
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from petrov.baselines import ThermalOnlyLR  # noqa: E402
from petrov.data import load_table  # noqa: E402
from petrov.schema import MODALITIES, enable_thermal_shape  # noqa: E402

enable_thermal_shape()
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--feat", default="data/acled_feat")
ap.add_argument("--boot", type=int, default=500)
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

F1 = [f"nbr{r}_{k}" for r in (5, 10, 25) for k in ("n0", "frp0", "p3")]
F23 = ["bt4_mean", "bt4_max", "bt5_mean", "bt45_delta", "pix_area", "rec30_days", "rec30_n", "rec30_night"]
F5 = ["rec365_days", "rec365_n", "rec365_months", "rec365_night", "rec_ly_n", "rec_ly_any", "rec365_days_5km"]
F4 = ["wc_built_500", "wc_crop_500", "wc_tree_500", "wc_grass_500", "wc_built_2km", "wc_built_5km"]
SEASON = ["doy_sin", "doy_cos"]
THERMAL = list(MODALITIES["thermal"])
LEAN = THERMAL + F1 + F23 + F5 + F4 + SEASON
P = ["ev10_n", "ev25_n", "ev50_n", "ev_dmin"]
SPECS_ALL = {"lean": LEAN, "lean_prior": LEAN + P, "prior_only": P + F4 + SEASON}
LOGS = set(F1 + ["rec30_n", "rec365_days", "rec365_n", "rec365_days_5km", "rec_ly_n", "pix_area", "viirs_count", "viirs_frp_sum", "viirs_frp_max", "modis_count",
                 "viirs_frp_mean", "viirs_prev3_count", "viirs_run_days", "ev10_n", "ev25_n", "ev50_n"])
SETTINGS = {"forward": ("data/forward/real_alerts.csv", "forward"), "south": ("data/zap/real_alerts.csv", "south"), "luhansk": ("data/luhansk/real_alerts.csv", "luhansk"),
            "south_fwd": ("data/south_fwd/real_alerts.csv", "south_fwd")}
BOXES = ["zap", "azov", "mykolaiv"]
LABEL_SETS = ["L_U", "L_union", "L_both", "L_A"]


def design(df, cols):
    x = df[cols].copy()
    for c in cols:
        if c in LOGS:
            x[c] = np.log1p(x[c].clip(lower=0))
    return x.to_numpy(dtype=float)


def gbt(df, cols):
    m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=100, early_stopping=True,
                                       validation_fraction=0.15, n_iter_no_change=15, class_weight="balanced", random_state=0)
    return m.fit(design(df, cols), df["label"])


def vfeat(d, key):
    v = pd.read_csv(ROOT / a.feat / f"{key}.csv")
    n0 = len(d)
    d = d.merge(v, on="alert_id", how="left")
    d = d[d["in_range"] > 0].reset_index(drop=True)   # alerts after the last ACLED event date are left out of every ACLED comparison
    print(f"[{key}] {n0} alerts, {len(d)} within the ACLED date range ({n0 - len(d)} left out)", flush=True)
    return d


def load_main_style(alerts, key):
    d = load_table(str(ROOT / alerts)).reset_index(drop=True)
    for folder in ("plus", "plus2", "plus3"):
        p = pd.read_csv(ROOT / "data" / folder / f"{key}.csv")
        assert len(p) == len(d), (folder, key)
        d = d.merge(p, on="alert_id", how="left")
    d = vfeat(d, key)
    d["label0"] = d["label"]
    return d


def load_fresh():
    parts = []
    for bi, name in enumerate(BOXES):
        b = ROOT / "data/confirm" / name
        B = load_table(str(b / "alerts.csv")).reset_index(drop=True)
        for n in ("plus1", "plus2", "plus3"):
            B = B.merge(pd.read_csv(b / f"{n}.csv"), on="alert_id", how="left")
        B = vfeat(B, name)
        cx = pd.read_csv(ROOT / "data/ctx_local" / f"{name}.csv").rename(columns={"cropland_frac_l": "cropland_frac", "forest_frac_l": "forest_frac", "built_frac_l": "built_frac"})
        B = B.merge(cx, on="alert_id", how="left")
        B["block_id"] = (bi + 1) * 1_000_000 + B["block_id"].astype(int)
        doy = pd.to_datetime(B["date"]).dt.dayofyear.to_numpy()
        B["doy_sin"], B["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
        parts.append(B)
    F = pd.concat(parts, ignore_index=True)
    F["label0"] = F["label"]
    return F


def relabel(d, ls):
    """Label sets of PREREGISTRATION_acled.md. Numeric labels: 0 static, 1 environmental, 2 conflict. Alerts that fit no rule are dropped."""
    x = d.copy()
    l0, v5, v25 = x["label0"].to_numpy(), x["a5"].to_numpy() > 0, x["a25"].to_numpy() > 0
    new = np.full(len(x), -1)
    new[l0 == 0] = 0
    ns = l0 != 0
    if ls == "L_U":
        new = l0.copy()
    elif ls == "L_A":
        new[ns & v5] = 2
        new[ns & ~v5 & ~v25] = 1
    elif ls == "L_union":
        new[ns & ((l0 == 2) | v5)] = 2
        new[(l0 == 1) & ~v5 & ~v25] = 1
    elif ls == "L_both":
        new[(l0 == 2) & v5] = 2
        new[(l0 == 1) & ~v25] = 1
    x["label"] = new
    x = x[x["label"] >= 0].reset_index(drop=True)
    x["is_con"] = (x["label"] == 2).astype(int)
    return x


def lpt_folds(d, k, seed):
    g = d.groupby("block_id").agg(n=("is_con", "size"), c=("is_con", "sum")).reset_index()
    g["neg"] = g.n - g.c
    g["tie"] = np.random.default_rng(seed).random(len(g))
    g = g.sort_values(["n", "tie"], ascending=False)
    tc, tn = max(g.c.sum() / k, 1.0), max(g.neg.sum() / k, 1.0)
    load_, assign = np.zeros((k, 2)), {}
    for b, c, neg in zip(g.block_id, g.c, g.neg):
        j = int(np.argmin(load_[:, 0] / tc + load_[:, 1] / tn))
        assign[b] = j
        load_[j] += (c, neg)
    return assign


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


def fit_all(it, specs):
    ms = {n: gbt(it, SPECS_ALL[n]) for n in specs}
    ms["thermal_only_lr"] = ThermalOnlyLR().fit(it)
    return ms


def score(ms, d):
    S = {n: m.predict_proba(design(d, SPECS_ALL[n]))[:, 2] for n, m in ms.items() if n in SPECS_ALL}
    S["thermal_only_lr"] = ms["thermal_only_lr"].predict_proba(d)[:, 2]
    return S


def auc(y, s):
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else float("nan")


# ---------------------------------------------------------------- data
main0 = load_main_style("data/real_alerts_shape.csv", "main")
others0 = {n: load_main_style(p, k) for n, (p, k) in SETTINGS.items()}
others0["fresh"] = load_fresh()
alls = {"main": main0, **others0}

# ---------------------------------------------------------------- Q1: agreement (original labels)
q1 = []
for n, d in alls.items():
    for lab, nm in ((2, "UCDP conflict"), (1, "UCDP environmental"), (0, "static")):
        s = d[d["label0"] == lab]
        q1.append(dict(setting=n, ucdp_label=nm, n=len(s), v5_share=s["a5"].mean(), v25_share=s["a25"].mean()))
q1 = pd.DataFrame(q1)
tot = []
for lab, nm in ((2, "UCDP conflict"), (1, "UCDP environmental"), (0, "static")):
    s = pd.concat([d[d["label0"] == lab] for d in alls.values()])
    tot.append(dict(setting="ALL", ucdp_label=nm, n=len(s), v5_share=s["a5"].mean(), v25_share=s["a25"].mean()))
q1 = pd.concat([q1, pd.DataFrame(tot)])
q1.to_csv(out / "q1_agreement.csv", index=False)
pd.set_option("display.width", 220)
print("Q1: share of alerts with a precise ACLED event within 5 km +-1 day (v5_share) and any usable ACLED event within 25 km +-3 days (v25_share)")
print(q1.round(3).to_string(index=False), flush=True)
# sensitivity (announced in the plan): add Violence against civilians events
sens = []
for lab, nm in ((2, "UCDP conflict"), (1, "UCDP environmental"), (0, "static")):
    sub = pd.concat([d[d["label0"] == lab] for d in alls.values()])
    sens.append(dict(ucdp_label=nm, n=len(sub), a5_vac_share=sub["a5_vac"].mean(), a25_vac_share=sub["a25_vac"].mean()))
pd.DataFrame(sens).to_csv(out / "q1_sensitivity_vac.csv", index=False)
print("Q1 sensitivity (adds Violence against civilians):")
print(pd.DataFrame(sens).round(3).to_string(index=False), flush=True)
sizes = []
for ls in LABEL_SETS:
    for n, d in alls.items():
        r = relabel(d, ls)
        sizes.append(dict(label_set=ls, setting=n, n=len(r), n_conflict=int(r.is_con.sum()), n_env=int((r.label == 1).sum())))
pd.DataFrame(sizes).to_csv(out / "label_set_sizes.csv", index=False)
print(pd.DataFrame(sizes).to_string(index=False), flush=True)

# ---------------------------------------------------------------- Q3 and Q4: models under each label set
rows, diffs = [], []
rng = np.random.default_rng(0)
for ls in LABEL_SETS:
    specs = list(SPECS_ALL) if ls == "L_U" else ["lean"]
    main = relabel(main0, ls)
    main["fold"] = main["block_id"].map(lpt_folds(main, a.folds, a.seed))
    rec = {}

    def add(setting, d, S):
        r = rec.setdefault(setting, dict(block=[], y=[], S={m: [] for m in S}))
        r["block"].append(d["block_id"].to_numpy())
        r["y"].append(d["is_con"].to_numpy().astype(bool))
        for m in S:
            r["S"][m].append(S[m])

    for f in range(a.folds):
        te = main[main.fold == f].reset_index(drop=True)
        trn = main[main.fold != f].reset_index(drop=True)
        trn["inner"] = trn["block_id"].map(lpt_folds(trn, a.folds, a.seed + 1 + f))
        it = trn[trn.inner != 0].reset_index(drop=True)
        add("cv", te, score(fit_all(it, specs), te))
    A_ = main.copy()
    A_["inner"] = inner_transfer(A_)
    it = A_[A_.inner != 0].reset_index(drop=True)
    ms = fit_all(it, specs)
    for name, d0 in others0.items():
        B = relabel(d0, ls)
        add(name, B, score(ms, B))
    for setting, r in rec.items():
        block = np.concatenate(r["block"])
        y = np.concatenate(r["y"])
        S = {m: np.concatenate(r["S"][m]) for m in r["S"]}
        ub = np.unique(block)
        idx = {b: np.flatnonzero(block == b) for b in ub}
        draws = [np.concatenate([idx[b] for b in rng.choice(ub, len(ub))]) for _ in range(a.boot)]
        draws = [i for i in draws if 0 < y[i].sum() < len(i)]
        for m in S:
            rows.append(dict(label_set=ls, setting=setting, model=m, n=len(y), n_pos=int(y.sum()), auroc=auc(y, S[m])))
        for m1, m2 in (("lean", "thermal_only_lr"), ("lean_prior", "lean")):
            if m1 in S and m2 in S:
                bd = np.array([auc(y[i], S[m1][i]) - auc(y[i], S[m2][i]) for i in draws])
                diffs.append(dict(label_set=ls, setting=setting, a=m1, b=m2, diff=auc(y, S[m1]) - auc(y, S[m2]), lo=np.percentile(bd, 2.5), hi=np.percentile(bd, 97.5)))
    print(f"[{ls}] done", flush=True)
res, dif = pd.DataFrame(rows), pd.DataFrame(diffs)
res.to_csv(out / "results.csv", index=False)
dif.to_csv(out / "paired_differences.csv", index=False)
print(res.pivot_table(index=["label_set", "setting"], columns="model", values="auroc").round(3).to_string())
print(dif.round(3).to_string(index=False))

# ---------------------------------------------------------------- predictions
q = q1[q1.setting == "ALL"].set_index("ucdp_label")
print("R1 (>=60% of UCDP-conflict alerts have a precise ACLED event within 5 km +-1 day):", bool(q.loc["UCDP conflict", "v5_share"] >= 0.60), round(float(q.loc["UCDP conflict", "v5_share"]), 3))
print("R2a (>=2% of UCDP-environmental alerts have a precise ACLED event within 5 km +-1 day):", bool(q.loc["UCDP environmental", "v5_share"] >= 0.02), round(float(q.loc["UCDP environmental", "v5_share"]), 3))
print("R2b (>=10% of UCDP-environmental alerts have any usable ACLED event within 25 km +-3 days):", bool(q.loc["UCDP environmental", "v25_share"] >= 0.10), round(float(q.loc["UCDP environmental", "v25_share"]), 3))
d_ = dif[(dif.a == "lean") & (dif.b == "thermal_only_lr")].pivot(index="setting", columns="label_set", values="diff")
okc = {ls: int((np.abs(d_[ls] - d_["L_U"]) < 0.03).sum()) for ls in ("L_A", "L_union", "L_both")}
print("R4 settings (of", len(d_), ") with |change in lean-minus-thermal AUROC| < 0.03 vs L_U:", okc, "-> R4 met:", all(v >= 5 for v in okc.values()))
pr = res[(res.label_set == "L_U") & (res.model == "prior_only") & (res.setting == "cv")]["auroc"].iloc[0]
print("R5 (ACLED-only prior AUROC >= 0.90 against UCDP labels in cv):", bool(pr >= 0.90), round(float(pr), 3))
