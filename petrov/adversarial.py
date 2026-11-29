"""Adversarial training against the white-box 'paste real conflict signatures' feature attacker.

See PREREGISTRATION_adversarial_training.md. For every non-conflict training alert, K candidate versions are built in which the features of the
sensors the attacker controls (thermal; thermal+optical; thermal+optical+radar) are replaced by those of a random real conflict alert. Each epoch the
candidate the CURRENT model finds most conflict-like is chosen (white-box best-of-K), and a batch of these adversarial examples, labelled with the
alert's true non-conflict class, is added to every clean batch.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import to_tensors
from .model import EvidenceFusionNet, modality_dropout
from .schema import MODALITIES, SENSOR_MODALITIES

SENS = {
    "T": MODALITIES["thermal"],
    "O": ["s2_dnbr", "s2_dndvi", "avail_optical", "s2_cloud_frac", "s2_days_since_clear"],
    "R": ["s1_dvv", "s1_dvh", "avail_radar", "s1_days_since_obs"],
}
TRAIN_SETS = ["T", "TO", "TOR"]


def candidate_frame(targets: pd.DataFrame, donors: pd.DataFrame, parts, k: int, rng) -> pd.DataFrame:
    """k candidate versions of every target alert, the chosen sensors' features replaced by random real donors (alert-major order)."""
    rep = targets.loc[targets.index.repeat(k)].reset_index(drop=True)
    pick = donors.iloc[rng.integers(0, len(donors), len(rep))].reset_index(drop=True)
    cols = [c for p in parts for c in SENS[p]]
    rep[cols] = pick[cols].to_numpy()
    return rep


def build_attack_pool(train_df: pd.DataFrame, std, k: int, rng):
    """Pool of k candidates for every non-conflict training alert; the attacked sensor set is drawn once per alert from TRAIN_SETS."""
    targets = train_df[train_df["label"] != 2].reset_index(drop=True)
    donors = train_df[train_df["label"] == 2].reset_index(drop=True)
    which = rng.integers(0, len(TRAIN_SETS), len(targets))
    parts_frames = []
    for s_i, parts in enumerate(TRAIN_SETS):
        sub = targets[which == s_i]
        if len(sub):
            parts_frames.append(candidate_frame(sub, donors, parts, k, rng).assign(_alert=np.repeat(sub.index.to_numpy(), k)))
    pool_df = pd.concat(parts_frames, ignore_index=True).sort_values("_alert", kind="stable").reset_index(drop=True)
    xs, mask, obs, y = to_tensors(std.transform(pool_df), pool_df)
    n = len(targets)
    assert len(pool_df) == n * k
    return {"xs": xs, "mask": mask, "obs": obs, "y": y, "n": n, "k": k}


@torch.no_grad()
def _best_candidates(model, pool, chunk=65536):
    model.eval()
    n, k = pool["n"], pool["k"]
    p = torch.empty(n * k)
    for i in range(0, n * k, chunk):
        sl = slice(i, i + chunk)
        lg, _ = model({m: v[sl] for m, v in pool["xs"].items()}, pool["mask"][sl], pool["obs"][sl])
        p[sl] = torch.softmax(lg, dim=-1)[:, 2]
    best = p.view(n, k).argmax(1)
    return torch.arange(n) * k + best


def train_member_adv(xs, mask, obs, y, xs_v, mask_v, obs_v, y_v, cfg, seed, pool, weights=None, adv_frac=0.5, lam=1.0, log=print):
    torch.manual_seed(seed)
    model = EvidenceFusionNet(obs.shape[1], hidden=cfg["hidden"], dropout=cfg["dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    n = y.shape[0]
    best, best_state, bad = float("inf"), None, 0
    n_s = len(SENSOR_MODALITIES)
    for epoch in range(cfg["epochs"]):
        sel = _best_candidates(model, pool)
        ax = {m: v[sel] for m, v in pool["xs"].items()}
        am, ao, ay = pool["mask"][sel], pool["obs"][sel], pool["y"][sel]
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, cfg["batch_size"]):
            b = perm[i:i + cfg["batch_size"]]
            mb = modality_dropout(mask[b], cfg["modality_dropout"])
            ob = obs[b].clone()
            ob[:, -n_s:] = mb[:, :n_s]
            logits, _ = model({k: v[b] for k, v in xs.items()}, mb, ob)
            loss = F.cross_entropy(logits, y[b], weight=weights, label_smoothing=cfg["label_smoothing"])
            j = torch.randint(0, pool["n"], (max(1, int(adv_frac * len(b))),))
            la, _ = model({m: v[j] for m, v in ax.items()}, am[j], ao[j])
            loss = loss + lam * F.cross_entropy(la, ay[j], weight=weights, label_smoothing=cfg["label_smoothing"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            lv, _ = model(xs_v, mask_v, obs_v)
            vloss = F.cross_entropy(lv, y_v).item()
        if vloss < best - 1e-4:
            best, bad = vloss, 0
            best_state = {k_: v.clone() for k_, v in model.state_dict().items()}
        else:
            bad += 1
        if epoch % 5 == 0 or bad == 0:
            log(f"    [AT] seed {seed} epoch {epoch:3d}  train {tot / n:.4f}  val {vloss:.4f}")
        if bad >= cfg["patience"]:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model
