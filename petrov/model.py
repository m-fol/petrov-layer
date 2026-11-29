"""Evidence-fusion network and deep ensemble.

Design choices (each one is a sentence in the Method section):
  * one small encoder per evidence source, so each sensor's contribution is
    separable and reportable;
  * masked attention pooling over *available* modalities only: a missing
    sensor contributes nothing, rather than a zero vector the model might
    misread as "observed, no signal";
  * the observability vector (cloud, staleness, availability) enters the head
    directly, so the model can learn to be less certain when conditions are
    poor;
  * modality dropout during training, so the network does not lean on any
    single sensor and degrades gracefully when one is lost or untrustworthy;
  * a deep ensemble (independent seeds) gives epistemic uncertainty as the
    mutual information between prediction and ensemble member.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .schema import MODALITIES, SENSOR_MODALITIES  # noqa: F401


class EvidenceFusionNet(nn.Module):
    def __init__(self, obs_dim: int, hidden=64, n_classes=3, dropout=0.1):
        super().__init__()
        self.modalities = list(MODALITIES)
        self.encoders = nn.ModuleDict({
            m: nn.Sequential(nn.Linear(len(c), hidden), nn.GELU(),
                             nn.Dropout(dropout), nn.Linear(hidden, hidden))
            for m, c in MODALITIES.items()})
        self.mod_emb = nn.Parameter(torch.randn(len(self.modalities), hidden) * 0.02)
        self.score = nn.Linear(hidden, 1)
        self.head = nn.Sequential(
            nn.Linear(hidden + obs_dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, n_classes))

    def forward(self, xs: dict, mask: torch.Tensor, obs: torch.Tensor):
        h = torch.stack([self.encoders[m](xs[m]) for m in self.modalities], dim=1)
        h = h + self.mod_emb[None]
        s = self.score(torch.tanh(h)).squeeze(-1)
        s = s.masked_fill(mask <= 0, -1e9)
        att = torch.softmax(s, dim=1) * (mask > 0)
        att = att / att.sum(1, keepdim=True).clamp_min(1e-9)
        pooled = (att.unsqueeze(-1) * h).sum(1)
        return self.head(torch.cat([pooled, obs], dim=1)), att


def modality_dropout(mask: torch.Tensor, p: float):
    """Randomly hide sensor modalities (never all of them; background kept)."""
    if p <= 0:
        return mask
    n_sensor = len(SENSOR_MODALITIES)
    drop = (torch.rand(mask.shape[0], n_sensor) < p).float()
    new = mask.clone()
    new[:, :n_sensor] = mask[:, :n_sensor] * (1 - drop)
    # keep at least one originally-available sensor per row
    empty = new[:, :n_sensor].sum(1) == 0
    if empty.any():
        new[empty, :n_sensor] = mask[empty, :n_sensor]
    return new


def train_member(xs, mask, obs, y, xs_v, mask_v, obs_v, y_v, cfg, seed, weights=None, log=print):
    torch.manual_seed(seed)
    model = EvidenceFusionNet(obs.shape[1], hidden=cfg["hidden"], dropout=cfg["dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    n = y.shape[0]
    best, best_state, bad = float("inf"), None, 0
    obs_n_sensor = len(SENSOR_MODALITIES)
    for epoch in range(cfg["epochs"]):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, cfg["batch_size"]):
            b = perm[i:i + cfg["batch_size"]]
            mb = modality_dropout(mask[b], cfg["modality_dropout"])
            ob = obs[b].clone()
            ob[:, -obs_n_sensor:] = mb[:, :obs_n_sensor]       # keep obs-vector availability consistent
            logits, _ = model({k: v[b] for k, v in xs.items()}, mb, ob)
            loss = F.cross_entropy(logits, y[b], weight=weights, label_smoothing=cfg["label_smoothing"])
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
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if epoch % 5 == 0 or bad == 0:
            log(f"    seed {seed} epoch {epoch:3d}  train {tot / n:.4f}  val {vloss:.4f}")
        if bad >= cfg["patience"]:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model


class Ensemble:
    def __init__(self, members, temperature=1.0):
        self.members = members
        self.temperature = temperature

    @torch.no_grad()
    def member_logits(self, xs, mask, obs):
        outs, atts = zip(*[m(xs, mask, obs) for m in self.members])
        return torch.stack(outs), torch.stack(atts)          # (M, N, C), (M, N, K)

    @torch.no_grad()
    def predict(self, xs, mask, obs, temperature=None):
        T = self.temperature if temperature is None else temperature
        logits, atts = self.member_logits(xs, mask, obs)
        probs_m = torch.softmax(logits / T, dim=-1)
        p = probs_m.mean(0)
        ent = -(p * p.clamp_min(1e-12).log()).sum(-1)
        exp_ent = -(probs_m * probs_m.clamp_min(1e-12).log()).sum(-1).mean(0)
        return {
            "probs": p.numpy(),
            "total_uncertainty": ent.numpy(),
            "aleatoric": exp_ent.numpy(),
            "epistemic": (ent - exp_ent).clamp_min(0).numpy(),   # mutual information
            "attention": atts.mean(0).numpy(),
        }

    @torch.no_grad()
    def sensor_dependence(self, xs, mask, obs, target=2):
        """Counterfactual sensor ablation.

        For each available sensor, hide it and recompute P(target). The drop
        tells us how much the claim rests on that one source. A claim that
        collapses when one sensor is removed is single-source, however many
        other sensors were also available. Returns (N, n_sensors), 0 where
        the sensor was not available.
        """
        n_s = len(SENSOR_MODALITIES)
        base = self.predict(xs, mask, obs)["probs"][:, target]
        out = torch.zeros(mask.shape[0], n_s).numpy()
        for j in range(n_s):
            m2 = mask.clone()
            m2[:, j] = 0
            o2 = obs.clone()
            o2[:, -n_s + j] = 0
            empty = m2[:, :n_s].sum(1) == 0
            p = self.predict(xs, m2, o2)["probs"][:, target]
            dep = base - p
            dep[(mask[:, j] <= 0).numpy() | empty.numpy()] = 0.0
            out[:, j] = dep
        return out

    def state(self):
        return {"temperature": self.temperature,
                "members": [m.state_dict() for m in self.members]}
