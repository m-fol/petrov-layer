"""Loading, leakage-safe splitting and tensorisation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from .schema import (AVAIL_COLS, MODALITIES, OBSERVABILITY, SENSOR_MODALITIES,
                     avail_col)


def load_table(path: str) -> pd.DataFrame:
    if str(path).endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path)


def block_split(df: pd.DataFrame, test_frac=0.2, val_frac=0.15, seed=0,
                temporal_holdout_from: str | None = None):
    """Spatial block split (whole blocks of cells go to one split).

    Neighbouring cells on neighbouring days are strongly correlated (same fire
    complex, same weather, same front). A random row split would leak and
    inflate every metric. Optionally also hold out a final time period
    (`temporal_holdout_from`, e.g. "2023-09-01") to test generalisation forward
    in time - recommended for the real-data paper results.
    """
    rng = np.random.default_rng(seed)
    blocks = np.array(sorted(df["block_id"].unique()))
    rng.shuffle(blocks)
    n_test = max(1, int(round(test_frac * len(blocks))))
    n_val = max(1, int(round(val_frac * len(blocks))))
    test_b, val_b = set(blocks[:n_test]), set(blocks[n_test:n_test + n_val])
    split = np.where(df["block_id"].isin(test_b), "test",
                     np.where(df["block_id"].isin(val_b), "val", "train"))
    if temporal_holdout_from:
        late = pd.to_datetime(df["date"]) >= pd.Timestamp(temporal_holdout_from)
        split = np.where(late & (split == "train"), "drop", split)   # keep train strictly earlier
        split = np.where(late & (split != "drop"), "test", split)
    out = df.copy()
    out["split"] = split
    return out[out["split"] != "drop"]


@dataclass
class Standardizer:
    mean: dict
    std: dict

    @classmethod
    def fit(cls, df: pd.DataFrame):
        cols = [c for m in MODALITIES.values() for c in m] + OBSERVABILITY
        x = df[cols].copy()
        for c in [c for c in ["viirs_count", "viirs_frp_sum", "viirs_frp_max", "modis_count", "viirs_frp_mean", "viirs_prev3_count", "viirs_run_days"] if c in x]:
            x[c] = np.log1p(x[c])
        return cls(mean=x.mean().to_dict(), std=(x.std() + 1e-6).to_dict())

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        x = df.copy()
        for c in [c for c in ["viirs_count", "viirs_frp_sum", "viirs_frp_max", "modis_count", "viirs_frp_mean", "viirs_prev3_count", "viirs_run_days"] if c in x]:
            x[c] = np.log1p(x[c])
        for c, mu in self.mean.items():
            x[c] = (x[c] - mu) / self.std[c]
        return x


def to_tensors(df_std: pd.DataFrame, df_raw: pd.DataFrame):
    """Return dict of modality tensors, availability mask, observability, labels.

    Unavailable modalities are zero-filled AND flagged in the mask, so the
    model can never confuse "not observed" with "observed, nothing there".
    """
    xs = {}
    for m, cols in MODALITIES.items():
        xs[m] = torch.tensor(df_std[cols].fillna(0.0).values, dtype=torch.float32)
    mask = torch.ones(len(df_raw), len(MODALITIES))
    for j, m in enumerate(MODALITIES):
        if m in SENSOR_MODALITIES:
            mask[:, j] = torch.tensor(df_raw[avail_col(m)].values, dtype=torch.float32)
    obs = torch.tensor(df_std[OBSERVABILITY].fillna(0.0).values, dtype=torch.float32)
    obs = torch.cat([obs, mask[:, :len(SENSOR_MODALITIES)]], dim=1)
    y = torch.tensor(df_raw["label"].values, dtype=torch.long) if "label" in df_raw else None
    return xs, mask, obs, y


def class_weights(y: np.ndarray, n_classes=3):
    counts = np.bincount(y, minlength=n_classes).astype(float)
    w = counts.sum() / (n_classes * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32)


__all__ = ["load_table", "block_split", "Standardizer", "to_tensors",
           "class_weights", "AVAIL_COLS"]
