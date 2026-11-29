"""Baselines a reviewer will ask for."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .schema import ALL_FEATURES, AVAIL_COLS, MODALITIES, OBSERVABILITY

LOG_COLS = ["viirs_count", "viirs_frp_sum", "viirs_frp_max", "modis_count"]


def _X(df, cols, fill=True):
    x = df[cols].copy()
    for c in LOG_COLS:
        if c in x:
            x[c] = np.log1p(x[c])
    return x.fillna(0.0).to_numpy() if fill else x.to_numpy()


class ThermalOnlyLR:
    """What most operational fire/strike dashboards effectively do: one sensor."""
    name = "thermal_only_lr"
    @property
    def cols(self):
        return list(MODALITIES["thermal"] + MODALITIES["context"])

    def fit(self, df):
        self.m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        self.m.fit(_X(df, self.cols), df["label"])
        return self

    def predict_proba(self, df):
        return self.m.predict_proba(_X(df, self.cols))


class ContextOnlyLR:
    """No sensor evidence at all: weather, land cover and season only.

    The environmental class is defined by the ABSENCE of nearby conflict events, so it comes from
    quieter places and periods. If this baseline does well, part of the task is geography and
    season rather than sensing, and the paper must say so."""
    name = "context_only_lr"
    @property
    def cols(self):
        return list(MODALITIES["weather"] + MODALITIES["context"])

    def fit(self, df):
        self.m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        self.m.fit(_X(df, self.cols), df["label"])
        return self

    def predict_proba(self, df):
        return self.m.predict_proba(_X(df, self.cols))


class AllFeaturesLR:
    """Naive fusion: everything concatenated, missing = 0, no availability flags."""
    name = "naive_fusion_lr"
    @property
    def cols(self):
        return list(ALL_FEATURES)

    def fit(self, df):
        self.m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
        self.m.fit(_X(df, self.cols), df["label"])
        return self

    def predict_proba(self, df):
        return self.m.predict_proba(_X(df, self.cols))


class GradientBoosting:
    """Strong tabular baseline; native NaN handling, sees availability + conditions."""
    name = "gbt_all"
    @property
    def cols(self):
        return list(ALL_FEATURES + OBSERVABILITY + AVAIL_COLS)

    def fit(self, df):
        self.m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                                class_weight="balanced", random_state=0)
        self.m.fit(_X(df, self.cols, fill=False), df["label"])
        return self

    def predict_proba(self, df):
        return self.m.predict_proba(_X(df, self.cols, fill=False))


BASELINES = [ThermalOnlyLR, ContextOnlyLR, AllFeaturesLR, GradientBoosting]
