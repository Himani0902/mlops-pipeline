"""Candidate models, threshold selection and metrics.

Preprocessing is part of the saved sklearn pipeline, so serving cannot apply it differently.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CostConfig, GateConfig
from .schema import CATEGORICAL, NUMERIC, TARGET, coerce


def candidates(seed: int) -> dict[str, Pipeline]:
    one_hot = OneHotEncoder(
        categories=[list(c.values) for c in CATEGORICAL.values()],
        handle_unknown="ignore",
        sparse_output=False,
    )
    linear = ColumnTransformer(
        [
            (
                "num",
                make_pipeline(
                    SimpleImputer(strategy="median", add_indicator=True), StandardScaler()
                ),
                list(NUMERIC),
            ),
            ("cat", one_hot, list(CATEGORICAL)),
        ]
    )
    trees = ColumnTransformer(
        [("num", "passthrough", list(NUMERIC)), ("cat", one_hot, list(CATEGORICAL))]
    )
    return {
        "logistic_regression": Pipeline(
            [("prep", linear), ("clf", LogisticRegression(max_iter=1000))]
        ),
        "gradient_boosting": Pipeline(
            [
                ("prep", trees),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        learning_rate=0.06,
                        max_leaf_nodes=15,
                        min_samples_leaf=40,
                        l2_regularization=1.0,
                        early_stopping=True,
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def score(model: Any, df: pd.DataFrame) -> np.ndarray:
    return np.asarray(model.predict_proba(coerce(df))[:, 1], dtype=float)


def cost_per_row(y: np.ndarray, p: np.ndarray, threshold: float, costs: CostConfig) -> float:
    flagged = p >= threshold
    fn = np.sum(~flagged & (y == 1)) * costs.false_negative
    fp = np.sum(flagged & (y == 0)) * costs.false_positive
    return float((fn + fp) / len(y))


def choose_threshold(y: np.ndarray, p: np.ndarray, costs: CostConfig) -> float:
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    return float(min(grid, key=lambda t: cost_per_row(y, p, t, costs)))


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
    }


def slice_metrics(df: pd.DataFrame, p: np.ndarray, cfg: GateConfig) -> dict[str, float]:
    """ROC AUC per segment. Segments too small to measure reliably are left out."""
    result: dict[str, float] = {}
    for column in cfg.slice_columns:
        for value in sorted(df[column].unique()):
            mask = (df[column] == value).to_numpy()
            y = df.loc[mask, TARGET].to_numpy()
            if mask.sum() >= cfg.min_slice_rows and len(np.unique(y)) == 2:
                result[f"{column}={value}"] = float(roc_auc_score(y, p[mask]))
    return result
