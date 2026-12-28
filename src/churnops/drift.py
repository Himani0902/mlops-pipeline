"""Population Stability Index against a reference profile saved with each model."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .schema import CATEGORICAL, NUMERIC

SCORE = "__score__"
_EPS = 1e-4


def _numeric_counts(values: pd.Series, edges: list[float]) -> np.ndarray:
    v = pd.to_numeric(values).to_numpy(dtype=float, na_value=np.nan)
    present = v[~np.isnan(v)]
    bins = np.bincount(np.searchsorted(edges, present, side="right"), minlength=len(edges) + 1)
    return np.append(bins, len(v) - len(present))  # nulls get their own bin


def _categorical_counts(values: pd.Series, levels: list[str]) -> np.ndarray:
    counts = [int((values == level).sum()) for level in levels]
    return np.array([*counts, len(values) - sum(counts)])


def _fractions(counts: np.ndarray) -> list[float]:
    return [float(c) for c in counts / max(counts.sum(), 1)]


def build_reference(features: pd.DataFrame, scores: np.ndarray) -> dict[str, Any]:
    profile: dict[str, Any] = {}
    columns = {name: features[name] for name in NUMERIC} | {SCORE: pd.Series(scores)}
    for name, values in columns.items():
        present = pd.to_numeric(values).dropna().to_numpy(dtype=float)
        edges = [float(e) for e in np.unique(np.quantile(present, np.linspace(0.1, 0.9, 9)))]
        profile[name] = {"edges": edges, "fractions": _fractions(_numeric_counts(values, edges))}
    for name, cat in CATEGORICAL.items():
        levels = list(cat.values)
        counts = _categorical_counts(features[name], levels)
        profile[name] = {"levels": levels, "fractions": _fractions(counts)}
    return profile


def psi(expected: list[float], actual: list[float]) -> float:
    e = np.clip(np.asarray(expected), _EPS, None)
    a = np.clip(np.asarray(actual), _EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def compare(
    reference: dict[str, Any], features: pd.DataFrame, scores: np.ndarray
) -> dict[str, float]:
    result: dict[str, float] = {}
    for name, ref in reference.items():
        values = pd.Series(scores) if name == SCORE else features[name]
        counts = (
            _numeric_counts(values, ref["edges"])
            if "edges" in ref
            else _categorical_counts(values, ref["levels"])
        )
        result[name] = psi(ref["fractions"], _fractions(counts))
    return result
