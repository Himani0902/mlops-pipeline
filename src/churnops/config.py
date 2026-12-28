"""Typed configuration. Tunables live in YAML; deployment settings come from the environment."""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())


class SplitConfig(_Strict):
    validation_fraction: float = Field(gt=0, lt=0.5)
    test_fraction: float = Field(gt=0, lt=0.5)


class CostConfig(_Strict):
    false_negative: float = Field(gt=0)
    false_positive: float = Field(gt=0)


class GateConfig(_Strict):
    min_roc_auc: float
    min_average_precision: float
    max_brier: float
    min_slice_roc_auc: float
    slice_columns: list[str]
    min_slice_rows: int = Field(gt=0)
    min_improvement: float


class MonitoringConfig(_Strict):
    window_days: int = Field(gt=0)
    min_rows: int = Field(gt=0)
    psi_warn: float = Field(gt=0)
    psi_alert: float = Field(gt=0)
    min_labelled_rows: int = Field(gt=0)
    min_live_roc_auc: float


class PipelineConfig(_Strict):
    seed: int
    model_name: str
    split: SplitConfig
    costs: CostConfig
    gates: GateConfig
    monitoring: MonitoringConfig


def load_config(path: str | Path | None = None) -> PipelineConfig:
    path = Path(path or os.environ.get("CHURNOPS_CONFIG", "configs/pipeline.yaml"))
    return PipelineConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def state_dir() -> Path:
    """Where prediction logs and reports are written."""
    return Path(os.environ.get("CHURNOPS_STATE_DIR", "state"))


def tracking_uri() -> str:
    default = f"sqlite:///{(state_dir() / 'mlflow.db').resolve().as_posix()}"
    return os.environ.get("MLFLOW_TRACKING_URI", default)
