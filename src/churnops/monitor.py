"""Checks live traffic for drift, and for quality once true outcomes arrive."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from . import data, pipeline, registry
from .config import PipelineConfig, state_dir
from .drift import compare
from .modeling import metrics
from .prediction_log import read_window
from .schema import TARGET

log = logging.getLogger(__name__)


def drift_status(psi: dict[str, float], cfg: PipelineConfig) -> str:
    worst = max(psi.values())
    if worst >= cfg.monitoring.psi_alert:
        return "alert"
    return "warn" if worst >= cfg.monitoring.psi_warn else "ok"


def run(cfg: PipelineConfig, labels_path: str | Path | None = None) -> dict[str, Any]:
    champion = registry.load_champion(registry.connect(), cfg.model_name)
    if champion is None:
        raise ValueError("no champion model to monitor")
    mon = cfg.monitoring
    live = read_window(state_dir() / "predictions", mon.window_days, champion.version)

    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "model_version": champion.version,
        "rows": len(live),
        "drift": {"status": "insufficient_data"},
        "quality": {"status": "insufficient_data"},
    }
    if len(live) >= mon.min_rows:
        psi = compare(champion.bundle["drift_reference"], live, live["probability"].to_numpy())
        report["drift"] = {"status": drift_status(psi, cfg), "psi": psi}

    if labels_path is not None:
        labels = pd.read_csv(labels_path, dtype={"prediction_id": "string"})
        joined = live.merge(
            labels[["prediction_id", TARGET]], on="prediction_id", validate="one_to_one"
        )
        report["quality"]["labelled_rows"] = len(joined)
        if len(joined) >= mon.min_labelled_rows and joined[TARGET].nunique() == 2:
            observed = metrics(joined[TARGET].to_numpy(), joined["probability"].to_numpy())
            healthy = observed["roc_auc"] >= mon.min_live_roc_auc
            report["quality"] |= {"status": "ok" if healthy else "alert", "metrics": observed}

    report["alert"] = "alert" in (report["drift"]["status"], report["quality"]["status"])
    out = state_dir() / "reports"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"monitor-{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info(
        "monitor v%s: rows=%d drift=%s quality=%s report=%s",
        champion.version,
        len(live),
        report["drift"]["status"],
        report["quality"]["status"],
        path,
    )
    return report


def retrain_if_needed(
    cfg: PipelineConfig, data_path: str | Path, labels_path: str | Path | None = None
) -> pipeline.PipelineResult | None:
    """Retrain on alert, but only if there is new data. The usual gates still apply."""
    if not run(cfg, labels_path)["alert"]:
        log.info("no alert: retraining not needed")
        return None
    champion = registry.load_champion(registry.connect(), cfg.model_name)
    if champion and champion.bundle["data_sha256"] == data.fingerprint(data.load(data_path)):
        log.warning("alert raised, but the champion was already trained on this exact dataset")
        return None
    return pipeline.run(data_path, cfg)
