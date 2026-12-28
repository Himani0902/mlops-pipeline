"""validate -> split -> train -> evaluate -> gate -> register -> promote"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import mlflow

from . import data, registry
from .config import PipelineConfig
from .drift import build_reference
from .gates import GateResult, evaluate_gates
from .modeling import (
    candidates,
    choose_threshold,
    cost_per_row,
    metrics,
    score,
    slice_metrics,
)
from .schema import TARGET, coerce

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineResult:
    version: str
    promoted: bool
    algorithm: str
    metrics: dict[str, float]
    gates: list[GateResult]


def run(data_path: str | Path, cfg: PipelineConfig) -> PipelineResult:
    df = data.load(data_path)
    data.validate(df)
    train, val, test = data.split_by_time(df, cfg.split)
    log.info("data ok: train=%d validation=%d test=%d", len(train), len(val), len(test))

    client = registry.connect()
    registry.use_experiment(client, cfg.model_name)
    champion = registry.load_champion(client, cfg.model_name)

    with mlflow.start_run():
        # Model and threshold are chosen on validation; test is used only for the gates.
        y_train = train[TARGET].to_numpy()
        y_val, y_test = val[TARGET].to_numpy(), test[TARGET].to_numpy()
        fitted, val_ap = {}, {}
        for name, model in candidates(cfg.seed).items():
            fitted[name] = model.fit(coerce(train), y_train)
            val_ap[name] = metrics(y_val, score(model, val))["average_precision"]
            log.info("candidate %s: validation average_precision=%.4f", name, val_ap[name])
        algorithm = max(val_ap, key=lambda k: val_ap[k])
        model = fitted[algorithm]

        threshold = choose_threshold(y_val, score(model, val), cfg.costs)
        p_test = score(model, test)
        test_metrics = metrics(y_test, p_test)
        slices = slice_metrics(test, p_test, cfg.gates)
        champion_metrics = metrics(y_test, score(champion.model, test)) if champion else None
        gates = evaluate_gates(test_metrics, slices, champion_metrics, cfg.gates)
        passed = all(g.passed for g in gates)

        data_sha = data.fingerprint(df)
        mlflow.log_params(
            {
                "algorithm": algorithm,
                "seed": cfg.seed,
                "threshold": threshold,
                "data_sha256": data_sha,
                "rows": len(df),
                "champion_version": champion.version if champion else "none",
            }
        )
        mlflow.log_metrics({f"val_ap_{k}": v for k, v in val_ap.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.log_metric("test_cost_per_row", cost_per_row(y_test, p_test, threshold, cfg.costs))
        mlflow.log_dict(cfg.model_dump(), "config.json")
        mlflow.log_dict(
            {
                "test": test_metrics,
                "champion_on_same_test": champion_metrics,
                "slices": slices,
                "gates": [asdict(g) for g in gates],
            },
            "evaluation.json",
        )
        bundle = {
            "algorithm": algorithm,
            "threshold": threshold,
            "metrics": test_metrics,
            "data_sha256": data_sha,
            # Scores come from held-out rows: training-set scores are overconfident and
            # would make healthy live traffic look drifted.
            "drift_reference": build_reference(test, p_test),
        }
        version = registry.log_and_register(
            client, cfg.model_name, model, coerce(test.head(5)), bundle, passed
        )

    for gate in gates:
        log.info("gate %-18s %s (%s)", gate.name, "PASS" if gate.passed else "FAIL", gate.detail)
    if passed:
        registry.promote(client, cfg.model_name, version)
    log.info("version %s %s", version, "promoted to champion" if passed else "NOT promoted")
    return PipelineResult(version, passed, algorithm, test_metrics, gates)
