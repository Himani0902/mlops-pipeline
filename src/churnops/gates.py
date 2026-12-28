"""Promotion gates: the only route by which a new model becomes champion automatically."""

from __future__ import annotations

from dataclasses import dataclass

from .config import GateConfig


@dataclass(frozen=True)
class GateResult:
    name: str
    passed: bool
    detail: str


def evaluate_gates(
    candidate: dict[str, float],
    slices: dict[str, float],
    champion: dict[str, float] | None,
    cfg: GateConfig,
) -> list[GateResult]:
    auc, ap, brier = candidate["roc_auc"], candidate["average_precision"], candidate["brier"]
    results = [
        GateResult("roc_auc", auc >= cfg.min_roc_auc, f"{auc:.4f} >= {cfg.min_roc_auc}"),
        GateResult(
            "average_precision",
            ap >= cfg.min_average_precision,
            f"{ap:.4f} >= {cfg.min_average_precision}",
        ),
        GateResult("calibration", brier <= cfg.max_brier, f"brier {brier:.4f} <= {cfg.max_brier}"),
    ]
    if slices:
        worst = min(slices, key=lambda k: slices[k])
        results.append(
            GateResult(
                "worst_slice",
                slices[worst] >= cfg.min_slice_roc_auc,
                f"{worst} roc_auc {slices[worst]:.4f} >= {cfg.min_slice_roc_auc}",
            )
        )
    else:
        results.append(GateResult("worst_slice", False, "no slice was large enough to measure"))
    if champion is not None:
        delta = ap - champion["average_precision"]
        results.append(
            GateResult(
                "beats_champion",
                delta >= cfg.min_improvement,
                f"average_precision delta {delta:+.4f} >= {cfg.min_improvement}",
            )
        )
    return results
