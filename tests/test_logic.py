import numpy as np
import pytest

from churnops import data
from churnops.config import CostConfig
from churnops.drift import SCORE, build_reference, compare, psi
from churnops.gates import evaluate_gates
from churnops.modeling import choose_threshold

GOOD = {"roc_auc": 0.85, "average_precision": 0.7, "brier": 0.12}
SLICES = {"contract=monthly": 0.8}


def failed(gates):
    return {g.name for g in gates if not g.passed}


@pytest.mark.parametrize(
    ("change", "slices", "champion_ap", "expected"),
    [
        ({}, SLICES, None, set()),
        ({}, SLICES, 0.7, set()),
        ({}, SLICES, 0.71, {"beats_champion"}),
        ({"roc_auc": 0.6}, SLICES, None, {"roc_auc"}),
        ({"average_precision": 0.2}, SLICES, None, {"average_precision"}),
        ({"brier": 0.3}, SLICES, None, {"calibration"}),
        ({"roc_auc": float("nan")}, SLICES, None, {"roc_auc"}),
        ({}, {**SLICES, "contract=annual": 0.5}, None, {"worst_slice"}),
        ({}, {}, None, {"worst_slice"}),
    ],
)
def test_gates(cfg, change, slices, champion_ap, expected):
    champion = None if champion_ap is None else {**GOOD, "average_precision": champion_ap}
    assert failed(evaluate_gates({**GOOD, **change}, slices, champion, cfg.gates)) == expected


def test_threshold_follows_costs():
    rng = np.random.default_rng(0)
    p = rng.random(5000)
    y = (rng.random(5000) < p).astype(int)
    # For calibrated scores the optimum is fp / (fp + fn)
    cheap_fp = choose_threshold(y, p, CostConfig(false_negative=9, false_positive=1))
    cheap_fn = choose_threshold(y, p, CostConfig(false_negative=1, false_positive=9))
    assert cheap_fp == pytest.approx(0.1, abs=0.06)
    assert cheap_fn == pytest.approx(0.9, abs=0.06)


def test_psi_is_zero_for_identical_distributions():
    assert psi([0.5, 0.5], [0.5, 0.5]) == 0


def test_drift_separates_same_and_shifted_populations(cfg):
    base = data.generate(4000, seed=1)
    scores = np.random.default_rng(0).random(4000)
    reference = build_reference(base, scores)
    same = compare(reference, data.generate(1000, seed=2), scores[:1000])
    shifted = compare(reference, data.generate(1000, seed=2, drift=1.0), scores[:1000] ** 3)
    assert max(same.values()) < cfg.monitoring.psi_warn
    assert shifted["support_tickets_90d"] > cfg.monitoring.psi_alert
    assert shifted[SCORE] > cfg.monitoring.psi_alert
    assert shifted["contract"] < cfg.monitoring.psi_warn


def test_drift_detects_a_feature_going_null():
    base = data.generate(2000, seed=1)
    scores = np.zeros(2000)
    reference = build_reference(base, scores)
    base["logins_30d"] = None
    assert compare(reference, base, scores)["logins_30d"] > 1
