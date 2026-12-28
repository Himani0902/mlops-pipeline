"""The full loop against a real (temporary) MLflow registry."""

import json
import time

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from churnops import data, monitor, pipeline, registry
from churnops.schema import FEATURES, TARGET
from churnops.serve import ServeSettings, create_app

KEY = {"X-API-Key": "test-key"}
CUSTOMER = {
    "tenure_months": 3,
    "monthly_charges": 90.0,
    "support_tickets_90d": 4,
    "logins_30d": None,
    "late_payments_12m": 2,
    "contract": "monthly",
    "payment_method": "card",
}


def wait_for(check, timeout=60):
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.05)


def ready(client):
    return client.get("/health/ready").status_code == 200


def app_client(cfg):
    return TestClient(create_app(cfg, ServeSettings(api_key="test-key", reload_seconds=0.1)))


def send(client, df):
    rows = json.loads(df[FEATURES].to_json(orient="records"))
    ids = []
    for i in range(0, len(rows), 500):
        body = client.post("/predict", json={"customers": rows[i : i + 500]}, headers=KEY)
        assert body.status_code == 200, body.text
        ids += [p["prediction_id"] for p in body.json()["predictions"]]
    return ids


def test_promotion_gate_failure_and_rollback(cfg, state, dataset):
    client = registry.connect()
    name = cfg.model_name

    first = pipeline.run(dataset, cfg)
    assert first.promoted
    assert registry.alias_version(client, name, "champion") == first.version

    strict = cfg.model_copy(update={"gates": cfg.gates.model_copy(update={"min_roc_auc": 0.999})})
    rejected = pipeline.run(dataset, strict)
    assert not rejected.promoted
    assert registry.alias_version(client, name, "champion") == first.version
    with pytest.raises(ValueError, match="did not pass"):
        registry.rollback(client, name, rejected.version)

    third = pipeline.run(dataset, cfg)  # same data and seed: ties with the champion
    assert third.promoted
    assert third.metrics == pytest.approx(first.metrics)
    assert registry.rollback(client, name) == first.version
    assert registry.alias_version(client, name, "champion") == first.version


def test_serving(cfg, state, dataset):
    with app_client(cfg) as client:
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 503
        body = {"customers": [CUSTOMER]}
        assert client.post("/predict", json=body, headers=KEY).status_code == 503

        version = pipeline.run(dataset, cfg).version
        wait_for(lambda: ready(client))  # picked up without a restart

        assert client.post("/predict", json=body).status_code == 401
        assert client.post("/predict", json=body, headers={"X-API-Key": "no"}).status_code == 401
        for bad in (
            {**CUSTOMER, "contract": "weekly"},
            {**CUSTOMER, "tenure_months": -1},
            {**CUSTOMER, "surprise": 1},
            {k: v for k, v in CUSTOMER.items() if k != "logins_30d"},
        ):
            response = client.post("/predict", json={"customers": [bad]}, headers=KEY)
            assert response.status_code == 422

        result = client.post("/predict", json=body, headers=KEY).json()
        assert result["model_version"] == version
        p = result["predictions"][0]
        assert 0 <= p["churn_probability"] <= 1
        assert p["will_churn"] == (p["churn_probability"] >= result["threshold"])
        assert f'churnops_model_info{{version="{version}"}} 1.0' in client.get("/metrics").text

        # Training-time scoring and API scoring must agree exactly
        loaded = registry.load_version(registry.connect(), cfg.model_name, version)
        expected = loaded.model.predict_proba(
            pd.DataFrame([CUSTOMER])[FEATURES].astype({"logins_30d": "float64"})
        )[0, 1]
        assert p["churn_probability"] == pytest.approx(expected)


def test_registry_outage_keeps_the_loaded_model(cfg, state, dataset, monkeypatch):
    pipeline.run(dataset, cfg)
    with app_client(cfg) as client:
        wait_for(lambda: ready(client))

        def down(*_):
            raise ConnectionError("registry down")

        monkeypatch.setattr(registry, "alias_version", down)
        wait_for(lambda: "reload_errors_total 0.0" not in client.get("/metrics").text)
        assert client.post("/predict", json={"customers": [CUSTOMER]}, headers=KEY).is_success


def test_drift_triggers_retraining(cfg, state, dataset, tmp_path):
    first = pipeline.run(dataset, cfg)
    assert monitor.run(cfg)["drift"]["status"] == "insufficient_data"
    with app_client(cfg) as client:
        wait_for(lambda: ready(client))
        healthy = data.generate(1500, seed=20)
        ids = send(client, healthy)
        labels = tmp_path / "labels.csv"
        pd.DataFrame({"prediction_id": ids, TARGET: healthy[TARGET]}).to_csv(labels, index=False)
        report = monitor.run(cfg, labels)
        assert not report["alert"], report
        assert report["quality"]["status"] == "ok"
        assert monitor.retrain_if_needed(cfg, dataset, labels) is None

        send(client, data.generate(3000, seed=21, drift=1.0))
        assert monitor.run(cfg)["drift"]["status"] == "alert"

        assert monitor.retrain_if_needed(cfg, dataset) is None  # nothing new to learn from
        fresh = tmp_path / "fresh.csv"
        pd.concat(
            [data.load(dataset), data.generate(6000, seed=22, drift=1.0, end_date="2027-12-01")]
        ).to_csv(fresh, index=False)
        result = monitor.retrain_if_needed(cfg, fresh)
        assert result is not None and result.version != first.version


def test_anonymous_serving_must_be_explicit(monkeypatch):
    monkeypatch.delenv("CHURNOPS_API_KEY", raising=False)
    monkeypatch.delenv("CHURNOPS_ALLOW_ANONYMOUS", raising=False)
    with pytest.raises(RuntimeError, match="CHURNOPS_API_KEY"):
        ServeSettings.from_env()
