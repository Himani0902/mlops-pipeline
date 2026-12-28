"""MLflow tracking and model registry. The only module that talks to MLflow.

Aliases: `champion` is what serving loads; `previous` is the rollback target.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import version as installed_version
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from .config import state_dir, tracking_uri

CHAMPION = "champion"
PREVIOUS = "previous"
GATE_TAG = "gates"
BUNDLE = "bundle.json"
MODEL_PACKAGES = ("cloudpickle", "numpy", "pandas", "scikit-learn", "scipy")


@dataclass(frozen=True)
class LoadedModel:
    version: str
    model: Any
    bundle: dict[str, Any]  # threshold, drift reference, metrics, data fingerprint

    @property
    def threshold(self) -> float:
        return float(self.bundle["threshold"])


def connect() -> MlflowClient:
    uri = tracking_uri()
    if uri.startswith("sqlite"):
        state_dir().mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    return MlflowClient()


def use_experiment(client: MlflowClient, name: str) -> None:
    if client.get_experiment_by_name(name) is None:
        # Local runs keep artifacts beside the DB; a tracking server picks its own location.
        local = tracking_uri().startswith("sqlite")
        location = (state_dir() / "artifacts").resolve().as_uri() if local else None
        client.create_experiment(name, artifact_location=location)
    mlflow.set_experiment(name)


def alias_version(client: MlflowClient, name: str, alias: str) -> str | None:
    try:
        return str(client.get_model_version_by_alias(name, alias).version)
    except MlflowException as exc:
        # Only "no such model/alias" means None. An outage must never look like "no champion",
        # because that would skip the comparison gate.
        if exc.error_code in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
            return None
        raise


def log_and_register(
    client: MlflowClient,
    name: str,
    model: Any,
    example: pd.DataFrame,
    bundle: dict[str, Any],
    gates_passed: bool,
) -> str:
    """Call inside an active run. Rejected models are registered too, tagged as failed."""
    mlflow.log_dict(bundle, BUNDLE)
    info = mlflow.sklearn.log_model(
        model,
        name="model",
        signature=infer_signature(example, model.predict_proba(example)),
        serialization_format="cloudpickle",
        # Explicit: otherwise MLflow reloads the model in a subprocess to guess these.
        pip_requirements=[f"{p}=={installed_version(p)}" for p in MODEL_PACKAGES],
    )
    version = mlflow.register_model(info.model_uri, name)
    client.set_model_version_tag(
        name, version.version, GATE_TAG, "passed" if gates_passed else "failed"
    )
    return str(version.version)


def promote(client: MlflowClient, name: str, version: str) -> None:
    if client.get_model_version(name, version).tags.get(GATE_TAG) != "passed":
        raise ValueError(f"{name} v{version} did not pass the promotion gates")
    current = alias_version(client, name, CHAMPION)
    if current == version:
        return
    if current is not None:
        client.set_registered_model_alias(name, PREVIOUS, current)
    client.set_registered_model_alias(name, CHAMPION, version)


def rollback(client: MlflowClient, name: str, version: str | None = None) -> str:
    target = version or alias_version(client, name, PREVIOUS)
    if target is None:
        raise ValueError("no previous champion to roll back to")
    promote(client, name, target)
    return target


def load_version(client: MlflowClient, name: str, version: str) -> LoadedModel:
    run_id = client.get_model_version(name, version).run_id
    return LoadedModel(
        version=version,
        model=mlflow.sklearn.load_model(f"models:/{name}/{version}"),
        bundle=mlflow.artifacts.load_dict(f"runs:/{run_id}/{BUNDLE}"),
    )


def load_champion(client: MlflowClient, name: str) -> LoadedModel | None:
    # Resolve the alias once so model and bundle always belong to the same version.
    version = alias_version(client, name, CHAMPION)
    return None if version is None else load_version(client, name, version)
