import shutil
from pathlib import Path

import pytest

from churnops import data, registry
from churnops.config import PipelineConfig, load_config

ROOT = Path(__file__).parents[1]


@pytest.fixture
def cfg() -> PipelineConfig:
    return load_config(ROOT / "configs" / "pipeline.yaml")


@pytest.fixture(scope="session")
def empty_db(tmp_path_factory) -> Path:
    """A migrated, empty MLflow DB. Creating one takes seconds, so tests copy this one."""
    root = tmp_path_factory.mktemp("template")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CHURNOPS_STATE_DIR", str(root))
        patch.delenv("MLFLOW_TRACKING_URI", raising=False)
        registry.connect().search_experiments()
    return root / "mlflow.db"


@pytest.fixture
def state(tmp_path, monkeypatch, empty_db) -> Path:
    """An isolated tracking DB, registry and prediction log for each test."""
    monkeypatch.setenv("CHURNOPS_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    (tmp_path / "state").mkdir()
    shutil.copy(empty_db, tmp_path / "state" / "mlflow.db")
    return tmp_path / "state"


@pytest.fixture
def dataset(tmp_path) -> Path:
    path = tmp_path / "customers.csv"
    data.generate(6000, seed=1).to_csv(path, index=False)
    return path
