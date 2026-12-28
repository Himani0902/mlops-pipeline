"""Append-only JSONL log of served predictions: the input to drift and quality monitoring."""

from __future__ import annotations

import json
import os
import socket
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from .schema import FEATURES


class PredictionLog:
    def __init__(self, directory: Path) -> None:
        self._dir = directory
        # One file per process, so replicas sharing a volume never interleave writes.
        self._writer = f"{socket.gethostname()}-{os.getpid()}"
        self._lock = threading.Lock()

    def append(self, records: list[dict[str, Any]]) -> None:
        now = datetime.now(UTC)
        lines = "".join(json.dumps({"ts": now.isoformat(), **r}) + "\n" for r in records)
        with self._lock:
            self._dir.mkdir(parents=True, exist_ok=True)
            path = self._dir / f"{now:%Y-%m-%d}_{self._writer}.jsonl"
            with path.open("a", encoding="utf-8") as fh:
                fh.write(lines)


def read_window(directory: Path, days: int, model_version: str) -> pd.DataFrame:
    """Predictions made by one model version in the last `days` days."""
    since = datetime.now(UTC) - timedelta(days=days)
    rows = []
    for path in sorted(directory.glob("*.jsonl")):
        if path.name[:10] < f"{since:%Y-%m-%d}":
            continue
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a line still being written, or cut short by a crash
                if (
                    record["model_version"] == model_version
                    and datetime.fromisoformat(record["ts"]) >= since
                ):
                    rows.append(
                        {
                            "prediction_id": record["prediction_id"],
                            "probability": record["probability"],
                            **record["features"],
                        }
                    )
    return pd.DataFrame(rows, columns=["prediction_id", "probability", *FEATURES])
