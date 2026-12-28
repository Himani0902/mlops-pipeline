"""Command line entry point. Exit codes: 0 ok, 1 error, 10 monitoring alert, 20 gates failed."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from . import data
from .config import load_config
from .schema import CATEGORICAL, FEATURES, NUMERIC, TARGET

EXIT_ALERT = 10
EXIT_GATES_FAILED = 20


def simulate(url: str, rows: int, drift: float, seed: int, labels_out: str | None) -> None:
    """Send SYNTHETIC customers to a running API and optionally save their true outcomes."""
    df = data.generate(rows, seed, drift=drift)
    headers = {"X-API-Key": os.environ.get("CHURNOPS_API_KEY", "")}
    ids: list[str] = []
    for start in range(0, rows, 200):
        customers = []
        for row in df.iloc[start : start + 200][FEATURES].to_dict("records"):
            item: dict[str, Any] = {c: str(row[c]) for c in CATEGORICAL}
            for name, num in NUMERIC.items():
                value = row[name]
                item[name] = None if pd.isna(value) else int(value) if num.integer else float(value)
            customers.append(item)
        response = requests.post(
            f"{url.rstrip('/')}/predict", json={"customers": customers}, headers=headers, timeout=30
        )
        response.raise_for_status()
        ids += [p["prediction_id"] for p in response.json()["predictions"]]
    if labels_out:
        Path(labels_out).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"prediction_id": ids, TARGET: df[TARGET]}).to_csv(labels_out, index=False)
    print(f"sent {len(ids)} predictions")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="churnops", description=__doc__)
    parser.add_argument("--config", help="default: $CHURNOPS_CONFIG or configs/pipeline.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate-data", help="write a SYNTHETIC dataset")
    p.add_argument("--out", required=True)
    p.add_argument("--rows", type=int, default=12000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--drift", type=float, default=0.0)

    p = sub.add_parser("validate", help="check a dataset against the feature contract")
    p.add_argument("--data", required=True)

    p = sub.add_parser("run", help="validate, train, gate, register and promote")
    p.add_argument("--data", required=True)

    p = sub.add_parser("monitor", help="check live predictions for drift and quality")
    p.add_argument("--labels", help="CSV with prediction_id,churned")

    p = sub.add_parser("retrain-if-needed", help="monitor, then run the pipeline on an alert")
    p.add_argument("--data", required=True)
    p.add_argument("--labels")

    p = sub.add_parser("rollback", help="restore the previous champion")
    p.add_argument("--to", help="a specific version (must have passed its gates)")

    p = sub.add_parser("simulate", help="send SYNTHETIC traffic to a running API")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--rows", type=int, default=1000)
    p.add_argument("--drift", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--labels-out")
    return parser


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "generate-data":
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        data.generate(args.rows, args.seed, drift=args.drift).to_csv(args.out, index=False)
        print(f"wrote {args.rows} synthetic rows to {args.out}")
        return 0
    if args.command == "validate":
        data.validate(data.load(args.data))
        print("data is valid")
        return 0
    if args.command == "simulate":
        simulate(args.url, args.rows, args.drift, args.seed, args.labels_out)
        return 0

    # Imported late: MLflow takes seconds to load and the commands above do not need it.
    from . import monitor, pipeline, registry

    cfg = load_config(args.config)
    if args.command == "run":
        return 0 if pipeline.run(args.data, cfg).promoted else EXIT_GATES_FAILED
    if args.command == "monitor":
        report = monitor.run(cfg, args.labels)
        print(json.dumps(report, indent=2))
        return EXIT_ALERT if report["alert"] else 0
    if args.command == "retrain-if-needed":
        result = monitor.retrain_if_needed(cfg, args.data, args.labels)
        return 0 if result is None or result.promoted else EXIT_GATES_FAILED
    version = registry.rollback(registry.connect(), cfg.model_name, args.to)
    print(f"champion is now version {version}")
    return 0


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        code = _dispatch(_parser().parse_args())
    except (ValueError, OSError, requests.RequestException) as exc:
        print(f"error: {exc}", file=sys.stderr)
        code = 1
    sys.exit(code)


if __name__ == "__main__":
    main()
