# MLOps Pipeline

An end-to-end production ML pipeline for a customer-churn model. The model itself is deliberately
simple. The project is about everything around it: data contracts, promotion gates, versioned
releases with rollback, a hardened API, drift monitoring and gated retraining.

> **The data is synthetic.** `churnops generate-data` creates it, so the metrics show that the
> pipeline works, not how well churn can be predicted for real customers.

```mermaid
flowchart LR
  D[Dataset] --> V[Validate] --> S[Split by time] --> T[Train candidates] --> G{Gates}
  G -- fail --> R1[Registered, tagged failed]
  G -- pass --> C[champion alias]
  C --> API[Prediction API]
  API --> L[Prediction log] --> M{Drift or quality alert?}
  M -- yes --> V
  API --> P[Prometheus alerts]
```

## Quick start

Requires Python 3.11 to 3.13.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --require-hashes -r requirements-dev.lock
pip install --no-deps -e .

churnops generate-data --out data/customers.csv
churnops run --data data/customers.csv
```

Start the API. Authentication is off here, for local use only:

```bash
export CHURNOPS_ALLOW_ANONYMOUS=true   # PowerShell: $env:CHURNOPS_ALLOW_ANONYMOUS = "true"
uvicorn churnops.serve:create_app --factory --port 8000
```

In a second terminal, send traffic and check for drift:

```bash
churnops simulate --rows 1500 --labels-out data/labels.csv
churnops monitor --labels data/labels.csv      # healthy: exit code 0
churnops simulate --rows 3000 --drift 1
churnops monitor                               # drifted: exit code 10
```

Interactive API docs are at <http://127.0.0.1:8000/docs>. To browse runs and model versions:
`mlflow ui --backend-store-uri sqlite:///state/mlflow.db`.

## Run with Docker

```bash
cp .env.example .env                   # then set CHURNOPS_API_KEY
docker compose up -d --build --wait
docker compose run --rm job generate-data --out /data/customers.csv
docker compose run --rm job run --data /data/customers.csv
```

| Service | URL |
|---|---|
| Prediction API | <http://localhost:8000/docs> |
| MLflow | <http://localhost:5000> |
| Prometheus | <http://localhost:9090/alerts> |

The API starts before any model exists. It reports "not ready" until the first promotion, then
loads the model within 30 seconds.

## Commands

| Command | Purpose |
|---|---|
| `churnops validate --data F` | Check a dataset against the feature contract |
| `churnops run --data F` | Validate, train, evaluate, gate, register, promote |
| `churnops monitor [--labels F]` | Drift report, plus live quality when outcomes are known |
| `churnops retrain-if-needed --data F` | Monitor, then run the pipeline if there is an alert |
| `churnops rollback [--to N]` | Restore the previous champion, or a specific version |
| `churnops simulate` | Send synthetic traffic, optionally with `--drift` |

Exit codes: `0` ok, `1` error, `10` monitoring alert, `20` gates failed. A scheduler (cron,
Airflow, a Kubernetes CronJob) can run `retrain-if-needed` daily and page on anything non-zero.
Run one training job at a time, because promotion is not locked against concurrent runs.

## Design decisions

| Decision | Why |
|---|---|
| One schema drives validation, the API model and drift checks | They cannot disagree about a valid row |
| Preprocessing is saved inside the model | No training/serving skew |
| Split by time, not at random | Testing on the newest data mirrors real use |
| Model and threshold chosen on validation, gates on test | The gates see data nothing was tuned on |
| Threshold minimises business cost | Missing a churner costs more than a wasted offer |
| Candidate and champion are scored on the same test rows | Comparing old stored metrics would be unfair |
| Rejected models are registered and tagged | Auditable, and rollback refuses to use them |
| The API follows an alias | Promotion and rollback need no redeploy |
| A registry outage keeps the loaded model serving | Training infrastructure cannot take down predictions |
| Retraining passes the same gates | Drift never pushes an unchecked model live |

Settings, including gates, costs and drift thresholds, are in
[`configs/pipeline.yaml`](configs/pipeline.yaml).

## Development

```bash
ruff check . && ruff format --check . && mypy && pytest -n auto
```

The tests run the whole loop against a temporary MLflow registry: promotion, gate rejection,
rollback, hot reload, a registry outage, drift and retraining. CI repeats it in containers.

To update dependencies, edit `pyproject.toml` and regenerate both lock files:

```bash
uv pip compile --python-version 3.11 --universal --generate-hashes pyproject.toml -o requirements.lock
uv pip compile --python-version 3.11 --universal --generate-hashes --extra dev -c requirements.lock pyproject.toml -o requirements-dev.lock
```

## Before using this for real

- **Data:** replace the synthetic CSV with an extract from your warehouse, and review the ranges in
  `schema.py` and the costs and gates in the config.
- **MLflow:** the compose server uses SQLite and has no login. Use PostgreSQL, object storage and
  authentication. Anyone who can write to the registry can run code in the API, because models are
  stored as pickles.
- **Prediction log:** it holds customer features on local disk and is never pruned. Send it to
  durable storage with a retention policy.
- **Network:** put the API behind TLS and rate limiting, and keep `/metrics` internal.
- **Alerts:** Prometheus evaluates the rules, but no Alertmanager is configured to notify anyone.
