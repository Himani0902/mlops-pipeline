# One image for every role (tracking server, trainer, API); compose picks the command.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.lock .
RUN pip install --require-hashes -r requirements.lock

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-deps .
COPY configs ./configs

RUN useradd --create-home --uid 10001 app && mkdir -p /state /data && chown app:app /state /data
USER app
ENV CHURNOPS_STATE_DIR=/state

EXPOSE 8000
# One worker per container: scale with replicas, so each keeps its own metrics and model.
CMD ["uvicorn", "churnops.serve:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
