"""The feature contract.

Training validation, the API request model and drift monitoring are all derived from this
one definition, so they cannot disagree about what a valid row looks like.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, create_model


@dataclass(frozen=True)
class Numeric:
    low: float
    high: float
    integer: bool = False
    nullable: bool = False


@dataclass(frozen=True)
class Categorical:
    values: tuple[str, ...]


NUMERIC: dict[str, Numeric] = {
    "tenure_months": Numeric(0, 240, integer=True),
    "monthly_charges": Numeric(0, 1000),
    "support_tickets_90d": Numeric(0, 200, integer=True),
    "logins_30d": Numeric(0, 5000, integer=True, nullable=True),
    "late_payments_12m": Numeric(0, 12, integer=True),
}
CATEGORICAL: dict[str, Categorical] = {
    "contract": Categorical(("monthly", "annual", "two_year")),
    "payment_method": Categorical(("card", "bank_transfer", "wallet", "invoice")),
}

FEATURES: list[str] = [*NUMERIC, *CATEGORICAL]
TARGET = "churned"
ID = "customer_id"
TIME = "snapshot_date"
COLUMNS: list[str] = [ID, TIME, *FEATURES, TARGET]


def _request_model() -> type[BaseModel]:
    fields: dict[str, Any] = {}
    for name, num in NUMERIC.items():
        base: Any = int if num.integer else float
        limits = (
            Field(ge=num.low, le=num.high, allow_inf_nan=False)
            if not num.integer
            else Field(ge=num.low, le=num.high)
        )
        # A nullable field must still be sent (as null): omission usually means a client bug.
        fields[name] = (base | None if num.nullable else base, limits)
    for name, cat in CATEGORICAL.items():
        fields[name] = (Literal[cat.values], ...)
    return create_model("CustomerFeatures", __config__=ConfigDict(extra="forbid"), **fields)


CustomerFeatures = _request_model()


def to_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a model input with the exact column order and dtypes used in training."""
    return coerce(pd.DataFrame(rows, columns=FEATURES))


def coerce(df: pd.DataFrame) -> pd.DataFrame:
    out = df[FEATURES].copy()
    for name in NUMERIC:
        out[name] = pd.to_numeric(out[name]).astype("float64")
    for name in CATEGORICAL:
        out[name] = out[name].astype("object")
    return out
