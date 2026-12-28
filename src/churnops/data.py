"""Dataset generation, validation, fingerprinting and splitting."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .config import SplitConfig
from .schema import CATEGORICAL, COLUMNS, ID, NUMERIC, TARGET, TIME


class DataValidationError(ValueError):
    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("Data validation failed:\n- " + "\n- ".join(problems))


def generate(
    rows: int, seed: int, end_date: str = "2026-12-01", drift: float = 0.0
) -> pd.DataFrame:
    """SYNTHETIC customers. `drift` > 0 shifts the population (0 = the training population)."""
    rng = np.random.default_rng(seed)
    tenure = np.clip(rng.gamma(2.0, 14.0 * (1 - 0.5 * min(drift, 1.0)), rows), 0, 240).astype(int)
    charges = np.clip(rng.normal(70 + 40 * drift, 25, rows), 5, 1000).round(2)
    tickets = rng.poisson(1.2 + 2.0 * drift, rows)
    logins = np.clip(rng.negative_binomial(3, 0.15, rows) * (1 - 0.4 * min(drift, 1.0)), 0, 5000)
    late = rng.binomial(12, min(0.07 + 0.08 * drift, 1.0), rows)
    contract = rng.choice(CATEGORICAL["contract"].values, rows, p=[0.55, 0.30, 0.15])
    payment = rng.choice(CATEGORICAL["payment_method"].values, rows, p=[0.45, 0.25, 0.20, 0.10])

    logit = (
        -1.15
        - 0.035 * tenure
        + 0.014 * (charges - 70)
        + 0.38 * tickets
        - 0.055 * logins
        + 0.45 * late
        + np.select([contract == "monthly", contract == "two_year"], [0.9, -1.2], 0.0)
        # An interaction that a linear model cannot represent
        + 1.1 * ((tickets >= 3) & (tenure < 12))
    )
    churned = rng.random(rows) < 1 / (1 + np.exp(-logit))

    logins_out = pd.Series(np.where(rng.random(rows) < 0.04, np.nan, np.floor(logins)))
    days_back = np.sort(rng.integers(0, 365, rows))[::-1]
    return pd.DataFrame(
        {
            ID: [f"C{seed}-{i:07d}" for i in range(rows)],
            TIME: (pd.Timestamp(end_date) - pd.to_timedelta(days_back, unit="D")).strftime(
                "%Y-%m-%d"
            ),
            "tenure_months": tenure,
            "monthly_charges": charges,
            "support_tickets_90d": tickets,
            "logins_30d": logins_out,
            "late_payments_12m": late,
            "contract": contract,
            "payment_method": payment,
            TARGET: churned.astype(int),
        }
    )[COLUMNS]


def load(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={ID: "string", TIME: "string"})


def validate(df: pd.DataFrame, min_rows: int = 1000) -> None:
    """Raise with every problem found, so one run reports everything that needs fixing."""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError([f"missing columns: {missing}"])

    problems: list[str] = []
    if len(df) < min_rows:
        problems.append(f"only {len(df)} rows, need at least {min_rows}")

    for name, num in NUMERIC.items():
        values = pd.to_numeric(df[name], errors="coerce")
        nulls = int(df[name].isna().sum())
        if nulls and not num.nullable:
            problems.append(f"{name}: {nulls} null values")
        if nulls > 0.3 * len(df):
            problems.append(f"{name}: more than 30% null")
        if bad := int((values.isna() & df[name].notna()).sum()):
            problems.append(f"{name}: {bad} non-numeric values")
        present = values.dropna()
        if out := int(((present < num.low) | (present > num.high)).sum()):
            problems.append(f"{name}: {out} values outside [{num.low}, {num.high}]")
        if num.integer and (frac := int((present % 1 != 0).sum())):
            problems.append(f"{name}: {frac} non-integer values")

    for name, cat in CATEGORICAL.items():
        unknown = df.loc[~df[name].isin(cat.values), name]
        if len(unknown):
            examples = sorted({str(v) for v in unknown})[:5]
            problems.append(f"{name}: {len(unknown)} unknown or null values, e.g. {examples}")

    if not df[TARGET].isin([0, 1]).all():
        problems.append(f"{TARGET}: values other than 0/1")
    elif not 0.01 <= df[TARGET].mean() <= 0.99:
        problems.append(f"{TARGET}: implausible positive rate {df[TARGET].mean():.3f}")

    dates = pd.to_datetime(df[TIME], format="%Y-%m-%d", errors="coerce")
    if bad_dates := int(dates.isna().sum()):
        problems.append(f"{TIME}: {bad_dates} invalid dates")
    if nulls := int(df[ID].isna().sum()):
        problems.append(f"{ID}: {nulls} null values")
    if dupes := int(df.duplicated([ID, TIME]).sum()):
        problems.append(f"{dupes} duplicate ({ID}, {TIME}) rows")

    if problems:
        raise DataValidationError(problems)


def fingerprint(df: pd.DataFrame) -> str:
    """Content hash that ties a model version to the exact rows it was built from."""
    return hashlib.sha256(df[COLUMNS].to_csv(index=False).encode()).hexdigest()


def split_by_time(
    df: pd.DataFrame, cfg: SplitConfig
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train on the past, test on the most recent data. A date never spans two splits."""
    dates = pd.to_datetime(df[TIME], format="%Y-%m-%d")
    ordered = dates.sort_values(ignore_index=True)
    test_start = ordered.iloc[int(len(df) * (1 - cfg.test_fraction))]
    val_start = ordered.iloc[int(len(df) * (1 - cfg.test_fraction - cfg.validation_fraction))]
    parts = (
        df.loc[dates < val_start],
        df.loc[(dates >= val_start) & (dates < test_start)],
        df.loc[dates >= test_start],
    )
    for name, part in zip(("train", "validation", "test"), parts, strict=True):
        if part[TARGET].nunique() < 2:
            raise DataValidationError([f"{name} split has {len(part)} rows and lacks both classes"])
    return parts
