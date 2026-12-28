import pandas as pd
import pytest

from churnops import data
from churnops.config import SplitConfig
from churnops.schema import TIME


@pytest.fixture
def df():
    return data.generate(3000, seed=3)


def test_generated_data_is_valid_and_reproducible(df):
    data.validate(df)
    pd.testing.assert_frame_equal(df, data.generate(3000, seed=3))


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("tenure_months", -1, "outside"),
        ("tenure_months", 1.5, "non-integer"),
        ("monthly_charges", None, "null"),
        ("contract", "weekly", "weekly"),
        ("churned", 2, "other than 0/1"),
        ("snapshot_date", "01/02/2026", "invalid dates"),
        ("customer_id", None, "customer_id: 1 null"),
    ],
)
def test_bad_value_is_rejected(df, column, value, message):
    df[column] = df[column].astype("object")
    df.loc[5, column] = value
    with pytest.raises(data.DataValidationError, match=message):
        data.validate(df)


def test_every_problem_is_reported_at_once(df):
    df.loc[0, "tenure_months"] = -1
    df = pd.concat([df, df.iloc[[7]]])
    with pytest.raises(data.DataValidationError) as err:
        data.validate(df)
    assert len(err.value.problems) == 2


def test_missing_column_is_rejected(df):
    with pytest.raises(data.DataValidationError, match="missing columns"):
        data.validate(df.drop(columns="contract"))


def test_split_is_ordered_in_time_without_overlap(df):
    split = SplitConfig(validation_fraction=0.2, test_fraction=0.2)
    train, val, test = data.split_by_time(df, split)
    assert train[TIME].max() < val[TIME].min()
    assert val[TIME].max() < test[TIME].min()
    assert len(train) + len(val) + len(test) == len(df)


def test_fingerprint_changes_with_content(df):
    before = data.fingerprint(df)
    df.loc[0, "monthly_charges"] += 1
    assert data.fingerprint(df) != before
