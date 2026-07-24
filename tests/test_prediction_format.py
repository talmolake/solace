"""Submission-schema checks for the approved Phase 10 forecast."""

from pathlib import Path

import pandas as pd


PREDICTIONS_PATH = Path("outputs/predictions/final_2024_forecast.csv")
EXPECTED_MONTHS = [f"2024-{month:02d}" for month in range(1, 13)]


def test_file_exists():
    assert PREDICTIONS_PATH.exists(), "Predictions CSV is missing"


def test_has_twelve_rows():
    df = pd.read_csv(PREDICTIONS_PATH)
    assert len(df) == 12, f"Expected 12 monthly rows, got {len(df)}"


def test_covers_2024():
    df = pd.read_csv(PREDICTIONS_PATH)
    assert list(df.columns) == ["year_month", "forecast"]
    assert df["year_month"].tolist() == EXPECTED_MONTHS
    assert not df["year_month"].duplicated().any()


def test_no_missing_values():
    df = pd.read_csv(PREDICTIONS_PATH)
    assert df.isnull().sum().sum() == 0, "Predictions CSV has missing values"
    assert pd.api.types.is_numeric_dtype(df["forecast"])
