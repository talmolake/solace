"""
Sanity check on the final predictions CSV before submission.
Run: pytest tests/test_prediction_format.py
"""

import pandas as pd
import pytest
from pathlib import Path

PREDICTIONS_PATH = "outputs/predictions/best_model_2024_forecast.csv"
MODEL_DECISION_PATH = Path("outputs/metrics/model_selection_decision.json")


pytestmark = pytest.mark.skipif(
    not MODEL_DECISION_PATH.exists(),
    reason="Phase 10 is blocked until valid deep-learning results select a winner",
)


def test_file_exists():
    import os
    assert os.path.exists(PREDICTIONS_PATH), "Predictions CSV is missing"


def test_has_twelve_rows():
    df = pd.read_csv(PREDICTIONS_PATH)
    assert len(df) == 12, f"Expected 12 monthly rows, got {len(df)}"


def test_covers_2024():
    df = pd.read_csv(PREDICTIONS_PATH)
    months = pd.to_datetime(df["month"]).dt.year.unique()
    assert list(months) == [2024], f"Expected only 2024 dates, got {months}"


def test_no_missing_values():
    df = pd.read_csv(PREDICTIONS_PATH)
    assert df.isnull().sum().sum() == 0, "Predictions CSV has missing values"
