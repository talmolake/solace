"""
Sanity check on the final predictions CSV before submission.
Run: pytest tests/test_prediction_format.py
"""

import json
from pathlib import Path

import pandas as pd
import pytest

PREDICTIONS_PATH = "outputs/predictions/best_model_2024_forecast.csv"
MODEL_DECISION_PATH = Path("outputs/metrics/model_selection_decision.json")


def phase_10_not_approved() -> bool:
    if not MODEL_DECISION_PATH.exists():
        return True
    decision = json.loads(MODEL_DECISION_PATH.read_text(encoding="utf-8"))
    return not decision.get("forecast_generation_approved", False)


pytestmark = pytest.mark.skipif(
    phase_10_not_approved(),
    reason="Phase 10 is blocked until the reviewed model decision approves forecasting",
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
