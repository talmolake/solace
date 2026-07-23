"""Tests for the Phase 5 benchmark and saved classical outputs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.feature_engineering import build_features, load_merged_data
from models.classical_model import (
    SAFE_EXOGENOUS_COLUMNS,
    seasonal_naive_forecaster,
)
from models.evaluate_models import PREDICTION_COLUMNS, make_expanding_window_folds


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_seasonal_naive_uses_same_month_previous_year():
    source = load_merged_data()
    result = build_features(source)
    fold = make_expanding_window_folds(result.dates)[0]
    train = result.y.loc[:fold.origin_period.to_timestamp()]
    forecast = seasonal_naive_forecaster(fold, train, source, result)
    expected = result.y.reindex(
        (fold.validation_periods - 12).to_timestamp()
    ).to_numpy()
    assert np.allclose(forecast, expected)


def test_exogenous_candidates_are_lag_12_only():
    assert len(SAFE_EXOGENOUS_COLUMNS) == 4
    assert all(column.endswith("lag12") for column in SAFE_EXOGENOUS_COLUMNS)


def test_saved_classical_outputs_have_expected_shapes_and_contract():
    baseline = pd.read_csv(REPO_ROOT / "outputs/metrics/seasonal_naive_fold_metrics.csv")
    classical = pd.read_csv(REPO_ROOT / "outputs/metrics/classical_fold_metrics.csv")
    predictions = pd.read_csv(
        REPO_ROOT / "outputs/predictions/classical_backtest_predictions.csv"
    )
    candidates = pd.read_csv(
        REPO_ROOT / "outputs/metrics/classical_candidate_comparison.csv"
    )
    assert baseline.shape == (5, 11)
    assert classical.shape == (5, 11)
    assert predictions.shape == (60, 9)
    assert predictions.columns.tolist() == PREDICTION_COLUMNS
    assert candidates.shape == (3, 8)
    assert predictions["forecast"].notna().all()
    assert predictions["prediction_month"].is_unique


def test_saved_summary_and_hyperparameters_are_consistent():
    summary = json.loads(
        (REPO_ROOT / "outputs/metrics/classical_summary_metrics.json").read_text()
    )
    hyperparameters = json.loads(
        (REPO_ROOT / "outputs/metrics/classical_hyperparameters.json").read_text()
    )
    assert summary["model_name"] in {"sarima", "sarimax_safe_exog"}
    assert hyperparameters["selected_model"] == summary["model_name"]
    assert len(hyperparameters["sarima_per_fold"]) == 5
    assert len(hyperparameters["sarimax_per_fold"]) == 5
    assert summary["validation_observations"] == 60
    assert all(metric in summary for metric in ["rmse", "mae", "mase"])


def test_required_figures_exist_and_are_nonempty():
    for filename in [
        "actual_vs_forecast.png",
        "residuals_over_time.png",
        "residual_distribution.png",
        "residual_acf.png",
    ]:
        path = REPO_ROOT / "outputs/figures/classical" / filename
        assert path.exists()
        assert path.stat().st_size > 10_000
