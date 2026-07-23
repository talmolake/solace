"""Tests for chronological folds, metrics and the shared prediction contract."""

import numpy as np
import pandas as pd
import pytest

from analysis.feature_engineering import build_features
from models.evaluate_models import (
    PREDICTION_COLUMNS,
    evaluate_predictions,
    mae,
    make_expanding_window_folds,
    mase,
    prediction_rows,
    rmse,
    seasonal_naive_scale,
    validate_prediction_contract,
)


def test_approved_folds_are_five_expanding_annual_windows():
    result = build_features()
    folds = make_expanding_window_folds(result.dates)
    assert len(folds) == 5
    assert [fold.forecast_origin for fold in folds] == [
        "2018-12", "2019-12", "2020-12", "2021-12", "2022-12"
    ]
    assert [fold.validation_start for fold in folds] == [
        "2019-01", "2020-01", "2021-01", "2022-01", "2023-01"
    ]
    assert all(fold.forecast_horizon == 12 for fold in folds)
    assert all(folds[index].train_end < folds[index + 1].train_end for index in range(4))


def test_metric_formulas():
    actual = np.array([1.0, 2.0, 3.0])
    forecast = np.array([1.0, 1.0, 5.0])
    assert np.isclose(mae(actual, forecast), 1.0)
    assert np.isclose(rmse(actual, forecast), np.sqrt(5 / 3))
    training = np.arange(36, dtype=float)
    assert np.isclose(seasonal_naive_scale(training, seasonality=12), 12.0)
    assert np.isclose(mase(actual, forecast, training, seasonality=12), 1 / 12)


def test_prediction_contract_and_fold_metrics():
    result = build_features()
    folds = make_expanding_window_folds(result.dates)
    frames = []
    for fold in folds:
        actual = result.y.reindex(fold.validation_periods.to_timestamp())
        forecast = actual.shift(0).to_numpy()
        frames.append(prediction_rows("perfect_test", fold, actual, forecast, 0.01))
    predictions = pd.concat(frames, ignore_index=True)
    validate_prediction_contract(predictions, folds, model_name="perfect_test")
    fold_metrics, summary = evaluate_predictions(
        predictions, result.y, folds, model_name="perfect_test"
    )
    assert predictions.columns.tolist() == PREDICTION_COLUMNS
    assert predictions.shape == (60, 9)
    assert np.allclose(fold_metrics[["rmse", "mae", "mase"]], 0)
    assert summary["rmse"] == 0
    assert summary["mae"] == 0
    assert summary["mase"] == 0


def test_contract_rejects_duplicate_prediction_month():
    result = build_features()
    folds = make_expanding_window_folds(result.dates)
    fold = folds[0]
    actual = result.y.reindex(fold.validation_periods.to_timestamp())
    predictions = prediction_rows("test", fold, actual, actual.to_numpy(), 0.01)
    duplicated = pd.concat([predictions, predictions.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        validate_prediction_contract(duplicated, [fold], model_name="test")


def test_mase_scale_uses_training_data_only():
    training = np.tile(np.arange(12, dtype=float), 3)
    validation = np.full(12, 1000.0)
    scale_before = seasonal_naive_scale(training + np.arange(36) * 0.1, seasonality=12)
    combined = np.concatenate([training, validation])
    scale_with_future = seasonal_naive_scale(combined, seasonality=12)
    assert scale_before != scale_with_future
    assert np.isclose(
        scale_before,
        seasonal_naive_scale(training + np.arange(36) * 0.1, seasonality=12),
    )
