"""Phase 8 chronology, leakage, determinism and output-contract tests."""

from dataclasses import replace
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from torch import nn

from analysis.feature_engineering import FEATURE_NAMES, build_features, load_merged_data
from models.deep_learning_model import (
    CompactLSTM,
    LSTMConfig,
    build_training_sequences,
    fit_training_only_scalers,
    make_inner_split,
    parameter_count,
    recursive_forecast,
    set_global_seed,
)
from models.evaluate_models import (
    PREDICTION_COLUMNS,
    evaluate_predictions,
    make_expanding_window_folds,
    validate_prediction_contract,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


class ZeroScaledForecast(nn.Module):
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.zeros(features.shape[0], dtype=features.dtype)


def test_supplied_notebook_is_preserved_as_experimental_evidence():
    path = REPO_ROOT / "analysis/experiments/featuresV2code.ipynb"
    assert path.exists()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "95a43db2323809611dab113d3268aca34cc7b84dfbfc6e9bb94421c8f5b5f99f"
    )
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert len(notebook["cells"]) == 19


def test_compact_architecture_and_fixed_initialisation():
    set_global_seed(2026)
    first = CompactLSTM(input_size=11, hidden_size=16, dropout=0.2)
    first_state = [value.detach().clone() for value in first.state_dict().values()]
    set_global_seed(2026)
    second = CompactLSTM(input_size=11, hidden_size=16, dropout=0.2)
    second_state = list(second.state_dict().values())
    assert parameter_count(first) == 1873
    assert all(torch.equal(left, right) for left, right in zip(first_state, second_state, strict=True))


def test_sequence_windows_are_monthly_and_end_on_target_month():
    result = build_features()
    sequences = build_training_sequences(result.X.iloc[:36], result.y.iloc[:36], 12)
    assert sequences.X.shape == (25, 12, 11)
    assert sequences.y.shape == (25,)
    assert all(
        target.ordinal - start.ordinal == 11
        for start, target in zip(
            sequences.window_start_periods,
            sequences.target_periods,
            strict=True,
        )
    )
    assert sequences.target_periods[0] == pd.Period("2002-12", freq="M")


def test_inner_validation_and_outer_test_are_disjoint():
    result = build_features()
    fold = make_expanding_window_folds(result.dates)[0]
    split = make_inner_split(fold, result.dates)
    assert split.inner_train_periods.max() == pd.Period("2017-12", freq="M")
    assert split.inner_validation_periods.equals(
        pd.period_range("2018-01", "2018-12", freq="M")
    )
    assert split.outer_test_periods.equals(pd.period_range("2019-01", "2019-12", freq="M"))
    assert not split.inner_validation_periods.isin(split.outer_test_periods).any()


def test_scalers_use_inner_training_rows_only():
    result = build_features()
    fold = make_expanding_window_folds(result.dates)[0]
    split = make_inner_split(fold, result.dates, validation_months=12)
    periods = pd.PeriodIndex(result.dates, freq="M")
    inner_mask = periods.isin(split.inner_train_periods)
    outer_mask = periods <= fold.origin_period
    inner_X = result.X.loc[inner_mask]
    inner_y = result.y.loc[inner_mask]
    feature_scaler, target_scaler = fit_training_only_scalers(inner_X, inner_y)
    assert np.allclose(feature_scaler.mean, inner_X.mean().to_numpy())
    assert np.isclose(target_scaler.mean[0], inner_y.mean())
    assert not np.allclose(feature_scaler.mean, result.X.loc[outer_mask].mean().to_numpy())


def test_training_sequences_stop_before_inner_validation_boundary():
    result = build_features()
    fold = make_expanding_window_folds(result.dates)[0]
    split = make_inner_split(fold, result.dates, validation_months=12)
    periods = pd.PeriodIndex(result.dates, freq="M")
    inner_mask = periods.isin(split.inner_train_periods)
    sequences = build_training_sequences(
        result.X.loc[inner_mask], result.y.loc[inner_mask], sequence_length=12
    )
    assert sequences.target_periods.max() == split.inner_train_end
    assert not sequences.target_periods.isin(split.inner_validation_periods).any()
    assert not sequences.target_periods.isin(split.outer_test_periods).any()


def test_recursive_path_never_requires_actual_2024_features():
    source = load_merged_data()
    result = build_features(source)
    feature_scaler, target_scaler = fit_training_only_scalers(result.X, result.y)
    forecasts = recursive_forecast(
        ZeroScaledForecast(),
        source,
        result,
        pd.Period("2023-12", freq="M"),
        pd.period_range("2024-01", "2024-12", freq="M"),
        feature_scaler,
        target_scaler,
        sequence_length=12,
    )
    assert forecasts.shape == (12,)
    assert np.isfinite(forecasts).all()
    assert pd.PeriodIndex(source["year_month"], freq="M").max() == pd.Period("2023-12", freq="M")


def test_recursive_path_rejects_horizon_beyond_known_exogenous_window():
    source = load_merged_data()
    result = build_features(source)
    feature_scaler, target_scaler = fit_training_only_scalers(result.X, result.y)
    with np.testing.assert_raises_regex(ValueError, "unavailable at the forecast origin"):
        recursive_forecast(
            ZeroScaledForecast(),
            source,
            result,
            pd.Period("2022-12", freq="M"),
            pd.period_range("2023-01", "2024-01", freq="M"),
            feature_scaler,
            target_scaler,
            sequence_length=12,
        )


def test_outer_test_actuals_cannot_change_recursive_forecasts():
    source = load_merged_data()
    result = build_features(source)
    fold = make_expanding_window_folds(result.dates)[0]
    feature_scaler, target_scaler = fit_training_only_scalers(result.X, result.y)
    baseline = recursive_forecast(
        ZeroScaledForecast(),
        source,
        result,
        fold.origin_period,
        fold.validation_periods,
        feature_scaler,
        target_scaler,
        sequence_length=12,
    )
    tampered = build_features(source)
    validation_dates = fold.validation_periods.to_timestamp()
    tampered.y.loc[validation_dates] = 1_000_000.0
    repeated = recursive_forecast(
        ZeroScaledForecast(),
        source,
        tampered,
        fold.origin_period,
        fold.validation_periods,
        feature_scaler,
        target_scaler,
        sequence_length=12,
    )
    assert np.array_equal(baseline, repeated)


def test_default_configuration_matches_approved_compact_design():
    config = LSTMConfig()
    assert config.sequence_length == 12
    assert config.hidden_size == 16
    assert config.dropout == 0.2
    assert config.learning_rate == 0.001
    assert config.weight_decay == 0.0001
    assert config.gradient_clip == 1.0
    assert config.maximum_epochs == 300
    assert config.early_stopping_patience == 20
    assert config.inner_validation_months == 12
    assert replace(config, seed=2027).seed == 2027


def test_saved_outputs_align_with_classical_folds_and_metrics():
    result = build_features()
    folds = make_expanding_window_folds(result.dates)
    predictions = pd.read_csv(
        REPO_ROOT / "outputs/predictions/deep_learning_backtest_predictions.csv"
    )
    classical = pd.read_csv(
        REPO_ROOT / "outputs/predictions/classical_backtest_predictions.csv"
    )
    fold_metrics = pd.read_csv(REPO_ROOT / "outputs/metrics/deep_learning_fold_metrics.csv")
    summary = json.loads(
        (REPO_ROOT / "outputs/metrics/deep_learning_summary_metrics.json").read_text()
    )
    hyperparameters = json.loads(
        (REPO_ROOT / "outputs/metrics/deep_learning_hyperparameters.json").read_text()
    )
    validate_prediction_contract(predictions, folds, model_name="lstm")
    recomputed_folds, recomputed_summary = evaluate_predictions(
        predictions, result.y, folds, model_name="lstm"
    )
    assert predictions.shape == (60, 9)
    assert predictions.columns.tolist() == PREDICTION_COLUMNS
    assert predictions["prediction_month"].tolist() == classical["prediction_month"].tolist()
    assert fold_metrics.shape == (5, 11)
    assert np.allclose(
        fold_metrics[["rmse", "mae", "mase"]],
        recomputed_folds[["rmse", "mae", "mase"]],
        atol=1e-10,
    )
    for metric in ["rmse", "mae", "mase"]:
        assert np.isclose(summary[metric], recomputed_summary[metric], atol=1e-10)
    assert hyperparameters["features"] == list(FEATURE_NAMES)
    assert hyperparameters["architecture"]["trainable_parameters"] == 1873
    assert len(hyperparameters["fold_training"]) == 5
    assert all(record["best_state_restored"] for record in hyperparameters["fold_training"])
    assert all(
        record["scaler_fit_end"] == record["inner_train_end"]
        and record["inner_validation_end"] < record["outer_test_start"]
        for record in hyperparameters["fold_training"]
    )
    assert hyperparameters["leakage_controls"]["actual_2024_predictor_access"] is False
    assert hyperparameters["leakage_controls"]["maximum_source_month"] == "2023-12"
    assert predictions["prediction_month"].max() == "2023-12"
    assert len(summary["seed_stability"]) == 3
    assert summary["fixed_seed_replay"]["reproduced_within_tolerance"] is True
    assert summary["fixed_seed_replay"]["maximum_absolute_forecast_difference"] <= 1e-8


def test_required_deep_learning_figures_exist_and_are_decision_relevant():
    for filename in [
        "training_history.png",
        "actual_vs_forecast.png",
        "residuals_over_time.png",
        "residual_acf.png",
    ]:
        path = REPO_ROOT / "outputs/figures/deep_learning" / filename
        assert path.exists()
        assert path.stat().st_size > 10_000
