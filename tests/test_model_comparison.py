"""Contracts for the frozen Phase 9 SARIMA/LSTM comparison."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = REPO_ROOT / "outputs" / "metrics"
FIGURES_DIR = REPO_ROOT / "outputs" / "figures" / "comparison"
FROZEN_INPUTS = {
    "models/classical_model.py": "9bbebb1b10fa6d55241db9e9de62d546f8e4d6d96ab8f792274512c183e61af6",
    "models/deep_learning_model.py": "76515a7a76d2a319789d2c7aff87c9009039d1f7911b65974979f2318a12c977",
    "outputs/predictions/classical_backtest_predictions.csv": "f0658d21b09a2b60da7ef3ddf5e6bab5dee313962bac6c2c255b6ef45105fed0",
    "outputs/predictions/deep_learning_backtest_predictions.csv": "648ce245e38bd8231c3599586ec505d8f8fc0591388e10b8ef85c7e74d3da7bf",
}


def _decision() -> dict[str, object]:
    return json.loads(
        (METRICS_DIR / "model_selection_decision.json").read_text(encoding="utf-8")
    )


def test_frozen_phase_8_inputs_are_unchanged():
    for relative_path, expected_hash in FROZEN_INPUTS.items():
        observed = hashlib.sha256((REPO_ROOT / relative_path).read_bytes()).hexdigest()
        assert observed == expected_hash


def test_comparison_outputs_have_exact_contracts():
    aggregate = pd.read_csv(METRICS_DIR / "model_comparison.csv")
    folds = pd.read_csv(METRICS_DIR / "model_fold_comparison.csv")
    paired = pd.read_csv(METRICS_DIR / "paired_error_analysis.csv")
    assert aggregate.shape == (2, 19)
    assert folds.shape == (5, 14)
    assert paired.shape == (60, 20)
    assert aggregate["model_name"].tolist() == ["sarima", "lstm"]
    assert paired[["fold", "forecast_origin", "prediction_month"]].duplicated().sum() == 0
    assert paired["prediction_month"].min() == "2019-01"
    assert paired["prediction_month"].max() == "2023-12"


def test_aggregate_metrics_are_recalculated_from_paired_predictions():
    aggregate = pd.read_csv(METRICS_DIR / "model_comparison.csv").set_index("model_name")
    paired = pd.read_csv(METRICS_DIR / "paired_error_analysis.csv")
    for model in ["sarima", "lstm"]:
        error = paired[f"{model}_error"].to_numpy(dtype=float)
        assert np.isclose(aggregate.loc[model, "rmse"], np.sqrt(np.mean(error**2)))
        assert np.isclose(aggregate.loc[model, "mae"], np.mean(np.abs(error)))
    assert np.isclose(aggregate.loc["sarima", "rmse"], 4.367543599987398)
    assert np.isclose(aggregate.loc["lstm", "rmse"], 4.221096272458079)
    assert np.isclose(aggregate.loc["sarima", "mae"], 3.1133358097880732)
    assert np.isclose(aggregate.loc["lstm", "mae"], 3.1410327387586787)
    assert np.isclose(aggregate.loc["sarima", "mase"], 0.7684199688927791)
    assert np.isclose(aggregate.loc["lstm", "mase"], 0.7735425264815792)


def test_fold_and_paired_evidence_preserve_mixed_result():
    folds = pd.read_csv(METRICS_DIR / "model_fold_comparison.csv")
    paired = pd.read_csv(METRICS_DIR / "paired_error_analysis.csv")
    assert folds["rmse_winner"].tolist() == ["sarima", "lstm", "lstm", "sarima", "lstm"]
    assert folds["mae_winner"].tolist() == folds["rmse_winner"].tolist()
    assert folds["mase_winner"].tolist() == folds["rmse_winner"].tolist()
    assert (paired["absolute_error_winner"] == "sarima").sum() == 30
    assert (paired["absolute_error_winner"] == "lstm").sum() == 30
    assert paired["high_inflation"].sum() == 15
    assert paired["volatile_period"].sum() == 15
    assert paired["recent_period_2022_2023"].sum() == 24


def test_decision_uses_primary_seed_and_preserves_qualified_selection():
    decision = _decision()
    assert decision["comparability"]["passed"] is True
    assert decision["comparability"]["maximum_actual_difference"] == 0.0
    assert decision["comparability"]["actual_2024_information_used"] is False
    assert decision["authoritative_lstm_seed"] == 2026
    assert decision["lstm_seed_sensitivity"]["official_score_uses_seed"] == 2026
    assert decision["lstm_seed_sensitivity"]["best_seed_not_used_for_selection"] is True
    assert decision["selected_model"] == "lstm"
    assert decision["statistical_superiority_claimed"] is False
    assert decision["forecast_generation_approved"] is True
    assert decision["phase"] == 10
    assert decision["output_contract"]["final_2024_forecast_generated"] is True
    dm = decision["paired_statistical_evidence"]["dm_style_test"]
    bootstrap = decision["paired_statistical_evidence"]["moving_block_bootstrap"]
    assert np.isclose(dm["two_sided_p_value"], 0.5292852102885699)
    assert dm["statistically_significant_at_5_percent"] is False
    assert bootstrap["confidence_interval_95_percent"][0] < 0
    assert bootstrap["confidence_interval_95_percent"][1] > 0
    assert bootstrap["interval_excludes_zero"] is False


def test_comparison_figures_are_report_ready():
    expected = {
        "model_metric_comparison.png",
        "fold_performance_comparison.png",
        "actual_vs_predictions.png",
        "error_difference_over_time.png",
    }
    observed = {path.name for path in FIGURES_DIR.glob("*.png")}
    assert observed == expected | {"final_2024_forecast.png"}
    assert all((FIGURES_DIR / name).stat().st_size > 10_000 for name in expected)
