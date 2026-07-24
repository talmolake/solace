"""Phase 9 comparison of the frozen SARIMA and primary-seed LSTM outputs.

This module never refits either model. It validates the two approved prediction
artifacts, recalculates all metrics from their common 60 months, performs
paired supporting analyses, selects the evidence-based winner, and writes only
Phase 9 comparison evidence. It does not generate a 2024 forecast.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import os
import sys
import tempfile


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "team-solace-mpl")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox

from analysis.feature_engineering import build_features, load_merged_data
from models.evaluate_models import (
    evaluate_predictions,
    make_expanding_window_folds,
    validate_prediction_contract,
    write_summary_json,
)


METRICS_DIR = REPO_ROOT / "outputs" / "metrics"
PREDICTIONS_DIR = REPO_ROOT / "outputs" / "predictions"
FIGURES_DIR = REPO_ROOT / "outputs" / "figures" / "comparison"

SARIMA_PREDICTIONS = PREDICTIONS_DIR / "classical_backtest_predictions.csv"
LSTM_PREDICTIONS = PREDICTIONS_DIR / "deep_learning_backtest_predictions.csv"
SARIMA_SUMMARY = METRICS_DIR / "classical_summary_metrics.json"
LSTM_SUMMARY = METRICS_DIR / "deep_learning_summary_metrics.json"
SARIMA_HYPERPARAMETERS = METRICS_DIR / "classical_hyperparameters.json"
LSTM_HYPERPARAMETERS = METRICS_DIR / "deep_learning_hyperparameters.json"

FROZEN_INPUT_SHA256 = {
    "models/classical_model.py": "9bbebb1b10fa6d55241db9e9de62d546f8e4d6d96ab8f792274512c183e61af6",
    "models/deep_learning_model.py": "7bab4e27156ada753417068d0aa6ef0f35c63317bf616fee7ad4771aa8a89ab1",
    "outputs/predictions/classical_backtest_predictions.csv": "f0658d21b09a2b60da7ef3ddf5e6bab5dee313962bac6c2c255b6ef45105fed0",
    "outputs/predictions/deep_learning_backtest_predictions.csv": "648ce245e38bd8231c3599586ec505d8f8fc0591388e10b8ef85c7e74d3da7bf",
}

MODEL_COMPARISON_PATH = METRICS_DIR / "model_comparison.csv"
FOLD_COMPARISON_PATH = METRICS_DIR / "model_fold_comparison.csv"
PAIRED_ANALYSIS_PATH = METRICS_DIR / "paired_error_analysis.csv"
DECISION_PATH = METRICS_DIR / "model_selection_decision.json"

JOIN_KEYS = ["fold", "forecast_origin", "prediction_month"]
SARIMA = "sarima"
LSTM = "lstm"
MODEL_LABELS = {SARIMA: "SARIMA", LSTM: "LSTM"}
COLORS = {SARIMA: "#2F5D8A", LSTM: "#C28E2C"}
INK = "#1F2937"
GREY = "#6B7280"
LIGHT_GREY = "#E5E7EB"


@dataclass(frozen=True)
class ComparisonConfig:
    authoritative_lstm_seed: int = 2026
    high_inflation_quantile: float = 0.75
    volatility_quantile: float = 0.75
    dm_hac_lag: int = 11
    forecast_horizon: int = 12
    bootstrap_block_length: int = 12
    bootstrap_replications: int = 20_000
    bootstrap_seed: int = 2029


def raw_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _winner(first: float, second: float, tolerance: float = 1e-12) -> str:
    if np.isclose(first, second, atol=tolerance, rtol=0.0):
        return "tie"
    return SARIMA if first < second else LSTM


def _load_prediction(
    path: Path,
    expected_model: str,
    folds,
) -> pd.DataFrame:
    frame = pd.read_csv(path)
    validate_prediction_contract(frame, folds, model_name=expected_model)
    if set(frame["status"]) != {"success"}:
        raise ValueError(f"{expected_model} prediction artifact is not fully successful")
    return frame


def validate_comparability() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, object],
]:
    """Validate the comparison gate before calculating or selecting anything."""
    for relative_path, expected_hash in FROZEN_INPUT_SHA256.items():
        observed_hash = raw_sha256(REPO_ROOT / relative_path)
        if observed_hash != expected_hash:
            raise ValueError(
                f"Frozen Phase 8 input changed: {relative_path}; comparison stopped"
            )
    source = load_merged_data()
    features = build_features(source)
    folds = make_expanding_window_folds(features.dates)
    sarima = _load_prediction(SARIMA_PREDICTIONS, SARIMA, folds)
    lstm = _load_prediction(LSTM_PREDICTIONS, LSTM, folds)

    if not sarima[JOIN_KEYS].equals(lstm[JOIN_KEYS]):
        raise ValueError("Prediction keys differ; the models are not comparable")
    if not np.array_equal(
        sarima["actual"].to_numpy(dtype=float),
        lstm["actual"].to_numpy(dtype=float),
    ):
        raise ValueError("Actual values differ across model prediction artifacts")

    target_by_period = features.y.copy()
    target_by_period.index = pd.PeriodIndex(target_by_period.index, freq="M")
    periods = pd.PeriodIndex(sarima["prediction_month"], freq="M")
    expected_actual = target_by_period.reindex(periods).to_numpy(dtype=float)
    if not np.array_equal(sarima["actual"].to_numpy(dtype=float), expected_actual):
        raise ValueError("Prediction actuals do not match the authoritative target")

    sarima_folds, sarima_metrics = evaluate_predictions(
        sarima, features.y, folds, model_name=SARIMA
    )
    lstm_folds, lstm_metrics = evaluate_predictions(
        lstm, features.y, folds, model_name=LSTM
    )
    saved_sarima = _read_json(SARIMA_SUMMARY)
    saved_lstm = _read_json(LSTM_SUMMARY)
    for metric in ["rmse", "mae", "mase"]:
        if not np.isclose(sarima_metrics[metric], saved_sarima[metric], atol=1e-10):
            raise ValueError(f"Recomputed SARIMA {metric} differs from its frozen summary")
        if not np.isclose(lstm_metrics[metric], saved_lstm[metric], atol=1e-10):
            raise ValueError(f"Recomputed LSTM {metric} differs from its frozen summary")

    lstm_hyperparameters = _read_json(LSTM_HYPERPARAMETERS)
    sarima_hyperparameters = _read_json(SARIMA_HYPERPARAMETERS)
    if lstm_hyperparameters["configuration"]["seed"] != 2026:
        raise ValueError("The frozen LSTM artifact is not the predefined primary seed")
    if lstm_hyperparameters["leakage_controls"]["actual_2024_predictor_access"]:
        raise ValueError("The LSTM artifact reports actual 2024 predictor access")
    if sarima_hyperparameters["safe_exogenous_features"]:
        raise ValueError("The selected SARIMA unexpectedly uses exogenous predictors")

    max_prediction_month = max(sarima["prediction_month"].max(), lstm["prediction_month"].max())
    max_source_month = str(pd.PeriodIndex(source["year_month"], freq="M").max())
    if max_prediction_month > "2023-12" or max_source_month > "2023-12":
        raise ValueError("Phase 9 comparison must not use actual 2024 information")

    merged = sarima.merge(
        lstm,
        on=JOIN_KEYS,
        how="inner",
        suffixes=("_sarima", "_lstm"),
        validate="one_to_one",
    )
    if len(merged) != 60:
        raise ValueError("Paired comparison must contain exactly 60 common months")

    comparison_checks = {
        "passed": True,
        "target": features.y.name,
        "same_target": features.y.name == "bwa_food_inflation",
        "same_outer_folds": sarima["fold"].tolist() == lstm["fold"].tolist(),
        "folds": len(folds),
        "same_forecast_horizon": all(fold.forecast_horizon == 12 for fold in folds),
        "forecast_horizon_months": 12,
        "same_prediction_keys": True,
        "same_prediction_months": sarima["prediction_month"].tolist()
        == lstm["prediction_month"].tolist(),
        "same_actual_values": True,
        "maximum_actual_difference": 0.0,
        "same_metric_implementation": "models.evaluate_models.evaluate_predictions",
        "recomputed_metrics_match_frozen_summaries": True,
        "prediction_rows_per_model": 60,
        "prediction_period": [sarima["prediction_month"].min(), max_prediction_month],
        "maximum_source_month": max_source_month,
        "actual_2024_information_used": False,
        "forecast_safe_assumptions": {
            "sarima": "univariate recursive SARIMA; no future exogenous inputs",
            "lstm": "recursive target features and only lag-12 exogenous values known at origin",
        },
    }
    fold_metrics = pd.concat([sarima_folds, lstm_folds], ignore_index=True)
    summaries = {SARIMA: sarima_metrics, LSTM: lstm_metrics}
    return merged, fold_metrics, features.y, {
        "checks": comparison_checks,
        "summaries": summaries,
        "saved_lstm": saved_lstm,
        "sarima_hyperparameters": sarima_hyperparameters,
        "lstm_hyperparameters": lstm_hyperparameters,
    }


def _sarima_parameter_range(hyperparameters: dict[str, object]) -> tuple[int, int]:
    counts = []
    for record in hyperparameters["sarima_per_fold"]:
        p, _, q = record["order"]
        seasonal_p, _, seasonal_q, _ = record["seasonal_order"]
        trend_parameters = 0 if record["trend"] == "n" else 1
        counts.append(p + q + seasonal_p + seasonal_q + trend_parameters + 1)
    return min(counts), max(counts)


def aggregate_comparison(
    merged: pd.DataFrame,
    fold_metrics: pd.DataFrame,
    metadata: dict[str, object],
) -> pd.DataFrame:
    sarima_min, sarima_max = _sarima_parameter_range(metadata["sarima_hyperparameters"])
    lstm_parameters = metadata["lstm_hyperparameters"]["architecture"][
        "trainable_parameters"
    ]
    rows = []
    for model, suffix in [(SARIMA, "sarima"), (LSTM, "lstm")]:
        summary = metadata["summaries"][model]
        residual = merged[f"residual_{suffix}"].to_numpy(dtype=float)
        ljung_box = acorr_ljungbox(residual, lags=[12], return_df=True).iloc[0]
        model_folds = fold_metrics.loc[fold_metrics["model_name"] == model]
        if model == SARIMA:
            complexity = "compact statistical model; training-only AIC choice among five candidates"
            parameter_min, parameter_max = sarima_min, sarima_max
            parameter_basis = "estimated coefficients including innovation variance"
            primary_seed = "not applicable"
        else:
            complexity = "one-layer 16-unit LSTM with dropout and linear output head"
            parameter_min = parameter_max = int(lstm_parameters)
            parameter_basis = "trainable neural-network parameters"
            primary_seed = "2026"
        rows.append(
            {
                "model_name": model,
                "comparison_role": "frozen authoritative result",
                "primary_seed": primary_seed,
                "rmse": float(summary["rmse"]),
                "mae": float(summary["mae"]),
                "mase": float(summary["mase"]),
                "residual_mean": float(residual.mean()),
                "residual_standard_deviation": float(residual.std(ddof=1)),
                "maximum_absolute_error": float(np.abs(residual).max()),
                "ljung_box_lag12_statistic": float(ljung_box["lb_stat"]),
                "ljung_box_lag12_p_value": float(ljung_box["lb_pvalue"]),
                "runtime_seconds": float(summary["runtime_seconds"]),
                "fold_rmse_mean": float(model_folds["rmse"].mean()),
                "fold_rmse_standard_deviation": float(model_folds["rmse"].std(ddof=1)),
                "fold_rmse_coefficient_of_variation": float(
                    model_folds["rmse"].std(ddof=1) / model_folds["rmse"].mean()
                ),
                "model_complexity": complexity,
                "parameter_count_min": parameter_min,
                "parameter_count_max": parameter_max,
                "parameter_count_basis": parameter_basis,
            }
        )
    return pd.DataFrame(rows)


def fold_comparison(
    merged: pd.DataFrame,
    fold_metrics: pd.DataFrame,
) -> pd.DataFrame:
    sarima = fold_metrics.loc[fold_metrics["model_name"] == SARIMA].set_index("fold")
    lstm = fold_metrics.loc[fold_metrics["model_name"] == LSTM].set_index("fold")
    sarima_sse = merged.groupby("fold")["residual_sarima"].apply(
        lambda values: float(np.square(values).sum())
    )
    lstm_sse = merged.groupby("fold")["residual_lstm"].apply(
        lambda values: float(np.square(values).sum())
    )
    rows = []
    for fold in sorted(sarima.index):
        rows.append(
            {
                "fold": int(fold),
                "forecast_origin": sarima.loc[fold, "forecast_origin"],
                "forecast_year": int(str(sarima.loc[fold, "validation_start"])[:4]),
                "sarima_rmse": float(sarima.loc[fold, "rmse"]),
                "lstm_rmse": float(lstm.loc[fold, "rmse"]),
                "rmse_winner": _winner(sarima.loc[fold, "rmse"], lstm.loc[fold, "rmse"]),
                "sarima_mae": float(sarima.loc[fold, "mae"]),
                "lstm_mae": float(lstm.loc[fold, "mae"]),
                "mae_winner": _winner(sarima.loc[fold, "mae"], lstm.loc[fold, "mae"]),
                "sarima_mase": float(sarima.loc[fold, "mase"]),
                "lstm_mase": float(lstm.loc[fold, "mase"]),
                "mase_winner": _winner(sarima.loc[fold, "mase"], lstm.loc[fold, "mase"]),
                "sarima_squared_error_share": float(sarima_sse.loc[fold] / sarima_sse.sum()),
                "lstm_squared_error_share": float(lstm_sse.loc[fold] / lstm_sse.sum()),
            }
        )
    return pd.DataFrame(rows)


def _segment_metrics(frame: pd.DataFrame, mask: pd.Series) -> dict[str, object]:
    subset = frame.loc[mask]
    sarima_error = subset["sarima_error"].to_numpy(dtype=float)
    lstm_error = subset["lstm_error"].to_numpy(dtype=float)
    sarima_wins = int((subset["sarima_absolute_error"] < subset["lstm_absolute_error"]).sum())
    lstm_wins = int((subset["lstm_absolute_error"] < subset["sarima_absolute_error"]).sum())
    ties = int(len(subset) - sarima_wins - lstm_wins)
    return {
        "observations": int(len(subset)),
        "sarima_rmse": float(np.sqrt(np.mean(np.square(sarima_error)))),
        "lstm_rmse": float(np.sqrt(np.mean(np.square(lstm_error)))),
        "rmse_winner": _winner(
            np.sqrt(np.mean(np.square(sarima_error))),
            np.sqrt(np.mean(np.square(lstm_error))),
        ),
        "sarima_mae": float(np.mean(np.abs(sarima_error))),
        "lstm_mae": float(np.mean(np.abs(lstm_error))),
        "mae_winner": _winner(np.mean(np.abs(sarima_error)), np.mean(np.abs(lstm_error))),
        "sarima_monthly_wins": sarima_wins,
        "lstm_monthly_wins": lstm_wins,
        "ties": ties,
    }


def _dm_style_test(loss_difference: np.ndarray, config: ComparisonConfig) -> dict[str, object]:
    """Horizon-adjusted DM-style test with Bartlett Newey-West covariance."""
    difference = np.asarray(loss_difference, dtype=float)
    observations = len(difference)
    centered = difference - difference.mean()
    long_run_variance = float(np.dot(centered, centered) / observations)
    for lag in range(1, config.dm_hac_lag + 1):
        covariance = float(np.dot(centered[lag:], centered[:-lag]) / observations)
        weight = 1.0 - lag / (config.dm_hac_lag + 1)
        long_run_variance += 2.0 * weight * covariance
    if long_run_variance <= 0:
        raise ValueError("DM-style HAC long-run variance is not positive")
    unadjusted = float(difference.mean() / np.sqrt(long_run_variance / observations))
    correction = float(
        np.sqrt(
            (
                observations
                + 1
                - 2 * config.forecast_horizon
                + config.forecast_horizon * (config.forecast_horizon - 1) / observations
            )
            / observations
        )
    )
    statistic = unadjusted * correction
    p_value = float(2.0 * stats.t.sf(abs(statistic), df=observations - 1))
    return {
        "loss_difference": "SARIMA squared error minus LSTM squared error; positive favors LSTM",
        "mean_loss_difference": float(difference.mean()),
        "hac_lag": config.dm_hac_lag,
        "horizon_small_sample_correction": correction,
        "statistic": statistic,
        "two_sided_p_value": p_value,
        "statistically_significant_at_5_percent": p_value < 0.05,
        "interpretation": (
            "paired squared-error difference is not statistically decisive"
            if p_value >= 0.05
            else "paired squared-error difference is statistically significant"
        ),
    }


def _moving_block_bootstrap(
    loss_difference: np.ndarray,
    config: ComparisonConfig,
) -> dict[str, object]:
    difference = np.asarray(loss_difference, dtype=float)
    block_length = config.bootstrap_block_length
    blocks = np.stack(
        [difference[start : start + block_length] for start in range(len(difference) - block_length + 1)]
    )
    blocks_per_sample = int(np.ceil(len(difference) / block_length))
    generator = np.random.default_rng(config.bootstrap_seed)
    bootstrap_means = np.empty(config.bootstrap_replications, dtype=float)
    for replication in range(config.bootstrap_replications):
        selected = generator.integers(0, len(blocks), size=blocks_per_sample)
        bootstrap_means[replication] = blocks[selected].ravel()[: len(difference)].mean()
    lower, median, upper = np.quantile(bootstrap_means, [0.025, 0.5, 0.975])
    two_sided_p = float(
        min(
            1.0,
            2.0
            * min(
                np.mean(bootstrap_means <= 0.0),
                np.mean(bootstrap_means >= 0.0),
            ),
        )
    )
    return {
        "loss_difference": "SARIMA squared error minus LSTM squared error; positive favors LSTM",
        "block_length_months": block_length,
        "replications": config.bootstrap_replications,
        "seed": config.bootstrap_seed,
        "mean_loss_difference": float(difference.mean()),
        "bootstrap_median": float(median),
        "confidence_interval_95_percent": [float(lower), float(upper)],
        "two_sided_bootstrap_p_value": two_sided_p,
        "interval_excludes_zero": bool(lower > 0.0 or upper < 0.0),
        "interpretation": (
            "95% interval includes zero; paired MSE evidence is not decisive"
            if lower <= 0.0 <= upper
            else "95% interval excludes zero"
        ),
    }


def paired_error_analysis(
    merged: pd.DataFrame,
    target: pd.Series,
    config: ComparisonConfig,
) -> tuple[pd.DataFrame, dict[str, object]]:
    paired = pd.DataFrame(
        {
            "fold": merged["fold"].astype(int),
            "forecast_origin": merged["forecast_origin"],
            "prediction_month": merged["prediction_month"],
            "actual": merged["actual_sarima"].astype(float),
            "sarima_forecast": merged["forecast_sarima"].astype(float),
            "lstm_forecast": merged["forecast_lstm"].astype(float),
            "sarima_error": merged["residual_sarima"].astype(float),
            "lstm_error": merged["residual_lstm"].astype(float),
        }
    )
    paired["sarima_absolute_error"] = paired["sarima_error"].abs()
    paired["lstm_absolute_error"] = paired["lstm_error"].abs()
    paired["absolute_error_difference_sarima_minus_lstm"] = (
        paired["sarima_absolute_error"] - paired["lstm_absolute_error"]
    )
    paired["sarima_squared_error"] = paired["sarima_error"].pow(2)
    paired["lstm_squared_error"] = paired["lstm_error"].pow(2)
    paired["squared_error_difference_sarima_minus_lstm"] = (
        paired["sarima_squared_error"] - paired["lstm_squared_error"]
    )
    paired["absolute_error_winner"] = np.where(
        paired["sarima_absolute_error"] < paired["lstm_absolute_error"],
        SARIMA,
        np.where(
            paired["lstm_absolute_error"] < paired["sarima_absolute_error"],
            LSTM,
            "tie",
        ),
    )

    target_by_period = target.copy()
    target_by_period.index = pd.PeriodIndex(target_by_period.index, freq="M")
    periods = pd.PeriodIndex(paired["prediction_month"], freq="M")
    paired["actual_monthly_change"] = [
        float(abs(target_by_period.loc[period] - target_by_period.loc[period - 1]))
        for period in periods
    ]
    high_threshold = float(paired["actual"].quantile(config.high_inflation_quantile))
    volatility_threshold = float(
        paired["actual_monthly_change"].quantile(config.volatility_quantile)
    )
    paired["high_inflation"] = paired["actual"] >= high_threshold
    paired["volatile_period"] = paired["actual_monthly_change"] >= volatility_threshold
    paired["recent_period_2022_2023"] = paired["fold"] >= 4
    paired["largest_error_rank"] = (
        paired[["sarima_absolute_error", "lstm_absolute_error"]]
        .max(axis=1)
        .rank(method="first", ascending=False)
        .astype(int)
    )

    overall = _segment_metrics(paired, pd.Series(True, index=paired.index))
    paired_summary = {
        "difference_sign_convention": "positive differences mean LSTM has the smaller error",
        "monthly_absolute_error_wins": {
            "sarima": overall["sarima_monthly_wins"],
            "lstm": overall["lstm_monthly_wins"],
            "ties": overall["ties"],
            "sarima_percentage": overall["sarima_monthly_wins"] / len(paired) * 100.0,
            "lstm_percentage": overall["lstm_monthly_wins"] / len(paired) * 100.0,
        },
        "high_inflation_definition": {
            "rule": "actual inflation at or above the common-sample 75th percentile",
            "threshold": high_threshold,
            "metrics": _segment_metrics(paired, paired["high_inflation"]),
        },
        "volatile_period_definition": {
            "rule": "absolute month-to-month inflation change at or above the common-sample 75th percentile",
            "threshold": volatility_threshold,
            "metrics": _segment_metrics(paired, paired["volatile_period"]),
        },
        "recent_period_2022_2023": _segment_metrics(
            paired, paired["recent_period_2022_2023"]
        ),
        "squared_error_difference_by_fold": {
            str(int(fold)): float(value)
            for fold, value in paired.groupby("fold")[
                "squared_error_difference_sarima_minus_lstm"
            ].sum().items()
        },
        "dm_style_test": _dm_style_test(
            paired["squared_error_difference_sarima_minus_lstm"].to_numpy(),
            config,
        ),
        "moving_block_bootstrap": _moving_block_bootstrap(
            paired["squared_error_difference_sarima_minus_lstm"].to_numpy(),
            config,
        ),
        "largest_error_cases": paired.nsmallest(5, "largest_error_rank")[
            [
                "fold",
                "prediction_month",
                "actual",
                "sarima_forecast",
                "lstm_forecast",
                "sarima_absolute_error",
                "lstm_absolute_error",
                "absolute_error_winner",
            ]
        ].to_dict(orient="records"),
    }
    return paired, paired_summary


def select_model(
    aggregate: pd.DataFrame,
    folds: pd.DataFrame,
    paired_summary: dict[str, object],
    metadata: dict[str, object],
    config: ComparisonConfig,
) -> dict[str, object]:
    by_model = aggregate.set_index("model_name")
    primary_winner = _winner(by_model.loc[SARIMA, "rmse"], by_model.loc[LSTM, "rmse"])
    fold_rmse_wins = folds["rmse_winner"].value_counts().to_dict()
    latest_fold = folds.loc[folds["forecast_year"].idxmax()]
    high_metrics = paired_summary["high_inflation_definition"]["metrics"]
    volatile_metrics = paired_summary["volatile_period_definition"]["metrics"]
    recent_metrics = paired_summary["recent_period_2022_2023"]
    dm_test = paired_summary["dm_style_test"]
    bootstrap = paired_summary["moving_block_bootstrap"]
    squared_error_difference_by_fold = paired_summary[
        "squared_error_difference_by_fold"
    ]

    rmse_improvement = float(
        (by_model.loc[SARIMA, "rmse"] - by_model.loc[LSTM, "rmse"])
        / by_model.loc[SARIMA, "rmse"]
    )
    if primary_winner != LSTM or fold_rmse_wins.get(LSTM, 0) < 3:
        raise AssertionError("Recorded Phase 9 selection rationale no longer matches evidence")

    seed_rows = metadata["saved_lstm"]["seed_stability"]
    sarima_specs = metadata["sarima_hyperparameters"]["sarima_per_fold"]
    specification_counts: dict[str, int] = {}
    for record in sarima_specs:
        label = f"{tuple(record['order'])} x {tuple(record['seasonal_order'])}"
        specification_counts[label] = specification_counts.get(label, 0) + 1

    return {
        "schema_version": 1,
        "phase": 9,
        "status": "comparison_complete_pending_forecast_approval",
        "implementations_frozen": True,
        "selected_model": LSTM,
        "selected_model_display_name": "compact LSTM",
        "authoritative_lstm_seed": config.authoritative_lstm_seed,
        "statistical_superiority_claimed": False,
        "selection_confidence": "qualified; directional advantage with material uncertainty",
        "forecast_generation_approved": False,
        "forecast_generation_status": "blocked pending review and Phase 10 approval",
        "primary_criterion": "aggregate RMSE over the 60 common out-of-sample months",
        "selection_rule": (
            "Use aggregate RMSE first because large misses matter, then require the choice "
            "to remain credible under MAE, MASE, fold and recent performance, residuals, "
            "stability, reproducibility and complexity. Statistical tests are supporting only."
        ),
        "aggregate_rmse_relative_improvement_of_lstm": rmse_improvement,
        "criteria": {
            "aggregate_rmse": {"winner": primary_winner},
            "aggregate_mae": {
                "winner": _winner(by_model.loc[SARIMA, "mae"], by_model.loc[LSTM, "mae"])
            },
            "aggregate_mase": {
                "winner": _winner(by_model.loc[SARIMA, "mase"], by_model.loc[LSTM, "mase"])
            },
            "fold_rmse_wins": {
                SARIMA: int(fold_rmse_wins.get(SARIMA, 0)),
                LSTM: int(fold_rmse_wins.get(LSTM, 0)),
            },
            "latest_fold_2023_rmse": {"winner": latest_fold["rmse_winner"]},
            "combined_2022_2023_rmse": {"winner": recent_metrics["rmse_winner"]},
            "high_inflation_rmse": {"winner": high_metrics["rmse_winner"]},
            "volatile_period_rmse": {"winner": volatile_metrics["rmse_winner"]},
            "residual_absolute_bias": {
                "winner": _winner(
                    abs(by_model.loc[SARIMA, "residual_mean"]),
                    abs(by_model.loc[LSTM, "residual_mean"]),
                )
            },
            "maximum_absolute_error": {
                "winner": _winner(
                    by_model.loc[SARIMA, "maximum_absolute_error"],
                    by_model.loc[LSTM, "maximum_absolute_error"],
                )
            },
            "monthly_absolute_error_wins": paired_summary["monthly_absolute_error_wins"],
            "aggregate_squared_error_difference_by_fold": squared_error_difference_by_fold,
            "complexity_and_runtime": {"winner": SARIMA},
        },
        "paired_statistical_evidence": {
            "dm_style_test": dm_test,
            "moving_block_bootstrap": bootstrap,
            "conclusion": "Neither paired test supports a claim of statistical superiority at 5%.",
        },
        "lstm_seed_sensitivity": {
            "official_score_uses_seed": config.authoritative_lstm_seed,
            "seed_results": seed_rows,
            "rmse_mean": metadata["saved_lstm"]["seed_rmse_mean"],
            "rmse_standard_deviation": metadata["saved_lstm"][
                "seed_rmse_standard_deviation"
            ],
            "rmse_range": metadata["saved_lstm"]["seed_rmse_range"],
            "best_seed_not_used_for_selection": True,
        },
        "sarima_specification_stability": {
            "selection_method": "lowest training-only AIC from five fixed candidates",
            "selected_specification_counts": specification_counts,
            "all_fits_converged": all(record["converged"] for record in sarima_specs),
        },
        "decision_rationale": [
            "LSTM seed 2026 has 3.35% lower aggregate RMSE, the declared primary criterion.",
            "LSTM wins RMSE, MAE and MASE in three of five folds, including the latest 2023 fold.",
            "LSTM also has lower error in the descriptive high-inflation and volatile subsets, lower absolute residual bias and a slightly smaller maximum miss.",
            "The LSTM aggregate squared-error advantage is concentrated in 2021; that fold contributes more than the net total because SARIMA offsets part of the gain in 2019 and 2022.",
            "SARIMA remains competitive: it has slightly lower aggregate MAE and MASE, slightly better combined 2022-2023 error, much lower runtime and far lower complexity.",
            "Monthly absolute-error wins split 30-30, both residual series remain autocorrelated, and paired tests are inconclusive; the selection is therefore qualified rather than a superiority claim.",
        ],
        "why_preferable_for_2024_review": (
            "The LSTM retains the primary RMSE advantage and wins the latest fold and stress-period "
            "descriptives without a reproducibility failure. These corroborating results justify "
            "carrying it into Phase 10, while the near-tie in recent performance and weak paired "
            "tests require cautious interpretation."
        ),
        "limitations": [
            "Only 60 paired months and five annual forecast origins are available.",
            "The DM-style and bootstrap tests have limited power and are supporting evidence only.",
            "High-inflation and volatility subsets are descriptive post-hoc slices, not tuning criteria.",
            "Both models deteriorate in 2022-2023 and retain strong residual autocorrelation.",
            "The LSTM aggregate RMSE advantage is not uniform and depends heavily on its 2021 fold improvement.",
            "The LSTM is sensitive to random initialisation across only three tested seeds.",
            "The selected winner has not yet been retrained for, or used to generate, the 2024 forecast.",
        ],
    }


def _style_axes(axis) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(GREY)
    axis.tick_params(colors=INK, labelsize=8)
    axis.grid(axis="y", color=LIGHT_GREY, linewidth=0.7, alpha=0.8)
    axis.set_axisbelow(True)


def _save_figure(figure, path: Path) -> None:
    figure.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def plot_outputs(
    aggregate: pd.DataFrame,
    folds: pd.DataFrame,
    paired: pd.DataFrame,
) -> None:
    """Create the four static report figures from reviewed comparison tables.

    Chart map: grouped bars compare aggregate and fold metrics; a 60-point line
    chart compares actuals and forecasts; signed monthly bars show the paired
    absolute-error difference. The palette is capped at blue and gold plus
    neutrals, and line style/marker shape provides non-color distinction.
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
            "axes.titlesize": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
        }
    )

    aggregate_by_model = aggregate.set_index("model_name")
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for axis, metric, label in zip(
        axes,
        ["rmse", "mae", "mase"],
        ["RMSE", "MAE", "MASE"],
        strict=True,
    ):
        values = [aggregate_by_model.loc[SARIMA, metric], aggregate_by_model.loc[LSTM, metric]]
        bars = axis.bar(
            ["SARIMA", "LSTM"],
            values,
            color=[COLORS[SARIMA], COLORS[LSTM]],
            edgecolor=INK,
            linewidth=0.6,
            width=0.62,
        )
        axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
        axis.set_title(label)
        axis.set_ylim(0, max(values) * 1.22)
        _style_axes(axis)
    figure.suptitle("Aggregate model metrics", x=0.05, ha="left", fontsize=13, fontweight="bold")
    figure.text(0.05, 0.91, "Five 12-month folds, 60 common predictions, 2019-2023", fontsize=8, color=GREY)
    figure.text(0.05, 0.01, "Lower is better. Source: frozen model prediction artifacts.", fontsize=7, color=GREY)
    figure.tight_layout(rect=[0.03, 0.05, 0.99, 0.88])
    _save_figure(figure, FIGURES_DIR / "model_metric_comparison.png")

    figure, axes = plt.subplots(1, 3, figsize=(11.5, 4.1), sharex=True)
    positions = np.arange(len(folds))
    width = 0.36
    for axis, metric, label in zip(
        axes,
        ["rmse", "mae", "mase"],
        ["RMSE", "MAE", "MASE"],
        strict=True,
    ):
        axis.bar(
            positions - width / 2,
            folds[f"sarima_{metric}"],
            width,
            color=COLORS[SARIMA],
            edgecolor=INK,
            linewidth=0.5,
            label="SARIMA",
        )
        axis.bar(
            positions + width / 2,
            folds[f"lstm_{metric}"],
            width,
            color=COLORS[LSTM],
            edgecolor=INK,
            linewidth=0.5,
            hatch="//",
            label="LSTM",
        )
        axis.set_xticks(positions, folds["forecast_year"].astype(str), rotation=0)
        axis.set_title(label)
        axis.set_ylim(bottom=0)
        _style_axes(axis)
    axes[0].set_ylabel("Percentage points")
    axes[2].set_ylabel("Scaled error")
    axes[-1].legend(frameon=False, fontsize=8, loc="upper left")
    figure.suptitle("Fold-level model performance", x=0.05, ha="left", fontsize=13, fontweight="bold")
    figure.text(0.05, 0.91, "Annual forecast horizons; lower bars indicate lower error", fontsize=8, color=GREY)
    figure.text(0.05, 0.01, "The latest folds are 2022 and 2023. Source: recomputed shared metrics.", fontsize=7, color=GREY)
    figure.tight_layout(rect=[0.03, 0.05, 0.99, 0.88])
    _save_figure(figure, FIGURES_DIR / "fold_performance_comparison.png")

    dates = pd.to_datetime(paired["prediction_month"])
    year_ticks = pd.to_datetime([f"{year}-01-01" for year in range(2019, 2024)])
    year_labels = [str(year) for year in range(2019, 2024)]
    figure, axis = plt.subplots(figsize=(11, 4.4))
    axis.plot(dates, paired["actual"], color=INK, linewidth=2.1, label="Actual")
    axis.plot(
        dates,
        paired["sarima_forecast"],
        color=COLORS[SARIMA],
        linewidth=1.5,
        linestyle="--",
        label="SARIMA",
    )
    axis.plot(
        dates,
        paired["lstm_forecast"],
        color=COLORS[LSTM],
        linewidth=1.5,
        marker="o",
        markersize=2.5,
        markevery=3,
        label="LSTM",
    )
    figure.suptitle(
        "Actual inflation and frozen model predictions",
        x=0.05,
        y=0.98,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    figure.text(
        0.05,
        0.92,
        "Monthly year-over-year Botswana food inflation, 2019-2023",
        fontsize=8,
        color=GREY,
    )
    axis.set_ylabel("Percentage points")
    axis.set_xlabel("Prediction month")
    axis.set_xticks(year_ticks, year_labels)
    axis.set_xlim(dates.min() - pd.Timedelta(days=15), dates.max() + pd.Timedelta(days=15))
    axis.legend(frameon=False, ncol=3, loc="upper left")
    _style_axes(axis)
    figure.text(0.08, 0.01, "Each year is a separate 12-month recursive forecast fold.", fontsize=7, color=GREY)
    figure.tight_layout(rect=[0.04, 0.05, 0.99, 0.88])
    _save_figure(figure, FIGURES_DIR / "actual_vs_predictions.png")

    difference = paired["absolute_error_difference_sarima_minus_lstm"].to_numpy()
    bar_colors = np.where(difference >= 0, COLORS[LSTM], COLORS[SARIMA])
    figure, axis = plt.subplots(figsize=(11, 4.4))
    axis.bar(dates, difference, width=24, color=bar_colors, edgecolor=INK, linewidth=0.25)
    axis.axhline(0, color=INK, linewidth=0.9)
    figure.suptitle(
        "Monthly absolute-error difference",
        x=0.05,
        y=0.98,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    figure.text(
        0.05,
        0.92,
        "SARIMA absolute error minus LSTM absolute error; positive values favor LSTM",
        fontsize=8,
        color=GREY,
    )
    axis.set_ylabel("Absolute-error difference (percentage points)")
    axis.set_xlabel("Prediction month")
    axis.set_xticks(year_ticks, year_labels)
    axis.set_xlim(dates.min() - pd.Timedelta(days=15), dates.max() + pd.Timedelta(days=15))
    axis.legend(
        handles=[
            Patch(facecolor=COLORS[LSTM], edgecolor=INK, label="LSTM lower error"),
            Patch(facecolor=COLORS[SARIMA], edgecolor=INK, label="SARIMA lower error"),
        ],
        frameon=False,
        ncol=2,
        loc="upper left",
    )
    _style_axes(axis)
    figure.text(0.08, 0.01, "Monthly wins split 30-30; paired significance tests remain inconclusive.", fontsize=7, color=GREY)
    figure.tight_layout(rect=[0.04, 0.05, 0.99, 0.88])
    _save_figure(figure, FIGURES_DIR / "error_difference_over_time.png")


def run_comparison(config: ComparisonConfig | None = None) -> dict[str, object]:
    active_config = config or ComparisonConfig()
    merged, all_fold_metrics, target, metadata = validate_comparability()
    aggregate = aggregate_comparison(merged, all_fold_metrics, metadata)
    folds = fold_comparison(merged, all_fold_metrics)
    paired, paired_summary = paired_error_analysis(merged, target, active_config)
    decision = select_model(aggregate, folds, paired_summary, metadata, active_config)
    decision.update(
        {
            "comparison_configuration": asdict(active_config),
            "comparability": metadata["checks"],
            "frozen_inputs": FROZEN_INPUT_SHA256,
            "aggregate_metrics": aggregate.to_dict(orient="records"),
            "fold_metrics": folds.to_dict(orient="records"),
            "paired_error_summary": paired_summary,
            "output_contract": {
                "model_comparison_rows": len(aggregate),
                "model_fold_comparison_rows": len(folds),
                "paired_error_analysis_rows": len(paired),
                "comparison_figures": 4,
                "final_2024_forecast_generated": False,
            },
        }
    )

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    aggregate.to_csv(MODEL_COMPARISON_PATH, index=False)
    folds.to_csv(FOLD_COMPARISON_PATH, index=False)
    paired.to_csv(PAIRED_ANALYSIS_PATH, index=False)
    write_summary_json(decision, DECISION_PATH)
    plot_outputs(aggregate, folds, paired)
    return decision


def main() -> None:
    decision = run_comparison()
    summary = {
        "comparability_passed": decision["comparability"]["passed"],
        "selected_model": decision["selected_model"],
        "authoritative_lstm_seed": decision["authoritative_lstm_seed"],
        "statistical_superiority_claimed": decision["statistical_superiority_claimed"],
        "forecast_generation_approved": decision["forecast_generation_approved"],
        "output_contract": decision["output_contract"],
        "status": decision["status"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
