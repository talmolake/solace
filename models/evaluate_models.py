"""Shared chronological evaluation for Team Solace forecasting models.

The framework uses five expanding-window folds with 12-month validation
horizons. Model-specific code supplies a forecasting callback; this module owns
fold definitions, the prediction contract and RMSE/MAE/MASE calculations.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable, Sequence
import json
import sys

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.feature_engineering import (  # noqa: E402
    FeatureEngineeringResult,
    build_features,
    load_merged_data,
)


METRICS_DIR = REPO_ROOT / "outputs" / "metrics"
PREDICTION_COLUMNS = [
    "model_name",
    "fold",
    "forecast_origin",
    "prediction_month",
    "actual",
    "forecast",
    "residual",
    "runtime",
    "status",
]
FOLD_METRIC_COLUMNS = [
    "model_name",
    "fold",
    "forecast_origin",
    "validation_start",
    "validation_end",
    "n_predictions",
    "rmse",
    "mae",
    "mase",
    "seasonal_naive_scale",
    "status",
]


@dataclass(frozen=True)
class EvaluationFold:
    fold: int
    train_start: str
    train_end: str
    forecast_origin: str
    validation_start: str
    validation_end: str
    forecast_horizon: int = 12
    strategy: str = "expanding-window recursive"

    @property
    def origin_period(self) -> pd.Period:
        return pd.Period(self.forecast_origin, freq="M")

    @property
    def validation_periods(self) -> pd.PeriodIndex:
        return pd.period_range(self.validation_start, self.validation_end, freq="M")


ForecastCallback = Callable[
    [EvaluationFold, pd.Series, pd.DataFrame, FeatureEngineeringResult],
    Sequence[float] | pd.Series | np.ndarray,
]


def make_expanding_window_folds(
    dates: pd.DatetimeIndex | pd.PeriodIndex,
    first_validation_year: int = 2019,
    last_validation_year: int = 2023,
    horizon: int = 12,
) -> list[EvaluationFold]:
    """Create annual 12-month validation folds from a monthly feature index."""
    if horizon != 12:
        raise ValueError("The approved evaluation design requires a 12-month horizon")
    periods = pd.PeriodIndex(dates, freq="M")
    if periods.has_duplicates or not periods.is_monotonic_increasing:
        raise ValueError("Feature dates must be unique and chronological")

    folds: list[EvaluationFold] = []
    for fold_number, validation_year in enumerate(
        range(first_validation_year, last_validation_year + 1), start=1
    ):
        validation_periods = pd.period_range(
            f"{validation_year}-01", f"{validation_year}-12", freq="M"
        )
        missing = validation_periods.difference(periods)
        if len(missing):
            raise ValueError(
                f"Cannot create fold {fold_number}; missing validation months: "
                f"{missing.astype(str).tolist()}"
            )
        origin = validation_periods[0] - 1
        train_periods = periods[periods <= origin]
        if len(train_periods) < 2 * horizon:
            raise ValueError("Initial training window is too short for seasonal evaluation")
        folds.append(
            EvaluationFold(
                fold=fold_number,
                train_start=str(train_periods.min()),
                train_end=str(train_periods.max()),
                forecast_origin=str(origin),
                validation_start=str(validation_periods.min()),
                validation_end=str(validation_periods.max()),
                forecast_horizon=horizon,
            )
        )
    return folds


def rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    true = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean(np.square(true - predicted))))


def mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    true = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(true - predicted)))


def seasonal_naive_scale(training_target: Sequence[float], seasonality: int = 12) -> float:
    """Training-only mean absolute seasonal-naive error for MASE."""
    training = np.asarray(training_target, dtype=float)
    if training.size <= seasonality:
        raise ValueError("Training target is too short to compute seasonal-naive scale")
    scale = float(np.mean(np.abs(training[seasonality:] - training[:-seasonality])))
    if not np.isfinite(scale) or scale <= np.finfo(float).eps:
        raise ValueError("Seasonal-naive MASE scale is zero or non-finite")
    return scale


def mase(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    training_target: Sequence[float],
    seasonality: int = 12,
) -> float:
    return mae(y_true, y_pred) / seasonal_naive_scale(training_target, seasonality)


def _normalise_forecast(
    forecast: Sequence[float] | pd.Series | np.ndarray,
    periods: pd.PeriodIndex,
) -> pd.Series:
    if isinstance(forecast, pd.Series):
        values = forecast.to_numpy(dtype=float)
    else:
        values = np.asarray(forecast, dtype=float)
    if values.ndim != 1 or len(values) != len(periods):
        raise ValueError(
            f"Forecast must contain exactly {len(periods)} one-dimensional values"
        )
    if not np.isfinite(values).all():
        raise ValueError("Forecast contains missing or non-finite values")
    return pd.Series(values, index=periods, name="forecast")


def prediction_rows(
    model_name: str,
    fold: EvaluationFold,
    actual: pd.Series,
    forecast: Sequence[float] | pd.Series | np.ndarray,
    runtime_seconds: float,
    status: str = "success",
) -> pd.DataFrame:
    periods = fold.validation_periods
    prediction = _normalise_forecast(forecast, periods)
    actual_by_period = actual.copy()
    actual_by_period.index = pd.PeriodIndex(actual_by_period.index, freq="M")
    actual_values = actual_by_period.reindex(periods)
    if actual_values.isna().any():
        raise ValueError(f"Actual target is missing for fold {fold.fold}")

    rows = pd.DataFrame(
        {
            "model_name": model_name,
            "fold": fold.fold,
            "forecast_origin": fold.forecast_origin,
            "prediction_month": periods.astype(str),
            "actual": actual_values.to_numpy(dtype=float),
            "forecast": prediction.to_numpy(dtype=float),
            "runtime": float(runtime_seconds),
            "status": status,
        }
    )
    rows["residual"] = rows["actual"] - rows["forecast"]
    return rows.loc[:, PREDICTION_COLUMNS]


def validate_prediction_contract(
    predictions: pd.DataFrame,
    folds: Sequence[EvaluationFold],
    model_name: str | None = None,
) -> None:
    """Raise a clear error when model output violates the shared contract."""
    if predictions.columns.tolist() != PREDICTION_COLUMNS:
        raise ValueError(
            f"Prediction columns must be exactly {PREDICTION_COLUMNS}; "
            f"received {predictions.columns.tolist()}"
        )
    if predictions.duplicated(["model_name", "fold", "prediction_month"]).any():
        raise ValueError("Prediction output contains duplicate model/fold/month rows")
    if predictions[["actual", "forecast", "residual", "runtime"]].isna().any().any():
        raise ValueError("Prediction output contains missing numeric values")
    if not np.isfinite(predictions[["actual", "forecast", "residual", "runtime"]].to_numpy()).all():
        raise ValueError("Prediction output contains non-finite numeric values")
    if model_name is not None and set(predictions["model_name"]) != {model_name}:
        raise ValueError(f"Expected only model_name={model_name}")
    if not np.allclose(
        predictions["residual"], predictions["actual"] - predictions["forecast"]
    ):
        raise ValueError("Residual must equal actual minus forecast")

    expected_rows = sum(fold.forecast_horizon for fold in folds)
    if len(predictions) != expected_rows:
        raise ValueError(f"Expected {expected_rows} prediction rows; received {len(predictions)}")
    for fold in folds:
        fold_rows = predictions.loc[predictions["fold"] == fold.fold]
        if fold_rows["prediction_month"].tolist() != fold.validation_periods.astype(str).tolist():
            raise ValueError(f"Fold {fold.fold} months do not match the approved validation period")
        if set(fold_rows["forecast_origin"]) != {fold.forecast_origin}:
            raise ValueError(f"Fold {fold.fold} forecast origin is inconsistent")


def evaluate_predictions(
    predictions: pd.DataFrame,
    target: pd.Series,
    folds: Sequence[EvaluationFold],
    model_name: str,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Calculate fold and aggregate RMSE, MAE and training-scaled MASE."""
    validate_prediction_contract(predictions, folds, model_name=model_name)
    target_by_period = target.copy()
    target_by_period.index = pd.PeriodIndex(target_by_period.index, freq="M")
    metric_rows = []
    for fold in folds:
        fold_predictions = predictions.loc[predictions["fold"] == fold.fold]
        training = target_by_period.loc[:fold.origin_period].dropna()
        scale = seasonal_naive_scale(training.to_numpy(), seasonality=12)
        fold_mae = mae(fold_predictions["actual"], fold_predictions["forecast"])
        metric_rows.append(
            {
                "model_name": model_name,
                "fold": fold.fold,
                "forecast_origin": fold.forecast_origin,
                "validation_start": fold.validation_start,
                "validation_end": fold.validation_end,
                "n_predictions": len(fold_predictions),
                "rmse": rmse(fold_predictions["actual"], fold_predictions["forecast"]),
                "mae": fold_mae,
                "mase": fold_mae / scale,
                "seasonal_naive_scale": scale,
                "status": "success",
            }
        )
    fold_metrics = pd.DataFrame(metric_rows).loc[:, FOLD_METRIC_COLUMNS]
    summary = {
        "model_name": model_name,
        "validation_design": "five expanding-window annual folds",
        "forecast_horizon_months": 12,
        "forecast_strategy": "recursive",
        "folds": len(folds),
        "validation_observations": len(predictions),
        "rmse": rmse(predictions["actual"], predictions["forecast"]),
        "mae": mae(predictions["actual"], predictions["forecast"]),
        "mase": float(fold_metrics["mase"].mean()),
        "mase_aggregation": "unweighted mean of equal-sized fold MASE values",
        "runtime_seconds": float(
            predictions.groupby("fold", sort=True)["runtime"].first().sum()
        ),
        "status": "success",
    }
    return fold_metrics, summary


def run_backtest(
    model_name: str,
    forecaster: ForecastCallback,
    feature_result: FeatureEngineeringResult | None = None,
    source_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Execute a model callback over every approved chronological fold."""
    source = load_merged_data() if source_df is None else source_df
    result = build_features(source) if feature_result is None else feature_result
    folds = make_expanding_window_folds(result.dates)
    prediction_frames = []
    for fold in folds:
        origin_timestamp = fold.origin_period.to_timestamp(how="start")
        train_target = result.y.loc[:origin_timestamp]
        actual = result.y.reindex(fold.validation_periods.to_timestamp(how="start"))
        started = perf_counter()
        forecast = forecaster(fold, train_target, source, result)
        runtime = perf_counter() - started
        prediction_frames.append(
            prediction_rows(model_name, fold, actual, forecast, runtime)
        )
    predictions = pd.concat(prediction_frames, ignore_index=True)
    fold_metrics, summary = evaluate_predictions(
        predictions, result.y, folds, model_name=model_name
    )
    return predictions, fold_metrics, summary


def write_evaluation_design(path: Path | None = None) -> pd.DataFrame:
    """Save the canonical folds for model and teammate handoff."""
    result = build_features()
    folds = make_expanding_window_folds(result.dates)
    frame = pd.DataFrame([asdict(fold) for fold in folds])
    destination = path or METRICS_DIR / "evaluation_folds.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    return frame


def write_summary_json(summary: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    folds = write_evaluation_design()
    print("Canonical expanding-window evaluation folds:")
    print(folds.to_string(index=False))
    print("Metrics: RMSE, MAE and training-only seasonal MASE")
    print("Prediction contract:", ", ".join(PREDICTION_COLUMNS))


if __name__ == "__main__":
    main()
