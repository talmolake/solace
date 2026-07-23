"""Leakage-safe compact LSTM for Botswana food-inflation backtesting.

The authoritative implementation consumes the shared forecast-safe feature
interface and the five expanding-window folds. It deliberately runs on CPU for
small-data determinism and writes only Phase 8 backtest evidence; it does not
select the overall winner or generate the 2024 forecast.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Sequence
import hashlib
import json
import os
import platform
import random
import sys
import tempfile


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "team-solace-mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from analysis.feature_engineering import (
    EXOGENOUS_LAG,
    FEATURE_NAMES,
    FeatureEngineeringResult,
    build_features,
    build_forecast_feature_row,
    load_merged_data,
)
from models.evaluate_models import (
    EvaluationFold,
    evaluate_predictions,
    make_expanding_window_folds,
    prediction_rows,
    rmse,
    validate_prediction_contract,
    write_summary_json,
)


MODEL_NAME = "lstm"
METRICS_DIR = REPO_ROOT / "outputs" / "metrics"
PREDICTIONS_DIR = REPO_ROOT / "outputs" / "predictions"
FIGURES_DIR = REPO_ROOT / "outputs" / "figures" / "deep_learning"


@dataclass(frozen=True)
class LSTMConfig:
    sequence_length: int = 12
    hidden_size: int = 16
    num_layers: int = 1
    dropout: float = 0.2
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    gradient_clip: float = 1.0
    batch_size: int = 16
    maximum_epochs: int = 300
    early_stopping_patience: int = 20
    early_stopping_min_delta: float = 0.0001
    inner_validation_months: int = 12
    seed: int = 2026


@dataclass(frozen=True)
class Standardizer:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "Standardizer":
        array = np.asarray(values, dtype=np.float64)
        if array.ndim != 2 or len(array) == 0:
            raise ValueError("Standardizer expects a non-empty two-dimensional array")
        mean = array.mean(axis=0)
        scale = array.std(axis=0, ddof=0)
        scale = np.where(scale <= np.finfo(float).eps, 1.0, scale)
        return cls(mean=mean, scale=scale)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=np.float64) - self.mean) / self.scale

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=np.float64) * self.scale + self.mean

    def to_dict(self, names: Sequence[str]) -> dict[str, dict[str, float]]:
        return {
            name: {"mean": float(mean), "standard_deviation": float(scale)}
            for name, mean, scale in zip(names, self.mean, self.scale, strict=True)
        }


@dataclass(frozen=True)
class InnerSplit:
    inner_train_periods: pd.PeriodIndex
    inner_validation_periods: pd.PeriodIndex
    outer_test_periods: pd.PeriodIndex

    @property
    def inner_train_end(self) -> pd.Period:
        return self.inner_train_periods.max()


@dataclass(frozen=True)
class SequenceSet:
    X: np.ndarray
    y: np.ndarray
    window_start_periods: pd.PeriodIndex
    target_periods: pd.PeriodIndex


@dataclass
class FoldTrainingResult:
    fold: int
    seed: int
    forecasts: np.ndarray
    runtime_seconds: float
    history: pd.DataFrame
    record: dict[str, object]


class CompactLSTM(nn.Module):
    """One recurrent layer plus explicit post-recurrent dropout and linear head."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 16,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        recurrent_output, _ = self.lstm(features)
        final_state = recurrent_output[:, -1, :]
        return self.output(self.dropout(final_state)).squeeze(-1)


def set_global_seed(seed: int) -> None:
    """Fix all randomness used by the CPU training path."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


def parameter_count(model: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))


def state_dict_sha256(state_dict: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        digest.update(name.encode("utf-8"))
        tensor_bytes = (
            state_dict[name]
            .detach()
            .cpu()
            .contiguous()
            .view(torch.uint8)
            .reshape(-1)
            .tolist()
        )
        digest.update(bytes(tensor_bytes))
    return digest.hexdigest()


def make_inner_split(
    fold: EvaluationFold,
    feature_dates: pd.DatetimeIndex | pd.PeriodIndex,
    validation_months: int = 12,
) -> InnerSplit:
    """Reserve a chronological tail inside outer training for early stopping."""
    periods = pd.PeriodIndex(feature_dates, freq="M")
    outer_train = periods[(periods >= pd.Period(fold.train_start, freq="M")) & (periods <= fold.origin_period)]
    if validation_months < 12:
        raise ValueError("Internal validation must cover at least one annual horizon")
    if len(outer_train) <= validation_months + 12:
        raise ValueError("Outer training period is too short for the requested inner split")
    inner_train = outer_train[:-validation_months]
    inner_validation = outer_train[-validation_months:]
    outer_test = fold.validation_periods
    if inner_train.max() >= inner_validation.min():
        raise AssertionError("Inner training and validation periods overlap")
    if inner_validation.max() >= outer_test.min():
        raise AssertionError("Inner validation and outer test periods overlap")
    return InnerSplit(inner_train, inner_validation, outer_test)


def build_training_sequences(
    features: pd.DataFrame,
    target: pd.Series,
    sequence_length: int,
) -> SequenceSet:
    """Create chronological sequences whose target is the final row's month."""
    if not features.index.equals(target.index):
        raise ValueError("Features and target must have the same ordered index")
    periods = pd.PeriodIndex(features.index, freq="M")
    expected = pd.period_range(periods.min(), periods.max(), freq="M")
    if not periods.equals(expected):
        raise ValueError("Sequence rows must be contiguous monthly observations")
    if len(features) < sequence_length:
        raise ValueError("Not enough rows for the requested sequence length")

    sequences: list[np.ndarray] = []
    labels: list[float] = []
    starts: list[pd.Period] = []
    targets: list[pd.Period] = []
    values = features.to_numpy(dtype=np.float32)
    target_values = target.to_numpy(dtype=np.float32)
    for target_position in range(sequence_length - 1, len(features)):
        start_position = target_position - sequence_length + 1
        sequences.append(values[start_position : target_position + 1])
        labels.append(float(target_values[target_position]))
        starts.append(periods[start_position])
        targets.append(periods[target_position])
    return SequenceSet(
        X=np.stack(sequences).astype(np.float32),
        y=np.asarray(labels, dtype=np.float32),
        window_start_periods=pd.PeriodIndex(starts, freq="M"),
        target_periods=pd.PeriodIndex(targets, freq="M"),
    )


def fit_training_only_scalers(
    features: pd.DataFrame,
    target: pd.Series,
) -> tuple[Standardizer, Standardizer]:
    """Fit feature and target scalers on inner-training rows only."""
    return (
        Standardizer.fit(features.to_numpy(dtype=float)),
        Standardizer.fit(target.to_numpy(dtype=float).reshape(-1, 1)),
    )


def recursive_forecast(
    model: nn.Module,
    source: pd.DataFrame,
    feature_result: FeatureEngineeringResult,
    history_end: pd.Period,
    forecast_periods: pd.PeriodIndex,
    feature_scaler: Standardizer,
    target_scaler: Standardizer,
    sequence_length: int,
) -> np.ndarray:
    """Forecast recursively without inserting any actual forecast-period target."""
    periods = pd.PeriodIndex(forecast_periods, freq="M")
    if periods[0] != history_end + 1:
        raise ValueError("Forecast periods must begin immediately after the history end")
    if not periods.equals(pd.period_range(periods.min(), periods.max(), freq="M")):
        raise ValueError("Forecast periods must be contiguous")
    if len(periods) > EXOGENOUS_LAG:
        raise ValueError(
            "Recursive horizons longer than the exogenous lag would access predictor "
            "values unavailable at the forecast origin"
        )

    target_history = feature_result.y.copy()
    target_history.index = pd.PeriodIndex(target_history.index, freq="M")
    target_history = target_history.loc[:history_end]

    feature_history = feature_result.X.copy()
    feature_history.index = pd.PeriodIndex(feature_history.index, freq="M")
    feature_history = feature_history.loc[:history_end]
    if len(feature_history) < sequence_length - 1:
        raise ValueError("Insufficient feature context for recursive forecasting")

    forecasts: list[float] = []
    model.eval()
    with torch.no_grad():
        for period in periods:
            row = build_forecast_feature_row(target_history, source, period)
            row.name = period
            feature_history.loc[period, list(FEATURE_NAMES)] = row.to_numpy(dtype=float)
            sequence = feature_history.loc[:period].tail(sequence_length)
            if len(sequence) != sequence_length:
                raise AssertionError("Recursive sequence length changed at a fold boundary")
            scaled = feature_scaler.transform(sequence.to_numpy(dtype=float)).astype(np.float32)
            tensor = torch.tensor(scaled.tolist(), dtype=torch.float32).unsqueeze(0)
            scaled_prediction = float(model(tensor).item())
            prediction = float(
                target_scaler.inverse_transform(np.array([[scaled_prediction]]))[0, 0]
            )
            forecasts.append(prediction)
            target_history.loc[period] = prediction
    return np.asarray(forecasts, dtype=float)


def _scaled_training_data(
    feature_result: FeatureEngineeringResult,
    split: InnerSplit,
    feature_scaler: Standardizer,
    target_scaler: Standardizer,
    sequence_length: int,
) -> SequenceSet:
    all_periods = pd.PeriodIndex(feature_result.dates, freq="M")
    mask = all_periods.isin(split.inner_train_periods)
    inner_features = feature_result.X.loc[mask]
    inner_target = feature_result.y.loc[mask]
    scaled_features = pd.DataFrame(
        feature_scaler.transform(inner_features.to_numpy(dtype=float)),
        index=inner_features.index,
        columns=inner_features.columns,
    )
    scaled_target = pd.Series(
        target_scaler.transform(inner_target.to_numpy(dtype=float).reshape(-1, 1)).ravel(),
        index=inner_target.index,
        name=inner_target.name,
    )
    return build_training_sequences(scaled_features, scaled_target, sequence_length)


def train_fold(
    source: pd.DataFrame,
    feature_result: FeatureEngineeringResult,
    fold: EvaluationFold,
    config: LSTMConfig,
) -> FoldTrainingResult:
    """Train one fold with untouched outer test data and recursive early stopping."""
    started = perf_counter()
    set_global_seed(config.seed)
    split = make_inner_split(fold, feature_result.dates, config.inner_validation_months)
    all_periods = pd.PeriodIndex(feature_result.dates, freq="M")
    inner_mask = all_periods.isin(split.inner_train_periods)
    inner_features = feature_result.X.loc[inner_mask]
    inner_target = feature_result.y.loc[inner_mask]
    feature_scaler, target_scaler = fit_training_only_scalers(inner_features, inner_target)
    sequences = _scaled_training_data(
        feature_result,
        split,
        feature_scaler,
        target_scaler,
        config.sequence_length,
    )

    model = CompactLSTM(
        input_size=len(feature_result.feature_names),
        hidden_size=config.hidden_size,
        dropout=config.dropout,
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    loss_function = nn.MSELoss()
    dataset = TensorDataset(
        torch.tensor(sequences.X.tolist(), dtype=torch.float32),
        torch.tensor(sequences.y.tolist(), dtype=torch.float32),
    )
    generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )

    validation_actual = feature_result.y.copy()
    validation_actual.index = all_periods
    validation_actual = validation_actual.reindex(split.inner_validation_periods)
    best_validation_rmse = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    epochs_without_improvement = 0
    history_rows: list[dict[str, float | int | bool]] = []

    for epoch in range(1, config.maximum_epochs + 1):
        model.train()
        total_loss = 0.0
        observations = 0
        for batch_features, batch_target in loader:
            optimizer.zero_grad()
            predictions = model(batch_features)
            loss = loss_function(predictions, batch_target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_features)
            observations += len(batch_features)

        validation_forecast = recursive_forecast(
            model,
            source,
            feature_result,
            split.inner_train_end,
            split.inner_validation_periods,
            feature_scaler,
            target_scaler,
            config.sequence_length,
        )
        validation_rmse = rmse(validation_actual.to_numpy(), validation_forecast)
        improved = validation_rmse < best_validation_rmse - config.early_stopping_min_delta
        if improved:
            best_validation_rmse = validation_rmse
            best_state = deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        history_rows.append(
            {
                "fold": fold.fold,
                "seed": config.seed,
                "epoch": epoch,
                "training_mse_scaled": total_loss / observations,
                "inner_validation_rmse": validation_rmse,
                "is_best": improved,
            }
        )
        if epochs_without_improvement >= config.early_stopping_patience:
            break

    if best_state is None:
        raise RuntimeError(f"Fold {fold.fold} never produced a valid model state")
    best_hash = state_dict_sha256(best_state)
    model.load_state_dict(best_state)
    restored_hash = state_dict_sha256(model.state_dict())
    if restored_hash != best_hash:
        raise AssertionError("Best model state was not restored exactly")

    restored_validation = recursive_forecast(
        model,
        source,
        feature_result,
        split.inner_train_end,
        split.inner_validation_periods,
        feature_scaler,
        target_scaler,
        config.sequence_length,
    )
    restored_validation_rmse = rmse(validation_actual.to_numpy(), restored_validation)
    if not np.isclose(restored_validation_rmse, best_validation_rmse, atol=1e-8):
        raise AssertionError("Restored model does not reproduce the best validation score")

    forecasts = recursive_forecast(
        model,
        source,
        feature_result,
        fold.origin_period,
        fold.validation_periods,
        feature_scaler,
        target_scaler,
        config.sequence_length,
    )
    runtime = perf_counter() - started
    record: dict[str, object] = {
        "fold": fold.fold,
        "seed": config.seed,
        "inner_train_start": str(split.inner_train_periods.min()),
        "inner_train_end": str(split.inner_train_periods.max()),
        "inner_train_rows": len(split.inner_train_periods),
        "training_sequences": len(sequences.X),
        "inner_validation_start": str(split.inner_validation_periods.min()),
        "inner_validation_end": str(split.inner_validation_periods.max()),
        "inner_validation_rows": len(split.inner_validation_periods),
        "outer_test_start": fold.validation_start,
        "outer_test_end": fold.validation_end,
        "scaler_fit_start": str(split.inner_train_periods.min()),
        "scaler_fit_end": str(split.inner_train_periods.max()),
        "feature_scaler": feature_scaler.to_dict(feature_result.feature_names),
        "target_scaler": target_scaler.to_dict([feature_result.y.name]),
        "epochs_trained": len(history_rows),
        "best_epoch": best_epoch,
        "best_inner_validation_rmse": best_validation_rmse,
        "restored_inner_validation_rmse": restored_validation_rmse,
        "best_state_sha256": best_hash,
        "best_state_restored": restored_hash == best_hash,
        "runtime_seconds": runtime,
    }
    return FoldTrainingResult(
        fold=fold.fold,
        seed=config.seed,
        forecasts=forecasts,
        runtime_seconds=runtime,
        history=pd.DataFrame(history_rows),
        record=record,
    )


def run_seed_backtest(
    source: pd.DataFrame,
    feature_result: FeatureEngineeringResult,
    folds: Sequence[EvaluationFold],
    config: LSTMConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object], pd.DataFrame, list[dict[str, object]]]:
    prediction_frames: list[pd.DataFrame] = []
    histories: list[pd.DataFrame] = []
    records: list[dict[str, object]] = []
    for fold in folds:
        result = train_fold(source, feature_result, fold, config)
        actual = feature_result.y.reindex(fold.validation_periods.to_timestamp())
        prediction_frames.append(
            prediction_rows(
                MODEL_NAME,
                fold,
                actual,
                result.forecasts,
                result.runtime_seconds,
            )
        )
        histories.append(result.history)
        records.append(result.record)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    validate_prediction_contract(predictions, folds, model_name=MODEL_NAME)
    fold_metrics, summary = evaluate_predictions(
        predictions,
        feature_result.y,
        folds,
        model_name=MODEL_NAME,
    )
    return predictions, fold_metrics, summary, pd.concat(histories, ignore_index=True), records


def _residual_diagnostics(predictions: pd.DataFrame) -> dict[str, object]:
    residuals = predictions["residual"].to_numpy(dtype=float)
    diagnostic = acorr_ljungbox(residuals, lags=[12], return_df=True).iloc[0]
    return {
        "residual_mean": float(np.mean(residuals)),
        "residual_standard_deviation": float(np.std(residuals, ddof=1)),
        "ljung_box_lag": 12,
        "ljung_box_statistic": float(diagnostic["lb_stat"]),
        "ljung_box_p_value": float(diagnostic["lb_pvalue"]),
        "residual_autocorrelation_assessment": (
            "residual autocorrelation remains at 5%"
            if float(diagnostic["lb_pvalue"]) < 0.05
            else "no residual autocorrelation detected at 5%"
        ),
    }


def _plot_outputs(predictions: pd.DataFrame, history: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    dates = pd.to_datetime(predictions["prediction_month"])

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for fold, group in history.groupby("fold", sort=True):
        axes[0].plot(group["epoch"], group["training_mse_scaled"], label=f"Fold {fold}")
        axes[1].plot(group["epoch"], group["inner_validation_rmse"], label=f"Fold {fold}")
        best = group.loc[group["inner_validation_rmse"].idxmin()]
        axes[1].scatter(best["epoch"], best["inner_validation_rmse"], s=22)
    axes[0].set(title="LSTM training loss by outer fold", xlabel="Epoch", ylabel="Scaled MSE")
    axes[1].set(title="Recursive inner-validation error", xlabel="Epoch", ylabel="RMSE (percentage points)")
    axes[1].legend(ncol=2, fontsize=8)
    figure.suptitle("Compact LSTM training history | Primary seed 2026")
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "training_history.png", dpi=180, bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(11, 4.8))
    axis.plot(dates, predictions["actual"], color="#111827", label="Actual")
    axis.plot(dates, predictions["forecast"], color="#2563eb", label="LSTM forecast")
    axis.set(
        title="Botswana food inflation: LSTM rolling-origin backtest (2019-2023)",
        xlabel="Prediction month",
        ylabel="Year-over-year food inflation (percentage points)",
    )
    axis.legend()
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "actual_vs_forecast.png", dpi=180, bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(11, 4.5))
    axis.axhline(0, color="#111827", linewidth=1)
    axis.plot(dates, predictions["residual"], marker="o", markersize=3, color="#b91c1c")
    axis.set(
        title="Compact LSTM out-of-sample residuals (actual minus forecast)",
        xlabel="Prediction month",
        ylabel="Residual (percentage points)",
    )
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "residuals_over_time.png", dpi=180, bbox_inches="tight")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 4.5))
    plot_acf(predictions["residual"].to_numpy(dtype=float), lags=20, zero=False, ax=axis)
    axis.set(
        title="Compact LSTM residual autocorrelation | 60 backtest months",
        xlabel="Lag (months)",
        ylabel="Autocorrelation",
    )
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / "residual_acf.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def run_deep_learning_pipeline(
    config: LSTMConfig | None = None,
    stability_seeds: Sequence[int] = (2026, 2027, 2028),
) -> dict[str, object]:
    """Run Phase 8 backtests, seed checks, outputs and decision-relevant figures."""
    primary_config = config or LSTMConfig()
    if primary_config.seed not in stability_seeds:
        raise ValueError("Primary seed must be included in stability_seeds")
    source = load_merged_data()
    feature_result = build_features(source)
    folds = make_expanding_window_folds(feature_result.dates)

    primary_predictions: pd.DataFrame | None = None
    primary_fold_metrics: pd.DataFrame | None = None
    primary_summary: dict[str, object] | None = None
    primary_history: pd.DataFrame | None = None
    primary_records: list[dict[str, object]] | None = None
    stability: list[dict[str, object]] = []

    for seed in stability_seeds:
        seed_config = replace(primary_config, seed=int(seed))
        predictions, fold_metrics, summary, history, records = run_seed_backtest(
            source,
            feature_result,
            folds,
            seed_config,
        )
        stability.append(
            {
                "seed": int(seed),
                "rmse": float(summary["rmse"]),
                "mae": float(summary["mae"]),
                "mase": float(summary["mase"]),
                "runtime_seconds": float(summary["runtime_seconds"]),
            }
        )
        if seed == primary_config.seed:
            primary_predictions = predictions
            primary_fold_metrics = fold_metrics
            primary_summary = summary
            primary_history = history
            primary_records = records

    if any(value is None for value in [primary_predictions, primary_fold_metrics, primary_summary, primary_history, primary_records]):
        raise AssertionError("Primary-seed results were not captured")
    assert primary_predictions is not None
    assert primary_fold_metrics is not None
    assert primary_summary is not None
    assert primary_history is not None
    assert primary_records is not None

    replay = train_fold(source, feature_result, folds[0], primary_config)
    original_fold_one = primary_predictions.loc[
        primary_predictions["fold"] == folds[0].fold, "forecast"
    ].to_numpy(dtype=float)
    replay_max_absolute_difference = float(
        np.max(np.abs(original_fold_one - replay.forecasts))
    )
    if replay_max_absolute_difference > 1e-8:
        raise AssertionError("Fixed-seed fold replay did not reproduce forecasts")

    stability_frame = pd.DataFrame(stability)
    diagnostics = _residual_diagnostics(primary_predictions)
    primary_summary.update(
        {
            "residual_diagnostics": diagnostics,
            "seed_stability": stability,
            "seed_rmse_mean": float(stability_frame["rmse"].mean()),
            "seed_rmse_standard_deviation": float(stability_frame["rmse"].std(ddof=0)),
            "seed_rmse_range": float(stability_frame["rmse"].max() - stability_frame["rmse"].min()),
            "stability_training_runtime_seconds": float(
                stability_frame["runtime_seconds"].sum()
            ),
            "total_training_runtime_seconds_including_replay": float(
                stability_frame["runtime_seconds"].sum() + replay.runtime_seconds
            ),
            "fixed_seed_replay": {
                "fold": folds[0].fold,
                "seed": primary_config.seed,
                "runtime_seconds": replay.runtime_seconds,
                "maximum_absolute_forecast_difference": replay_max_absolute_difference,
                "reproduced_within_tolerance": True,
            },
            "limitations": [
                "The modelling interface contains only 264 monthly rows.",
                "Inner early-stopping tails reduce the rows used for gradient updates.",
                "Recursive validation compounds prior forecast error across each horizon.",
                "Only three fixed seeds are used for the computational stability check.",
            ],
        }
    )

    model = CompactLSTM(len(feature_result.feature_names), primary_config.hidden_size, primary_config.dropout)
    hyperparameters = {
        "model_name": MODEL_NAME,
        "architecture": {
            "recurrent_layer": "one LSTM layer",
            "input_size": len(feature_result.feature_names),
            "hidden_size": primary_config.hidden_size,
            "num_layers": primary_config.num_layers,
            "post_recurrent_dropout": primary_config.dropout,
            "output_layer": "linear hidden_size to one scaled target",
            "trainable_parameters": parameter_count(model),
        },
        "configuration": asdict(primary_config),
        "sequence_length_justification": "12 monthly feature rows retain an annual recurrent context while each row already contains forecast-safe lag and rolling summaries.",
        "features": feature_result.feature_names,
        "feature_subset": "all 11 shared forecast-safe features",
        "inner_validation": "last 12 months of each outer training window; recursively forecast and used only for early stopping",
        "scaling": "feature and target z-scores fitted on inner-training rows only",
        "best_weight_restoration": "in-memory best state_dict selected by recursive inner-validation RMSE and restored before outer testing",
        "outer_test_usage": "untouched until the restored model generates the 12 recursive predictions",
        "fold_training": primary_records,
        "seed_stability": stability,
        "fixed_seed_replay": primary_summary["fixed_seed_replay"],
        "environment": {
            "python_version": platform.python_version(),
            "pytorch_version": torch.__version__,
            "device_used": "cpu",
            "cuda_available": bool(torch.cuda.is_available()),
            "torch_threads": torch.get_num_threads(),
        },
        "leakage_controls": {
            "shared_feature_interface": True,
            "shared_outer_folds": True,
            "actual_outer_targets_inserted_recursively": False,
            "actual_2024_predictor_access": False,
            "maximum_source_month": str(pd.PeriodIndex(source["year_month"], freq="M").max()),
            "maximum_backtest_prediction_month": str(primary_predictions["prediction_month"].max()),
            "scaler_scope": "inner training only",
        },
    }

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    primary_fold_metrics.to_csv(METRICS_DIR / "deep_learning_fold_metrics.csv", index=False)
    write_summary_json(primary_summary, METRICS_DIR / "deep_learning_summary_metrics.json")
    write_summary_json(hyperparameters, METRICS_DIR / "deep_learning_hyperparameters.json")
    primary_predictions.to_csv(
        PREDICTIONS_DIR / "deep_learning_backtest_predictions.csv",
        index=False,
    )
    _plot_outputs(primary_predictions, primary_history)
    return primary_summary


def main() -> None:
    summary = run_deep_learning_pipeline()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
