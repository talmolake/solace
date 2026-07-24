"""Generate the approved seed-2026 compact-LSTM forecast for 2024.

Phase 10 freezes the Phase 9 selection and every LSTM hyperparameter. The final
fit uses 2023 as a chronological internal-validation tail to select an epoch,
then reinitialises seed 2026, refits scalers through 2023-12, retrains for
exactly that epoch count, and recursively forecasts January-December 2024.
No actual 2024 target or predictor value is read.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Sequence
import hashlib
import json
import os
import platform
import sys
import tempfile


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "team-solace-mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from analysis.feature_engineering import (
    EXOGENOUS_FEATURES,
    EXOGENOUS_LAG,
    FEATURE_NAMES,
    TARGET,
    TARGET_LAGS,
    FeatureEngineeringResult,
    build_features,
    build_forecast_feature_row,
    load_merged_data,
)
from models.deep_learning_model import (
    CompactLSTM,
    LSTMConfig,
    Standardizer,
    build_training_sequences,
    fit_training_only_scalers,
    parameter_count,
    recursive_forecast,
    set_global_seed,
    state_dict_sha256,
)
from models.evaluate_models import rmse, write_summary_json


DECISION_PATH = REPO_ROOT / "outputs" / "metrics" / "model_selection_decision.json"
HYPERPARAMETERS_PATH = REPO_ROOT / "outputs" / "metrics" / "deep_learning_hyperparameters.json"
SUBMISSION_PATH = REPO_ROOT / "outputs" / "predictions" / "final_2024_forecast.csv"
AUDIT_PATH = REPO_ROOT / "outputs" / "metrics" / "final_2024_forecast_audit.csv"
METADATA_PATH = REPO_ROOT / "outputs" / "metrics" / "final_2024_forecast_metadata.json"
FIGURE_PATH = REPO_ROOT / "outputs" / "figures" / "comparison" / "final_2024_forecast.png"
DATA_PATH = REPO_ROOT / "data" / "monthly_master_descriptive.csv"

DATA_CUTOFF = pd.Period("2023-12", freq="M")
FORECAST_PERIODS = pd.period_range("2024-01", "2024-12", freq="M")
SELECTION_VALIDATION_PERIODS = pd.period_range("2023-01", "2023-12", freq="M")
APPROVED_MODEL = "lstm"
APPROVED_SEED = 2026
EXPECTED_SOURCE_CANONICAL_SHA256 = (
    "b10f5a9adce667bd4836cae3a28f890af2ba24eb50dc782394fe9a321354e150"
)


def _read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def raw_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_text_sha256(path: Path) -> str:
    content = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(content).hexdigest()


def scaler_sha256(scaler: Standardizer, names: Sequence[str]) -> str:
    """Hash a scaler's ordered names and exact float64 parameters."""
    digest = hashlib.sha256()
    for name in names:
        digest.update(str(name).encode("utf-8"))
        digest.update(b"\0")
    digest.update(np.asarray(scaler.mean, dtype="<f8").tobytes())
    digest.update(np.asarray(scaler.scale, dtype="<f8").tobytes())
    return digest.hexdigest()


def combined_scaler_sha256(feature_hash: str, target_hash: str) -> str:
    return hashlib.sha256(f"{feature_hash}:{target_hash}".encode("ascii")).hexdigest()


def _config_contract(config: LSTMConfig) -> dict[str, object]:
    return {
        "sequence_length": config.sequence_length,
        "hidden_size": config.hidden_size,
        "num_layers": config.num_layers,
        "dropout": config.dropout,
        "learning_rate": config.learning_rate,
        "weight_decay": config.weight_decay,
        "gradient_clip": config.gradient_clip,
        "batch_size": config.batch_size,
        "maximum_epochs": config.maximum_epochs,
        "early_stopping_patience": config.early_stopping_patience,
        "early_stopping_min_delta": config.early_stopping_min_delta,
        "inner_validation_months": config.inner_validation_months,
        "seed": config.seed,
    }


def validate_phase_10_gate(config: LSTMConfig) -> dict[str, object]:
    """Reject any drift in the frozen model selection or implementation."""
    decision = _read_json(DECISION_PATH)
    hyperparameters = _read_json(HYPERPARAMETERS_PATH)
    if decision.get("selected_model") != APPROVED_MODEL:
        raise ValueError("Frozen Phase 9 decision does not select the compact LSTM")
    if decision.get("authoritative_lstm_seed") != APPROVED_SEED:
        raise ValueError("Frozen Phase 9 decision does not use seed 2026")
    if decision.get("statistical_superiority_claimed") is not False:
        raise ValueError("The qualified Phase 9 statistical conclusion changed")
    if not decision.get("implementations_frozen"):
        raise ValueError("Phase 9 implementations are not marked frozen")

    expected_config = hyperparameters["configuration"]
    if _config_contract(config) != expected_config:
        raise ValueError("Final-fit configuration differs from the approved LSTM configuration")
    if list(hyperparameters["features"]) != list(FEATURE_NAMES):
        raise ValueError("Final-fit feature order differs from the approved 11-feature interface")
    if config.seed != APPROVED_SEED:
        raise ValueError("Only predefined seed 2026 is authorised for the final forecast")

    frozen_deep_hash = decision["frozen_inputs"]["models/deep_learning_model.py"]
    observed_deep_hash = raw_sha256(REPO_ROOT / "models" / "deep_learning_model.py")
    if observed_deep_hash != frozen_deep_hash:
        raise ValueError("The frozen Phase 8 LSTM implementation changed")
    if canonical_text_sha256(DATA_PATH) != EXPECTED_SOURCE_CANONICAL_SHA256:
        raise ValueError("The authoritative forecasting dataset changed")
    return decision


def pick_best_model(decision_path: Path = DECISION_PATH) -> str:
    """Read the frozen selection instead of re-selecting from observed scores."""
    decision = _read_json(decision_path)
    selected = str(decision.get("selected_model", ""))
    if selected != APPROVED_MODEL or decision.get("authoritative_lstm_seed") != APPROVED_SEED:
        raise ValueError("Phase 10 requires the frozen seed-2026 compact-LSTM decision")
    return selected


def _period_index(frame: pd.DataFrame | pd.Series) -> pd.PeriodIndex:
    return pd.PeriodIndex(frame.index, freq="M")


def _scaled_sequences(
    features: pd.DataFrame,
    target: pd.Series,
    feature_scaler: Standardizer,
    target_scaler: Standardizer,
    sequence_length: int,
):
    scaled_features = pd.DataFrame(
        feature_scaler.transform(features.to_numpy(dtype=float)),
        index=features.index,
        columns=features.columns,
    )
    scaled_target = pd.Series(
        target_scaler.transform(target.to_numpy(dtype=float).reshape(-1, 1)).ravel(),
        index=target.index,
        name=target.name,
    )
    return build_training_sequences(scaled_features, scaled_target, sequence_length)


def _training_components(
    sequences,
    config: LSTMConfig,
) -> tuple[CompactLSTM, torch.optim.Optimizer, nn.Module, DataLoader]:
    model = CompactLSTM(
        input_size=len(FEATURE_NAMES),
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
    return model, optimizer, loss_function, loader


def _train_one_epoch(
    model: CompactLSTM,
    optimizer: torch.optim.Optimizer,
    loss_function: nn.Module,
    loader: DataLoader,
    gradient_clip: float,
) -> float:
    model.train()
    total_loss = 0.0
    observations = 0
    for batch_features, batch_target in loader:
        optimizer.zero_grad()
        predictions = model(batch_features)
        loss = loss_function(predictions, batch_target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        optimizer.step()
        total_loss += float(loss.item()) * len(batch_features)
        observations += len(batch_features)
    return total_loss / observations


def select_final_epoch(
    source: pd.DataFrame,
    feature_result: FeatureEngineeringResult,
    config: LSTMConfig,
) -> tuple[int, dict[str, object], pd.DataFrame]:
    """Select an epoch using 2023 only as a chronological validation tail."""
    started = perf_counter()
    set_global_seed(config.seed)
    periods = _period_index(feature_result.X)
    train_mask = periods <= pd.Period("2022-12", freq="M")
    selection_features = feature_result.X.loc[train_mask]
    selection_target = feature_result.y.loc[train_mask]
    if str(periods.max()) != str(DATA_CUTOFF):
        raise ValueError("Feature data must end at 2023-12")
    if not SELECTION_VALIDATION_PERIODS.equals(periods[~train_mask]):
        raise ValueError("The epoch-selection validation tail must be exactly 2023-01 to 2023-12")

    feature_scaler, target_scaler = fit_training_only_scalers(
        selection_features, selection_target
    )
    sequences = _scaled_sequences(
        selection_features,
        selection_target,
        feature_scaler,
        target_scaler,
        config.sequence_length,
    )
    model, optimizer, loss_function, loader = _training_components(sequences, config)
    validation_actual = feature_result.y.copy()
    validation_actual.index = periods
    validation_actual = validation_actual.reindex(SELECTION_VALIDATION_PERIODS)

    best_validation_rmse = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    history_rows: list[dict[str, float | int | bool]] = []

    for epoch in range(1, config.maximum_epochs + 1):
        training_loss = _train_one_epoch(
            model, optimizer, loss_function, loader, config.gradient_clip
        )
        validation_forecast = recursive_forecast(
            model,
            source,
            feature_result,
            pd.Period("2022-12", freq="M"),
            SELECTION_VALIDATION_PERIODS,
            feature_scaler,
            target_scaler,
            config.sequence_length,
        )
        validation_rmse = rmse(validation_actual.to_numpy(dtype=float), validation_forecast)
        improved = validation_rmse < best_validation_rmse - config.early_stopping_min_delta
        if improved:
            best_validation_rmse = validation_rmse
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        history_rows.append(
            {
                "epoch": epoch,
                "training_mse_scaled": training_loss,
                "inner_validation_rmse": validation_rmse,
                "is_best": improved,
            }
        )
        if epochs_without_improvement >= config.early_stopping_patience:
            break

    if best_state is None or best_epoch < 1:
        raise RuntimeError("Final epoch selection did not produce a valid model state")
    record: dict[str, object] = {
        "strategy": "chronological 2023 validation tail used only to select epoch",
        "training_start": str(periods[train_mask].min()),
        "training_end": "2022-12",
        "training_rows": int(train_mask.sum()),
        "training_sequences": len(sequences.X),
        "validation_start": "2023-01",
        "validation_end": "2023-12",
        "validation_rows": 12,
        "scaler_fit_start": str(periods[train_mask].min()),
        "scaler_fit_end": "2022-12",
        "selected_epoch": best_epoch,
        "epochs_evaluated": len(history_rows),
        "best_validation_rmse": best_validation_rmse,
        "selection_model_sha256": state_dict_sha256(best_state),
        "feature_scaler_sha256": scaler_sha256(feature_scaler, FEATURE_NAMES),
        "target_scaler_sha256": scaler_sha256(target_scaler, [TARGET]),
        "runtime_seconds": perf_counter() - started,
        "actual_2024_information_used": False,
    }
    return best_epoch, record, pd.DataFrame(history_rows)


def fit_final_model(
    feature_result: FeatureEngineeringResult,
    config: LSTMConfig,
    selected_epoch: int,
) -> tuple[CompactLSTM, Standardizer, Standardizer, dict[str, object]]:
    """Reinitialise and train on all historical rows for the selected epochs."""
    if not 1 <= selected_epoch <= config.maximum_epochs:
        raise ValueError("Selected epoch is outside the frozen training limit")
    started = perf_counter()
    set_global_seed(config.seed)
    periods = _period_index(feature_result.X)
    if str(periods.max()) != str(DATA_CUTOFF):
        raise ValueError("Final fitting data must stop at 2023-12")

    feature_scaler, target_scaler = fit_training_only_scalers(
        feature_result.X, feature_result.y
    )
    sequences = _scaled_sequences(
        feature_result.X,
        feature_result.y,
        feature_scaler,
        target_scaler,
        config.sequence_length,
    )
    model, optimizer, loss_function, loader = _training_components(sequences, config)
    final_training_loss = float("nan")
    for _ in range(selected_epoch):
        final_training_loss = _train_one_epoch(
            model, optimizer, loss_function, loader, config.gradient_clip
        )
    model.eval()

    feature_hash = scaler_sha256(feature_scaler, FEATURE_NAMES)
    target_hash = scaler_sha256(target_scaler, [TARGET])
    record: dict[str, object] = {
        "strategy": "seed-2026 reinitialisation and all-history retraining for selected epochs",
        "training_start": str(periods.min()),
        "training_end": str(periods.max()),
        "training_rows": len(periods),
        "training_sequences": len(sequences.X),
        "scaler_fit_start": str(periods.min()),
        "scaler_fit_end": str(periods.max()),
        "selected_epoch": selected_epoch,
        "epochs_trained": selected_epoch,
        "final_training_mse_scaled": final_training_loss,
        "model_state_sha256": state_dict_sha256(model.state_dict()),
        "feature_scaler_sha256": feature_hash,
        "target_scaler_sha256": target_hash,
        "combined_scalers_sha256": combined_scaler_sha256(feature_hash, target_hash),
        "trainable_parameters": parameter_count(model),
        "runtime_seconds": perf_counter() - started,
        "actual_2024_information_used": False,
    }
    return model, feature_scaler, target_scaler, record


def recursive_forecast_with_audit(
    model: CompactLSTM,
    source: pd.DataFrame,
    feature_result: FeatureEngineeringResult,
    feature_scaler: Standardizer,
    target_scaler: Standardizer,
    config: LSTMConfig,
    selected_epoch: int,
    model_hash: str,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Generate the 12 forecasts and retain the exact feature/dependency trail."""
    source_periods = pd.PeriodIndex(source["year_month"], freq="M")
    if source_periods.max() != DATA_CUTOFF:
        raise ValueError("Authoritative source must stop at 2023-12")

    target_history = feature_result.y.copy()
    target_history.index = _period_index(feature_result.y)
    target_history = target_history.loc[:DATA_CUTOFF]
    feature_history = feature_result.X.copy()
    feature_history.index = _period_index(feature_result.X)
    feature_history = feature_history.loc[:DATA_CUTOFF]

    forecasts: list[float] = []
    audit_rows: list[dict[str, object]] = []
    model.eval()
    with torch.no_grad():
        for step, period in enumerate(FORECAST_PERIODS, start=1):
            row = build_forecast_feature_row(target_history, source, period)
            if row.isna().any():
                raise ValueError(f"Forecast features contain missing values for {period}")
            row.name = period
            feature_history.loc[period, list(FEATURE_NAMES)] = row.to_numpy(dtype=float)
            sequence = feature_history.loc[:period].tail(config.sequence_length)
            if len(sequence) != config.sequence_length or sequence.index.max() != period:
                raise AssertionError("Final recursive sequence contract failed")
            scaled = feature_scaler.transform(sequence.to_numpy(dtype=float)).astype(np.float32)
            tensor = torch.tensor(scaled.tolist(), dtype=torch.float32).unsqueeze(0)
            scaled_prediction = float(model(tensor).item())
            prediction = float(
                target_scaler.inverse_transform(np.array([[scaled_prediction]]))[0, 0]
            )

            exogenous_period = period - EXOGENOUS_LAG
            if exogenous_period.year != 2023:
                raise AssertionError("2024 lag-12 exogenous mapping did not remain in 2023")
            audit: dict[str, object] = {
                "year_month": str(period),
                "forecast": prediction,
                "recursive_step": step,
                "sequence_start": str(sequence.index.min()),
                "sequence_end": str(sequence.index.max()),
                "feature_generation_status": "passed: prior targets and 2023 lag-12 exogenous only",
                "model_seed": config.seed,
                "selected_epoch": selected_epoch,
                "model_hash": model_hash,
                "data_cutoff": str(DATA_CUTOFF),
                "lag12_exogenous_source_month": str(exogenous_period),
                "rolling_3_start": str(period - 3),
                "rolling_3_end": str(period - 1),
                "rolling_12_start": str(period - 12),
                "rolling_12_end": str(period - 1),
                "actual_2024_target_access": False,
                "actual_2024_predictor_access": False,
            }
            for lag in TARGET_LAGS:
                audit[f"target_lag_{lag}_source_month"] = str(period - lag)
            for feature_name in FEATURE_NAMES:
                audit[f"feature__{feature_name}"] = float(row[feature_name])
            audit_rows.append(audit)
            forecasts.append(prediction)
            target_history.loc[period] = prediction

    forecast_array = np.asarray(forecasts, dtype=float)
    approved_path_forecast = recursive_forecast(
        model,
        source,
        feature_result,
        DATA_CUTOFF,
        FORECAST_PERIODS,
        feature_scaler,
        target_scaler,
        config.sequence_length,
    )
    if not np.array_equal(forecast_array, approved_path_forecast):
        raise AssertionError("Audited recursion differs from the approved LSTM forecast path")
    return forecast_array, pd.DataFrame(audit_rows)


def validate_submission(frame: pd.DataFrame) -> None:
    if list(frame.columns) != ["year_month", "forecast"]:
        raise ValueError("Submission columns must be exactly year_month,forecast")
    if frame.shape != (12, 2):
        raise ValueError("Submission must contain exactly 12 rows and two columns")
    if frame["year_month"].tolist() != FORECAST_PERIODS.astype(str).tolist():
        raise ValueError("Submission months must be ordered 2024-01 through 2024-12")
    if frame["year_month"].duplicated().any() or frame["forecast"].isna().any():
        raise ValueError("Submission contains duplicate months or missing forecasts")
    if not pd.api.types.is_numeric_dtype(frame["forecast"]):
        raise ValueError("Forecast values must be numeric")


def plot_final_forecast(source: pd.DataFrame, forecast: pd.DataFrame) -> None:
    """Export the static observed-history/forecast boundary chart.

    Chart contract: temporal trend; 288 observed source rows and 12 forecast
    rows; hard two-root cap with charcoal observed and gold dashed forecast;
    line style, markers, direct boundary and legend prevent color-only meaning.
    """
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    history = source[["date", TARGET]].dropna().copy()
    forecast_dates = pd.to_datetime(forecast["year_month"] + "-01")
    ink = "#1F2937"
    gold = "#C28E2C"
    grey = "#6B7280"
    light_grey = "#E5E7EB"

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
            "text.color": ink,
            "axes.labelcolor": ink,
        }
    )
    figure, axis = plt.subplots(figsize=(12, 5.2))
    axis.plot(
        history["date"],
        history[TARGET],
        color=ink,
        linewidth=1.7,
        label="Observed through Dec 2023",
    )
    axis.plot(
        forecast_dates,
        forecast["forecast"],
        color=gold,
        linewidth=2.0,
        linestyle="--",
        marker="o",
        markersize=4.0,
        markeredgecolor=ink,
        markeredgewidth=0.4,
        label="Seed-2026 LSTM forecast",
    )
    boundary = pd.Timestamp("2024-01-01")
    axis.axvline(boundary, color=grey, linewidth=1.2, linestyle=":")
    axis.annotate(
        "Forecast begins",
        xy=(boundary, axis.get_ylim()[1]),
        xytext=(6, -8),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=8,
        color=grey,
    )
    figure.suptitle(
        "Botswana food inflation: observed history and 2024 forecast",
        x=0.08,
        y=0.98,
        ha="left",
        fontsize=14,
        fontweight="bold",
    )
    figure.text(
        0.08,
        0.91,
        "Monthly year-over-year percentage change; observed through Dec 2023, forecast Jan-Dec 2024",
        fontsize=9,
        color=grey,
    )
    axis.set_ylabel("Year-over-year inflation (percentage points)")
    axis.set_xlabel("Month")
    axis.xaxis.set_major_locator(mdates.YearLocator(3))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axis.grid(axis="y", color=light_grey, linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(grey)
    axis.tick_params(colors=ink, labelsize=8)
    axis.legend(frameon=False, ncol=2, loc="upper left")
    axis.margins(x=0.01)
    figure.text(
        0.08,
        0.015,
        "Forecast values are model outputs, not observations. Source: frozen monthly dataset and Phase 10 final fit.",
        fontsize=8,
        color=grey,
    )
    figure.tight_layout(rect=[0.05, 0.06, 0.99, 0.88])
    figure.savefig(FIGURE_PATH, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _update_decision(
    decision: dict[str, object],
    metadata: dict[str, object],
) -> dict[str, object]:
    updated = deepcopy(decision)
    updated["schema_version"] = 2
    updated["phase"] = 10
    updated["status"] = "final_2024_forecast_complete_pending_review"
    updated["forecast_generation_approved"] = True
    updated["forecast_generation_status"] = "completed under the approved Phase 10 contract"
    updated["hcp_projection_approved"] = False
    updated["hcp_projection_status"] = "blocked pending separate review and approval"
    updated["final_forecast"] = {
        "selected_model": metadata["selected_model"],
        "model_seed": metadata["model_seed"],
        "data_cutoff": metadata["data_cutoff"],
        "selected_epoch": metadata["epoch_selection"]["selected_epoch"],
        "scaler_fit_period": [
            metadata["final_fit"]["scaler_fit_start"],
            metadata["final_fit"]["scaler_fit_end"],
        ],
        "model_state_sha256": metadata["final_fit"]["model_state_sha256"],
        "combined_scalers_sha256": metadata["final_fit"]["combined_scalers_sha256"],
        "forecast_generation_timestamp_utc": metadata["forecast_generation_timestamp_utc"],
        "submission_path": metadata["outputs"]["submission_path"],
        "submission_canonical_text_sha256": metadata["outputs"][
            "submission_canonical_text_sha256"
        ],
        "audit_path": metadata["outputs"]["audit_path"],
        "figure_path": metadata["outputs"]["figure_path"],
        "replay_verified": metadata["reproducibility"]["replay_verified"],
        "maximum_absolute_replay_difference": metadata["reproducibility"][
            "maximum_absolute_forecast_difference"
        ],
        "actual_2024_target_access": False,
        "actual_2024_predictor_access": False,
    }
    updated["output_contract"]["final_2024_forecast_generated"] = True
    updated["output_contract"].update(
        {
            "final_2024_forecast_rows": 12,
            "final_2024_forecast_columns": ["year_month", "forecast"],
        }
    )
    limitations = [
        item
        for item in updated["limitations"]
        if "has not yet been retrained" not in item
    ]
    required_limitations = [
        "Model-selection confidence remains qualified; statistical superiority over SARIMA was not established.",
        "Both model families retain residual autocorrelation and under-predicted the 2022 shock.",
        "The LSTM remains sensitive to random initialisation despite using the predefined seed 2026.",
        "Unprecedented 2024 shocks cannot be represented reliably by historical relationships.",
        "The 2024 forecast is conditional on historical relationships continuing.",
    ]
    for limitation in required_limitations:
        if limitation not in limitations:
            limitations.append(limitation)
    updated["limitations"] = limitations
    return updated


def generate_forecast(
    best_model_name: str = APPROVED_MODEL,
    config: LSTMConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Fit the approved model, verify a replay, and return Phase 10 artifacts."""
    active_config = config or LSTMConfig()
    if best_model_name != APPROVED_MODEL:
        raise ValueError("Phase 10 authorises only the frozen compact-LSTM selection")
    decision = validate_phase_10_gate(active_config)
    source = load_merged_data(DATA_PATH)
    source_periods = pd.PeriodIndex(source["year_month"], freq="M")
    if source_periods.max() != DATA_CUTOFF or (source_periods > DATA_CUTOFF).any():
        raise ValueError("Source data includes information after the approved 2023-12 cutoff")
    feature_result = build_features(source)
    if list(feature_result.feature_names) != list(FEATURE_NAMES):
        raise ValueError("Forecast feature interface changed")

    selected_epoch, epoch_record, epoch_history = select_final_epoch(
        source, feature_result, active_config
    )
    model, feature_scaler, target_scaler, final_record = fit_final_model(
        feature_result, active_config, selected_epoch
    )
    forecasts, audit = recursive_forecast_with_audit(
        model,
        source,
        feature_result,
        feature_scaler,
        target_scaler,
        active_config,
        selected_epoch,
        str(final_record["model_state_sha256"]),
    )

    replay_model, replay_feature_scaler, replay_target_scaler, replay_record = fit_final_model(
        feature_result, active_config, selected_epoch
    )
    replay_forecasts, replay_audit = recursive_forecast_with_audit(
        replay_model,
        source,
        feature_result,
        replay_feature_scaler,
        replay_target_scaler,
        active_config,
        selected_epoch,
        str(replay_record["model_state_sha256"]),
    )
    maximum_difference = float(np.max(np.abs(forecasts - replay_forecasts)))
    replay_verified = (
        maximum_difference <= 1e-8
        and final_record["model_state_sha256"] == replay_record["model_state_sha256"]
        and final_record["combined_scalers_sha256"]
        == replay_record["combined_scalers_sha256"]
        and audit.filter(like="feature__").equals(replay_audit.filter(like="feature__"))
    )
    if not replay_verified:
        raise AssertionError("Seed-2026 final forecast replay failed")

    submission = pd.DataFrame(
        {"year_month": FORECAST_PERIODS.astype(str), "forecast": forecasts}
    )
    validate_submission(submission)
    generated_at = (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )
    metadata: dict[str, object] = {
        "schema_version": 1,
        "phase": 10,
        "status": "success",
        "selected_model": APPROVED_MODEL,
        "model_seed": active_config.seed,
        "selection_decision_frozen": True,
        "selection_confidence": decision["selection_confidence"],
        "statistical_superiority_claimed": decision["statistical_superiority_claimed"],
        "data_cutoff": str(DATA_CUTOFF),
        "source_data_canonical_text_sha256": canonical_text_sha256(DATA_PATH),
        "forecast_generation_timestamp_utc": generated_at,
        "configuration": asdict(active_config),
        "features": list(FEATURE_NAMES),
        "epoch_selection": epoch_record,
        "final_fit": final_record,
        "feature_generation_audit": {
            "forecast_period": [str(FORECAST_PERIODS.min()), str(FORECAST_PERIODS.max())],
            "forecast_rows": len(submission),
            "recursive_target_updates": True,
            "rolling_features_use_prior_values_only": True,
            "centered_windows_used": False,
            "lag12_exogenous_source_period": ["2023-01", "2023-12"],
            "actual_2024_target_access": False,
            "actual_2024_predictor_access": False,
            "outer_test_actuals_inserted": False,
            "all_feature_rows_passed": bool(
                audit["feature_generation_status"].str.startswith("passed").all()
            ),
        },
        "reproducibility": {
            "replay_seed": active_config.seed,
            "replay_verified": replay_verified,
            "maximum_absolute_forecast_difference": maximum_difference,
            "model_hash_match": final_record["model_state_sha256"]
            == replay_record["model_state_sha256"],
            "scaler_hash_match": final_record["combined_scalers_sha256"]
            == replay_record["combined_scalers_sha256"],
        },
        "epoch_selection_history": epoch_history.to_dict(orient="records"),
        "environment": {
            "python_version": platform.python_version(),
            "pytorch_version": torch.__version__,
            "device": "cpu",
            "cuda_available": torch.cuda.is_available(),
            "torch_threads": torch.get_num_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
        "limitations": [
            "Model-selection confidence remains qualified and statistical superiority over SARIMA was not established.",
            "Residual autocorrelation remains and both models under-predicted the 2022 shock.",
            "The compact LSTM is sensitive to random initialisation; seed 2026 is predefined rather than selected post hoc.",
            "Unprecedented 2024 shocks cannot be represented reliably.",
            "The 2024 forecast is conditional on historical relationships continuing.",
        ],
    }
    return submission, audit, metadata


def write_outputs(
    submission: pd.DataFrame,
    audit: pd.DataFrame,
    metadata: dict[str, object],
) -> dict[str, object]:
    SUBMISSION_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(SUBMISSION_PATH, index=False)
    audit.to_csv(AUDIT_PATH, index=False)
    validate_submission(pd.read_csv(SUBMISSION_PATH))

    source = load_merged_data(DATA_PATH)
    plot_final_forecast(source, submission)
    metadata["outputs"] = {
        "submission_path": SUBMISSION_PATH.relative_to(REPO_ROOT).as_posix(),
        "submission_shape": list(submission.shape),
        "submission_columns": list(submission.columns),
        "submission_canonical_text_sha256": canonical_text_sha256(SUBMISSION_PATH),
        "audit_path": AUDIT_PATH.relative_to(REPO_ROOT).as_posix(),
        "audit_shape": list(audit.shape),
        "audit_canonical_text_sha256": canonical_text_sha256(AUDIT_PATH),
        "metadata_path": METADATA_PATH.relative_to(REPO_ROOT).as_posix(),
        "figure_path": FIGURE_PATH.relative_to(REPO_ROOT).as_posix(),
        "figure_raw_sha256": raw_sha256(FIGURE_PATH),
    }
    write_summary_json(metadata, METADATA_PATH)
    decision = _update_decision(_read_json(DECISION_PATH), metadata)
    write_summary_json(decision, DECISION_PATH)
    return decision


def run_final_forecast() -> tuple[pd.DataFrame, dict[str, object]]:
    selected = pick_best_model()
    submission, audit, metadata = generate_forecast(selected)
    decision = write_outputs(submission, audit, metadata)
    return submission, decision


def main() -> None:
    submission, decision = run_final_forecast()
    summary = {
        "status": decision["status"],
        "selected_model": decision["selected_model"],
        "model_seed": decision["authoritative_lstm_seed"],
        "selected_epoch": decision["final_forecast"]["selected_epoch"],
        "data_cutoff": decision["final_forecast"]["data_cutoff"],
        "forecast_rows": len(submission),
        "forecast_period": [submission["year_month"].min(), submission["year_month"].max()],
        "submission_path": decision["final_forecast"]["submission_path"],
        "submission_canonical_text_sha256": decision["final_forecast"][
            "submission_canonical_text_sha256"
        ],
        "replay_verified": decision["final_forecast"]["replay_verified"],
        "actual_2024_target_access": decision["final_forecast"][
            "actual_2024_target_access"
        ],
        "actual_2024_predictor_access": decision["final_forecast"][
            "actual_2024_predictor_access"
        ],
        "hcp_projection_approved": decision["hcp_projection_approved"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
