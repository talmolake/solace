"""Direct multi-horizon LSTM for Botswana food-price inflation.

Supports both single-country (Botswana-only) and multi-country (global)
training. Always outputs 12 Botswana inflation values in a single forward pass.

Key design decisions:
- Direct output: nn.Linear(hidden_size, 12) — no recursive feeding of predictions
- Optional country embedding (dim=3) for multi-country candidates
- Per-country z-score scalers fitted on training data only
- Zimbabwe normalised by its own scaler so it cannot dominate the Huber loss
- Huber loss delta=1.0 matching the winning recursive experiment
- CPU-deterministic training using torch.use_deterministic_algorithms(True)
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sys
import tempfile
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "team-solace-mpl"))

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from analysis.feature_engineering import load_merged_data
from models.evaluate_models import (
    EvaluationFold,
    make_expanding_window_folds,
    rmse,
    mae,
    seasonal_naive_scale,
    write_summary_json,
)

# ── Constants ──────────────────────────────────────────────────────────────────
TARGET_COL = "bwa_food_inflation"
HORIZON = 12

COUNTRY_COLS = {
    "BWA": "bwa_food_inflation",
    "ZAF": "zaf_food_inflation",
    "NAM": "nam_food_inflation",
    "KEN": "ken_food_inflation",
    "ZWE": "zwe_food_inflation",
}

EXPERIMENT_DIR = REPO_ROOT / "outputs" / "experiments" / "global_direct_lstm"
PREDICTIONS_DIR = REPO_ROOT / "outputs" / "predictions"


# ── Config ────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class DirectLSTMConfig:
    sequence_length: int = 12
    hidden_size: int = 16
    dropout: float = 0.2
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    gradient_clip: float = 1.0
    batch_size: int = 16
    maximum_epochs: int = 300
    early_stopping_patience: int = 20
    early_stopping_min_delta: float = 0.0001
    inner_validation_months: int = 12
    huber_delta: float = 1.0
    seed: int = 2026
    countries: tuple[str, ...] = ("BWA",)
    embedding_dim: int = 3
    candidate_name: str = "candidate_a"


# ── Utilities ─────────────────────────────────────────────────────────────────
def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


@dataclass(frozen=True)
class CountryScaler:
    """Per-country z-score scaler fitted on training rows only."""
    mean: float
    std: float

    @classmethod
    def fit(cls, values: np.ndarray) -> "CountryScaler":
        arr = np.asarray(values, dtype=float)
        m = float(np.mean(arr))
        s = float(np.std(arr, ddof=0))
        if s <= np.finfo(float).eps:
            s = 1.0
        return cls(mean=m, std=s)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=float) - self.mean) / self.std

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=float) * self.std + self.mean


def state_dict_sha256(state_dict: dict) -> str:
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        digest.update(name.encode("utf-8"))
        tensor_bytes = (
            state_dict[name].detach().cpu().contiguous().view(torch.uint8).reshape(-1).tolist()
        )
        digest.update(bytes(tensor_bytes))
    return digest.hexdigest()


# ── Model ─────────────────────────────────────────────────────────────────────
class DirectInflationLSTM(nn.Module):
    """One LSTM layer → dropout → linear with 12 direct-horizon outputs.

    When use_embedding=True a small country embedding is concatenated to every
    time step of the input sequence before the recurrent layer.
    """

    def __init__(
        self,
        sequence_length: int,
        hidden_size: int = 16,
        dropout: float = 0.2,
        n_countries: int = 1,
        embedding_dim: int = 3,
        use_embedding: bool = False,
    ) -> None:
        super().__init__()
        self.use_embedding = use_embedding
        self.sequence_length = sequence_length

        if use_embedding and n_countries > 1:
            self.country_embedding = nn.Embedding(n_countries, embedding_dim)
            input_size = 1 + embedding_dim  # inflation value + embedding
        else:
            self.country_embedding = None
            input_size = 1  # just the inflation value

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size, HORIZON)

    def forward(
        self,
        sequence: torch.Tensor,  # (batch, seq_len, 1)
        country_id: torch.Tensor | None = None,  # (batch,)
    ) -> torch.Tensor:  # (batch, 12)
        if self.use_embedding and country_id is not None and self.country_embedding is not None:
            emb = self.country_embedding(country_id)  # (batch, embed_dim)
            emb_expanded = emb.unsqueeze(1).expand(-1, sequence.size(1), -1)
            x = torch.cat([sequence, emb_expanded], dim=-1)
        else:
            x = sequence
        recurrent_out, _ = self.lstm(x)
        final_state = recurrent_out[:, -1, :]  # (batch, hidden)
        return self.output(self.dropout(final_state))  # (batch, 12)


# ── Sequence building ─────────────────────────────────────────────────────────
def build_direct_sequences(
    series: np.ndarray,
    periods: pd.PeriodIndex,
    sequence_length: int,
    train_end: pd.Period,
    country_id: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[pd.Period]]:
    """Build (input_seq, target_vec_12) pairs for direct multi-horizon training.

    A pair is eligible only when ALL 12 future months are within the training
    window (periods <= train_end). No target vector crosses the fold boundary.

    Returns:
        X: (N, seq_len, 1) scaled input sequences
        y: (N, 12) scaled target vectors
        country_ids: (N,) integer country identifiers
        target_start_periods: list of first target month for each example
    """
    seqs, targets, cids, tsp = [], [], [], []

    for i in range(sequence_length - 1, len(series) - HORIZON):
        seq_end_idx = i
        target_start_idx = i + 1
        target_end_idx = i + HORIZON

        # All 12 target months must be inside training window
        if periods[target_end_idx] > train_end:
            break

        seq = series[seq_end_idx - sequence_length + 1 : seq_end_idx + 1]
        tgt = series[target_start_idx : target_end_idx + 1]

        if len(seq) != sequence_length or len(tgt) != HORIZON:
            continue

        if np.any(np.isnan(seq)) or np.any(np.isnan(tgt)):
            continue

        seqs.append(seq.reshape(-1, 1).astype(np.float32))
        targets.append(tgt.astype(np.float32))
        cids.append(country_id)
        tsp.append(periods[target_start_idx])

    if not seqs:
        return (
            np.empty((0, sequence_length, 1), dtype=np.float32),
            np.empty((0, HORIZON), dtype=np.float32),
            np.array([], dtype=np.int64),
            [],
        )

    return (
        np.stack(seqs).astype(np.float32),
        np.stack(targets).astype(np.float32),
        np.array(cids, dtype=np.int64),
        tsp,
    )


# ── Data preparation ──────────────────────────────────────────────────────────
def load_country_series(source: pd.DataFrame, countries: Sequence[str]) -> dict[str, pd.Series]:
    """Return monthly inflation series indexed by PeriodIndex for each country."""
    result = {}
    for country in countries:
        col = COUNTRY_COLS[country]
        series = source[col].copy()
        series.index = pd.PeriodIndex(source["year_month"], freq="M")
        result[country] = series
    return result


def prepare_fold_data(
    source: pd.DataFrame,
    fold: EvaluationFold,
    config: DirectLSTMConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, CountryScaler]]:
    """Build training sequences for all configured countries.

    Inner-validation uses the last `inner_validation_months` of the Botswana
    training window for early stopping — identical design to the recursive LSTM.
    """
    country_series = load_country_series(source, config.countries)
    origin_period = fold.origin_period
    train_end_inner = origin_period - config.inner_validation_months

    # Fit scalers on inner training portion of each country
    scalers: dict[str, CountryScaler] = {}
    for country, series in country_series.items():
        inner_train = series[series.index <= train_end_inner].dropna()
        if len(inner_train) == 0:
            raise ValueError(f"No inner training data for {country}")
        scalers[country] = CountryScaler.fit(inner_train.to_numpy())

    all_X, all_y, all_cids = [], [], []
    for c_idx, country in enumerate(config.countries):
        series = country_series[country]
        scaler = scalers[country]
        all_periods = series.dropna().index
        values_raw = series.reindex(all_periods).to_numpy(dtype=float)
        values_scaled = scaler.transform(values_raw)

        X, y, cids, _ = build_direct_sequences(
            values_scaled, all_periods, config.sequence_length,
            train_end_inner, country_id=c_idx,
        )
        if len(X) > 0:
            all_X.append(X)
            all_y.append(y)
            all_cids.append(cids)

    if not all_X:
        raise ValueError("No training sequences could be built")

    X_all = np.concatenate(all_X, axis=0)
    y_all = np.concatenate(all_y, axis=0)
    cids_all = np.concatenate(all_cids, axis=0)

    return X_all, y_all, cids_all, scalers


def prepare_validation_data(
    source: pd.DataFrame,
    fold: EvaluationFold,
    config: DirectLSTMConfig,
    scalers: dict[str, CountryScaler],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build inner-validation sequences for Botswana only (for early stopping)."""
    country_series = load_country_series(source, config.countries)
    bwa_series = country_series["BWA"]
    origin_period = fold.origin_period
    train_end_inner = origin_period - config.inner_validation_months
    val_end = origin_period

    bwa_scaler = scalers["BWA"]
    bwa_full = bwa_series.dropna()
    bwa_periods = bwa_full.index
    bwa_values_scaled = bwa_scaler.transform(bwa_full.to_numpy(dtype=float))

    # Inner-validation sequences: targets must be within (train_end_inner, val_end]
    seqs, targets, _ = [], [], []
    for i in range(config.sequence_length - 1, len(bwa_values_scaled) - HORIZON):
        seq_periods = bwa_periods[i - config.sequence_length + 1 : i + 1]
        target_start_idx = i + 1
        target_end_idx = i + HORIZON

        if target_end_idx >= len(bwa_periods):
            break

        first_target = bwa_periods[target_start_idx]
        last_target = bwa_periods[target_end_idx]

        # Sequence must start after inner train end and end before or at origin
        if first_target <= train_end_inner:
            continue
        if last_target > val_end:
            break

        seq = bwa_values_scaled[i - config.sequence_length + 1 : i + 1]
        tgt = bwa_values_scaled[target_start_idx : target_end_idx + 1]

        if len(seq) != config.sequence_length or len(tgt) != HORIZON:
            continue
        if np.any(np.isnan(seq)) or np.any(np.isnan(tgt)):
            continue

        seqs.append(seq.reshape(-1, 1).astype(np.float32))
        targets.append(tgt.astype(np.float32))

    if not seqs:
        return (
            np.empty((0, config.sequence_length, 1), dtype=np.float32),
            np.empty((0, HORIZON), dtype=np.float32),
            np.zeros(0, dtype=np.int64),
        )

    bwa_idx = list(config.countries).index("BWA")
    cids = np.zeros(len(seqs), dtype=np.int64) + bwa_idx
    return np.stack(seqs), np.stack(targets), cids


# ── Training ──────────────────────────────────────────────────────────────────
def train_one_fold(
    source: pd.DataFrame,
    fold: EvaluationFold,
    config: DirectLSTMConfig,
) -> tuple[DirectInflationLSTM, dict[str, CountryScaler], dict, pd.DataFrame]:
    """Train one fold and return best model (by inner-val RMSE), scalers, record, history."""
    set_global_seed(config.seed)
    started = perf_counter()

    X_train, y_train, cids_train, scalers = prepare_fold_data(source, fold, config)
    X_val, y_val, cids_val = prepare_validation_data(source, fold, config, scalers)

    use_embedding = len(config.countries) > 1
    n_countries = len(config.countries)

    model = DirectInflationLSTM(
        sequence_length=config.sequence_length,
        hidden_size=config.hidden_size,
        dropout=config.dropout,
        n_countries=n_countries,
        embedding_dim=config.embedding_dim,
        use_embedding=use_embedding,
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    loss_fn = nn.HuberLoss(delta=config.huber_delta, reduction="mean")

    dataset = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train),
        torch.tensor(cids_train, dtype=torch.long),
    )
    generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(
        dataset, batch_size=config.batch_size, shuffle=True,
        generator=generator, num_workers=0,
    )

    best_val_rmse = float("inf")
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0
    history_rows = []

    for epoch in range(1, config.maximum_epochs + 1):
        model.train()
        total_loss = 0.0
        n_obs = 0
        for xb, yb, cb in loader:
            optimizer.zero_grad()
            if use_embedding:
                preds = model(xb, cb)
            else:
                preds = model(xb)
            loss = loss_fn(preds, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)
            n_obs += len(xb)

        # Validation RMSE (Botswana only, on raw scale)
        val_rmse_scaled = float("inf")
        if len(X_val) > 0:
            model.eval()
            with torch.no_grad():
                xv = torch.from_numpy(X_val)
                cv = torch.tensor(cids_val, dtype=torch.long) if use_embedding else None
                if use_embedding:
                    val_preds_scaled = model(xv, cv).numpy()
                else:
                    val_preds_scaled = model(xv).numpy()
            # Unscale and compute RMSE across all horizons
            bwa_scaler = scalers["BWA"]
            val_preds_raw = bwa_scaler.inverse_transform(val_preds_scaled)
            val_actual_raw = bwa_scaler.inverse_transform(y_val)
            val_rmse_scaled = float(rmse(val_actual_raw.ravel(), val_preds_raw.ravel()))

        improved = val_rmse_scaled < best_val_rmse - config.early_stopping_min_delta
        if improved:
            best_val_rmse = val_rmse_scaled
            best_state = deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        history_rows.append({
            "fold": fold.fold,
            "seed": config.seed,
            "epoch": epoch,
            "training_loss_scaled": total_loss / max(n_obs, 1),
            "inner_validation_rmse": val_rmse_scaled,
            "is_best": improved,
        })
        if epochs_without_improvement >= config.early_stopping_patience:
            break

    if best_state is None:
        raise RuntimeError(f"Fold {fold.fold} never produced a valid model state")

    model.load_state_dict(best_state)
    runtime = perf_counter() - started

    record = {
        "fold": fold.fold,
        "seed": config.seed,
        "candidate": config.candidate_name,
        "countries": list(config.countries),
        "sequence_length": config.sequence_length,
        "hidden_size": config.hidden_size,
        "n_train_sequences": int(len(X_train)),
        "n_val_sequences": int(len(X_val)),
        "epochs_trained": len(history_rows),
        "best_epoch": best_epoch,
        "best_inner_val_rmse": best_val_rmse,
        "best_state_sha256": state_dict_sha256(model.state_dict()),
        "runtime_seconds": runtime,
    }

    return model, scalers, record, pd.DataFrame(history_rows)


# ── Inference ─────────────────────────────────────────────────────────────────
def direct_forecast_fold(
    model: DirectInflationLSTM,
    source: pd.DataFrame,
    fold: EvaluationFold,
    scalers: dict[str, CountryScaler],
    config: DirectLSTMConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate 12-month direct forecast for Botswana using fold origin as context end.

    Returns (forecasts_raw, actuals_raw) — both shape (12,).
    """
    bwa_series = load_country_series(source, ["BWA"])["BWA"]
    bwa_scaler = scalers["BWA"]
    bwa_periods = bwa_series.dropna().index
    bwa_values = bwa_series.dropna().to_numpy(dtype=float)
    bwa_values_scaled = bwa_scaler.transform(bwa_values)

    origin = fold.origin_period
    origin_idx = np.where(bwa_periods == origin)[0]
    if len(origin_idx) == 0:
        raise ValueError(f"Fold origin {origin} not found in BWA series")
    origin_idx = int(origin_idx[0])

    if origin_idx < config.sequence_length - 1:
        raise ValueError("Not enough history for sequence at fold origin")

    seq = bwa_values_scaled[origin_idx - config.sequence_length + 1 : origin_idx + 1]
    seq_tensor = torch.from_numpy(seq.reshape(1, -1, 1).astype(np.float32))

    use_embedding = len(config.countries) > 1
    bwa_idx = list(config.countries).index("BWA")

    model.eval()
    with torch.no_grad():
        if use_embedding:
            cid = torch.tensor([bwa_idx], dtype=torch.long)
            preds_scaled = model(seq_tensor, cid).numpy().ravel()
        else:
            preds_scaled = model(seq_tensor).numpy().ravel()

    forecasts_raw = bwa_scaler.inverse_transform(preds_scaled)

    # Actuals
    val_periods = fold.validation_periods
    actuals_raw = []
    bwa_all = bwa_series.dropna()
    for p in val_periods:
        if p in bwa_all.index:
            actuals_raw.append(float(bwa_all.loc[p]))
        else:
            actuals_raw.append(float("nan"))

    return forecasts_raw, np.array(actuals_raw)


# ── Fold runner ───────────────────────────────────────────────────────────────
def run_candidate(
    source: pd.DataFrame,
    folds: list[EvaluationFold],
    config: DirectLSTMConfig,
) -> dict:
    """Run all five folds for one candidate. Returns structured results dict."""
    all_forecasts, all_actuals, all_fold_rmse = [], [], []
    all_records, all_histories = [], []
    fold_predictions = []
    total_runtime = 0.0

    for fold in folds:
        model, scalers, record, history = train_one_fold(source, fold, config)
        forecasts, actuals = direct_forecast_fold(model, source, fold, scalers, config)

        fold_rmse = rmse(actuals, forecasts)
        all_forecasts.append(forecasts)
        all_actuals.append(actuals)
        all_fold_rmse.append(fold_rmse)
        all_records.append(record)
        all_histories.append(history)
        total_runtime += record["runtime_seconds"]

        for h, (f, a) in enumerate(zip(forecasts, actuals), start=1):
            fold_predictions.append({
                "candidate": config.candidate_name,
                "seed": config.seed,
                "fold": fold.fold,
                "forecast_origin": fold.forecast_origin,
                "prediction_month": str(fold.validation_periods[h - 1]),
                "horizon": h,
                "actual": float(a),
                "forecast": float(f),
                "residual": float(a - f),
            })

    all_forecasts_flat = np.concatenate(all_forecasts)
    all_actuals_flat = np.concatenate(all_actuals)

    # Mask of valid (non-NaN) rows
    valid_mask = np.isfinite(all_actuals_flat) & np.isfinite(all_forecasts_flat)
    agg_rmse = rmse(all_actuals_flat[valid_mask], all_forecasts_flat[valid_mask])
    agg_mae = mae(all_actuals_flat[valid_mask], all_forecasts_flat[valid_mask])

    # MASE — use training data up to fold 1 origin
    bwa_series = load_country_series(source, ["BWA"])["BWA"]
    training_target = bwa_series.loc[bwa_series.index <= folds[0].origin_period].dropna().to_numpy()
    agg_mase = agg_mae / seasonal_naive_scale(training_target)

    # 2022-2023 RMSE
    shock_mask = [
        p.startswith("2022") or p.startswith("2023")
        for p in [row["prediction_month"] for row in fold_predictions]
    ]
    shock_forecasts = np.array([fold_predictions[i]["forecast"] for i in range(len(fold_predictions)) if shock_mask[i]])
    shock_actuals = np.array([fold_predictions[i]["actual"] for i in range(len(fold_predictions)) if shock_mask[i]])
    rmse_2022_2023 = rmse(shock_actuals, shock_forecasts) if len(shock_actuals) > 0 else float("nan")

    # Horizon-level RMSE
    horizon_rmses = []
    for h in range(1, HORIZON + 1):
        h_rows = [r for r in fold_predictions if r["horizon"] == h]
        h_actual = np.array([r["actual"] for r in h_rows])
        h_forecast = np.array([r["forecast"] for r in h_rows])
        horizon_rmses.append({
            "candidate": config.candidate_name,
            "horizon": h,
            "rmse": rmse(h_actual, h_forecast),
            "mae": mae(h_actual, h_forecast),
        })

    return {
        "candidate": config.candidate_name,
        "config": asdict(config),
        "aggregate_rmse": agg_rmse,
        "mae": agg_mae,
        "mase": agg_mase,
        "fold_rmses": all_fold_rmse,
        "mean_fold_rmse": float(np.mean(all_fold_rmse)),
        "std_fold_rmse": float(np.std(all_fold_rmse, ddof=0)),
        "rmse_2022_2023": rmse_2022_2023,
        "max_absolute_error": float(np.max(np.abs(all_actuals_flat[valid_mask] - all_forecasts_flat[valid_mask]))),
        "mean_residual": float(np.mean(all_actuals_flat[valid_mask] - all_forecasts_flat[valid_mask])),
        "runtime_seconds": total_runtime,
        "fold_predictions": fold_predictions,
        "horizon_metrics": horizon_rmses,
        "fold_records": all_records,
        "histories": pd.concat(all_histories, ignore_index=True),
    }


# ── Forecast generation ───────────────────────────────────────────────────────
def generate_final_forecast(
    source: pd.DataFrame,
    config: DirectLSTMConfig,
    selected_epoch: int | None = None,
) -> tuple[np.ndarray, dict]:
    """Train on ALL data through 2023-12 and produce the 12 direct 2024 forecasts.

    Uses 2023 as a held-out epoch-selection tail (same design as the recursive pipeline).
    If selected_epoch is None, runs early stopping with the 2023 tail to pick epoch.
    Then retrains for exactly that many epochs on full history.
    """
    set_global_seed(config.seed)
    bwa_series = load_country_series(source, ["BWA"])["BWA"]

    # Step 1: find best epoch using 2022-12 train / 2023 validation split
    train_cutoff = pd.Period("2022-12", freq="M")
    full_cutoff = pd.Period("2023-12", freq="M")

    # Fit scaler on data through 2022-12
    inner_train = bwa_series.loc[bwa_series.index <= train_cutoff].dropna()
    scaler = CountryScaler.fit(inner_train.to_numpy())

    bwa_all = bwa_series.dropna()
    bwa_periods = bwa_all.index
    bwa_scaled = scaler.transform(bwa_all.to_numpy(dtype=float))

    def make_model():
        use_emb = len(config.countries) > 1
        return DirectInflationLSTM(
            sequence_length=config.sequence_length,
            hidden_size=config.hidden_size,
            dropout=config.dropout,
            n_countries=max(len(config.countries), 1),
            embedding_dim=config.embedding_dim,
            use_embedding=use_emb,
        )

    if selected_epoch is None:
        # Build inner-training sequences (targets end at 2022-12)
        X_train_inner, y_train_inner, cids_inner, _ = build_direct_sequences(
            bwa_scaled, bwa_periods, config.sequence_length, train_cutoff, country_id=0
        )
        # Build validation sequences (targets within 2023)
        val_start = pd.Period("2023-01", freq="M")
        val_end = pd.Period("2023-12", freq="M")
        X_val_seq, y_val_seq, val_cids = [], [], []
        for i in range(config.sequence_length - 1, len(bwa_scaled) - HORIZON):
            target_start_idx = i + 1
            target_end_idx = i + HORIZON
            if target_end_idx >= len(bwa_periods):
                break
            first_t = bwa_periods[target_start_idx]
            last_t = bwa_periods[target_end_idx]
            if first_t < val_start:
                continue
            if last_t > val_end:
                continue
            seq = bwa_scaled[i - config.sequence_length + 1 : i + 1]
            tgt = bwa_scaled[target_start_idx : target_end_idx + 1]
            if len(seq) == config.sequence_length and len(tgt) == HORIZON:
                X_val_seq.append(seq.reshape(-1, 1).astype(np.float32))
                y_val_seq.append(tgt.astype(np.float32))

        use_emb = len(config.countries) > 1
        model = make_model()
        optimizer = torch.optim.Adam(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        loss_fn = nn.HuberLoss(delta=config.huber_delta, reduction="mean")

        dataset = TensorDataset(
            torch.from_numpy(X_train_inner),
            torch.from_numpy(y_train_inner),
            torch.tensor(cids_inner, dtype=torch.long),
        )
        gen = torch.Generator().manual_seed(config.seed)
        loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, generator=gen, num_workers=0)

        best_rmse = float("inf")
        best_state = None
        best_epoch = 0
        epochs_without_improvement = 0

        X_val_t = torch.from_numpy(np.stack(X_val_seq)) if X_val_seq else None
        y_val_arr = np.stack(y_val_seq) if y_val_seq else None

        for epoch in range(1, config.maximum_epochs + 1):
            model.train()
            for xb, yb, cb in loader:
                optimizer.zero_grad()
                preds = model(xb, cb) if use_emb else model(xb)
                loss = loss_fn(preds, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
                optimizer.step()

            if X_val_t is not None and y_val_arr is not None:
                model.eval()
                with torch.no_grad():
                    vp = model(X_val_t).numpy()
                vp_raw = scaler.inverse_transform(vp)
                va_raw = scaler.inverse_transform(y_val_arr)
                v_rmse = float(rmse(va_raw.ravel(), vp_raw.ravel()))
                if v_rmse < best_rmse - config.early_stopping_min_delta:
                    best_rmse = v_rmse
                    best_state = deepcopy(model.state_dict())
                    best_epoch = epoch
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                if epochs_without_improvement >= config.early_stopping_patience:
                    break

        selected_epoch = best_epoch if best_epoch > 0 else epoch

    # Step 2: retrain on ALL data through 2023-12 for selected_epoch epochs
    set_global_seed(config.seed)
    # Refit scaler on ALL data
    full_train = bwa_series.loc[bwa_series.index <= full_cutoff].dropna()
    full_scaler = CountryScaler.fit(full_train.to_numpy())

    bwa_full = bwa_series.loc[bwa_series.index <= full_cutoff].dropna()
    bwa_full_periods = bwa_full.index
    bwa_full_scaled = full_scaler.transform(bwa_full.to_numpy(dtype=float))

    X_full, y_full, cids_full, _ = build_direct_sequences(
        bwa_full_scaled, bwa_full_periods,
        config.sequence_length, full_cutoff, country_id=0
    )

    use_emb = len(config.countries) > 1
    final_model = make_model()
    final_opt = torch.optim.Adam(
        final_model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    final_loss_fn = nn.HuberLoss(delta=config.huber_delta, reduction="mean")

    final_ds = TensorDataset(
        torch.from_numpy(X_full),
        torch.from_numpy(y_full),
        torch.tensor(cids_full, dtype=torch.long),
    )
    final_gen = torch.Generator().manual_seed(config.seed)
    final_loader = DataLoader(final_ds, batch_size=config.batch_size, shuffle=True, generator=final_gen, num_workers=0)

    for _ in range(selected_epoch):
        final_model.train()
        for xb, yb, cb in final_loader:
            final_opt.zero_grad()
            preds = final_model(xb, cb) if use_emb else final_model(xb)
            loss = final_loss_fn(preds, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(final_model.parameters(), config.gradient_clip)
            final_opt.step()

    # Step 3: generate 2024 forecast using last 'sequence_length' months of 2023
    final_model.eval()
    last_seq_raw = bwa_full.iloc[-config.sequence_length:].to_numpy(dtype=float)
    last_seq_scaled = full_scaler.transform(last_seq_raw)
    seq_tensor = torch.from_numpy(last_seq_scaled.reshape(1, -1, 1).astype(np.float32))

    with torch.no_grad():
        preds_scaled = final_model(seq_tensor).numpy().ravel()

    forecasts_raw = full_scaler.inverse_transform(preds_scaled)

    # Verify no 2024 data used
    assert bwa_full_periods.max() == full_cutoff, "Training data extends beyond 2023-12"

    record = {
        "candidate": config.candidate_name,
        "selected_epoch": selected_epoch,
        "training_data_end": str(full_cutoff),
        "sequence_input_start": str(bwa_full_periods[-config.sequence_length]),
        "sequence_input_end": str(bwa_full_periods[-1]),
        "model_state_sha256": state_dict_sha256(final_model.state_dict()),
        "full_scaler_mean": full_scaler.mean,
        "full_scaler_std": full_scaler.std,
        "actual_2024_target_access": False,
        "actual_2024_predictor_access": False,
    }

    return forecasts_raw, record
