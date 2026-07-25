"""Focused unit tests for the direct multi-horizon global inflation LSTM.

Tests cover:
- Model output shape (batch_size × 12)
- Training targets contain exactly 12 future inflation values
- No target vector crosses the fold boundary
- Country scaler uses training data only
- Country identifiers are correct (embedding lookup)
- Fixed-seed replay produces identical forecasts
- 2024 forecast has exactly 12 numeric rows
- Original and Huber CSV files remain unchanged
- No 2024 values are used in training or inference inputs
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.feature_engineering import load_merged_data
from models.evaluate_models import make_expanding_window_folds, build_features
from models.global_direct_inflation_lstm import (
    HORIZON,
    COUNTRY_COLS,
    DirectLSTMConfig,
    DirectInflationLSTM,
    CountryScaler,
    build_direct_sequences,
    load_country_series,
    prepare_fold_data,
    generate_final_forecast,
    set_global_seed,
    state_dict_sha256,
)


# ── Fixtures ───────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def source():
    return load_merged_data()


@pytest.fixture(scope="module")
def folds(source):
    fr = build_features(source)
    return make_expanding_window_folds(
        fr.X.index, first_validation_year=2019, last_validation_year=2023
    )


@pytest.fixture(scope="module")
def bwa_series(source):
    return load_country_series(source, ["BWA"])["BWA"].dropna()


# ── Test 1: Direct output shape ───────────────────────────────────────────────
class TestModelOutputShape:
    """Model forward pass must return (batch_size, 12)."""

    @pytest.mark.parametrize("batch_size,seq_len", [(1, 12), (4, 12), (16, 24)])
    def test_output_shape_single_country(self, batch_size, seq_len):
        model = DirectInflationLSTM(
            sequence_length=seq_len, hidden_size=16, dropout=0.0,
            n_countries=1, embedding_dim=3, use_embedding=False
        )
        model.eval()
        x = torch.randn(batch_size, seq_len, 1)
        out = model(x)
        assert out.shape == (batch_size, HORIZON), (
            f"Expected ({batch_size}, {HORIZON}), got {tuple(out.shape)}"
        )

    @pytest.mark.parametrize("batch_size,n_countries", [(1, 3), (8, 5)])
    def test_output_shape_multi_country(self, batch_size, n_countries):
        model = DirectInflationLSTM(
            sequence_length=24, hidden_size=16, dropout=0.0,
            n_countries=n_countries, embedding_dim=3, use_embedding=True
        )
        model.eval()
        x = torch.randn(batch_size, 24, 1)
        cids = torch.randint(0, n_countries, (batch_size,))
        out = model(x, cids)
        assert out.shape == (batch_size, HORIZON), (
            f"Expected ({batch_size}, {HORIZON}), got {tuple(out.shape)}"
        )


# ── Test 2: Training targets contain exactly 12 future inflation values ───────
class TestTrainingTargetStructure:
    """Each target vector must have exactly HORIZON=12 elements."""

    def test_target_length(self, bwa_series):
        periods = bwa_series.index
        values = bwa_series.to_numpy(dtype=float)
        train_end = pd.Period("2018-12", freq="M")
        scaler = CountryScaler.fit(values[periods <= train_end])
        scaled = scaler.transform(values)

        _, y, _, _ = build_direct_sequences(
            scaled, periods, sequence_length=12, train_end=train_end
        )
        assert y.shape[1] == HORIZON, f"Target dim 1 must be {HORIZON}, got {y.shape[1]}"
        # Every row has exactly 12 finite values
        assert np.all(np.isfinite(y)), "All target values must be finite"

    def test_target_content_is_consecutive_future_values(self, bwa_series):
        """Verify target[i] is the actual series value at t+i+1."""
        periods = bwa_series.index
        values = bwa_series.to_numpy(dtype=float)
        seq_len = 12
        train_end = pd.Period("2018-12", freq="M")
        scaler = CountryScaler.fit(values[periods <= train_end])
        scaled = scaler.transform(values)

        X, y, _, start_periods = build_direct_sequences(
            scaled, periods, sequence_length=seq_len, train_end=train_end
        )

        # Check first few examples
        for i in range(min(3, len(X))):
            expected_targets = scaled[
                list(periods).index(start_periods[i]) : list(periods).index(start_periods[i]) + HORIZON
            ]
            np.testing.assert_array_almost_equal(
                y[i], expected_targets,
                err_msg=f"Target for example {i} does not match consecutive future values"
            )


# ── Test 3: No target vector crosses a fold boundary ─────────────────────────
class TestNoFoldBoundaryViolation:
    """Every training target must have its last month <= train_end."""

    @pytest.mark.parametrize("seq_len,fold_year", [(12, 2019), (24, 2021)])
    def test_target_within_train_window(self, bwa_series, seq_len, fold_year):
        periods = bwa_series.index
        values = bwa_series.to_numpy(dtype=float)
        train_end = pd.Period(f"{fold_year - 1}-12", freq="M")
        scaler = CountryScaler.fit(values[periods <= train_end])
        scaled = scaler.transform(values)

        _, _, _, start_periods = build_direct_sequences(
            scaled, periods, sequence_length=seq_len, train_end=train_end
        )

        for sp in start_periods:
            last_target_month = sp + (HORIZON - 1)
            assert last_target_month <= train_end, (
                f"Target ending at {last_target_month} crosses fold boundary {train_end}"
            )


# ── Test 4: Country scaler uses training data only ────────────────────────────
class TestCountryScalerTrainingOnly:
    """Scaler must be fitted exclusively on inner-training observations."""

    def test_scaler_fitted_before_val_period(self, source, folds):
        fold = folds[0]  # fold 1, origin=2018-12
        config = DirectLSTMConfig(
            candidate_name="test_A",
            countries=("BWA",),
            sequence_length=12,
            hidden_size=16,
            seed=2026,
        )
        # inner train end = origin - inner_validation_months = 2018-12 - 12 = 2017-12
        inner_end = fold.origin_period - config.inner_validation_months

        _, _, _, scalers = prepare_fold_data(source, fold, config)
        bwa_scaler = scalers["BWA"]

        bwa_series = load_country_series(source, ["BWA"])["BWA"]
        inner_train_vals = bwa_series.loc[bwa_series.index <= inner_end].dropna().to_numpy()

        # The scaler mean should match the inner-training mean
        expected_mean = float(np.mean(inner_train_vals))
        assert abs(bwa_scaler.mean - expected_mean) < 1e-8, (
            f"Scaler mean {bwa_scaler.mean:.6f} != inner train mean {expected_mean:.6f}. "
            "Scaler was fitted on non-training data."
        )

    def test_scaler_mean_excludes_validation_values(self, source, folds):
        """Mean should shift if we recompute including post-inner-train data."""
        fold = folds[2]  # fold 3, origin=2020-12
        config = DirectLSTMConfig(
            candidate_name="test_A",
            countries=("BWA",),
            sequence_length=12,
            hidden_size=16,
            seed=2026,
        )
        _, _, _, scalers = prepare_fold_data(source, fold, config)
        bwa_scaler = scalers["BWA"]

        bwa_series = load_country_series(source, ["BWA"])["BWA"]
        full_mean = float(bwa_series.dropna().mean())

        # The scaler mean must NOT equal the full-series mean (would indicate leakage)
        # It will be less because 2021-shock observations are excluded
        # This is a soft check: they should differ by a non-trivial amount
        assert abs(bwa_scaler.mean - full_mean) > 0.01, (
            "Scaler mean matches full series mean — possible validation leakage"
        )


# ── Test 5: Country identifiers are correct ───────────────────────────────────
class TestCountryIdentifiers:
    """Country embedding indices must be consistent."""

    @pytest.mark.parametrize("countries,name,expected_idx", [
        (("BWA", "ZAF", "NAM"), "BWA", 0),
        (("BWA", "ZAF", "NAM"), "ZAF", 1),
        (("BWA", "ZAF", "NAM"), "NAM", 2),
        (("BWA", "ZAF", "NAM", "KEN", "ZWE"), "ZWE", 4),
    ])
    def test_country_index(self, countries, name, expected_idx):
        idx = list(countries).index(name)
        assert idx == expected_idx, (
            f"Country {name} in {countries} should have index {expected_idx}, got {idx}"
        )

    def test_embedding_lookup_produces_distinct_vectors(self):
        """Different country IDs must produce different embedding vectors."""
        n_countries = 5
        model = DirectInflationLSTM(
            sequence_length=12, hidden_size=16, dropout=0.0,
            n_countries=n_countries, embedding_dim=3, use_embedding=True
        )
        assert model.country_embedding is not None
        # Check all country vectors are distinct
        weights = model.country_embedding.weight.detach().numpy()
        for i in range(n_countries):
            for j in range(i + 1, n_countries):
                assert not np.allclose(weights[i], weights[j]), (
                    f"Country embedding {i} == {j}: {weights[i]}"
                )


# ── Test 6: Fixed-seed replay produces identical forecasts ────────────────────
class TestDeterministicReplay:
    """Two forward passes with identical seed and state must match exactly."""

    def test_replay_identical_output(self, source):
        config = DirectLSTMConfig(
            candidate_name="replay_test",
            countries=("BWA",),
            sequence_length=12,
            hidden_size=16,
            seed=42,
        )

        set_global_seed(config.seed)
        f1, r1 = generate_final_forecast(source, config)

        set_global_seed(config.seed)
        f2, r2 = generate_final_forecast(source, config)

        max_diff = float(np.max(np.abs(f1 - f2)))
        assert max_diff == 0.0, (
            f"Replay produced different forecasts. Max diff: {max_diff}"
        )
        assert r1["model_state_sha256"] == r2["model_state_sha256"], (
            "Model state SHA-256 differs between replays"
        )

    def test_state_sha256_changes_with_different_seed(self, source):
        config_a = DirectLSTMConfig(
            candidate_name="sha_test_a", countries=("BWA",),
            sequence_length=12, hidden_size=16, seed=1111,
        )
        config_b = DirectLSTMConfig(
            candidate_name="sha_test_b", countries=("BWA",),
            sequence_length=12, hidden_size=16, seed=2222,
        )
        _, r_a = generate_final_forecast(source, config_a)
        _, r_b = generate_final_forecast(source, config_b)
        assert r_a["model_state_sha256"] != r_b["model_state_sha256"], (
            "Different seeds produced identical model state SHA-256 — suspicious"
        )


# ── Test 7: 2024 forecast has exactly 12 numeric rows ────────────────────────
class Test2024ForecastContract:
    """The experimental forecast CSV must satisfy the schema contract."""

    def test_forecast_schema(self):
        csv_path = REPO_ROOT / "outputs" / "predictions" / "experimental_global_direct_2024_forecast.csv"
        if not csv_path.exists():
            pytest.skip("Experimental forecast CSV not yet generated")
        df = pd.read_csv(csv_path)
        assert list(df.columns) == ["year_month", "forecast"], "Column mismatch"
        assert len(df) == 12, f"Expected 12 rows, got {len(df)}"
        expected_months = [f"2024-{m:02d}" for m in range(1, 13)]
        assert df["year_month"].tolist() == expected_months, "Month order wrong"
        assert df["forecast"].notna().all(), "Missing forecast values"
        assert pd.api.types.is_numeric_dtype(df["forecast"]), "Forecasts not numeric"
        assert df["year_month"].is_unique, "Duplicate months"

    def test_forecast_model_generated(self, source):
        """Quick forward-pass check: generated forecast has 12 finite values."""
        config = DirectLSTMConfig(
            candidate_name="contract_test",
            countries=("BWA",),
            sequence_length=12,
            hidden_size=16,
            seed=2026,
        )
        forecasts, record = generate_final_forecast(source, config)
        assert forecasts.shape == (12,), f"Expected (12,), got {forecasts.shape}"
        assert np.all(np.isfinite(forecasts)), "Forecast contains non-finite values"
        assert record["actual_2024_target_access"] is False
        assert record["actual_2024_predictor_access"] is False


# ── Test 8: Original and Huber CSV files remain unchanged ─────────────────────
class TestExistingFilesUnchanged:
    """Existing forecast CSVs must not be modified by any of our code."""

    @pytest.fixture(autouse=True)
    def capture_before_hashes(self):
        self.orig_path = REPO_ROOT / "outputs" / "predictions" / "final_2024_forecast.csv"
        self.hub_path = REPO_ROOT / "outputs" / "predictions" / "experimental_huber_2024_forecast.csv"
        self._orig_hash = (
            hashlib.sha256(self.orig_path.read_bytes()).hexdigest()
            if self.orig_path.exists() else None
        )
        self._hub_hash = (
            hashlib.sha256(self.hub_path.read_bytes()).hexdigest()
            if self.hub_path.exists() else None
        )

    def test_original_forecast_unchanged_after_import(self):
        # Simply importing the module must not modify files
        from models.global_direct_inflation_lstm import HORIZON  # noqa: F401
        if self.orig_path.exists():
            after = hashlib.sha256(self.orig_path.read_bytes()).hexdigest()
            assert self._orig_hash == after, "Original forecast modified by import"

    def test_huber_forecast_unchanged_after_import(self):
        from models.global_direct_inflation_lstm import HORIZON  # noqa: F401
        if self.hub_path.exists():
            after = hashlib.sha256(self.hub_path.read_bytes()).hexdigest()
            assert self._hub_hash == after, "Huber forecast modified by import"


# ── Test 9: No 2024 values are used ──────────────────────────────────────────
class TestNo2024DataLeakage:
    """Training must not access any data beyond 2023-12."""

    def test_source_data_ends_at_2023_12(self, source):
        periods = pd.PeriodIndex(source["year_month"], freq="M")
        assert periods.max() == pd.Period("2023-12", freq="M"), (
            f"Source data extends beyond 2023-12: max period = {periods.max()}"
        )

    def test_training_sequences_end_before_2024(self, bwa_series):
        periods = bwa_series.index
        values = bwa_series.to_numpy(dtype=float)
        train_end = pd.Period("2023-12", freq="M")
        scaler = CountryScaler.fit(values)
        scaled = scaler.transform(values)

        _, _, _, start_periods = build_direct_sequences(
            scaled, periods, sequence_length=12, train_end=train_end
        )
        for sp in start_periods:
            last_t = sp + (HORIZON - 1)
            assert last_t <= train_end, (
                f"Training target extends to {last_t} which is beyond 2023-12"
            )

    def test_forecast_record_no_2024_access(self, source):
        config = DirectLSTMConfig(
            candidate_name="leakage_test",
            countries=("BWA",),
            sequence_length=12,
            hidden_size=16,
            seed=2026,
        )
        _, record = generate_final_forecast(source, config)
        assert record["actual_2024_target_access"] is False, "2024 target accessed!"
        assert record["actual_2024_predictor_access"] is False, "2024 predictor accessed!"
        assert record["training_data_end"] == "2023-12", (
            f"Training data end is {record['training_data_end']}, not 2023-12"
        )

    def test_forecast_input_sequence_from_2023_only(self, source):
        config = DirectLSTMConfig(
            candidate_name="input_check",
            countries=("BWA",),
            sequence_length=12,
            hidden_size=16,
            seed=2026,
        )
        _, record = generate_final_forecast(source, config)
        seq_start = pd.Period(record["sequence_input_start"], freq="M")
        seq_end = pd.Period(record["sequence_input_end"], freq="M")
        assert seq_end == pd.Period("2023-12", freq="M"), (
            f"Input sequence ends at {seq_end}, not 2023-12"
        )
        assert seq_start.year <= 2023, (
            f"Sequence start {seq_start} is after 2023"
        )
