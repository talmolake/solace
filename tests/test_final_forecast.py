"""Leakage, lineage, hash and replay contracts for the Phase 10 forecast."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.feature_engineering import (
    EXOGENOUS_LAG,
    FEATURE_NAMES,
    build_features,
    build_forecast_feature_row,
    load_merged_data,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
SUBMISSION_PATH = REPO_ROOT / "outputs/predictions/final_2024_forecast.csv"
AUDIT_PATH = REPO_ROOT / "outputs/metrics/final_2024_forecast_audit.csv"
METADATA_PATH = REPO_ROOT / "outputs/metrics/final_2024_forecast_metadata.json"
DECISION_PATH = REPO_ROOT / "outputs/metrics/model_selection_decision.json"
FIGURE_PATH = REPO_ROOT / "outputs/figures/comparison/final_2024_forecast.png"


def _canonical_text_sha256(path: Path) -> str:
    content = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(content).hexdigest()


def _metadata() -> dict[str, object]:
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def test_internal_audit_contains_required_lineage():
    audit = pd.read_csv(AUDIT_PATH)
    required = {
        "year_month",
        "forecast",
        "recursive_step",
        "sequence_start",
        "sequence_end",
        "feature_generation_status",
        "model_seed",
        "selected_epoch",
        "model_hash",
        "data_cutoff",
    }
    assert required.issubset(audit.columns)
    assert audit.shape[0] == 12
    assert audit["recursive_step"].tolist() == list(range(1, 13))
    assert audit["year_month"].tolist() == [f"2024-{month:02d}" for month in range(1, 13)]
    assert audit["feature_generation_status"].str.startswith("passed").all()
    assert set(audit["model_seed"]) == {2026}
    assert set(audit["data_cutoff"]) == {"2023-12"}


def test_no_actual_2024_information_and_source_stops_at_2023_12():
    source = load_merged_data()
    audit = pd.read_csv(AUDIT_PATH)
    metadata = _metadata()
    assert pd.PeriodIndex(source["year_month"], freq="M").max() == pd.Period(
        "2023-12", freq="M"
    )
    assert not audit["actual_2024_target_access"].any()
    assert not audit["actual_2024_predictor_access"].any()
    feature_audit = metadata["feature_generation_audit"]
    assert feature_audit["actual_2024_target_access"] is False
    assert feature_audit["actual_2024_predictor_access"] is False
    assert feature_audit["outer_test_actuals_inserted"] is False
    assert feature_audit["centered_windows_used"] is False


def test_recursive_features_match_reconstructed_history_exactly():
    source = load_merged_data()
    feature_result = build_features(source)
    history = feature_result.y.copy()
    history.index = pd.PeriodIndex(history.index, freq="M")
    audit = pd.read_csv(AUDIT_PATH)
    for row in audit.itertuples(index=False):
        period = pd.Period(row.year_month, freq="M")
        expected = build_forecast_feature_row(history, source, period)
        recorded = np.asarray(
            [getattr(row, f"feature__{name}") for name in FEATURE_NAMES], dtype=float
        )
        assert np.allclose(recorded, expected.to_numpy(dtype=float), atol=1e-12)
        assert row.target_lag_1_source_month == str(period - 1)
        if period > pd.Period("2024-01", freq="M"):
            prior_forecast = audit.loc[
                audit["year_month"] == str(period - 1), "forecast"
            ].iloc[0]
            assert np.isclose(recorded[0], prior_forecast, atol=1e-12)
        history.loc[period] = row.forecast


def test_lag12_exogenous_mapping_uses_corresponding_2023_months():
    source = load_merged_data()
    audit = pd.read_csv(AUDIT_PATH)
    for row in audit.itertuples(index=False):
        period = pd.Period(row.year_month, freq="M")
        assert row.lag12_exogenous_source_month == str(period - EXOGENOUS_LAG)
        assert pd.Period(row.lag12_exogenous_source_month, freq="M").year == 2023
    assert audit["lag12_exogenous_source_month"].tolist() == [
        f"2023-{month:02d}" for month in range(1, 13)
    ]


def test_final_model_scalers_and_submission_hashes_are_recorded():
    metadata = _metadata()
    final_fit = metadata["final_fit"]
    audit = pd.read_csv(AUDIT_PATH)
    for key in [
        "model_state_sha256",
        "feature_scaler_sha256",
        "target_scaler_sha256",
        "combined_scalers_sha256",
    ]:
        assert len(final_fit[key]) == 64
        int(final_fit[key], 16)
    assert set(audit["model_hash"]) == {final_fit["model_state_sha256"]}
    assert metadata["outputs"]["submission_canonical_text_sha256"] == _canonical_text_sha256(
        SUBMISSION_PATH
    )
    assert metadata["outputs"]["audit_canonical_text_sha256"] == _canonical_text_sha256(
        AUDIT_PATH
    )


def test_seed_2026_replay_is_exact_and_epoch_contract_is_chronological():
    metadata = _metadata()
    selection = metadata["epoch_selection"]
    final_fit = metadata["final_fit"]
    replay = metadata["reproducibility"]
    assert metadata["model_seed"] == 2026
    assert selection["training_end"] == "2022-12"
    assert selection["validation_start"] == "2023-01"
    assert selection["validation_end"] == "2023-12"
    assert selection["scaler_fit_end"] == "2022-12"
    assert final_fit["training_end"] == "2023-12"
    assert final_fit["scaler_fit_end"] == "2023-12"
    assert final_fit["epochs_trained"] == selection["selected_epoch"]
    assert replay["replay_verified"] is True
    assert replay["maximum_absolute_forecast_difference"] == 0.0
    assert replay["model_hash_match"] is True
    assert replay["scaler_hash_match"] is True


def test_decision_and_figure_record_completed_phase_10_and_hcp_gate():
    decision = json.loads(DECISION_PATH.read_text(encoding="utf-8"))
    assert decision["phase"] == 10
    assert decision["selected_model"] == "lstm"
    assert decision["authoritative_lstm_seed"] == 2026
    assert decision["statistical_superiority_claimed"] is False
    assert decision["forecast_generation_approved"] is True
    assert decision["output_contract"]["final_2024_forecast_generated"] is True
    assert decision["hcp_projection_approved"] is True
    assert decision["hcp_projection_status"].startswith("completed under the approved Phase 11")
    assert (REPO_ROOT / "outputs/predictions/hcp_2024_projections.csv").exists()
    assert FIGURE_PATH.stat().st_size > 50_000
