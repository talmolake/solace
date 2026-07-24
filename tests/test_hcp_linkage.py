"""Phase 11 Botswana HCP data, analysis and projection contracts."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from pypdf import PdfReader

from models.hcp_linkage import (
    EXPECTED_LFPR,
    EXPECTED_PERIODS,
    EXPECTED_YOUTH,
    FORECAST_CANONICAL_SHA256,
    canonical_text_sha256,
    main as build_hcp_outputs,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
HCP_DIR = REPO_ROOT / "data" / "hcp"
METRICS_DIR = REPO_ROOT / "outputs" / "metrics"
PREDICTIONS_DIR = REPO_ROOT / "outputs" / "predictions"


def test_primary_hcp_has_seven_exact_verified_rounds_without_interpolation():
    primary = pd.read_csv(HCP_DIR / "botswana_hcp_primary.csv")
    assert primary["period"].tolist() == EXPECTED_PERIODS
    assert primary["period"].nunique() == 7
    assert np.allclose(primary["youth_unemployment_rate_15_35"], EXPECTED_YOUTH)
    assert np.allclose(primary["lfpr_15_plus"], EXPECTED_LFPR)
    continuous = pd.period_range("2019-Q3", "2023-Q3", freq="Q-DEC").astype(str).tolist()
    assert primary["period"].tolist() != continuous
    assert not primary["notes"].str.contains("interpol", case=False).any()


def test_supporting_18_plus_rate_reproduces_from_official_counts():
    supporting = pd.read_csv(HCP_DIR / "botswana_hcp_supporting.csv")
    derived = supporting["labour_force_18_plus"] / supporting["population_18_plus"] * 100
    assert len(supporting) == 4
    assert np.allclose(derived, supporting["derived_lfpr_18_plus"], atol=1e-12)
    assert "Derived from official Statistics Botswana population and labour-force counts." in (
        HCP_DIR / "README.md"
    ).read_text(encoding="utf-8")


def test_alignment_uses_exact_three_month_current_and_previous_quarters():
    aligned = pd.read_csv(METRICS_DIR / "hcp_aligned_data.csv")
    assert aligned["period"].tolist() == EXPECTED_PERIODS
    assert (aligned["same_quarter_months_used"] == 3).all()
    assert (aligned["previous_quarter_months_used"] == 3).all()
    for row in aligned.itertuples(index=False):
        quarter = pd.Period(row.period, freq="Q-DEC")
        assert row.same_quarter_start_month == str(quarter.asfreq("M", "start"))
        assert row.same_quarter_end_month == str(quarter.asfreq("M", "end"))
        previous = quarter - 1
        assert row.previous_quarter_start_month == str(previous.asfreq("M", "start"))
        assert row.previous_quarter_end_month == str(previous.asfreq("M", "end"))


def test_locked_forecast_checksum_and_four_quarter_averages():
    forecast_path = PREDICTIONS_DIR / "final_2024_forecast.csv"
    assert canonical_text_sha256(forecast_path) == FORECAST_CANONICAL_SHA256
    quarterly = pd.read_csv(METRICS_DIR / "hcp_2024_quarterly_inflation.csv")
    quarter_rows = quarterly.loc[quarterly["aggregation"] == "quarterly mean"]
    assert quarter_rows["period"].tolist() == ["2024-Q1", "2024-Q2", "2024-Q3", "2024-Q4"]
    assert (quarter_rows["months_used"] == 3).all()
    assert np.allclose(
        quarter_rows["food_inflation"],
        [9.614875170877652, 8.534006728301787, 7.613441613567519, 7.141484067104844],
        atol=1e-10,
    )
    assert quarterly.iloc[-1]["period"] == "2024-Annual"
    assert quarterly.iloc[-1]["months_used"] == 12


def test_projection_mapping_and_no_actual_2024_hcp_access():
    projections = pd.read_csv(PREDICTIONS_DIR / "hcp_2024_projections.csv")
    primary = projections.loc[projections["specification"] == "previous_quarter_primary"]
    assert len(projections) == 16
    assert not projections["actual_2024_hcp_access"].any()
    assert primary.loc[
        primary["indicator"] == "youth_unemployment_rate_15_35",
        "inflation_input_period",
    ].tolist() == ["2023-Q4", "2024-Q1", "2024-Q2", "2024-Q3"]
    assert set(projections["historical_n"]) == {7}
    assert projections.filter(regex="interval95|mean_ci95").notna().all().all()


def test_regression_correlation_and_leave_one_out_outputs_are_complete():
    regression = pd.read_csv(METRICS_DIR / "hcp_regression_results.csv")
    correlations = pd.read_csv(METRICS_DIR / "hcp_correlation_results.csv")
    leave_one_out = pd.read_csv(METRICS_DIR / "hcp_leave_one_out_results.csv")
    required_regression = {
        "intercept",
        "inflation_coefficient",
        "coefficient_standard_error",
        "coefficient_p_value",
        "coefficient_ci95_lower",
        "coefficient_ci95_upper",
        "r_squared",
        "adjusted_r_squared",
        "n_observations",
        "residual_mean",
        "residual_standard_deviation",
        "pearson_r",
        "pearson_p_value",
        "spearman_rho",
        "spearman_p_value",
    }
    assert len(regression) == 4
    assert required_regression.issubset(regression.columns)
    assert len(correlations) == 4
    assert len(leave_one_out) == 14
    assert (leave_one_out.groupby("indicator")["omitted_period"].nunique() == 7).all()
    assert (leave_one_out["n_observations"] == 6).all()
    assert leave_one_out["direction_matches_full_sample"].all()


def test_hcp_memo_is_exactly_two_pages_and_has_required_cautions():
    markdown = (REPO_ROOT / "reports" / "hcp_linkage_memo.md").read_text(encoding="utf-8")
    pdf = PdfReader(REPO_ROOT / "reports" / "final" / "hcp_linkage_memo.pdf")
    assert len(pdf.pages) == 2
    assert markdown.count("<!-- PAGEBREAK -->") == 1
    assert "The results should not be interpreted as causal estimates." in markdown
    for phrase in [
        "n=7",
        "irregular",
        "seasonally",
        "COVID-era gaps",
        "Omitted variables",
        "p-values and intervals are unstable",
        "Unprecedented shocks may invalidate the projection",
        "not an adult-only measure",
    ]:
        assert phrase in markdown


def test_hcp_machine_readable_outputs_reproduce_exactly():
    paths = [
        METRICS_DIR / "hcp_aligned_data.csv",
        METRICS_DIR / "hcp_regression_results.csv",
        METRICS_DIR / "hcp_correlation_results.csv",
        METRICS_DIR / "hcp_leave_one_out_results.csv",
        METRICS_DIR / "hcp_2024_quarterly_inflation.csv",
        PREDICTIONS_DIR / "hcp_2024_projections.csv",
    ]
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    build_hcp_outputs()
    after = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    assert after == before
    assert canonical_text_sha256(PREDICTIONS_DIR / "final_2024_forecast.csv") == FORECAST_CANONICAL_SHA256
