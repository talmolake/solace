"""Forecast-safety tests for the shared feature interface."""

import numpy as np
import pandas as pd

from analysis.feature_engineering import (
    FEATURE_NAMES,
    TARGET,
    build_feature_dictionary,
    build_features,
    build_forecast_feature_row,
    load_merged_data,
)


def test_feature_matrix_shape_and_alignment():
    result = build_features()
    assert result.X.shape == (264, 11)
    assert result.y.shape == (264,)
    assert result.feature_names == list(FEATURE_NAMES)
    assert result.X.index.equals(result.y.index)
    assert result.dates.min() == pd.Timestamp("2002-01-01")
    assert result.dates.max() == pd.Timestamp("2023-12-01")
    assert len(result.rows_removed) == 24


def test_no_prohibited_same_month_fields():
    prohibited = {TARGET, "bwa_food_cpi", "policy_rate"}
    assert prohibited.isdisjoint(FEATURE_NAMES)
    assert all("lag" in name or "rolling" in name for name in FEATURE_NAMES)


def test_rolling_features_use_only_prior_target_values():
    source = load_merged_data()
    result = build_features(source)
    date = pd.Timestamp("2010-01-01")
    prior_three = source.loc[pd.Timestamp("2009-10-01"):pd.Timestamp("2009-12-01"), TARGET]
    prior_twelve = source.loc[pd.Timestamp("2009-01-01"):pd.Timestamp("2009-12-01"), TARGET]
    assert np.isclose(result.X.loc[date, "target_rolling_mean_3_prior"], prior_three.mean())
    assert np.isclose(result.X.loc[date, "target_rolling_mean_12_prior"], prior_twelve.mean())
    assert np.isclose(result.X.loc[date, "target_rolling_std_12_prior"], prior_twelve.std())


def test_2024_forecast_row_uses_only_2023_or_earlier_values():
    source = load_merged_data()
    history = source[TARGET].dropna()
    row = build_forecast_feature_row(history, source, "2024-01")
    jan_2023 = source.loc[pd.Timestamp("2023-01-01")]
    assert np.isclose(row["bdi_mean_log_lag12"], np.log1p(jan_2023["bdi_mean"]))
    assert np.isclose(row["brent_usd_per_barrel_lag12"], jan_2023["brent_usd_per_barrel"])
    assert np.isclose(row["zaf_food_inflation_lag12"], jan_2023["zaf_food_inflation"])
    assert np.isclose(row["nam_food_inflation_lag12"], jan_2023["nam_food_inflation"])


def test_recursive_row_accepts_prior_forecasts_but_not_future_actuals():
    source = load_merged_data()
    history = source[TARGET].dropna().copy()
    history.loc[pd.Timestamp("2024-01-01")] = 5.5
    february = build_forecast_feature_row(history, source, "2024-02")
    assert february["target_lag_1"] == 5.5
    assert np.isclose(
        february["brent_usd_per_barrel_lag12"],
        source.loc[pd.Timestamp("2023-02-01"), "brent_usd_per_barrel"],
    )


def test_feature_dictionary_matches_interface():
    dictionary = build_feature_dictionary()
    assert dictionary["feature_name"].tolist() == list(FEATURE_NAMES)
    assert dictionary["known_for_12_month_horizon"].all()
