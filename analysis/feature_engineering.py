"""
FEATURE ENGINEERING PIPELINE
=============================
Merges and cleans the 5 provided source datasets into
data/monthly_master_descriptive.csv.

TODO:
- Load each of the 5 source datasets
- Aggregate daily BDI into monthly features (volatility, trend, momentum,
  extremes) with documented rationale — required for Criterion B
- Build lag features; document the lag/forecast strategy used for any
  feature missing 2024 values (lagged-only, VAR, or two-stage forecast)
- Do NOT use real 2024 BDI/Brent/Policy Rate values as inputs
- Save the final merged table to data/monthly_master_descriptive.csv
"""

import pandas as pd


def load_source_datasets() -> dict[str, pd.DataFrame]:
    """TODO: load each of the 5 provided datasets, return as a dict keyed
    by dataset name."""
    raise NotImplementedError


def aggregate_daily_bdi_to_monthly(bdi_df: pd.DataFrame) -> pd.DataFrame:
    """TODO: derive monthly volatility, trend, momentum, and extreme-value
    features from daily BDI data. Document the economic rationale for each
    feature in the Feature Engineering Report."""
    raise NotImplementedError


def build_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """TODO: build lagged predictors. Document your strategy for handling
    features with no known 2024 value."""
    raise NotImplementedError


def merge_all(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """TODO: merge all sources into one monthly master table on date."""
    raise NotImplementedError


if __name__ == "__main__":
    sources = load_source_datasets()
    merged = merge_all(sources)
    merged.to_csv("data/monthly_master_descriptive.csv", index=False)
    print("Saved data/monthly_master_descriptive.csv")
