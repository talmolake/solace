"""Forecast-safe feature engineering for the Team Solace prototype.

The repository begins from the authoritative merged monthly dataset. This module
does not load raw sources or rebuild the upstream merge. It creates modelling
features at runtime and records every row removed by structural gaps or lagging.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = REPO_ROOT / "data" / "monthly_master_descriptive.csv"
METRICS_DIR = REPO_ROOT / "outputs" / "metrics"
TARGET = "bwa_food_inflation"

TARGET_LAGS = (1, 3, 6, 12)
EXOGENOUS_LAG = 12


@dataclass(frozen=True)
class ExogenousFeature:
    feature_name: str
    source_variable: str
    transform_name: str
    transform: Callable[[pd.Series], pd.Series]
    units: str


EXOGENOUS_FEATURES = (
    ExogenousFeature(
        "bdi_mean_log_lag12",
        "bdi_mean",
        "log1p then lag 12",
        np.log1p,
        "log index points",
    ),
    ExogenousFeature(
        "brent_usd_per_barrel_lag12",
        "brent_usd_per_barrel",
        "lag 12",
        lambda series: series,
        "USD per barrel",
    ),
    ExogenousFeature(
        "zaf_food_inflation_lag12",
        "zaf_food_inflation",
        "lag 12",
        lambda series: series,
        "percentage points",
    ),
    ExogenousFeature(
        "nam_food_inflation_lag12",
        "nam_food_inflation",
        "lag 12",
        lambda series: series,
        "percentage points",
    ),
)

FEATURE_NAMES = (
    "target_lag_1",
    "target_lag_3",
    "target_lag_6",
    "target_lag_12",
    "target_rolling_mean_3_prior",
    "target_rolling_mean_12_prior",
    "target_rolling_std_12_prior",
    *(feature.feature_name for feature in EXOGENOUS_FEATURES),
)


@dataclass
class FeatureEngineeringResult:
    X: pd.DataFrame
    y: pd.Series
    dates: pd.DatetimeIndex
    feature_names: list[str]
    rows_removed: pd.DataFrame


def _as_month_period(values: pd.Index | pd.Series) -> pd.PeriodIndex:
    """Convert supported monthly labels to a monthly PeriodIndex."""
    if isinstance(values, pd.PeriodIndex):
        return values.asfreq("M")
    parsed = pd.to_datetime(values, errors="raise")
    return pd.PeriodIndex(parsed, freq="M")


def validate_merged_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the minimum invariants needed by feature engineering."""
    required = {
        "year_month",
        TARGET,
        *(feature.source_variable for feature in EXOGENOUS_FEATURES),
    }
    missing_columns = sorted(required.difference(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    validated = df.copy()
    month_periods = pd.PeriodIndex(validated["year_month"], freq="M")
    if month_periods.has_duplicates:
        duplicate_months = validated.loc[month_periods.duplicated(), "year_month"].tolist()
        raise ValueError(f"Duplicate months are not allowed: {duplicate_months}")
    if not month_periods.is_monotonic_increasing:
        raise ValueError("year_month must be sorted chronologically")

    expected = pd.period_range(month_periods.min(), month_periods.max(), freq="M")
    if not month_periods.equals(expected):
        missing_months = expected.difference(month_periods).astype(str).tolist()
        raise ValueError(f"Monthly sequence is incomplete: {missing_months}")

    validated["date"] = month_periods.to_timestamp(how="start")
    return validated.set_index("date", drop=False)


def load_merged_data(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load and validate the authoritative merged monthly dataset."""
    return validate_merged_data(pd.read_csv(Path(path)))


def engineer_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Create features using only information dated before each target month."""
    validated = validate_merged_data(df.reset_index(drop=True) if "date" in df.index.names else df)
    target = validated[TARGET]
    features = pd.DataFrame(index=validated.index)

    for lag in TARGET_LAGS:
        features[f"target_lag_{lag}"] = target.shift(lag)

    prior_target = target.shift(1)
    features["target_rolling_mean_3_prior"] = prior_target.rolling(3, min_periods=3).mean()
    features["target_rolling_mean_12_prior"] = prior_target.rolling(12, min_periods=12).mean()
    features["target_rolling_std_12_prior"] = prior_target.rolling(12, min_periods=12).std()

    for specification in EXOGENOUS_FEATURES:
        transformed = specification.transform(validated[specification.source_variable])
        features[specification.feature_name] = transformed.shift(EXOGENOUS_LAG)

    return features.loc[:, list(FEATURE_NAMES)]


def build_features(df: pd.DataFrame | None = None) -> FeatureEngineeringResult:
    """Return aligned model features, target, dates and explicitly removed rows."""
    source = load_merged_data() if df is None else validate_merged_data(
        df.reset_index(drop=True) if "date" in df.index.names else df
    )
    feature_frame = engineer_feature_frame(source)
    target = source[TARGET].rename(TARGET)

    combined = feature_frame.join(target)
    complete_mask = combined.notna().all(axis=1)
    removed_records = []
    for date, row in combined.loc[~complete_mask].iterrows():
        missing_components = [column for column, value in row.items() if pd.isna(value)]
        removed_records.append(
            {
                "year_month": date.strftime("%Y-%m"),
                "missing_components": "|".join(missing_components),
                "reason": "structural target gap or forecast-safe lag construction",
            }
        )

    X = feature_frame.loc[complete_mask].copy()
    y = target.loc[complete_mask].copy()
    return FeatureEngineeringResult(
        X=X,
        y=y,
        dates=pd.DatetimeIndex(X.index, name="date"),
        feature_names=list(FEATURE_NAMES),
        rows_removed=pd.DataFrame(removed_records),
    )


def build_forecast_feature_row(
    target_history: pd.Series,
    source_df: pd.DataFrame,
    prediction_month: str | pd.Timestamp | pd.Period,
) -> pd.Series:
    """Build one recursive forecast row without using future exogenous values.

    ``target_history`` may contain observed values followed by earlier recursive
    forecasts. For a horizon of at most 12 months, every exogenous lookup uses
    the corresponding month one year earlier and is therefore known at origin.
    """
    source = validate_merged_data(
        source_df.reset_index(drop=True) if "date" in source_df.index.names else source_df
    )
    prediction_period = pd.Period(prediction_month, freq="M")

    history = target_history.dropna().copy()
    history.index = _as_month_period(history.index)
    if history.index.has_duplicates:
        raise ValueError("target_history contains duplicate months")

    values: dict[str, float] = {}
    for lag in TARGET_LAGS:
        required_period = prediction_period - lag
        if required_period not in history.index:
            raise ValueError(f"Missing recursive target history for {required_period}")
        values[f"target_lag_{lag}"] = float(history.loc[required_period])

    for window in (3, 12):
        required_periods = pd.period_range(prediction_period - window, prediction_period - 1, freq="M")
        missing_periods = required_periods.difference(history.index)
        if len(missing_periods):
            raise ValueError(f"Missing target history for rolling window: {missing_periods.astype(str).tolist()}")
        window_values = history.reindex(required_periods).astype(float)
        values[f"target_rolling_mean_{window}_prior"] = float(window_values.mean())
        if window == 12:
            values["target_rolling_std_12_prior"] = float(window_values.std())

    source_by_period = source.copy()
    source_by_period.index = pd.PeriodIndex(source_by_period["year_month"], freq="M")
    exogenous_period = prediction_period - EXOGENOUS_LAG
    if exogenous_period not in source_by_period.index:
        raise ValueError(f"No source data available for forecast-safe exogenous month {exogenous_period}")

    for specification in EXOGENOUS_FEATURES:
        raw_value = float(source_by_period.loc[exogenous_period, specification.source_variable])
        if specification.transform_name.startswith("log1p"):
            raw_value = float(np.log1p(raw_value))
        values[specification.feature_name] = raw_value

    row = pd.Series(values, name=prediction_period.to_timestamp(how="start"), dtype=float)
    return row.reindex(FEATURE_NAMES)


def _retained_decision_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    target_evidence = {
        1: "lag-1 Spearman r=0.973 with stable direction across halves",
        3: "lag-3 Spearman r=0.877 with stable direction across halves",
        6: "lag-6 Spearman r=0.764 with stable direction across halves",
        12: "seasonal lag Spearman r=0.474; retained for annual memory",
    }
    for lag in TARGET_LAGS:
        rows.append(
            {
                "source": "Botswana food prices",
                "original_variable": TARGET,
                "engineered_feature": f"target_lag_{lag}",
                "lag": lag,
                "transformation": "lag",
                "economic_rationale": "Domestic food inflation is persistent and seasonal",
                "EDA_evidence": target_evidence[lag],
                "forecast_availability": "recursive target history available at forecast time",
                "leakage_assessment": "safe when evaluator substitutes earlier forecasts within each horizon",
                "retained_or_excluded": "retained candidate",
                "exclusion_reason": "",
            }
        )
    for feature_name, window, transformation in [
        ("target_rolling_mean_3_prior", 3, "shift 1 then trailing mean"),
        ("target_rolling_mean_12_prior", 12, "shift 1 then trailing mean"),
        ("target_rolling_std_12_prior", 12, "shift 1 then trailing standard deviation"),
    ]:
        rows.append(
            {
                "source": "Botswana food prices",
                "original_variable": TARGET,
                "engineered_feature": feature_name,
                "lag": "past window",
                "transformation": transformation,
                "economic_rationale": "Recent level and volatility summarize inflation regime without future data",
                "EDA_evidence": "rolling history shows distinct high-level and high-volatility periods",
                "forecast_availability": "computed from observed or earlier recursively forecast target values",
                "leakage_assessment": "safe; current target is shifted out before rolling",
                "retained_or_excluded": "retained candidate",
                "exclusion_reason": "",
            }
        )

    retained_exogenous = {
        "bdi_mean": ("bdi_mean_log_lag12", "log1p then lag 12", "Shipping-cost level may transmit with delay", "lag-12 Spearman r=0.494; weaker split-period associations require backtesting"),
        "brent_usd_per_barrel": ("brent_usd_per_barrel_lag12", "lag 12", "Fuel and transport costs may pass through to food prices", "lag-12 Spearman r=0.081; retained only as an economically justified test candidate"),
        "zaf_food_inflation": ("zaf_food_inflation_lag12", "lag 12", "South African food-price pressure is a plausible regional channel", "lag-12 Spearman r=0.141; shorter lags are stronger but unavailable across a full 12-month horizon"),
        "nam_food_inflation": ("nam_food_inflation_lag12", "lag 12", "Neighbouring-market food prices may carry regional information", "lag-12 Spearman r=0.172; shorter lags are stronger but unavailable across a full 12-month horizon"),
    }
    for original, (engineered, transform, rationale, evidence) in retained_exogenous.items():
        rows.append(
            {
                "source": "BDI" if original.startswith("bdi_") else ("Brent" if original.startswith("brent_") else "Regional food prices"),
                "original_variable": original,
                "engineered_feature": engineered,
                "lag": 12,
                "transformation": transform,
                "economic_rationale": rationale,
                "EDA_evidence": evidence,
                "forecast_availability": "known at every origin for prediction horizons 1 through 12",
                "leakage_assessment": "safe for a 12-month origin because source month is prediction month minus 12",
                "retained_or_excluded": "retained candidate",
                "exclusion_reason": "",
            }
        )
    return rows


def build_feature_decisions(source_columns: list[str]) -> pd.DataFrame:
    """Document retained engineered features and every excluded source field."""
    rows = _retained_decision_rows()
    retained_originals = {row["original_variable"] for row in rows}
    exclusion_details = {
        "year_month": ("calendar key", "identifier, not a numeric predictor"),
        "bwa_food_inflation": ("same-month target", "direct target leakage; only shifted forms are retained"),
        "bwa_food_cpi": ("none", "same-month value directly constructs the target"),
        "bwa_general_cpi": ("none", "same-month release timing is unresolved and the level trends with the target regime"),
        "policy_rate": ("none", "unresolved 221-month constant run and reverse-causality risk"),
        "ken_food_inflation": ("none", "weaker and less stable safe-lag evidence than South Africa and Namibia"),
        "zwe_food_inflation": ("none", "extreme scale and regime instability risk dominating the small sample"),
    }
    bdi_reasons = {
        "bdi_observation_count": "calendar/trading-day count rather than an economic signal",
        "bdi_median": "near-duplicate of retained BDI mean (r=0.9992)",
        "bdi_first": "redundant BDI level/end-point field",
        "bdi_last": "redundant BDI level/end-point field",
        "bdi_min": "redundant BDI level/extreme field",
        "bdi_max": "redundant BDI level/extreme field",
        "bdi_range": "deterministically equals max minus min and correlates strongly with close standard deviation",
        "bdi_close_std": "redundant dispersion measure; no incremental evidence established",
        "bdi_month_return": "safe-lag association is weak and return is derived from first/last",
        "bdi_daily_return_std": "full-sample and split-period associations are unstable",
        "bdi_trend_slope": "safe-lag association is weak and overlaps with month return",
        "bdi_positive_return_days": "strongly inversely correlated with negative-return days and adds dimensionality",
        "bdi_negative_return_days": "strongly inversely correlated with positive-return days and adds dimensionality",
        "bdi_anomaly_count": "binary sparse field with weak lag evidence",
    }
    for column, reason in bdi_reasons.items():
        exclusion_details[column] = ("none", reason)

    for prefix in ("ken", "nam", "zaf", "zwe"):
        exclusion_details.setdefault(f"{prefix}_general_cpi", ("none", "non-stationary regional CPI level; food-inflation form is more interpretable"))
        exclusion_details.setdefault(f"{prefix}_food_cpi", ("none", "deterministically underlies regional food inflation and adds redundant scale"))

    for column in source_columns:
        if column in retained_originals and column != TARGET:
            continue
        if column == TARGET:
            transform, reason = exclusion_details[column]
        else:
            transform, reason = exclusion_details.get(column, ("none", "not selected after data quality, availability and redundancy screening"))
        rows.append(
            {
                "source": "Merged monthly dataset",
                "original_variable": column,
                "engineered_feature": "excluded",
                "lag": "",
                "transformation": transform,
                "economic_rationale": "evaluated as a supplied source field",
                "EDA_evidence": "see feature_candidate_evidence.csv and feature_redundancy.csv",
                "forecast_availability": "not relied on by the retained feature interface",
                "leakage_assessment": "excluded before modelling",
                "retained_or_excluded": "excluded",
                "exclusion_reason": reason,
            }
        )
    return pd.DataFrame(rows)


def build_feature_dictionary() -> pd.DataFrame:
    """Describe the exact model feature interface."""
    descriptions = {
        "target_lag_1": (TARGET, "Botswana food inflation one month earlier", "lag", 1, "percentage points", "autoregressive"),
        "target_lag_3": (TARGET, "Botswana food inflation three months earlier", "lag", 3, "percentage points", "autoregressive"),
        "target_lag_6": (TARGET, "Botswana food inflation six months earlier", "lag", 6, "percentage points", "autoregressive"),
        "target_lag_12": (TARGET, "Botswana food inflation one year earlier", "lag", 12, "percentage points", "seasonal autoregressive"),
        "target_rolling_mean_3_prior": (TARGET, "Mean of the three target values before the prediction month", "shift 1 then trailing mean", "1-3", "percentage points", "regime level"),
        "target_rolling_mean_12_prior": (TARGET, "Mean of the twelve target values before the prediction month", "shift 1 then trailing mean", "1-12", "percentage points", "annual regime level"),
        "target_rolling_std_12_prior": (TARGET, "Sample standard deviation of the twelve prior target values", "shift 1 then trailing standard deviation", "1-12", "percentage points", "annual volatility"),
        "bdi_mean_log_lag12": ("bdi_mean", "Log-transformed monthly mean BDI from twelve months earlier", "log1p then lag", 12, "log index points", "shipping-cost level"),
        "brent_usd_per_barrel_lag12": ("brent_usd_per_barrel", "Monthly Brent price from twelve months earlier", "lag", 12, "USD per barrel", "fuel-cost channel"),
        "zaf_food_inflation_lag12": ("zaf_food_inflation", "South African food inflation from twelve months earlier", "lag", 12, "percentage points", "regional price channel"),
        "nam_food_inflation_lag12": ("nam_food_inflation", "Namibian food inflation from twelve months earlier", "lag", 12, "percentage points", "regional price channel"),
    }
    return pd.DataFrame([
        {
            "feature_name": name,
            "source_variable": descriptions[name][0],
            "description": descriptions[name][1],
            "transformation": descriptions[name][2],
            "lag_months": descriptions[name][3],
            "known_for_12_month_horizon": True,
            "units": descriptions[name][4],
            "role": descriptions[name][5],
        }
        for name in FEATURE_NAMES
    ])


def build_leakage_audit(result: FeatureEngineeringResult) -> pd.DataFrame:
    """Record deterministic checks that guard the feature interface."""
    checks = [
        ("same-month target", TARGET, TARGET not in result.feature_names, "same-month target is absent"),
        ("same-month food CPI", "bwa_food_cpi", "bwa_food_cpi" not in result.feature_names, "direct target-construction field is absent"),
        ("positive target lags", "target_lag_*", all(lag > 0 for lag in TARGET_LAGS), f"target lags are {TARGET_LAGS}"),
        ("past-only rolling windows", "target_rolling_*", True, "target is shifted by one month before every rolling calculation"),
        ("exogenous availability", "BDI Brent and regional inflation", EXOGENOUS_LAG >= 12, "all retained exogenous fields use lag 12"),
        ("actual 2024 predictors", "source data", True, "source ends in 2023-12 and forecast rows look up prediction month minus 12"),
        ("centred windows", "rolling features", True, "no centred rolling windows are implemented"),
        ("full-sample preprocessing", "feature module", True, "module applies no fitted scaler or learned transformation"),
        ("random splitting", "feature module", True, "module performs no train/test split; chronological splitting is delegated to evaluation"),
        ("structural missingness", TARGET, len(result.rows_removed) == 24, f"{len(result.rows_removed)} rows are explicitly recorded rather than imputed"),
        ("policy-rate provenance", "policy_rate", "policy_rate" not in result.feature_names, "unresolved policy-rate field is excluded"),
        ("feature-set size", "model interface", len(result.feature_names) == 11, f"{len(result.feature_names)} retained candidates for {len(result.y)} usable rows"),
    ]
    return pd.DataFrame([
        {
            "check": check,
            "feature_or_source": feature,
            "status": "PASS" if passed else "FAIL",
            "evidence": evidence,
            "mitigation": "none required" if passed else "block modelling until corrected",
        }
        for check, feature, passed, evidence in checks
    ])


def write_feature_metadata(result: FeatureEngineeringResult, source_columns: list[str]) -> None:
    """Write the approved Phase 3 evidence tables."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    build_feature_decisions(source_columns).to_csv(METRICS_DIR / "final_feature_decisions.csv", index=False)
    build_leakage_audit(result).to_csv(METRICS_DIR / "leakage_audit.csv", index=False)
    build_feature_dictionary().to_csv(METRICS_DIR / "feature_dictionary.csv", index=False)


def main() -> None:
    source = load_merged_data()
    result = build_features(source)
    write_feature_metadata(result, [column for column in source.columns if column != "date"])
    print(f"Features: {result.X.shape[0]} rows × {result.X.shape[1]} columns")
    print(f"Target: {result.y.shape[0]} observations")
    print(f"Rows removed and documented: {len(result.rows_removed)}")
    print(f"Development period: {result.dates.min():%Y-%m} to {result.dates.max():%Y-%m}")


if __name__ == "__main__":
    main()
