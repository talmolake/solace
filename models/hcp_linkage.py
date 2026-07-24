"""Build the approved Botswana HCP linkage analysis and 2024 projections.

The module keeps the seven irregular Statistics Botswana survey observations
separate from the frozen forecasting dataset.  It never refits the food-price
model and never reads actual 2024 HCP outcomes.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "team_solace_matplotlib")
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm


REPO_ROOT = Path(__file__).resolve().parents[1]
HCP_DIR = REPO_ROOT / "data" / "hcp"
METRICS_DIR = REPO_ROOT / "outputs" / "metrics"
PREDICTIONS_DIR = REPO_ROOT / "outputs" / "predictions"
FIGURE_DIR = REPO_ROOT / "outputs" / "figures" / "hcp"

WORKBOOK_PATH = HCP_DIR / "HCP_Workbook.xlsx"
PRIMARY_PATH = HCP_DIR / "botswana_hcp_primary.csv"
SUPPORTING_PATH = HCP_DIR / "botswana_hcp_supporting.csv"
MONTHLY_PATH = REPO_ROOT / "data" / "monthly_master_descriptive.csv"
FORECAST_PATH = PREDICTIONS_DIR / "final_2024_forecast.csv"
DECISION_PATH = METRICS_DIR / "model_selection_decision.json"

WORKBOOK_RAW_SHA256 = "0abaedb4db9b5f8e83e9a612125ef6509c2f07b9abf23d3d711402d1c3e392ad"
FORECAST_CANONICAL_SHA256 = "ccf7ac9af27a95353d7f22c8ed85992b3e6d214807b8ef32a66afa67d4723fb4"
EXPECTED_PERIODS = [
    "2019-Q3",
    "2019-Q4",
    "2020-Q1",
    "2020-Q4",
    "2021-Q4",
    "2022-Q4",
    "2023-Q3",
]
EXPECTED_YOUTH = [26.7, 28.8, 30.5, 32.4, 34.4, 33.5, 34.4]
EXPECTED_LFPR = [59.8, 59.0, 59.7, 60.0, 59.2, 59.7, 63.6]

BLUE = "#0072B2"
VERMILLION = "#D55E00"
GREEN = "#009E73"
GREY = "#6B7280"
LIGHT_GREY = "#E5E7EB"


def raw_sha256(path: Path) -> str:
    """Return a SHA-256 over the exact file bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_text_sha256(path: Path) -> str:
    """Hash text consistently across LF and CRLF checkouts."""
    content = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(content).hexdigest()


def _validate_sources() -> tuple[pd.DataFrame, pd.DataFrame]:
    if raw_sha256(WORKBOOK_PATH) != WORKBOOK_RAW_SHA256:
        raise ValueError("Approved HCP workbook checksum does not match the Phase 11 contract")

    primary = pd.read_csv(PRIMARY_PATH)
    supporting = pd.read_csv(SUPPORTING_PATH)
    if primary["period"].tolist() != EXPECTED_PERIODS:
        raise ValueError("Primary HCP periods differ from the seven approved survey rounds")
    if primary["period"].duplicated().any():
        raise ValueError("Primary HCP periods must be unique")
    if not np.allclose(primary["youth_unemployment_rate_15_35"], EXPECTED_YOUTH):
        raise ValueError("Youth unemployment values differ from the reviewed workbook")
    if not np.allclose(primary["lfpr_15_plus"], EXPECTED_LFPR):
        raise ValueError("LFPR 15+ values differ from the reviewed workbook")
    if any(pd.Period(period, freq="Q-DEC").year >= 2024 for period in primary["period"]):
        raise ValueError("Actual 2024 HCP observations are prohibited")
    if any(pd.Period(period, freq="Q-DEC").year >= 2024 for period in supporting["period"]):
        raise ValueError("Actual 2024 supporting HCP observations are prohibited")
    expected_derived = (
        supporting["labour_force_18_plus"]
        / supporting["population_18_plus"]
        * 100.0
    )
    if not np.allclose(expected_derived, supporting["derived_lfpr_18_plus"], atol=1e-12):
        raise ValueError("Derived LFPR 18+ does not reproduce from the official counts")
    return primary, supporting


def _quarter_months(quarter: pd.Period) -> pd.PeriodIndex:
    return pd.period_range(
        quarter.asfreq("M", how="start"),
        quarter.asfreq("M", how="end"),
        freq="M",
    )


def build_aligned_data(primary: pd.DataFrame) -> pd.DataFrame:
    """Align each exact survey quarter to current and prior three-month means."""
    monthly = pd.read_csv(MONTHLY_PATH)
    monthly["month"] = pd.PeriodIndex(monthly["year_month"], freq="M")
    if monthly["month"].max() != pd.Period("2023-12", freq="M"):
        raise ValueError("Historical forecasting data must end at 2023-12")
    target = monthly.set_index("month")["bwa_food_inflation"]

    rows: list[dict[str, object]] = []
    for source in primary.itertuples(index=False):
        quarter = pd.Period(source.period, freq="Q-DEC")
        same_months = _quarter_months(quarter)
        previous_months = _quarter_months(quarter - 1)
        same = target.reindex(same_months)
        previous = target.reindex(previous_months)
        if len(same) != 3 or len(previous) != 3 or same.isna().any() or previous.isna().any():
            raise ValueError(f"Quarter alignment is incomplete for {source.period}")
        rows.append(
            {
                "period": source.period,
                "year": source.year,
                "quarter": source.quarter,
                "same_quarter_food_inflation": float(same.mean()),
                "previous_quarter_food_inflation": float(previous.mean()),
                "youth_unemployment_rate_15_35": source.youth_unemployment_rate_15_35,
                "lfpr_15_plus": source.lfpr_15_plus,
                "source_status": "verified Statistics Botswana survey observation",
                "alignment_status": "passed: exact quarter and previous quarter; 3 months each",
                "same_quarter_start_month": str(same_months[0]),
                "same_quarter_end_month": str(same_months[-1]),
                "same_quarter_months_used": len(same),
                "previous_quarter_start_month": str(previous_months[0]),
                "previous_quarter_end_month": str(previous_months[-1]),
                "previous_quarter_months_used": len(previous),
            }
        )
    aligned = pd.DataFrame(rows)
    if len(aligned) != 7 or not (aligned.filter(like="months_used") == 3).all().all():
        raise AssertionError("Every retained HCP round must use exactly two three-month windows")
    return aligned


def _fit_ols(x: pd.Series | np.ndarray, y: pd.Series | np.ndarray):
    x_array = np.asarray(x, dtype=float)
    y_array = np.asarray(y, dtype=float)
    return sm.OLS(y_array, sm.add_constant(x_array), missing="raise").fit()


def run_historical_analysis(
    aligned: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[tuple[str, str], object]]:
    """Fit the two prespecified one-variable OLS models and sensitivity models."""
    indicators = {
        "youth_unemployment_rate_15_35": "Youth unemployment rate (ages 15-35)",
        "lfpr_15_plus": "Labour-force participation rate (ages 15+)",
    }
    specifications = {
        "previous_quarter_primary": "previous_quarter_food_inflation",
        "same_quarter_sensitivity": "same_quarter_food_inflation",
    }
    regression_rows: list[dict[str, object]] = []
    correlation_rows: list[dict[str, object]] = []
    fitted: dict[tuple[str, str], object] = {}

    for indicator, label in indicators.items():
        for specification, predictor in specifications.items():
            x = aligned[predictor].astype(float)
            y = aligned[indicator].astype(float)
            result = _fit_ols(x, y)
            pearson = stats.pearsonr(x, y)
            spearman = stats.spearmanr(x, y)
            interval = result.conf_int(alpha=0.05)[1]
            fitted[(indicator, specification)] = result
            regression_rows.append(
                {
                    "indicator": indicator,
                    "indicator_label": label,
                    "specification": specification,
                    "outcome_column": indicator,
                    "inflation_column": predictor,
                    "intercept": result.params[0],
                    "inflation_coefficient": result.params[1],
                    "coefficient_standard_error": result.bse[1],
                    "coefficient_p_value": result.pvalues[1],
                    "coefficient_ci95_lower": interval[0],
                    "coefficient_ci95_upper": interval[1],
                    "r_squared": result.rsquared,
                    "adjusted_r_squared": result.rsquared_adj,
                    "n_observations": int(result.nobs),
                    "residual_mean": float(np.mean(result.resid)),
                    "residual_standard_deviation": float(np.std(result.resid, ddof=1)),
                    "pearson_r": pearson.statistic,
                    "pearson_p_value": pearson.pvalue,
                    "spearman_rho": spearman.statistic,
                    "spearman_p_value": spearman.pvalue,
                    "coefficient_direction": "positive" if result.params[1] > 0 else "negative",
                    "statistically_significant_at_5pct": bool(result.pvalues[1] < 0.05),
                    "interpretation_status": "exploratory association; no causal interpretation",
                }
            )
            correlation_rows.append(
                {
                    "indicator": indicator,
                    "indicator_label": label,
                    "specification": specification,
                    "inflation_column": predictor,
                    "n_observations": len(aligned),
                    "pearson_r": pearson.statistic,
                    "pearson_p_value": pearson.pvalue,
                    "spearman_rho": spearman.statistic,
                    "spearman_p_value": spearman.pvalue,
                    "interpretation_status": "descriptive association from seven irregular survey rounds",
                }
            )

    regression = pd.DataFrame(regression_rows)
    correlations = pd.DataFrame(correlation_rows)

    loo_rows: list[dict[str, object]] = []
    for indicator, label in indicators.items():
        full = fitted[(indicator, "previous_quarter_primary")]
        full_coefficient = float(full.params[1])
        indicator_rows: list[dict[str, object]] = []
        for omitted_index, omitted_period in enumerate(aligned["period"]):
            keep = aligned.index != omitted_index
            result = _fit_ols(
                aligned.loc[keep, "previous_quarter_food_inflation"],
                aligned.loc[keep, indicator],
            )
            coefficient = float(result.params[1])
            indicator_rows.append(
                {
                    "indicator": indicator,
                    "indicator_label": label,
                    "specification": "previous_quarter_primary",
                    "omitted_period": omitted_period,
                    "n_observations": int(result.nobs),
                    "full_sample_coefficient": full_coefficient,
                    "leave_one_out_coefficient": coefficient,
                    "leave_one_out_p_value": float(result.pvalues[1]),
                    "full_sample_significant_at_5pct": bool(full.pvalues[1] < 0.05),
                    "leave_one_out_significant_at_5pct": bool(result.pvalues[1] < 0.05),
                    "coefficient_direction": "positive" if coefficient > 0 else "negative",
                    "direction_matches_full_sample": bool(np.sign(coefficient) == np.sign(full_coefficient)),
                    "absolute_change_from_full_sample": abs(coefficient - full_coefficient),
                }
            )
        changes = [float(row["absolute_change_from_full_sample"]) for row in indicator_rows]
        coefficients = [float(row["leave_one_out_coefficient"]) for row in indicator_rows]
        most_influential = indicator_rows[int(np.argmax(changes))]["omitted_period"]
        direction_controlled = any(not bool(row["direction_matches_full_sample"]) for row in indicator_rows)
        significance_changes = any(
            bool(row["full_sample_significant_at_5pct"])
            != bool(row["leave_one_out_significant_at_5pct"])
            for row in indicator_rows
        )
        for row in indicator_rows:
            row["coefficient_min_across_omissions"] = min(coefficients)
            row["coefficient_max_across_omissions"] = max(coefficients)
            row["most_influential_omission"] = most_influential
            row["is_most_influential_omission"] = row["omitted_period"] == most_influential
            row["single_period_controls_coefficient_direction"] = direction_controlled
            row["any_omission_changes_5pct_significance"] = significance_changes
        loo_rows.extend(indicator_rows)

    leave_one_out = pd.DataFrame(loo_rows)
    return regression, correlations, leave_one_out, fitted


def build_quarterly_forecast() -> tuple[pd.DataFrame, dict[str, float]]:
    """Aggregate the approved forecast without changing its stored precision."""
    if canonical_text_sha256(FORECAST_PATH) != FORECAST_CANONICAL_SHA256:
        raise ValueError("The approved final forecast checksum has changed")
    forecast = pd.read_csv(FORECAST_PATH)
    expected_months = pd.period_range("2024-01", "2024-12", freq="M").astype(str).tolist()
    if forecast["year_month"].tolist() != expected_months or list(forecast.columns) != [
        "year_month",
        "forecast",
    ]:
        raise ValueError("Final forecast must retain its exact 12-month two-column contract")
    forecast["month"] = pd.PeriodIndex(forecast["year_month"], freq="M")
    forecast["quarter"] = forecast["month"].dt.asfreq("Q-DEC")

    rows: list[dict[str, object]] = []
    quarter_values: dict[str, float] = {}
    for quarter, group in forecast.groupby("quarter", sort=True):
        if len(group) != 3:
            raise AssertionError(f"Forecast quarter {quarter} does not contain three months")
        value = float(group["forecast"].mean())
        quarter_label = f"{quarter.year}-Q{quarter.quarter}"
        quarter_values[quarter_label] = value
        rows.append(
            {
                "period": quarter_label,
                "aggregation": "quarterly mean",
                "food_inflation": value,
                "start_month": group["year_month"].iloc[0],
                "end_month": group["year_month"].iloc[-1],
                "months_used": len(group),
                "source_status": "approved locked seed-2026 LSTM forecast",
                "forecast_canonical_text_sha256": FORECAST_CANONICAL_SHA256,
            }
        )
    rows.append(
        {
            "period": "2024-Annual",
            "aggregation": "annual mean",
            "food_inflation": float(forecast["forecast"].mean()),
            "start_month": "2024-01",
            "end_month": "2024-12",
            "months_used": len(forecast),
            "source_status": "approved locked seed-2026 LSTM forecast",
            "forecast_canonical_text_sha256": FORECAST_CANONICAL_SHA256,
        }
    )
    if len(quarter_values) != 4:
        raise AssertionError("Exactly four 2024 forecast quarters are required")
    return pd.DataFrame(rows), quarter_values


def build_projections(
    aligned: pd.DataFrame,
    quarterly_values: dict[str, float],
    fitted: dict[tuple[str, str], object],
) -> pd.DataFrame:
    """Apply frozen historical coefficients to prespecified 2024 inflation inputs."""
    observed_q4_2023 = pd.read_csv(MONTHLY_PATH)
    observed_q4_2023 = observed_q4_2023.loc[
        observed_q4_2023["year_month"].isin(["2023-10", "2023-11", "2023-12"]),
        "bwa_food_inflation",
    ]
    if len(observed_q4_2023) != 3 or observed_q4_2023.isna().any():
        raise ValueError("Observed 2023-Q4 lag input is incomplete")
    lagged_input = {
        "2024-Q1": ("2023-Q4", float(observed_q4_2023.mean()), "observed historical"),
        "2024-Q2": ("2024-Q1", quarterly_values["2024-Q1"], "approved forecast"),
        "2024-Q3": ("2024-Q2", quarterly_values["2024-Q2"], "approved forecast"),
        "2024-Q4": ("2024-Q3", quarterly_values["2024-Q3"], "approved forecast"),
    }
    same_input = {
        f"2024-Q{quarter}": (
            f"2024-Q{quarter}",
            quarterly_values[f"2024-Q{quarter}"],
            "approved forecast",
        )
        for quarter in range(1, 5)
    }
    indicators = {
        "youth_unemployment_rate_15_35": "Youth unemployment rate (ages 15-35)",
        "lfpr_15_plus": "Labour-force participation rate (ages 15+)",
    }
    specifications = {
        "previous_quarter_primary": lagged_input,
        "same_quarter_sensitivity": same_input,
    }

    rows: list[dict[str, object]] = []
    for indicator, label in indicators.items():
        for specification, inputs in specifications.items():
            result = fitted[(indicator, specification)]
            for projection_period, (input_period, input_value, input_status) in inputs.items():
                prediction = result.get_prediction(np.array([[1.0, input_value]])).summary_frame(alpha=0.05).iloc[0]
                rows.append(
                    {
                        "projection_period": projection_period,
                        "indicator": indicator,
                        "indicator_label": label,
                        "specification": specification,
                        "inflation_input_period": input_period,
                        "inflation_input": input_value,
                        "inflation_input_status": input_status,
                        "frozen_intercept": float(result.params[0]),
                        "frozen_inflation_coefficient": float(result.params[1]),
                        "projected_value": float(prediction["mean"]),
                        "mean_ci95_lower": float(prediction["mean_ci_lower"]),
                        "mean_ci95_upper": float(prediction["mean_ci_upper"]),
                        "prediction_interval95_lower": float(prediction["obs_ci_lower"]),
                        "prediction_interval95_upper": float(prediction["obs_ci_upper"]),
                        "historical_n": int(result.nobs),
                        "actual_2024_hcp_access": False,
                        "interval_status": "statistically defined OLS intervals; wide and unstable with n=7",
                        "interpretation_status": "conditional exploratory projection; not a causal forecast",
                    }
                )
    return pd.DataFrame(rows)


def _style_axis(axis: plt.Axes) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color=LIGHT_GREY, linewidth=0.8)
    axis.set_axisbelow(True)


def plot_historical_linkage(
    aligned: pd.DataFrame, fitted: dict[tuple[str, str], object]
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    panels = [
        ("youth_unemployment_rate_15_35", "Youth unemployment (ages 15-35)", VERMILLION),
        ("lfpr_15_plus", "Labour-force participation (ages 15+)", BLUE),
    ]
    x = aligned["previous_quarter_food_inflation"].astype(float)
    grid = np.linspace(max(0.0, x.min() - 0.5), x.max() + 0.5, 100)
    for axis, (indicator, title, color) in zip(axes, panels):
        result = fitted[(indicator, "previous_quarter_primary")]
        y = aligned[indicator].astype(float)
        axis.scatter(x, y, color=color, s=50, zorder=3)
        axis.plot(grid, result.params[0] + result.params[1] * grid, color=GREY, linewidth=2)
        for x_value, y_value, period in zip(x, y, aligned["period"]):
            axis.annotate(period, (x_value, y_value), xytext=(4, 5), textcoords="offset points", fontsize=7)
        axis.set_title(title, loc="left", weight="bold")
        axis.set_xlabel("Previous-quarter average food inflation (%)")
        axis.set_ylabel("Observed survey rate (%)")
        axis.text(
            0.02,
            0.98,
            f"OLS coefficient {result.params[1]:.3f}\np = {result.pvalues[1]:.3f}; n = 7",
            transform=axis.transAxes,
            va="top",
            fontsize=9,
            bbox={"facecolor": "white", "edgecolor": LIGHT_GREY, "pad": 4},
        )
        _style_axis(axis)
    figure.suptitle("Exploratory historical linkage: observed rounds and fitted association", fontsize=15, weight="bold", y=0.97)
    figure.subplots_adjust(left=0.08, right=0.99, bottom=0.18, top=0.79, wspace=0.22)
    figure.text(0.01, 0.035, "Sources: Statistics Botswana QMTS; Team Solace alignment. Association only—no causal interpretation.", fontsize=8, color=GREY)
    figure.savefig(FIGURE_DIR / "historical_linkage.png", dpi=200, bbox_inches="tight", pad_inches=0.2)
    plt.close(figure)


def plot_projections(aligned: pd.DataFrame, projections: pd.DataFrame) -> None:
    figure, axes = plt.subplots(2, 1, figsize=(11, 8))
    panels = [
        ("youth_unemployment_rate_15_35", "Youth unemployment (ages 15-35)", VERMILLION),
        ("lfpr_15_plus", "Labour-force participation (ages 15+)", BLUE),
    ]
    historical_dates = pd.PeriodIndex(aligned["period"], freq="Q-DEC").to_timestamp(how="end")
    projection_dates = pd.period_range("2024-Q1", "2024-Q4", freq="Q-DEC").to_timestamp(how="end")
    for axis, (indicator, title, color) in zip(axes, panels):
        projected = projections.loc[
            (projections["indicator"] == indicator)
            & (projections["specification"] == "previous_quarter_primary")
        ].sort_values("projection_period")
        axis.scatter(historical_dates, aligned[indicator], color=GREY, s=42, label="Observed survey rounds", zorder=3)
        axis.plot(projection_dates, projected["projected_value"], color=color, marker="o", linewidth=2.2, label="2024 conditional projection")
        axis.fill_between(
            projection_dates,
            projected["mean_ci95_lower"].to_numpy(float),
            projected["mean_ci95_upper"].to_numpy(float),
            color=color,
            alpha=0.18,
            label="95% mean-response interval",
        )
        axis.axvline(pd.Timestamp("2023-12-31"), color=GREY, linestyle="--", linewidth=1.2)
        axis.text(pd.Timestamp("2023-12-31"), axis.get_ylim()[1], "  projection boundary", va="top", color=GREY, fontsize=8)
        axis.set_title(title, loc="left", weight="bold")
        axis.set_ylabel("Rate (%)")
        axis.xaxis.set_major_locator(mdates.YearLocator())
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        axis.legend(frameon=False, ncol=3, fontsize=8, loc="best")
        _style_axis(axis)
    figure.suptitle("2024 HCP projection from the frozen lagged-quarter equations", fontsize=15, weight="bold", y=0.97)
    figure.subplots_adjust(left=0.08, right=0.99, bottom=0.10, top=0.86, hspace=0.34)
    figure.text(0.01, 0.025, "Conditional on the approved food-inflation forecast and n=7 historical fits; intervals are wide and unstable.", fontsize=8, color=GREY)
    figure.savefig(FIGURE_DIR / "hcp_2024_projection.png", dpi=200, bbox_inches="tight", pad_inches=0.2)
    plt.close(figure)


def plot_adult_context(supporting: pd.DataFrame) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    panels = [
        ("unemployment_rate_18_plus", "Unemployment rate (ages 18+)", VERMILLION),
        ("derived_lfpr_18_plus", "Derived LFPR (ages 18+)", GREEN),
    ]
    x = np.arange(len(supporting))
    for axis, (column, title, color) in zip(axes, panels):
        values = supporting[column].astype(float)
        axis.scatter(x, values, color=color, s=85, zorder=3)
        for x_value, value in zip(x, values):
            axis.annotate(f"{value:.1f}%", (x_value, value), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9)
        axis.set_xticks(x, supporting["period"], rotation=25, ha="right")
        axis.set_title(title, loc="left", weight="bold")
        axis.set_ylabel("Rate (%)")
        axis.set_ylim(values.min() - 1.2, values.max() + 1.6)
        _style_axis(axis)
    figure.suptitle("Botswana legal-adult context: descriptive evidence only (four rounds)", fontsize=14, weight="bold", y=0.96)
    figure.subplots_adjust(left=0.08, right=0.99, bottom=0.25, top=0.76, wspace=0.22)
    figure.text(0.01, 0.045, "Derived from official Statistics Botswana population and labour-force counts. The 18+ LFPR is not a directly published rate.", fontsize=8, color=GREY)
    figure.savefig(FIGURE_DIR / "botswana_adult_context.png", dpi=200, bbox_inches="tight", pad_inches=0.2)
    plt.close(figure)


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.10f", lineterminator="\n")


def _record_phase11_completion() -> None:
    decision = json.loads(DECISION_PATH.read_text(encoding="utf-8"))
    if (
        decision.get("phase") != 10
        or decision.get("forecast_generation_approved") is not True
        or decision.get("output_contract", {}).get("final_2024_forecast_generated") is not True
    ):
        raise ValueError("Phase 11 requires the approved, completed Phase 10 decision contract")
    decision["hcp_projection_approved"] = True
    decision["hcp_projection_status"] = (
        "completed under the approved Phase 11 separate analysis contract"
    )
    DECISION_PATH.write_text(
        json.dumps(decision, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    primary, supporting = _validate_sources()
    aligned = build_aligned_data(primary)
    regression, correlations, leave_one_out, fitted = run_historical_analysis(aligned)
    quarterly, quarterly_values = build_quarterly_forecast()
    projections = build_projections(aligned, quarterly_values, fitted)

    _write_csv(aligned, METRICS_DIR / "hcp_aligned_data.csv")
    _write_csv(regression, METRICS_DIR / "hcp_regression_results.csv")
    _write_csv(correlations, METRICS_DIR / "hcp_correlation_results.csv")
    _write_csv(leave_one_out, METRICS_DIR / "hcp_leave_one_out_results.csv")
    _write_csv(quarterly, METRICS_DIR / "hcp_2024_quarterly_inflation.csv")
    _write_csv(projections, PREDICTIONS_DIR / "hcp_2024_projections.csv")

    plot_historical_linkage(aligned, fitted)
    plot_projections(aligned, projections)
    plot_adult_context(supporting)
    _record_phase11_completion()

    print("HCP source validation: passed (7 primary rounds; no interpolation or 2024 HCP actuals)")
    print("Quarter alignment: passed (3 current-quarter and 3 previous-quarter months per round)")
    for row in regression.itertuples(index=False):
        print(
            f"{row.indicator} | {row.specification}: "
            f"coefficient={row.inflation_coefficient:.6f}, p={row.coefficient_p_value:.6f}, n={row.n_observations}"
        )
    print("2024 projection rows: 16 (2 indicators x 2 specifications x 4 quarters)")


if __name__ == "__main__":
    main()
