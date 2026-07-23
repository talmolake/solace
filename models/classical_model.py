"""Seasonal-naive benchmark and compact classical forecasting comparison."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence
import json
import os
import sys
import tempfile
import warnings

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "team_solace_matplotlib")
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.sm_exceptions import ConvergenceWarning


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.feature_engineering import (  # noqa: E402
    FeatureEngineeringResult,
    build_features,
    load_merged_data,
)
from models.evaluate_models import (  # noqa: E402
    EvaluationFold,
    run_backtest,
    write_summary_json,
)


METRICS_DIR = REPO_ROOT / "outputs" / "metrics"
PREDICTIONS_DIR = REPO_ROOT / "outputs" / "predictions"
FIGURES_DIR = REPO_ROOT / "outputs" / "figures" / "classical"
SOURCE_NOTE = (
    "Source: Team Solace authoritative merged monthly dataset; "
    "five expanding-window 12-month validation folds, 2019–2023."
)
BLUE = "#2F5D8A"
GOLD = "#C28E2C"
ORANGE = "#D46B35"
GREY = "#6B7280"

SAFE_EXOGENOUS_COLUMNS = [
    "bdi_mean_log_lag12",
    "brent_usd_per_barrel_lag12",
    "zaf_food_inflation_lag12",
    "nam_food_inflation_lag12",
]


@dataclass(frozen=True)
class SarimaSpecification:
    order: tuple[int, int, int]
    seasonal_order: tuple[int, int, int, int]
    trend: str = "n"


CANDIDATE_SPECIFICATIONS = (
    SarimaSpecification((1, 1, 0), (1, 0, 0, 12)),
    SarimaSpecification((0, 1, 1), (1, 0, 0, 12)),
    SarimaSpecification((1, 1, 1), (1, 0, 0, 12)),
    SarimaSpecification((2, 1, 0), (1, 0, 0, 12)),
    SarimaSpecification((1, 1, 0), (0, 1, 1, 12)),
)


def seasonal_naive_forecaster(
    fold: EvaluationFold,
    train_target: pd.Series,
    source_df: pd.DataFrame,
    feature_result: FeatureEngineeringResult,
) -> np.ndarray:
    """Forecast each validation month from the same month one year earlier."""
    del source_df, feature_result
    history = train_target.copy()
    history.index = pd.PeriodIndex(history.index, freq="M")
    forecasts = []
    for period in fold.validation_periods:
        reference = period - 12
        if reference not in history.index:
            raise ValueError(f"Seasonal-naive reference month missing: {reference}")
        forecasts.append(float(history.loc[reference]))
    return np.asarray(forecasts)


def _scale_exogenous(
    training: pd.DataFrame,
    validation: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, float]]]:
    """Apply training-only standardisation for numerical stability."""
    means = training.mean()
    standard_deviations = training.std(ddof=0).replace(0, 1.0)
    scaled_training = (training - means) / standard_deviations
    scaled_validation = (validation - means) / standard_deviations
    scaler = {
        column: {
            "mean": float(means[column]),
            "standard_deviation": float(standard_deviations[column]),
        }
        for column in training.columns
    }
    return scaled_training, scaled_validation, scaler


def fit_candidate_grid(
    train_target: pd.Series,
    train_exogenous: pd.DataFrame | None = None,
) -> tuple[object, SarimaSpecification, pd.DataFrame]:
    """Select a compact SARIMA/SARIMAX specification by training-only AIC."""
    candidates = []
    fitted_models: dict[int, object] = {}
    for candidate_number, specification in enumerate(CANDIDATE_SPECIFICATIONS):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                warnings.simplefilter("ignore", UserWarning)
                model = sm.tsa.SARIMAX(
                    train_target.astype(float),
                    exog=train_exogenous,
                    order=specification.order,
                    seasonal_order=specification.seasonal_order,
                    trend=specification.trend,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                fitted = model.fit(disp=False, maxiter=200)
            converged = bool(fitted.mle_retvals.get("converged", True))
            candidates.append(
                {
                    "candidate": candidate_number,
                    "order": str(specification.order),
                    "seasonal_order": str(specification.seasonal_order),
                    "aic": float(fitted.aic),
                    "bic": float(fitted.bic),
                    "converged": converged,
                    "status": "success" if np.isfinite(fitted.aic) else "non-finite AIC",
                }
            )
            fitted_models[candidate_number] = fitted
        except (ValueError, np.linalg.LinAlgError) as error:
            candidates.append(
                {
                    "candidate": candidate_number,
                    "order": str(specification.order),
                    "seasonal_order": str(specification.seasonal_order),
                    "aic": np.nan,
                    "bic": np.nan,
                    "converged": False,
                    "status": f"failed: {type(error).__name__}",
                }
            )

    candidate_table = pd.DataFrame(candidates)
    eligible = candidate_table.loc[
        candidate_table["aic"].notna() & candidate_table["converged"]
    ]
    if eligible.empty:
        eligible = candidate_table.loc[candidate_table["aic"].notna()]
    if eligible.empty:
        raise RuntimeError("All compact SARIMA candidates failed")
    selected_number = int(eligible.sort_values(["aic", "bic"]).iloc[0]["candidate"])
    return (
        fitted_models[selected_number],
        CANDIDATE_SPECIFICATIONS[selected_number],
        candidate_table,
    )


class SarimaForecaster:
    """Fold callback that records training-only model-selection evidence."""

    def __init__(self, include_exogenous: bool):
        self.include_exogenous = include_exogenous
        self.selections: list[dict[str, object]] = []

    @property
    def model_name(self) -> str:
        return "sarimax_safe_exog" if self.include_exogenous else "sarima"

    def __call__(
        self,
        fold: EvaluationFold,
        train_target: pd.Series,
        source_df: pd.DataFrame,
        feature_result: FeatureEngineeringResult,
    ) -> np.ndarray:
        del source_df
        train_exogenous = None
        validation_exogenous = None
        scaler: dict[str, dict[str, float]] | None = None
        if self.include_exogenous:
            raw_training = feature_result.X.loc[train_target.index, SAFE_EXOGENOUS_COLUMNS]
            validation_dates = fold.validation_periods.to_timestamp(how="start")
            raw_validation = feature_result.X.reindex(validation_dates)[SAFE_EXOGENOUS_COLUMNS]
            if raw_training.isna().any().any() or raw_validation.isna().any().any():
                raise ValueError("Forecast-safe exogenous matrix contains missing values")
            train_exogenous, validation_exogenous, scaler = _scale_exogenous(
                raw_training, raw_validation
            )

        fitted, specification, candidate_table = fit_candidate_grid(
            train_target, train_exogenous
        )
        forecast = fitted.get_forecast(
            steps=fold.forecast_horizon,
            exog=validation_exogenous,
        ).predicted_mean.to_numpy(dtype=float)
        self.selections.append(
            {
                "fold": fold.fold,
                "model_name": self.model_name,
                "order": list(specification.order),
                "seasonal_order": list(specification.seasonal_order),
                "trend": specification.trend,
                "aic": float(fitted.aic),
                "bic": float(fitted.bic),
                "converged": bool(fitted.mle_retvals.get("converged", True)),
                "exogenous_features": SAFE_EXOGENOUS_COLUMNS if self.include_exogenous else [],
                "training_only_scaler": scaler,
                "candidate_results": candidate_table.to_dict(orient="records"),
            }
        )
        return forecast


def _aggregate_candidate_row(
    model_name: str,
    summary: dict[str, object],
    fold_metrics: pd.DataFrame,
) -> dict[str, object]:
    return {
        "model_name": model_name,
        "rmse": summary["rmse"],
        "mae": summary["mae"],
        "mase": summary["mase"],
        "fold_rmse_mean": float(fold_metrics["rmse"].mean()),
        "fold_rmse_std": float(fold_metrics["rmse"].std(ddof=1)),
        "fold_rmse_coefficient_of_variation": float(
            fold_metrics["rmse"].std(ddof=1) / fold_metrics["rmse"].mean()
        ),
        "runtime_seconds": summary["runtime_seconds"],
    }


def select_classical_candidate(
    sarima_summary: dict[str, object],
    sarimax_summary: dict[str, object],
    sarima_folds: pd.DataFrame,
    sarimax_folds: pd.DataFrame,
) -> tuple[str, dict[str, object]]:
    """Apply the documented parsimony rule for exogenous inclusion."""
    sarima_rmse = float(sarima_summary["rmse"])
    sarimax_rmse = float(sarimax_summary["rmse"])
    relative_improvement = (sarima_rmse - sarimax_rmse) / sarima_rmse
    fold_wins = int(
        (sarimax_folds.set_index("fold")["rmse"] < sarima_folds.set_index("fold")["rmse"]).sum()
    )
    exogenous_approved = relative_improvement >= 0.02 and fold_wins >= 3
    selected = "sarimax_safe_exog" if exogenous_approved else "sarima"
    decision = {
        "selected_model": selected,
        "primary_metric": "aggregate RMSE",
        "parsimony_rule": "select SARIMAX only when RMSE improves by at least 2% and it wins at least 3 of 5 folds",
        "sarimax_relative_rmse_improvement": relative_improvement,
        "sarimax_fold_wins": fold_wins,
        "exogenous_variables_approved": exogenous_approved,
    }
    return selected, decision


def residual_diagnostics(predictions: pd.DataFrame) -> dict[str, object]:
    residuals = predictions["residual"].astype(float)
    ljung_box = acorr_ljungbox(residuals, lags=[12], return_df=True).iloc[0]
    return {
        "residual_mean": float(residuals.mean()),
        "residual_standard_deviation": float(residuals.std(ddof=1)),
        "ljung_box_lag": 12,
        "ljung_box_statistic": float(ljung_box["lb_stat"]),
        "ljung_box_p_value": float(ljung_box["lb_pvalue"]),
        "residual_autocorrelation_assessment": (
            "no evidence of residual autocorrelation at 5%"
            if float(ljung_box["lb_pvalue"]) >= 0.05
            else "residual autocorrelation remains at 5%"
        ),
    }


def _plot_classical_outputs(
    selected_predictions: pd.DataFrame,
    baseline_predictions: pd.DataFrame,
) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    dates = pd.to_datetime(selected_predictions["prediction_month"])
    actual = selected_predictions["actual"]
    forecast = selected_predictions["forecast"]
    residuals = selected_predictions["residual"]

    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 180,
            "axes.grid": True,
            "grid.color": "#E5E7EB",
            "legend.frameon": False,
        }
    )

    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(dates, actual, color=BLUE, linewidth=1.8, label="Actual")
    ax.plot(dates, forecast, color=GOLD, linewidth=1.6, label="Selected classical forecast")
    ax.plot(
        dates,
        baseline_predictions["forecast"],
        color=GREY,
        linewidth=1.0,
        linestyle="--",
        label="Seasonal-naive benchmark",
    )
    ax.set_title("Classical rolling-origin forecasts versus actual Botswana food inflation")
    ax.set_xlabel("Validation month")
    ax.set_ylabel("Year-over-year inflation (%)")
    ax.legend(ncol=3, loc="upper left")
    fig.text(0.01, 0.01, SOURCE_NOTE, fontsize=8, color=GREY)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIGURES_DIR / "actual_vs_forecast.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.3))
    ax.plot(dates, residuals, color=ORANGE, marker="o", markersize=3, linewidth=1.0)
    ax.axhline(0, color="#374151", linewidth=0.9)
    ax.set_title("Selected classical-model residuals over validation time")
    ax.set_xlabel("Validation month")
    ax.set_ylabel("Actual minus forecast (percentage points)")
    fig.text(0.01, 0.01, SOURCE_NOTE, fontsize=8, color=GREY)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIGURES_DIR / "residuals_over_time.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.hist(residuals, bins=12, color="#DCE8F2", edgecolor=BLUE)
    ax.axvline(residuals.mean(), color=GOLD, linewidth=1.5, label=f"Mean: {residuals.mean():.2f}")
    ax.set_title("Distribution of selected classical-model residuals")
    ax.set_xlabel("Actual minus forecast (percentage points)")
    ax.set_ylabel("Validation months")
    ax.legend(loc="upper right")
    fig.text(0.01, 0.01, SOURCE_NOTE, fontsize=8, color=GREY)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIGURES_DIR / "residual_distribution.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    plot_acf(residuals, lags=18, zero=False, ax=ax, color=BLUE)
    ax.set_title("Autocorrelation of selected classical-model residuals")
    ax.set_xlabel("Lag (months)")
    ax.set_ylabel("Correlation")
    fig.text(0.01, 0.01, SOURCE_NOTE, fontsize=8, color=GREY)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIGURES_DIR / "residual_acf.png", bbox_inches="tight")
    plt.close(fig)


def _modal_specification(selections: Sequence[dict[str, object]]) -> dict[str, object]:
    specification_counts = Counter(
        (tuple(selection["order"]), tuple(selection["seasonal_order"]))
        for selection in selections
    )
    (order, seasonal_order), count = specification_counts.most_common(1)[0]
    return {
        "order": list(order),
        "seasonal_order": list(seasonal_order),
        "fold_selection_count": count,
    }


def run_classical_pipeline() -> dict[str, object]:
    """Run benchmark and compact classical candidates, save all Phase 5 outputs."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    source = load_merged_data()
    feature_result = build_features(source)

    baseline_predictions, baseline_folds, baseline_summary = run_backtest(
        "seasonal_naive", seasonal_naive_forecaster, feature_result, source
    )

    sarima_forecaster = SarimaForecaster(include_exogenous=False)
    sarima_predictions, sarima_folds, sarima_summary = run_backtest(
        sarima_forecaster.model_name, sarima_forecaster, feature_result, source
    )

    sarimax_forecaster = SarimaForecaster(include_exogenous=True)
    sarimax_predictions, sarimax_folds, sarimax_summary = run_backtest(
        sarimax_forecaster.model_name, sarimax_forecaster, feature_result, source
    )

    selected_name, selection_decision = select_classical_candidate(
        sarima_summary, sarimax_summary, sarima_folds, sarimax_folds
    )
    if selected_name == "sarimax_safe_exog":
        selected_predictions = sarimax_predictions
        selected_folds = sarimax_folds
        selected_summary = sarimax_summary
        selected_forecaster = sarimax_forecaster
    else:
        selected_predictions = sarima_predictions
        selected_folds = sarima_folds
        selected_summary = sarima_summary
        selected_forecaster = sarima_forecaster

    diagnostics = residual_diagnostics(selected_predictions)
    candidate_comparison = pd.DataFrame(
        [
            _aggregate_candidate_row("seasonal_naive", baseline_summary, baseline_folds),
            _aggregate_candidate_row("sarima", sarima_summary, sarima_folds),
            _aggregate_candidate_row("sarimax_safe_exog", sarimax_summary, sarimax_folds),
        ]
    )
    candidate_comparison.to_csv(
        METRICS_DIR / "classical_candidate_comparison.csv", index=False
    )
    baseline_folds.to_csv(METRICS_DIR / "seasonal_naive_fold_metrics.csv", index=False)
    selected_folds.to_csv(METRICS_DIR / "classical_fold_metrics.csv", index=False)
    selected_predictions.to_csv(
        PREDICTIONS_DIR / "classical_backtest_predictions.csv", index=False
    )

    summary = {
        **selected_summary,
        "model_name": selected_name,
        "selected_classical_specification": selected_name,
        "order_selection": "lowest training-only AIC from five pre-specified compact candidates in each fold",
        "stationarity_treatment": "first difference in every candidate; one candidate also tests seasonal differencing",
        "candidate_comparison": candidate_comparison.to_dict(orient="records"),
        "selection_decision": selection_decision,
        "residual_diagnostics": diagnostics,
        "baseline_outperformed_selected_classical": bool(
            float(baseline_summary["rmse"]) < float(selected_summary["rmse"])
        ),
        "limitations": [
            "Only five annual folds are available for a full 12-month validation horizon.",
            "Structural shifts and target persistence can dominate exogenous signals.",
            "Lag-12 exogenous features are forecast-safe but may miss shorter transmission delays.",
            "Combined out-of-sample residual diagnostics pool multiple forecast origins.",
        ],
    }
    write_summary_json(summary, METRICS_DIR / "classical_summary_metrics.json")

    hyperparameters = {
        "candidate_grid": [asdict(specification) for specification in CANDIDATE_SPECIFICATIONS],
        "selection_decision": selection_decision,
        "sarima_per_fold": sarima_forecaster.selections,
        "sarimax_per_fold": sarimax_forecaster.selections,
        "selected_model": selected_name,
        "selected_model_modal_specification": _modal_specification(
            selected_forecaster.selections
        ),
        "safe_exogenous_features": (
            SAFE_EXOGENOUS_COLUMNS if selected_name == "sarimax_safe_exog" else []
        ),
        "fit_settings": {
            "maximum_iterations": 200,
            "enforce_stationarity": False,
            "enforce_invertibility": False,
            "trend": "none",
        },
    }
    write_summary_json(hyperparameters, METRICS_DIR / "classical_hyperparameters.json")
    _plot_classical_outputs(selected_predictions, baseline_predictions)
    return summary


def main() -> None:
    summary = run_classical_pipeline()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
