"""Verify frozen inputs, feature/fold contracts, and completed output shapes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import nbformat
import numpy as np
import pandas as pd
from pypdf import PdfReader


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.feature_engineering import (  # noqa: E402
    EXOGENOUS_LAG,
    FEATURE_NAMES,
    build_features,
    build_forecast_feature_row,
    load_merged_data,
)
from models.evaluate_models import make_expanding_window_folds  # noqa: E402


MANIFEST_PATH = REPO_ROOT / "docs" / "reproducibility_manifest.json"


def canonical_text_sha256(path: Path) -> str:
    """Hash text content consistently across LF and CRLF checkouts."""
    content = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(content).hexdigest()


def raw_sha256(path: Path) -> str:
    """Hash binary evidence without checkout-dependent normalisation."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify() -> list[str]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    checks: list[tuple[bool, str]] = []

    data_spec = manifest["authoritative_data"]
    data_path = REPO_ROOT / data_spec["path"]
    raw_source = pd.read_csv(data_path)
    source = load_merged_data(data_path)
    checks.extend(
        [
            (list(raw_source.shape) == data_spec["shape"], "authoritative data shape"),
            (
                canonical_text_sha256(data_path) == data_spec["sha256"],
                "authoritative data canonical SHA-256",
            ),
        ]
    )

    experiment_spec = manifest["initial_deep_learning_experiment"]
    experiment_path = REPO_ROOT / experiment_spec["path"]
    experiment = nbformat.read(experiment_path, as_version=4)
    experiment_code_cells = [cell for cell in experiment.cells if cell.cell_type == "code"]
    experiment_executed_cells = [
        cell for cell in experiment_code_cells if cell.execution_count is not None
    ]
    checks.extend(
        [
            (
                raw_sha256(experiment_path) == experiment_spec["sha256"],
                "initial LSTM notebook raw SHA-256",
            ),
            (
                len(experiment.cells) == experiment_spec["cells"],
                "initial LSTM notebook cell count",
            ),
            (
                len(experiment_executed_cells) == experiment_spec["executed_code_cells"],
                "initial LSTM executed code-cell count",
            ),
        ]
    )

    notebook_spec = manifest["executed_eda_notebook"]
    notebook_path = REPO_ROOT / notebook_spec["path"]
    notebook = nbformat.read(notebook_path, as_version=4)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    executed_cells = [cell for cell in code_cells if cell.execution_count is not None]
    checks.extend(
        [
            (
                canonical_text_sha256(notebook_path) == notebook_spec["sha256"],
                "EDA notebook canonical SHA-256",
            ),
            (len(code_cells) == notebook_spec["code_cells"], "EDA code-cell count"),
            (
                len(executed_cells) == notebook_spec["executed_code_cells"],
                "executed EDA code-cell count",
            ),
        ]
    )

    feature_spec = manifest["feature_interface"]
    features = build_features(source)
    checks.extend(
        [
            (list(features.X.shape) == feature_spec["shape"], "feature matrix shape"),
            (features.feature_names == feature_spec["features"], "ordered feature names"),
        ]
    )

    validation_spec = manifest["validation"]
    fold_path = REPO_ROOT / validation_spec["path"]
    folds = make_expanding_window_folds(features.dates)
    checks.extend(
        [
            (
                canonical_text_sha256(fold_path) == validation_spec["sha256"],
                "validation-fold canonical SHA-256",
            ),
            (len(folds) == validation_spec["folds"], "validation fold count"),
            (
                all(fold.forecast_horizon == validation_spec["forecast_horizon_months"] for fold in folds),
                "validation forecast horizon",
            ),
        ]
    )

    for relative_path, expected_shape in manifest["expected_tabular_outputs"].items():
        output_path = REPO_ROOT / relative_path
        checks.append((output_path.exists(), f"output exists: {relative_path}"))
        if output_path.exists():
            checks.append(
                (list(pd.read_csv(output_path).shape) == expected_shape, f"output shape: {relative_path}")
            )

    for relative_path, required_keys in manifest["expected_json_outputs"].items():
        output_path = REPO_ROOT / relative_path
        checks.append((output_path.exists(), f"JSON output exists: {relative_path}"))
        if output_path.exists():
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            checks.append(
                (
                    all(key in payload for key in required_keys),
                    f"JSON output keys: {relative_path}",
                )
            )

    runtime_spec = manifest["deep_learning_runtime"]
    hyperparameter_path = REPO_ROOT / "outputs/metrics/deep_learning_hyperparameters.json"
    summary_path = REPO_ROOT / "outputs/metrics/deep_learning_summary_metrics.json"
    if hyperparameter_path.exists() and summary_path.exists():
        hyperparameters = json.loads(hyperparameter_path.read_text(encoding="utf-8"))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        environment = hyperparameters["environment"]
        configuration = hyperparameters["configuration"]
        checks.extend(
            [
                (
                    environment["python_version"] == runtime_spec["python_version"],
                    "deep-learning Python version",
                ),
                (
                    environment["pytorch_version"] == runtime_spec["pytorch_version"],
                    "deep-learning PyTorch version",
                ),
                (
                    environment["device_used"] == runtime_spec["device"]
                    and environment["cuda_available"] == runtime_spec["cuda_available"]
                    and environment["torch_threads"] == runtime_spec["torch_threads"],
                    "deep-learning CPU execution contract",
                ),
                (
                    configuration["seed"] == runtime_spec["primary_seed"]
                    and configuration["sequence_length"] == runtime_spec["sequence_length"],
                    "deep-learning seed and sequence contract",
                ),
                (
                    hyperparameters["architecture"]["trainable_parameters"]
                    == runtime_spec["trainable_parameters"],
                    "deep-learning parameter count",
                ),
                (
                    [row["seed"] for row in summary["seed_stability"]]
                    == runtime_spec["stability_seeds"],
                    "deep-learning stability seeds",
                ),
            ]
        )

    comparison_spec = manifest["final_comparison"]
    for relative_path, expected_hash in comparison_spec["frozen_inputs"].items():
        frozen_path = REPO_ROOT / relative_path
        checks.extend(
            [
                (frozen_path.exists(), f"frozen comparison input exists: {relative_path}"),
                (
                    frozen_path.exists() and raw_sha256(frozen_path) == expected_hash,
                    f"frozen comparison input raw SHA-256: {relative_path}",
                ),
            ]
        )

    classical_predictions = pd.read_csv(
        REPO_ROOT / "outputs/predictions/classical_backtest_predictions.csv"
    )
    deep_predictions = pd.read_csv(
        REPO_ROOT / "outputs/predictions/deep_learning_backtest_predictions.csv"
    )
    paired_keys = ["fold", "forecast_origin", "prediction_month"]
    checks.extend(
        [
            (
                len(classical_predictions) == comparison_spec["comparison_rows"]
                and len(deep_predictions) == comparison_spec["comparison_rows"],
                "final comparison prediction row counts",
            ),
            (
                classical_predictions[paired_keys].equals(deep_predictions[paired_keys]),
                "final comparison paired keys",
            ),
            (
                classical_predictions["actual"].equals(deep_predictions["actual"]),
                "final comparison actual values",
            ),
            (
                [
                    classical_predictions["prediction_month"].min(),
                    classical_predictions["prediction_month"].max(),
                ]
                == comparison_spec["prediction_period"],
                "final comparison prediction period",
            ),
        ]
    )

    decision_path = REPO_ROOT / "outputs/metrics/model_selection_decision.json"
    if decision_path.exists():
        decision = json.loads(decision_path.read_text(encoding="utf-8"))
        configuration = decision["comparison_configuration"]
        checks.extend(
            [
                (decision["comparability"]["passed"], "final comparison gate passed"),
                (
                    decision["selected_model"] == comparison_spec["selected_model"],
                    "selected model contract",
                ),
                (
                    decision["authoritative_lstm_seed"]
                    == comparison_spec["authoritative_lstm_seed"],
                    "authoritative LSTM seed contract",
                ),
                (
                    comparison_spec["forecast_generation_approved_at_phase9"] is False,
                    "historical Phase 9 forecast gate",
                ),
                (
                    configuration["bootstrap_seed"] == comparison_spec["bootstrap_seed"]
                    and configuration["bootstrap_replications"]
                    == comparison_spec["bootstrap_replications"]
                    and configuration["bootstrap_block_length"]
                    == comparison_spec["bootstrap_block_length"]
                    and configuration["dm_hac_lag"] == comparison_spec["dm_hac_lag"],
                    "paired statistical configuration",
                ),
            ]
        )

    for relative_path in comparison_spec["figures"]:
        figure_path = REPO_ROOT / relative_path
        checks.append(
            (
                figure_path.exists() and figure_path.stat().st_size > 10_000,
                f"comparison figure exists and is non-trivial: {relative_path}",
            )
        )

    report_path = REPO_ROOT / comparison_spec["report_path"]
    checks.extend(
        [
            (report_path.exists(), "model-comparison report exists"),
            (
                report_path.exists()
                and len(PdfReader(report_path).pages) == comparison_spec["report_pages"],
                "model-comparison report page count",
            ),
        ]
    )

    final_spec = manifest["final_forecast"]
    submission_path = REPO_ROOT / final_spec["submission_path"]
    audit_path = REPO_ROOT / final_spec["audit_path"]
    metadata_path = REPO_ROOT / final_spec["metadata_path"]
    final_figure_path = REPO_ROOT / final_spec["figure_path"]
    submission = pd.read_csv(submission_path)
    audit = pd.read_csv(audit_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected_months = pd.period_range(
        final_spec["forecast_period"][0], final_spec["forecast_period"][1], freq="M"
    ).astype(str).tolist()
    checks.extend(
        [
            (
                list(submission.columns) == final_spec["submission_columns"],
                "final forecast exact submission columns",
            ),
            (
                submission["year_month"].tolist() == expected_months,
                "final forecast exact month sequence",
            ),
            (
                len(submission) == final_spec["forecast_rows"],
                "final forecast row count",
            ),
            (
                not submission.isna().any().any()
                and not submission["year_month"].duplicated().any()
                and pd.api.types.is_numeric_dtype(submission["forecast"]),
                "final forecast completeness, uniqueness and numeric values",
            ),
            (
                canonical_text_sha256(submission_path)
                == final_spec["submission_canonical_text_sha256"],
                "final forecast canonical SHA-256",
            ),
            (
                list(audit.shape) == final_spec["audit_shape"],
                "final forecast audit shape",
            ),
            (
                canonical_text_sha256(audit_path)
                == final_spec["audit_canonical_text_sha256"],
                "final forecast audit canonical SHA-256",
            ),
            (
                audit["feature_generation_status"].str.startswith("passed").all(),
                "final forecast feature-generation status",
            ),
            (
                not audit["actual_2024_target_access"].any()
                and not audit["actual_2024_predictor_access"].any(),
                "no actual 2024 audit access",
            ),
            (
                audit["lag12_exogenous_source_month"].tolist()
                == [str(pd.Period(month, freq="M") - EXOGENOUS_LAG) for month in expected_months],
                "lag-12 exogenous month mapping",
            ),
            (
                metadata["selected_model"] == final_spec["selected_model"]
                and metadata["model_seed"] == final_spec["model_seed"]
                and metadata["data_cutoff"] == final_spec["data_cutoff"],
                "final forecast model, seed and cutoff",
            ),
            (
                metadata["epoch_selection"]["selected_epoch"]
                == final_spec["selected_epoch"]
                and [
                    metadata["epoch_selection"]["training_start"],
                    metadata["epoch_selection"]["training_end"],
                ]
                == final_spec["epoch_selection_training_period"]
                and [
                    metadata["epoch_selection"]["validation_start"],
                    metadata["epoch_selection"]["validation_end"],
                ]
                == final_spec["epoch_selection_validation_period"],
                "final epoch-selection periods and selected epoch",
            ),
            (
                [
                    metadata["final_fit"]["training_start"],
                    metadata["final_fit"]["training_end"],
                ]
                == final_spec["final_training_period"]
                and [
                    metadata["final_fit"]["scaler_fit_start"],
                    metadata["final_fit"]["scaler_fit_end"],
                ]
                == final_spec["final_scaler_fit_period"],
                "final training and scaler periods",
            ),
            (
                metadata["final_fit"]["model_state_sha256"]
                == final_spec["model_state_sha256"]
                and metadata["final_fit"]["feature_scaler_sha256"]
                == final_spec["feature_scaler_sha256"]
                and metadata["final_fit"]["target_scaler_sha256"]
                == final_spec["target_scaler_sha256"]
                and metadata["final_fit"]["combined_scalers_sha256"]
                == final_spec["combined_scalers_sha256"],
                "final model and scaler hashes",
            ),
            (
                metadata["reproducibility"]["replay_verified"] is True
                and metadata["reproducibility"]["maximum_absolute_forecast_difference"]
                == final_spec["replay_maximum_absolute_forecast_difference"],
                "final seed-2026 replay",
            ),
            (
                final_figure_path.exists() and final_figure_path.stat().st_size > 50_000,
                "final forecast figure exists and is non-trivial",
            ),
        ]
    )

    target_history = features.y.copy()
    target_history.index = pd.PeriodIndex(target_history.index, freq="M")
    for row in audit.itertuples(index=False):
        period = pd.Period(row.year_month, freq="M")
        expected_features = build_forecast_feature_row(target_history, source, period)
        recorded_features = np.asarray(
            [getattr(row, f"feature__{name}") for name in FEATURE_NAMES], dtype=float
        )
        checks.append(
            (
                np.allclose(recorded_features, expected_features.to_numpy(dtype=float), atol=1e-12),
                f"recursive feature replay: {period}",
            )
        )
        target_history.loc[period] = float(row.forecast)

    checks.extend(
        [
            (
                decision["phase"] == 10
                and decision["forecast_generation_approved"] is True
                and decision["output_contract"]["final_2024_forecast_generated"] is True,
                "completed Phase 10 decision contract",
            ),
            (
                decision["final_forecast"]["submission_canonical_text_sha256"]
                == final_spec["submission_canonical_text_sha256"]
                and decision["final_forecast"]["model_state_sha256"]
                == final_spec["model_state_sha256"],
                "decision final forecast hashes",
            ),
            (
                decision["hcp_projection_approved"]
                == final_spec["hcp_projection_approved"],
                "HCP approval gate reflects Phase 11",
            ),
            (
                decision["hcp_projection_status"]
                == "completed under the approved Phase 11 separate analysis contract",
                "HCP Phase 11 completion status",
            ),
        ]
    )

    hcp_spec = manifest["hcp_linkage"]
    workbook_path = REPO_ROOT / hcp_spec["workbook_path"]
    checks.extend(
        [
            (workbook_path.exists(), "approved HCP workbook exists"),
            (
                workbook_path.exists()
                and raw_sha256(workbook_path) == hcp_spec["workbook_raw_sha256"],
                "approved HCP workbook raw SHA-256",
            ),
        ]
    )
    hcp_sources: dict[str, pd.DataFrame] = {}
    for key in ["primary", "supporting", "provenance"]:
        source_path = REPO_ROOT / hcp_spec[f"{key}_path"]
        frame = pd.read_csv(source_path)
        hcp_sources[key] = frame
        checks.extend(
            [
                (list(frame.shape) == hcp_spec[f"{key}_shape"], f"HCP {key} shape"),
                (
                    canonical_text_sha256(source_path) == hcp_spec[f"{key}_sha256"],
                    f"HCP {key} canonical SHA-256",
                ),
            ]
        )

    primary_hcp = hcp_sources["primary"]
    supporting_hcp = hcp_sources["supporting"]
    checks.extend(
        [
            (
                primary_hcp["period"].tolist() == hcp_spec["periods"]
                and not primary_hcp["period"].duplicated().any(),
                "seven exact unique HCP survey periods",
            ),
            (
                np.allclose(
                    primary_hcp["youth_unemployment_rate_15_35"],
                    [26.7, 28.8, 30.5, 32.4, 34.4, 33.5, 34.4],
                )
                and np.allclose(
                    primary_hcp["lfpr_15_plus"],
                    [59.8, 59.0, 59.7, 60.0, 59.2, 59.7, 63.6],
                ),
                "verified primary HCP values",
            ),
            (
                np.allclose(
                    supporting_hcp["labour_force_18_plus"]
                    / supporting_hcp["population_18_plus"]
                    * 100.0,
                    supporting_hcp["derived_lfpr_18_plus"],
                    atol=1e-12,
                ),
                "derived LFPR 18+ calculation",
            ),
            (
                all(pd.Period(period, freq="Q-DEC").year < 2024 for period in primary_hcp["period"])
                and all(
                    pd.Period(period, freq="Q-DEC").year < 2024
                    for period in supporting_hcp["period"]
                ),
                "no actual 2024 HCP source access",
            ),
        ]
    )

    hcp_outputs: dict[str, pd.DataFrame] = {}
    for relative_path, output_spec in hcp_spec["outputs"].items():
        output_path = REPO_ROOT / relative_path
        frame = pd.read_csv(output_path)
        hcp_outputs[relative_path] = frame
        checks.extend(
            [
                (list(frame.shape) == output_spec["shape"], f"HCP output shape: {relative_path}"),
                (
                    canonical_text_sha256(output_path) == output_spec["sha256"],
                    f"HCP output canonical SHA-256: {relative_path}",
                ),
            ]
        )

    aligned_hcp = hcp_outputs["outputs/metrics/hcp_aligned_data.csv"]
    monthly_target = raw_source.copy()
    monthly_target["month"] = pd.PeriodIndex(monthly_target["year_month"], freq="M")
    monthly_target = monthly_target.set_index("month")["bwa_food_inflation"]
    for row in aligned_hcp.itertuples(index=False):
        quarter = pd.Period(row.period, freq="Q-DEC")
        same_months = pd.period_range(
            quarter.asfreq("M", "start"), quarter.asfreq("M", "end"), freq="M"
        )
        previous = quarter - 1
        previous_months = pd.period_range(
            previous.asfreq("M", "start"), previous.asfreq("M", "end"), freq="M"
        )
        checks.append(
            (
                row.same_quarter_months_used == hcp_spec["quarter_months"]
                and row.previous_quarter_months_used == hcp_spec["quarter_months"]
                and np.isclose(
                    row.same_quarter_food_inflation,
                    monthly_target.loc[same_months].mean(),
                    atol=1e-10,
                )
                and np.isclose(
                    row.previous_quarter_food_inflation,
                    monthly_target.loc[previous_months].mean(),
                    atol=1e-10,
                ),
                f"exact HCP quarter alignment: {row.period}",
            )
        )

    hcp_regression = hcp_outputs["outputs/metrics/hcp_regression_results.csv"]
    hcp_loo = hcp_outputs["outputs/metrics/hcp_leave_one_out_results.csv"]
    hcp_quarterly = hcp_outputs["outputs/metrics/hcp_2024_quarterly_inflation.csv"]
    hcp_projections = hcp_outputs["outputs/predictions/hcp_2024_projections.csv"]
    required_regression_columns = {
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
    checks.extend(
        [
            (
                required_regression_columns.issubset(hcp_regression.columns)
                and (hcp_regression["n_observations"] == hcp_spec["historical_n"]).all(),
                "complete HCP regression statistics",
            ),
            (
                len(hcp_loo) == 14
                and (hcp_loo["n_observations"] == 6).all()
                and (hcp_loo.groupby("indicator")["omitted_period"].nunique() == 7).all(),
                "complete HCP leave-one-out evidence",
            ),
            (
                hcp_quarterly.loc[
                    hcp_quarterly["aggregation"] == "quarterly mean", "period"
                ].tolist()
                == ["2024-Q1", "2024-Q2", "2024-Q3", "2024-Q4"]
                and (
                    hcp_quarterly.loc[
                        hcp_quarterly["aggregation"] == "quarterly mean", "months_used"
                    ]
                    == 3
                ).all(),
                "four exact 2024 HCP forecast-quarter averages",
            ),
            (
                canonical_text_sha256(REPO_ROOT / hcp_spec["forecast_input_path"])
                == hcp_spec["forecast_input_canonical_text_sha256"],
                "frozen Phase 10 forecast checksum for HCP input",
            ),
            (
                len(hcp_projections) == 16
                and not hcp_projections["actual_2024_hcp_access"].any()
                and (hcp_projections["historical_n"] == hcp_spec["historical_n"]).all(),
                "HCP projection completeness and no actual 2024 HCP access",
            ),
        ]
    )
    for relative_path in hcp_spec["figures"]:
        figure_path = REPO_ROOT / relative_path
        checks.append(
            (
                figure_path.exists() and figure_path.stat().st_size > 50_000,
                f"HCP figure exists and is non-trivial: {relative_path}",
            )
        )
    hcp_report_path = REPO_ROOT / hcp_spec["report_path"]
    checks.append(
        (
            hcp_report_path.exists()
            and len(PdfReader(hcp_report_path).pages) == hcp_spec["report_pages"],
            "HCP memo exact two-page contract",
        )
    )

    failures = [label for passed, label in checks if not passed]
    if failures:
        raise AssertionError("Reproducibility checks failed:\n- " + "\n- ".join(failures))
    return [label for _, label in checks]


def main() -> None:
    passed = verify()
    print(f"Reproducibility manifest verified: {len(passed)} checks passed.")


if __name__ == "__main__":
    main()
