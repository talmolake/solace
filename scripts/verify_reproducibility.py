"""Verify frozen inputs, feature/fold contracts, and completed output shapes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import nbformat
import pandas as pd
from pypdf import PdfReader


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analysis.feature_engineering import build_features, load_merged_data  # noqa: E402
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
                    decision["forecast_generation_approved"]
                    == comparison_spec["forecast_generation_approved"],
                    "final forecast approval gate",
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

    failures = [label for passed, label in checks if not passed]
    if failures:
        raise AssertionError("Reproducibility checks failed:\n- " + "\n- ".join(failures))
    return [label for _, label in checks]


def main() -> None:
    passed = verify()
    print(f"Reproducibility manifest verified: {len(passed)} checks passed.")


if __name__ == "__main__":
    main()
