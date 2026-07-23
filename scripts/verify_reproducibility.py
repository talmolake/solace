"""Verify frozen inputs, feature/fold contracts, and completed output shapes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import nbformat
import pandas as pd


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

    failures = [label for passed, label in checks if not passed]
    if failures:
        raise AssertionError("Reproducibility checks failed:\n- " + "\n- ".join(failures))
    return [label for _, label in checks]


def main() -> None:
    passed = verify()
    print(f"Reproducibility manifest verified: {len(passed)} checks passed.")


if __name__ == "__main__":
    main()
