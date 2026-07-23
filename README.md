# Team Solace - Botswana food-price inflation prototype

This repository contains a reproducible forecasting prototype for Botswana's monthly year-over-year food-CPI inflation. It preserves the full analytical journey from the separately audited merged dataset through EDA, feature design, chronological validation, classical-model development and review-ready reporting.

The repository starts from, and does not rebuild the five raw sources, in [`data/monthly_master_descriptive.csv`](data/monthly_master_descriptive.csv). The forecasting dataset is frozen unless a verified defect is found.

## Current status

| Component | Status |
|---|---|
| Merged-data audit | Complete |
| Executed EDA | Complete |
| Forecast-safe feature interface | Complete: 264 rows x 11 features |
| Shared evaluation | Complete: five 12-month expanding-window folds |
| Seasonal-naive and SARIMA evaluation | Complete |
| Feature-engineering report | Four-page review draft complete |
| Deep-learning model | Blocked pending formal teammate handoff |
| Final model comparison and 2024 forecast | Blocked pending valid DL outputs |
| Human-capital linkage | Blocked pending approved HCP indicators |

The selected classical candidate is SARIMA with out-of-sample RMSE 4.368, MAE 3.113 and MASE 0.768. This is not a final classical-versus-LSTM winner decision.

## Environment setup

Python 3.11 or 3.12 is supported. From the repository root:

```text
python -m venv .venv
```

Activate the environment on Windows with `.venv\Scripts\activate`, or on POSIX with `source .venv/bin/activate`, then install the completed pipeline:

```text
python -m pip install --only-binary=:all: -r requirements.txt
```

`requirements-dl.txt` is isolated from the core environment because the teammate-owned implementation has not been handed over. Its Torch pin is retained for the current skeleton and must be confirmed during Phase 8.

## Reproduce completed results

Run these commands from the repository root and in this order. They are non-interactive and have been tested in a fresh virtual environment.

1. Execute the preserved EDA notebook without rewriting it:

   ```text
   python analysis/run_eda.py
   ```

   This executes all 16 code cells and regenerates the EDA metrics and decision-relevant figures. Add `--write` only when the team intentionally wants to refresh the tracked notebook outputs.

2. Rebuild the forecast-safe feature metadata:

   ```text
   python analysis/feature_engineering.py
   ```

   Expected interface: 264 rows, 11 ordered features and 264 target observations.

3. Rebuild the shared chronological fold definition:

   ```text
   python models/evaluate_models.py
   ```

   This command defines the common evaluation contract; it does not claim to compare an unavailable LSTM.

4. Re-run the seasonal-naive, SARIMA and forecast-safe SARIMAX evaluation:

   ```text
   python models/classical_model.py
   ```

   Expected selected-model output: 60 backtest predictions across five annual folds.

5. Regenerate the feature-engineering report PDF:

   ```text
   python reports/generate_reports.py --report feature-engineering
   ```

6. Verify hashes, feature names, folds and completed output shapes:

   ```text
   python scripts/verify_reproducibility.py
   ```

7. Run the repository tests:

   ```text
   python -m pytest -q -p no:cacheprovider
   ```

   Prediction-format tests are explicitly skipped until `model_selection_decision.json` exists; they are not weakened with fabricated forecasts.

## Commands intentionally unavailable

- **Deep-learning command: blocked.** [`models/deep_learning_model.py`](models/deep_learning_model.py) is the original teammate-owned skeleton, not a contract-compliant implementation.
- **Final-comparison command: blocked.** Valid DL fold metrics and predictions do not exist.
- **Winning-forecast command: blocked.** [`models/generate_best_forecast.py`](models/generate_best_forecast.py) remains a scaffold until the shared metrics select a winner.

Do not execute these scaffolds as if they were completed analytical steps.

## Repository structure

```text
analysis/              executed EDA notebook, automated runner and feature module
data/                  frozen authoritative monthly forecasting dataset
docs/                  project journey, architecture and reproducibility records
models/                evaluation framework, classical model and owned scaffolds
outputs/figures/        retained EDA and classical diagnostic figures
outputs/metrics/        validation, feature and model evidence
outputs/predictions/    backtest predictions and blocked final-forecast scaffold
reports/                report source, PDF generator and review-ready drafts
scripts/                repository-wide reproducibility verification
tests/                  contracts for features, folds, models, reports and docs
```

## Key outputs

- Feature evidence: `outputs/metrics/final_feature_decisions.csv`
- Leakage controls: `outputs/metrics/leakage_audit.csv`
- Validation folds: `outputs/metrics/evaluation_folds.csv`
- Classical metrics: `outputs/metrics/classical_summary_metrics.json`
- Classical predictions: `outputs/predictions/classical_backtest_predictions.csv`
- Feature report: `reports/final/feature_engineering_report.pdf`
- Figure lineage: [`docs/figure_manifest.md`](docs/figure_manifest.md)
- Machine-checkable manifest: [`docs/reproducibility_manifest.json`](docs/reproducibility_manifest.json)

## Documentation

- [`docs/project_overview.md`](docs/project_overview.md)
- [`docs/data_and_feature_journey.md`](docs/data_and_feature_journey.md)
- [`docs/model_development_log.md`](docs/model_development_log.md)
- [`docs/architecture.md`](docs/architecture.md)
- [`docs/reproducibility.md`](docs/reproducibility.md)

## Boundaries and roadmap

No frontend, API, database, authentication or dashboard is part of this prototype. HCP indicators, when approved, must be stored and analysed separately rather than silently joined into the frozen forecasting data.

The roadmap is:

```text
validated forecasting engine -> database and API -> decision-support dashboard
```

All reports remain drafts until Team Solace reviews and approves them.
