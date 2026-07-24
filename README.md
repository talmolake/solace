# Team Solace - Botswana food-price inflation prototype

This repository contains a reproducible forecasting prototype for Botswana's monthly year-over-year food-CPI inflation. It preserves the full analytical journey from the separately audited merged dataset through EDA, feature design, chronological validation, classical and deep-learning model development, and submission-ready reporting.

The repository starts from, and does not rebuild the five raw sources, in [`data/monthly_master_descriptive.csv`](data/monthly_master_descriptive.csv). The forecasting dataset is frozen unless a verified defect is found.

## Current status

| Component | Status |
|---|---|
| Merged-data audit | Complete |
| Executed EDA | Complete |
| Forecast-safe feature interface | Complete: 264 rows x 11 features |
| Shared evaluation | Complete: five 12-month expanding-window folds |
| Seasonal-naive and SARIMA evaluation | Complete |
| Feature-engineering report | Complete and submission-ready |
| Deep-learning model | Complete: compact leakage-safe LSTM with 60 common-fold predictions |
| Final model comparison | Complete |
| 2024 forecast | Complete and approved |
| Human-capital linkage | Complete and approved |
| Final reports | Complete and submission-ready |

The selected classical candidate is SARIMA with out-of-sample RMSE 4.368, MAE 3.113 and MASE 0.768. The predefined primary-seed LSTM records RMSE 4.221, MAE 3.141 and MASE 0.774 on the same 60 months. Phase 9 selects that compact LSTM because RMSE is the primary criterion and the supporting evidence is directionally favourable, but the decision is qualified: SARIMA has slightly better MAE and MASE, recent-period performance is a near tie, and paired tests do not establish statistical superiority. Phase 10 uses the frozen seed-2026 model contract to forecast 2024 without accessing actual 2024 targets or predictors.

## Environment setup

Python 3.11 or 3.12 is supported. From the repository root:

```text
python -m venv .venv
```

Activate the environment on Windows with `.venv\Scripts\activate`, or on POSIX with `source .venv/bin/activate`. Install the complete classical and deep-learning pipeline with one command:

```text
python -m pip install --only-binary=:all: -r requirements-dl.txt
```

`requirements-dl.txt` references `requirements.txt`, adds PyTorch's official CPU wheel index and pins `torch==2.3.1+cpu`. A separate base installation is therefore unnecessary. Use `requirements.txt` alone only for EDA, features, classical modelling and reports without the LSTM.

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

5. Run the compact LSTM backtest, three-seed stability check and deterministic replay:

   ```text
   python models/deep_learning_model.py
   ```

   A successful run reports `model_name` as `lstm`, five folds, 60 validation observations and exact replay within tolerance, then writes the four required deep-learning result files and four diagnostic figures. On the tested CPU, the primary five folds take about 154 seconds and all three seeds plus replay take about 483 seconds. The command does not select a winner or forecast 2024.

6. Rebuild the frozen-model comparison and selection evidence without refitting either model:

   ```text
   python models/compare_models.py
   ```

   Expected result: comparability passes on exactly 60 shared months, the primary seed remains 2026, and four comparison figures are written. This comparison step records the historical Phase 9 forecast gate; step 9 then reproduces the approved final forecast.

7. Regenerate the feature-engineering report PDF:

   ```text
   python reports/generate_reports.py --report feature-engineering
   ```

8. Regenerate the five-page final-model comparison PDF:

   ```text
   python reports/generate_reports.py --report model-comparison
   ```

9. Generate the approved January-December 2024 forecast, internal audit and review figure:

   ```text
   python models/generate_best_forecast.py
   ```

   The command uses 2023 as the chronological epoch-selection tail, refits scalers and the final model through 2023-12, performs an exact seed-2026 replay and writes the two-column submission file. Expected selected epoch: 5; expected forecast checksum: `ccf7ac9af27a95353d7f22c8ed85992b3e6d214807b8ef32a66afa67d4723fb4`.

10. Rebuild the separately governed Botswana HCP linkage, 2024 projections and three figures:

   ```text
   python models/hcp_linkage.py
   ```

   The command validates the approved workbook, the seven exact Statistics Botswana survey rounds, three-month quarter alignment and the locked forecast checksum. It writes four historical evidence tables, five forecast aggregation rows, 16 conditional projection rows and three HCP figures. It does not refit the food-inflation model or access actual 2024 HCP outcomes.

11. Regenerate the two-page HCP linkage memo:

   ```text
   python reports/generate_reports.py --report hcp
   ```

12. Verify hashes, feature names, folds, frozen comparison inputs and completed output shapes:

   ```text
   python scripts/verify_reproducibility.py
   ```

13. Run the repository tests:

   ```text
   python -m pytest -q -p no:cacheprovider
   ```

   The suite validates the completed Phase 10 forecast and Phase 11 HCP contracts.

## Final governance boundaries

- **Final forecast:** complete, approved and reproducible under the frozen seed-2026 model contract.
- **HCP projection:** complete and approved as a separate exploratory analysis dataset; it does not alter or extend the frozen forecasting data.

## Repository structure

```text
analysis/              executed EDA notebook, automated runner and feature module
data/                  frozen authoritative monthly forecasting dataset
docs/                  project journey, architecture and reproducibility records
models/                evaluation framework, classical model and owned scaffolds
outputs/figures/        retained EDA, classical and deep-learning diagnostic figures
outputs/metrics/        validation, feature and model evidence
outputs/predictions/    backtest predictions and the approved final 2024 forecast
reports/                report source, PDF generator and submission-ready PDFs
scripts/                repository-wide reproducibility verification
tests/                  contracts for features, folds, models, reports and docs
```

## Key outputs

- Feature evidence: `outputs/metrics/final_feature_decisions.csv`
- Leakage controls: `outputs/metrics/leakage_audit.csv`
- Validation folds: `outputs/metrics/evaluation_folds.csv`
- Classical metrics: `outputs/metrics/classical_summary_metrics.json`
- Classical predictions: `outputs/predictions/classical_backtest_predictions.csv`
- Deep-learning metrics: `outputs/metrics/deep_learning_summary_metrics.json`
- Deep-learning predictions: `outputs/predictions/deep_learning_backtest_predictions.csv`
- Final comparison: `outputs/metrics/model_comparison.csv`
- Fold comparison: `outputs/metrics/model_fold_comparison.csv`
- Paired error evidence: `outputs/metrics/paired_error_analysis.csv`
- Model-selection decision: `outputs/metrics/model_selection_decision.json`
- Final 2024 submission: `outputs/predictions/final_2024_forecast.csv`
- Final-fit audit: `outputs/metrics/final_2024_forecast_audit.csv`
- Final-fit metadata: `outputs/metrics/final_2024_forecast_metadata.json`
- Final forecast figure: `outputs/figures/comparison/final_2024_forecast.png`
- HCP aligned evidence: `outputs/metrics/hcp_aligned_data.csv`
- HCP statistical results: `outputs/metrics/hcp_regression_results.csv`
- HCP 2024 projections: `outputs/predictions/hcp_2024_projections.csv`
- HCP linkage memo: `reports/final/hcp_linkage_memo.pdf`
- Feature report: `reports/final/feature_engineering_report.pdf`
- Model comparison report: `reports/final/model_comparison_report.pdf`
- Figure lineage: [`docs/figure_manifest.md`](docs/figure_manifest.md)
- Machine-checkable manifest: [`docs/reproducibility_manifest.json`](docs/reproducibility_manifest.json)

## Documentation

- [`docs/project_overview.md`](docs/project_overview.md)
- [`docs/data_and_feature_journey.md`](docs/data_and_feature_journey.md)
- [`docs/model_development_log.md`](docs/model_development_log.md)
- [`docs/architecture.md`](docs/architecture.md)
- [`docs/reproducibility.md`](docs/reproducibility.md)

## Boundaries and roadmap

No frontend, API, database, authentication or dashboard is part of this prototype. HCP indicators are stored and analysed separately rather than silently joined into the frozen forecasting data.

The roadmap is:

```text
validated forecasting engine -> database and API -> decision-support dashboard
```

The feature-engineering report, model-comparison report and HCP linkage memo are complete and submission-ready.
