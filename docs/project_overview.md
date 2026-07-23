# Project overview

## Purpose

Team Solace is building a transparent prototype that forecasts Botswana's monthly year-over-year food-CPI inflation 12 months ahead. The current analytical endpoint is a January-December 2024 forecast produced by whichever of the classical and teammate-supplied deep-learning approaches wins an identical chronological evaluation.

The repository is designed as a complete analytical record rather than a collection shaped only around submission upload slots. Source assumptions, rejected variables, model attempts, diagnostics, report drafts and unresolved blockers remain visible.

## Scope

The completed forecasting work includes:

- direct validation of the authoritative monthly merged table;
- an executed, top-to-bottom EDA notebook;
- forecast-safe target, rolling and lag-12 exogenous features;
- five expanding-window validation folds with 12-month recursive horizons;
- a seasonal-naive benchmark;
- a compact SARIMA search and a forecast-safe SARIMAX challenge;
- a compact leakage-safe LSTM using the same 11 features and five folds;
- metrics, predictions, diagnostic figures and a feature-engineering report.

The prototype deliberately excludes application infrastructure such as a frontend, API, database, authentication and dashboard. The repository does not recreate the upstream five-source cleaning and merge process because those raw files are not part of the approved scope.

## Analytical question

The target is `bwa_food_inflation`, Botswana food CPI's year-over-year percentage change. The final question is not which model fits historical observations most closely; it is which approach predicts twelve unseen months most accurately and reliably using information available at each forecast origin.

RMSE is the primary selection measure. MAE, MASE, fold stability, residual behaviour and computational complexity provide supporting evidence. MAPE is not used because the target contains negative and near-zero values.

## Current evidence

The authoritative table contains 288 monthly rows and 33 columns from January 2000 through December 2023. After the structural first-year target gap and lag construction, the shared feature interface contains 264 rows and 11 candidate features.

The seasonal-naive benchmark recorded RMSE 6.021, MAE 4.699 and MASE 1.153. The selected SARIMA recorded RMSE 4.368, MAE 3.113 and MASE 0.768. Forecast-safe SARIMAX did not pass the pre-declared parsimony rule. The primary-seed compact LSTM recorded RMSE 4.221, MAE 3.141 and MASE 0.774 on the same 60 months; its three-seed RMSE range was 0.595. These results establish complete comparison inputs, but do not determine the final winner.

## Ownership and blockers

The teammate-supplied notebook is preserved in `analysis/experiments/` as the initial model attempt. The authoritative `models/deep_learning_model.py` now satisfies the shared features, folds, leakage controls and output contract. This separates historical evidence from the executable model without rewriting the teammate's notebook.

The final comparison and 2024 forecast remain approval-gated after Phase 8; no winner is selected here. The HCP analysis is a separate blocker: the forecasting table contains price indicators, not approved education, employment, health, skills or productivity indicators.

## Deliverable map

| Deliverable | Location | State |
|---|---|---|
| Authoritative forecasting data | `data/monthly_master_descriptive.csv` | Frozen |
| EDA notebook | `analysis/eda_feature_engineering.ipynb` | Executed |
| Feature interface | `analysis/feature_engineering.py` | Complete |
| Common evaluation | `models/evaluate_models.py` | Complete |
| Classical model | `models/classical_model.py` | Complete |
| Initial LSTM experiment | `analysis/experiments/featuresV2code.ipynb` | Preserved evidence |
| Authoritative compact LSTM | `models/deep_learning_model.py` | Complete |
| DL result contract | `outputs/metrics/deep_learning_result_contract.md` | Fulfilled |
| Feature report PDF | `reports/final/feature_engineering_report.pdf` | Review draft |
| Model comparison report | `reports/model_comparison_report.md` | Pre-handoff draft |
| Final forecast | `outputs/predictions/best_model_2024_forecast.csv` | Blocked scaffold |

## Roadmap

The intended evolution is a validated forecasting engine, followed by a database and API, and then a decision-support dashboard. Each layer should preserve the forecast-origin and provenance controls established in this prototype.
