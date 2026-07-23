# Deep-learning result contract

This contract was defined before Phase 8 and is now fulfilled by the authoritative
implementation in `models/deep_learning_model.py`. The supplied notebook is retained
separately as experimental evidence. Do not change the approved folds, target,
scaling rules or output schema without reporting the incompatibility first.

## Authoritative inputs

- Source file: `data/monthly_master_descriptive.csv`
- Target: `bwa_food_inflation`, measured in year-over-year percentage points
- Feature interface: `analysis.feature_engineering.build_features()`
- Recursive forecast-row helper:
  `analysis.feature_engineering.build_forecast_feature_row()`
- The feature interface begins at `2002-01`, returns 264 rows and 11 candidate
  features, and explicitly records the 24 rows removed because of structural
  target gaps and lag construction.

Do not rebuild the five-source merge. Do not use same-month Botswana food CPI,
same-month target values, actual 2024 predictors, or any field outside the shared
interface without a documented review.

## Required chronological folds

Use the exact rows in `outputs/metrics/evaluation_folds.csv`:

| Fold | Training period | Forecast origin | Validation period | Horizon |
|---:|---|---|---|---:|
| 1 | 2002-01 to 2018-12 | 2018-12 | 2019-01 to 2019-12 | 12 |
| 2 | 2002-01 to 2019-12 | 2019-12 | 2020-01 to 2020-12 | 12 |
| 3 | 2002-01 to 2020-12 | 2020-12 | 2021-01 to 2021-12 | 12 |
| 4 | 2002-01 to 2021-12 | 2021-12 | 2022-01 to 2022-12 | 12 |
| 5 | 2002-01 to 2022-12 | 2022-12 | 2023-01 to 2023-12 | 12 |

The approach is expanding-window, rolling-origin and recursive. Fit a fresh model
for every fold. Generate all 12 validation months one at a time. Once a validation
forecast is generated, append that **forecast**, not the actual validation target,
before building the next target-lag or target-rolling feature row.

## Scaling and leakage rules

1. Fit every scaler, encoder, imputer or learned transformation on the current
   fold's training rows only.
2. Apply the fitted training transformation to validation rows; never refit or
   update it with validation data.
3. If the target is scaled, inverse-transform predictions before writing outputs
   or calculating metrics.
4. Do not shuffle time-series splits. Batch shuffling inside the already-defined
   training window is allowed only if sequence construction remains chronological.
5. Do not inspect later folds or 2024 values during tuning.
6. Fix and report random seeds for Python, NumPy and the deep-learning framework
   where applicable.
7. Use early stopping or documented regularisation based only on a chronological
   sub-split inside each training window. The 12-month evaluation period must not
   be used for early stopping.
8. Exogenous features already use lag 12. Do not replace them with actual values
   from the validation year.

## Required prediction output

Write:

`outputs/predictions/deep_learning_backtest_predictions.csv`

with exactly these columns in this order:

```text
model_name,fold,forecast_origin,prediction_month,actual,forecast,residual,runtime,status
```

- Dates must use `YYYY-MM`.
- `residual` must equal `actual - forecast`.
- `runtime` is fold training plus 12-month forecasting time in seconds and should
  be repeated for each row of that fold.
- `status` must be `success` for valid rows.
- The file must contain 60 rows: 12 chronological predictions for each of five
  folds, with no missing or duplicate months.

Validate this file with
`models.evaluate_models.validate_prediction_contract()`.

## Required metrics

Calculate RMSE, MAE and MASE through
`models.evaluate_models.evaluate_predictions()` so both model families use the
same formulas. MASE uses the current fold's training-only 12-month seasonal-naive
scale. Do not use MAPE because the target includes negative and near-zero values.

Write:

- `outputs/metrics/deep_learning_fold_metrics.csv`
- `outputs/metrics/deep_learning_summary_metrics.json`
- `outputs/metrics/deep_learning_hyperparameters.json`

The fold-metrics CSV must use the framework's `FOLD_METRIC_COLUMNS`. The summary
JSON is returned by `evaluate_predictions()`. The hyperparameter JSON must record
the architecture, sequence length, optimizer, learning rate, batch size, epoch
limit, early-stopping rule, regularisation, seeds, scaler and training sub-split.

## Required figures

- `outputs/figures/deep_learning/training_history.png`
- `outputs/figures/deep_learning/actual_vs_forecast.png`
- `outputs/figures/deep_learning/residuals_over_time.png`
- `outputs/figures/deep_learning/residual_acf.png`

Every figure must identify the metric or series, date period, units and source.
The team must be able to explain the architecture, training process, scaling and
validation design before model comparison proceeds.
