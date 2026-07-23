# Model Comparison Report

**Team Solace - Botswana monthly food-price inflation prototype**

> **Review status:** Pre-handoff draft generated from repository evidence. Deep-learning results, the final comparison and the conclusion require teammate handoff and team approval.

## Scope and data

This report compares forecasting approaches for Botswana's monthly year-over-year food-CPI inflation (`bwa_food_inflation`). The authoritative merged dataset covers January 2000 through December 2023 at one row per month. The target is structurally unavailable for the first 12 months because it is calculated as the 12-month percentage change in Botswana food CPI.

The shared feature interface starts in January 2002 after accounting for the target's structural gap and the longest lag or rolling window. It returns 264 complete rows with 11 forecast-safe candidates: target lags 1, 3, 6 and 12; prior 3- and 12-month means; prior 12-month standard deviation; and lag-12 BDI mean, Brent price, South Africa food inflation and Namibia food inflation. Rolling statistics are shifted before calculation. At each forecast origin, target features are updated recursively and exogenous values come from 12 months earlier, so actual future predictors are not used.

The selected classical model is univariate. Forecast-safe exogenous candidates were retained in the shared interface so that both modelling approaches can test them under identical availability rules, but their presence does not imply that they improve forecasts.

## Shared validation and metrics

All models must use five expanding-window folds, each with a 12-month recursive forecast horizon and the following origins:

| Fold | Training period | Forecast origin | Validation period |
|---:|---|---|---|
| 1 | 2002-01 to 2018-12 | 2018-12 | 2019-01 to 2019-12 |
| 2 | 2002-01 to 2019-12 | 2019-12 | 2020-01 to 2020-12 |
| 3 | 2002-01 to 2020-12 | 2020-12 | 2021-01 to 2021-12 |
| 4 | 2002-01 to 2021-12 | 2021-12 | 2022-01 to 2022-12 |
| 5 | 2002-01 to 2022-12 | 2022-12 | 2023-01 to 2023-12 |

The shared metrics are root mean squared error (RMSE), mean absolute error (MAE) and mean absolute scaled error (MASE). Each fold's MASE denominator is calculated only from that fold's training target using a 12-month seasonal-naive scale. MAPE is excluded because Botswana food inflation contains negative and near-zero values. Aggregate RMSE and MAE use all 60 out-of-sample predictions; aggregate MASE is the unweighted mean of the five equal-sized fold values.

Every submitted model must return the common prediction fields `model_name`, `fold`, `forecast_origin`, `prediction_month`, `actual`, `forecast`, `residual`, `runtime` and `status`.

## Seasonal-naive benchmark

The benchmark predicts each month from the value 12 months earlier. Across all folds it recorded RMSE 6.021, MAE 4.699 and MASE 1.153. Performance weakened substantially during the later validation years: fold RMSE rose from 2.455 in 2019 and 2.471 in 2020 to 7.401 in 2022 and 9.745 in 2023. This is consistent with a seasonal benchmark struggling when the inflation regime shifts.

## Classical model

### Architecture and hyperparameters

The classical approach is a seasonal autoregressive integrated moving-average model with annual seasonality (SARIMA). Each fold chooses the lowest training-only AIC, with BIC as a tie-breaker, from five pre-specified compact candidates:

- `(1,1,0) x (1,0,0,12)`
- `(0,1,1) x (1,0,0,12)`
- `(1,1,1) x (1,0,0,12)`
- `(2,1,0) x (1,0,0,12)`
- `(1,1,0) x (0,1,1,12)`

All candidates use a first difference; the final candidate also tests seasonal differencing. Fits use no deterministic trend, a maximum of 200 iterations, and disabled stationarity and invertibility enforcement so that the compact training-only search can be compared consistently. The modal selected specification was `(1,1,1) x (1,0,0,12)`, selected in folds 1-3. Folds 4-5 selected `(1,1,0) x (1,0,0,12)`. All selected fits converged.

The level stationarity evidence is mixed (ADF p=0.220; KPSS p=0.078), while the first difference is stationary under both tests (ADF p<0.001; KPSS p=0.100). This supports the use of first differencing but does not prove that one fixed specification is stable across economic regimes.

### Training procedure and exogenous evidence

At each origin, model selection and fitting use only the expanding training window, followed by a 12-step forecast. No validation observation is used for AIC selection or refitting. An additional SARIMAX candidate used the four forecast-safe lag-12 exogenous features. Those variables were standardised with training-fold means and standard deviations only.

The exogenous candidate was subject to a pre-declared parsimony rule: it had to improve aggregate RMSE by at least 2% and win at least three of five folds. It recorded RMSE 4.537 versus 4.368 for SARIMA, a 3.87% deterioration, and won only one fold. The exogenous specification was therefore rejected rather than treated as evidence that global or regional indicators necessarily improve this forecast.

### Validation results

The selected SARIMA recorded aggregate RMSE 4.368, MAE 3.113 and MASE 0.768, outperforming the seasonal-naive benchmark on all three measures. Fold RMSE was 1.050, 0.779, 5.101, 6.544 and 4.982 from 2019 through 2023. The large deterioration after 2020 shows that the aggregate result is not uniformly stable across time.

| Model | RMSE | MAE | MASE | Status |
|---|---:|---:|---:|---|
| Seasonal naive | 6.021 | 4.699 | 1.153 | Completed benchmark |
| Selected SARIMA | 4.368 | 3.113 | 0.768 | Completed classical candidate |
| Deep learning | Pending teammate handoff | Pending teammate handoff | Pending teammate handoff | No valid outputs received |

### Residual diagnostics

Across the 60 out-of-sample forecasts, SARIMA residuals have mean 1.053 percentage points and standard deviation 4.274 percentage points. The pooled Ljung-Box statistic at lag 12 is 109.734 with p<0.001, so residual autocorrelation remains. The residual plots also need to be interpreted with care because they combine forecasts made from five different origins. These diagnostics prevent a claim that the classical model fully captures the time-series structure.

## Deep-learning sections pending teammate handoff

- **Final DL architecture:** Pending teammate handoff; architecture claims will be added only after the supplied implementation is audited.
- **DL hyperparameters:** Pending teammate handoff; no values are recorded in this draft.
- **DL training results:** Pending teammate handoff; no metrics or performance claims are recorded.
- **DL residual diagnostics:** Pending teammate handoff; no diagnostic results or figures are available.
- **Final winner:** Pending identical-fold comparison after valid deep-learning outputs exist.
- **Final conclusion:** Pending the evidence-based winner decision and team review.

The handoff must demonstrate fixed seeds where applicable, training-only scaling, the same chronological folds and horizon, regularisation or early stopping, and the required prediction/output contract. The repository will audit compatibility before changing any teammate-owned implementation.

## Current interpretation and limitations

At this stage SARIMA is the selected **classical** candidate; it is not the final project winner. Its lower error than seasonal naive demonstrates useful predictive structure, but fold instability and residual autocorrelation remain material weaknesses. No classical-versus-deep-learning conclusion is possible yet.

- Only five non-overlapping annual validation folds are available for a full 12-month horizon.
- The 264-row modelling interface is small for a deep-learning model and places a premium on regularisation and honest validation.
- Structural shifts after 2020 materially worsen both baseline and SARIMA errors.
- Lag-12 exogenous values are forecast-safe but may miss shorter economic transmission delays.
- Statistical associations do not establish causal transmission into Botswana food prices.
- Combined residual diagnostics pool multiple forecast origins.
- Runtime and complexity comparisons remain incomplete until deep-learning outputs are supplied.

## Evidence files

The completed sections use `outputs/metrics/evaluation_folds.csv`, `seasonal_naive_fold_metrics.csv`, `classical_fold_metrics.csv`, `classical_candidate_comparison.csv`, `classical_summary_metrics.json`, `classical_hyperparameters.json`, `stationarity_results.csv`, and `outputs/predictions/classical_backtest_predictions.csv`. Classical figures are stored in `outputs/figures/classical/`.

**Team review required:** verify the methodology wording, audit the teammate's deep-learning implementation, and approve the final comparison and conclusion before submission.
