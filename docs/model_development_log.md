# Model development log

## Evaluation contract established first

All model claims use five expanding-window folds. Training begins in 2002-01; forecast origins run from 2018-12 through 2022-12; validation covers calendar years 2019-2023. Each fold produces a 12-month recursive forecast. RMSE, MAE and training-only seasonal MASE are calculated from the same 60 out-of-sample months per model.

This design prevents a random split from making nearby, highly persistent months appear independent. It also makes feature availability at a real December forecast origin explicit.

## Attempt 1: seasonal-naive benchmark

The first defensible benchmark predicted each month from its value 12 months earlier. It recorded aggregate RMSE 6.021, MAE 4.699 and MASE 1.153. Fold RMSE increased from approximately 2.46 in 2019-2020 to 7.40 in 2022 and 9.75 in 2023.

The attempt established that annual persistence is useful but inadequate during later inflation-regime changes. It remains the scaling basis for MASE and a lower-complexity reference.

## Attempt 2: compact SARIMA search

Mixed level stationarity tests and stationary first differences motivated integrated models. For each training fold, the code selected the lowest training-only AIC, with BIC as a tie-breaker, from five compact specifications:

- `(1,1,0) x (1,0,0,12)`
- `(0,1,1) x (1,0,0,12)`
- `(1,1,1) x (1,0,0,12)`
- `(2,1,0) x (1,0,0,12)`
- `(1,1,0) x (0,1,1,12)`

The modal result was `(1,1,1) x (1,0,0,12)` in folds 1-3; folds 4-5 selected `(1,1,0) x (1,0,0,12)`. All selected fits converged. The aggregate result was RMSE 4.368, MAE 3.113 and MASE 0.768.

The improvement over seasonal naive justified retaining SARIMA. Its weakness is temporal instability: fold RMSE was 1.050, 0.779, 5.101, 6.544 and 4.982. Pooled residual mean was 1.053 percentage points, and the lag-12 Ljung-Box p-value was below 0.001, so residual autocorrelation remains.

## Attempt 3: forecast-safe SARIMAX refinement

A refinement added lag-12 log BDI mean, Brent, South Africa food inflation and Namibia food inflation. The variables were standardised with training-fold statistics only. A pre-declared parsimony rule required at least a 2% aggregate RMSE improvement and wins in three of five folds.

SARIMAX recorded RMSE 4.537, MAE 3.213 and MASE 0.793. It was 3.87% worse by RMSE and won only one fold. The evidence did not justify extra complexity, so the selected classical model remained SARIMA. This rejection also prevents economic plausibility from being presented as forecasting proof.

## Initial LSTM skeleton: observed weaknesses

The teammate-owned `models/deep_learning_model.py` is an initial design sketch rather than a completed attempt with results. It proposes a small one-layer LSTM with 16 hidden units, explicit dropout, Adam optimisation, mean-squared error and early stopping. Those choices show appropriate small-sample intent.

The current skeleton has not been formally handed over or run because it does not satisfy the shared interface:

- it references `food_inflation_pct` instead of the authoritative target name;
- it is univariate and does not use the approved feature module;
- it uses one 80/20 split rather than the five common folds;
- it predicts one step rather than producing audited recursive 12-month fold forecasts;
- it does not define training-only scaling;
- it does not set or record Python, NumPy or Torch seeds;
- it does not isolate a chronological early-stopping sub-split inside each fold;
- it does not write the common prediction, metrics, hyperparameter or figure outputs.

These are audit findings about a placeholder, not LSTM performance results.

## Required LSTM refinement and result gate

The formal handoff must use `build_features()`, reproduce `evaluation_folds.csv`, fit preprocessing only on the current fold's training rows, generate recursive predictions without inserting validation actuals, and record fixed seeds. Early stopping must use only a chronological subsection of training data. The required files and schemas are specified in `outputs/metrics/deep_learning_result_contract.md`.

No LSTM RMSE, MAE, MASE, residual diagnostic, hyperparameter choice or winner claim exists yet. After valid outputs arrive, the audit will compare identical months, metric definitions, fold stability, residual autocorrelation, volatile-period performance and computational complexity. No ensemble is planned.

## Remaining limitations

The monthly sample is small for deep learning. Five annual folds provide only five independent horizon-level comparisons. Structural shifts after 2020 dominate errors, lag-12 exogenous inputs may miss shorter transmission, and pooled residual diagnostics combine forecast origins. These limitations must remain in the final comparison regardless of which model wins.
