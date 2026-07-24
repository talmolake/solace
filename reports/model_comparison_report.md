# Final Model Comparison

**Team Solace - Botswana monthly food-price inflation prototype**

> The predefined seed-2026 compact LSTM was selected as the final forecasting model under the declared aggregate RMSE criterion. The paired evidence does not establish statistical superiority over SARIMA.

## Decision

Both approved implementations were frozen before comparison. The compact LSTM is selected because it has 3.35% lower aggregate RMSE, wins all three metrics in three of five folds, wins the latest 2023 fold, and performs better in the descriptive high-inflation and volatile subsets. The choice is qualified: SARIMA has slightly lower aggregate MAE and MASE, slightly better combined 2022-2023 performance, far lower complexity and runtime, and the monthly absolute-error wins split exactly 30-30.

| Model | RMSE | MAE | MASE | Residual mean | Max abs. error | Runtime | Parameters |
|---|---:|---:|---:|---:|---:|---:|---:|
| SARIMA | 4.368 | 3.113 | 0.768 | 1.053 | 11.338 | 7.9 s | 3-4 |
| LSTM seed 2026 | 4.221 | 3.141 | 0.774 | 0.572 | 11.095 | 153.7 s | 1,873 |

![Aggregate RMSE, MAE and MASE](../outputs/figures/comparison/model_metric_comparison.png)

## Comparability gate

The comparison passed every required gate: the same `bwa_food_inflation` target, five expanding-window outer folds, 12-month recursive horizons, 60 prediction keys, actual values and shared metric implementations. The prediction period is 2019-01 through 2023-12, both sources end in 2023-12, and neither result uses actual 2024 information. SARIMA is univariate; LSTM predictor construction is recursive and uses only lag-12 exogenous values known at each origin. Frozen source and prediction hashes are recorded in `model_selection_decision.json`.

## Model architecture and training

The SARIMA candidates use a non-seasonal integrated order with `d=1`, a 12-month seasonal cycle, compact autoregressive and moving-average terms, and recursive 12-month forecasts. Candidate selection uses training-only AIC inside each outer fold; validation targets do not influence specification choice. A separate forecast-safe SARIMAX challenge did not pass the declared parsimony rule.

ADF and KPSS testing produced mixed evidence for stationarity in the inflation level, while both supported stationarity after first differencing. This justified the integrated order d=1 in the SARIMA candidates.

The compact LSTM consumes 12 monthly feature rows, passes them through one recurrent layer and post-recurrent dropout, and maps the final hidden state to one scaled target through a linear output layer. Feature and target scalers are fitted on inner-training rows only. Adam optimisation uses mean-squared-error loss, mini-batches, gradient clipping, a 12-month recursive inner-validation tail for early stopping, and restoration of the best weights before each outer test.

| LSTM setting | Value | LSTM setting | Value |
|---|---:|---|---:|
| Sequence length | 12 | LSTM layers | 1 |
| Hidden units | 16 | Dropout | 0.2 |
| Optimiser | Adam | Learning rate | 0.001 |
| Weight decay | 0.0001 | Batch size | 16 |
| Maximum epochs | 300 | Early-stopping patience | 20 |
| Predefined seed | 2026 |  |  |

<!-- PAGEBREAK -->

## Fold-level and recent performance

| Fold | Year | SARIMA RMSE | LSTM RMSE | RMSE winner | SARIMA MAE | LSTM MAE | MAE winner |
|---:|---:|---:|---:|---|---:|---:|---|
| 1 | 2019 | 1.050 | 1.838 | SARIMA | 0.813 | 1.811 | SARIMA |
| 2 | 2020 | 0.779 | 0.471 | LSTM | 0.628 | 0.355 | LSTM |
| 3 | 2021 | 5.101 | 4.158 | LSTM | 4.401 | 3.461 | LSTM |
| 4 | 2022 | 6.544 | 6.773 | SARIMA | 5.180 | 5.771 | SARIMA |
| 5 | 2023 | 4.982 | 4.724 | LSTM | 4.545 | 4.308 | LSTM |

All three metrics have the same fold winner. SARIMA wins 2019 and 2022; LSTM wins 2020, 2021 and 2023. The combined 2022-2023 window is a near tie: SARIMA RMSE 5.816 versus LSTM 5.839, so the 2023 LSTM win is not a uniformly stronger recent record.

![Fold performance comparison](../outputs/figures/comparison/fold_performance_comparison.png)

## Shock-period evidence and fold concentration

| Slice | Months | SARIMA RMSE | LSTM RMSE | SARIMA MAE | LSTM MAE | RMSE winner |
|---|---:|---:|---:|---:|---:|---|
| High inflation: actual >= 9.882 | 15 | 7.190 | 6.816 | 6.396 | 6.014 | LSTM |
| Volatile: monthly change >= 1.270 | 15 | 5.468 | 5.272 | 4.935 | 4.734 | LSTM |
| Recent: 2022-2023 | 24 | 5.816 | 5.839 | 4.863 | 5.039 | SARIMA |

The 2022-2023 folds contribute 70.9% of SARIMA and 76.6% of LSTM squared error. LSTM's net +75.5 advantage depends on +104.8 in 2021, partly offset by SARIMA wins in 2019 and 2022; the lead is directional, not broad dominance.

<!-- PAGEBREAK -->

## Paired error and statistical evidence

Each model has lower absolute error in exactly 30 of the 60 common months; there are no ties. Positive differences below mean SARIMA has the larger absolute error and LSTM wins that month. The distribution alternates through time, with a few large improvements and losses rather than one model consistently winning every regime.

![Monthly paired absolute-error difference](../outputs/figures/comparison/error_difference_over_time.png)

### Supporting tests

| Test | Dependence treatment | Result | Two-sided p-value | Interpretation |
|---|---|---:|---:|---|
| DM-style squared-error test | Newey-West/Bartlett HAC lag 11 plus 12-step small-sample correction | t = 0.633 | 0.529 | Not decisive |
| Moving-block bootstrap | 12-month blocks, 20,000 replications, seed 2029 | 95% CI [-1.614, 4.858] | 0.387 | Interval includes zero |

The loss difference is SARIMA squared error minus LSTM squared error, so its positive mean of 1.258 favors LSTM. Both tests nevertheless include no difference as a plausible outcome. With 60 months and five forecast origins, these tests are supporting evidence only; the decision is not a claim that LSTM is statistically superior.

### Largest misses

| Month | Actual | SARIMA forecast | LSTM forecast | SARIMA abs. error | LSTM abs. error | Lower error |
|---|---:|---:|---:|---:|---:|---|
| 2022-12 | 16.909 | 5.571 | 5.814 | 11.338 | 11.095 | LSTM |
| 2022-10 | 15.793 | 5.780 | 5.887 | 10.013 | 9.906 | LSTM |
| 2022-11 | 15.663 | 5.819 | 5.838 | 9.844 | 9.825 | LSTM |
| 2021-05 | 12.556 | 3.026 | 4.015 | 9.530 | 8.541 | LSTM |
| 2022-09 | 14.818 | 6.008 | 5.878 | 8.810 | 8.940 | SARIMA |

Both models materially under-predict the 2022 inflation surge. The selected LSTM reduces several shock-period misses but does not solve the regime-change problem.

<!-- PAGEBREAK -->

## Forecast paths, residuals and stability

![Actual values and both model predictions](../outputs/figures/comparison/actual_vs_predictions.png)

| Diagnostic | SARIMA | LSTM seed 2026 | Interpretation |
|---|---:|---:|---|
| Residual mean | 1.053 | 0.572 | Both under-predict on average; LSTM bias is smaller |
| Residual standard deviation | 4.274 | 4.217 | Similar dispersion |
| Maximum absolute error | 11.338 | 11.095 | Both have a roughly 11-point maximum miss |
| Ljung-Box lag-12 statistic | 109.734 | 124.380 | Strong remaining serial structure |
| Ljung-Box lag-12 p-value | 6.76e-18 | 8.25e-21 | Reject residual independence for both |

Residual autocorrelation is not hidden: both p-values are extremely small, and the LSTM statistic is larger. Pooled residuals combine five forecast origins, but they still show that neither model captures all temporal structure.

### LSTM seed sensitivity

| Seed | Role | RMSE | MAE | MASE |
|---:|---|---:|---:|---:|
| 2026 | Predefined primary result | 4.221 | 3.141 | 0.774 |
| 2027 | Sensitivity only | 3.663 | 2.881 | 0.708 |
| 2028 | Sensitivity only | 4.258 | 3.292 | 0.807 |

Three-seed RMSE mean is 4.047, standard deviation 0.272 and range 0.595. Seed 2027 is not substituted for the primary result. All three seed RMSEs are below SARIMA, but three seeds remain limited sensitivity evidence.

### SARIMA specification stability

Training-only AIC selects `(1,1,1) x (1,0,0,12)` in three folds and `(1,1,0) x (1,0,0,12)` in two; all fits converge. Changing specifications and severe late errors show that deterministic estimation does not imply regime stability.

<!-- PAGEBREAK -->

## Preserved development journey

| Model | Initial approach | Problem discovered | Refinement made | Effect | Remaining limitation |
|---|---|---|---|---|---|
| SARIMA | Seasonal-naive benchmark followed by five compact SARIMA candidates | Annual persistence alone failed in shocks; forecast-safe SARIMAX did not pass the parsimony rule | Training-only AIC selection, first differencing and a separate safe-exogenous test | SARIMA beat seasonal naive and SARIMAX with RMSE 4.368 | Late-fold instability and residual autocorrelation remain |
| LSTM | Notebook using an independent raw merge, machine path and one reused holdout | Validation, scaling, feature, best-weight and result-contract issues prevented like-for-like evidence | Shared frozen data/features/folds, inner validation, training-only scaling, restored best weights and fixed seeds | Primary seed RMSE improved to 4.221 on the common 60 months | Small sample, seed sensitivity, late-regime misses and residual autocorrelation remain |

## Selection rule and conclusion

Aggregate RMSE is primary because large misses matter for this forecast. LSTM seed 2026 leads that metric by 3.35%, wins three annual folds including 2023, and has corroborating high-inflation, volatility, bias and maximum-error advantages. These points support the predefined final selection under the declared criterion.

The counterevidence remains material: SARIMA is slightly better on aggregate MAE and MASE, slightly better over 2022-2023 combined, approximately 20 times faster, and vastly simpler. The LSTM RMSE gain depends heavily on 2021; monthly wins are tied; both models fail residual independence; and the paired tests are inconclusive. The final selection is therefore qualified and should not be described as statistical superiority.

Data-snooping protection is preserved: aggregate RMSE and seed 2026 were predefined; seeds 2027 and 2028 and the descriptive shock slices are sensitivity evidence only. They were not used to substitute the primary result, retune either model or search for a more favourable selection rule.

## Remaining limitations

- Only 60 paired months and five annual origins support the decision.
- Shock and high-inflation slices are descriptive post-hoc evidence, not tuning criteria.
- Both models under-predict the 2022 surge and weaken materially after 2020.
- The LSTM has 1,873 trainable parameters versus 3-4 estimated SARIMA coefficients.
- Three seeds provide limited sensitivity evidence rather than a full uncertainty analysis.
- The approved 2024 forecast remains conditional on historical relationships continuing and does not quantify full predictive uncertainty.

## Reproducible evidence

The comparison is generated by `models/compare_models.py` from `classical_backtest_predictions.csv` and `deep_learning_backtest_predictions.csv`. The final seed-2026 fit and audited forecast are recorded in `final_2024_forecast_metadata.json` and `final_2024_forecast_audit.csv`. Review `model_comparison.csv`, `model_fold_comparison.csv`, `paired_error_analysis.csv` and `model_selection_decision.json` for exact values, hashes, thresholds, test configuration and limitations. The five-page PDF is generated with `python reports/generate_reports.py --report model-comparison`.
