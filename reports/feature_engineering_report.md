# Feature Engineering Report

**Team Solace - Botswana monthly food-price inflation prototype**

> **Review status:** Draft generated from repository evidence. Team review, correction and approval are required before submission.

## Executive summary

- The forecasting target is `bwa_food_inflation`, Botswana's year-over-year food-CPI inflation in percentage points.
- The authoritative merged table contains 288 complete calendar months from 2000-01 to 2023-12 and 33 columns. The target has 276 observations because year-over-year inflation cannot be calculated during the first 12 months.
- Strong target persistence supports lags 1, 3, 6 and 12. Rolling statistics are shifted first, so they use only previous target observations or earlier recursive forecasts.
- The supplied 15 BDI fields are deliberately reduced. Several level fields correlate above 0.98; `bdi_range` and `bdi_month_return` are deterministic from other BDI columns.
- All retained exogenous candidates use lag 12. This lets every January-December forecast use data known at the December forecast origin and avoids actual 2024 predictors.
- Same-month Botswana food CPI, policy rate, Zimbabwe inflation and weak or redundant BDI fields are excluded. In downstream validation, forecast-safe exogenous inputs did not improve SARIMA.

## Objective, target and data

The prototype forecasts monthly Botswana food-price inflation for January-December 2024. It begins from `data/monthly_master_descriptive.csv`; it does not rebuild the five-source cleaning and merge pipeline. The final table's grain, dates, completeness, missingness and deterministic relationships were verified directly. Claims about raw-source frequency conversion and reshaping are inherited from the separately audited preparation process because the raw files are intentionally absent.

The target equals the 12-month percentage change in `bwa_food_cpi` within less than 0.000005 percentage points of rounding error. This verifies its definition and also establishes that same-month food CPI is direct leakage.

![Botswana food inflation history](../outputs/figures/eda/target_history.png)

<!-- PAGEBREAK -->

## Merge strategy and supplied variables

All supplied sources were aligned upstream to a `year_month` key. From the final table, the repository verifies one row per month, no missing calendar months, no duplicate keys and no duplicate rows. It cannot independently reproduce raw-source joins.

| Evidence item | Observed result | Status | Evidence basis |
|---|---|---|---|
| Monthly grain | 288 unique months, 2000-01 to 2023-12 | Pass | Directly verified |
| Structural gaps | Five food-inflation columns missing only in 2000-01 to 2000-12 | Pass | Directly verified |
| BDI frequency | 15 monthly BDI aggregates are present | Inherited | Daily rows absent |
| Price reshaping | Botswana, Kenya, Namibia, South Africa and Zimbabwe have separate fields | Inherited | Long-form inputs absent |
| Policy rate | Eight values; 12.0 for 221 consecutive months | Review | Provenance unresolved |

## Daily-to-monthly BDI representation

The separately prepared table supplies BDI observation count, mean, median, first, last, minimum, maximum, range, close standard deviation, within-month return, daily-return standard deviation, trend slope, positive and negative return-day counts, and anomaly count. These fields were initially useful because shipping conditions can be represented by level, direction, volatility, trend and extremes. The repository does not claim to have recomputed these aggregates from daily rows.

Redundancy screening found:

| Finding | Evidence | Decision |
|---|---|---|
| Level duplication | Mean-median correlation 0.9992; several level pairs above 0.98 | Retain one level candidate |
| Range identity | `bdi_range = bdi_max - bdi_min` exactly | Exclude range with extrema |
| Return identity | `bdi_month_return = bdi_last / bdi_first - 1` | Do not retain return plus both endpoints |
| Dispersion duplication | Range-close standard deviation correlation 0.9823 | Exclude redundant dispersion fields |
| Weak direction evidence | Safe-lag return and trend associations below 0.09 | Exclude initially |

## Statistical screening, not causal selection

Target persistence is strong: Spearman correlations are 0.973, 0.877, 0.764 and 0.474 at lags 1, 3, 6 and 12. The level stationarity tests are mixed (ADF p=0.220; KPSS p=0.078), while the first difference is stationary under both tests (ADF p<0.001; KPSS p=0.100). These findings support differencing in the classical model but do not imply a causal mechanism.

South Africa and Namibia have stronger short-lag associations than other regional series, but those short lags are unavailable throughout a 12-month forecast unless the regional variables are forecast separately. Availability therefore overrides full-sample correlation: only lag-12 versions enter the shared candidate interface.

<!-- PAGEBREAK -->

## Final forecast-safe feature interface

The runtime function `analysis.feature_engineering.build_features()` returns 264 aligned rows and 11 candidate features. It explicitly records 24 removed months: the target's 12-month structural gap plus the history required by the longest target lag and rolling window. No structural target value is interpolated.

| Feature group | Engineered features | Rationale | Availability |
|---|---|---|---|
| Target persistence | Lags 1, 3 and 6 | Capture strong domestic persistence | Recursive history |
| Annual target memory | Lag 12 | Capture seasonal and annual persistence | Recursive history |
| Recent level | Prior 3-month and 12-month rolling means | Summarise the current inflation regime | Past targets only |
| Volatility | Prior 12-month rolling standard deviation | Represent changing uncertainty | Past targets only |
| Shipping level | `log1p(bdi_mean)` at lag 12 | Compact BDI level with reduced scale | Known at origin |
| Fuel cost | Brent USD per barrel at lag 12 | Test delayed transport-cost channel | Known at origin |
| Regional prices | South Africa and Namibia food inflation at lag 12 | Test delayed regional co-movement | Known at origin |

### Lag choices and rolling calculations

Every target rolling statistic first shifts the target by one month. During validation and forecasting, each new target forecast is appended before the next feature row is built; actual validation targets are never inserted. The lag-12 exogenous design is horizon-aware: for prediction month `t`, the feature uses month `t-12`. Thus January-December 2024 use January-December 2023 source values, all observed by the 2023-12 forecast origin.

### Transformations and scaling

BDI mean is transformed with `log1p` before lagging to reduce its extreme scale. Other retained exogenous candidates remain in interpretable units. No scaler is fitted in feature engineering. The tested SARIMAX specification standardised exogenous variables separately inside each training fold and applied those training parameters to validation rows.

### Downstream evidence

The feature interface preserves economically plausible exogenous candidates for fair testing, not guaranteed inclusion. Five expanding-window folds showed SARIMAX RMSE 4.537 versus univariate SARIMA RMSE 4.368. SARIMAX improved only one fold and was rejected under the pre-declared parsimony rule. The selected classical model therefore uses target history rather than exogenous predictors.

![Lagged feature associations](../outputs/figures/eda/lag_relationships.png)

<!-- PAGEBREAK -->

## Exclusions and leakage prevention

| Excluded field or group | Reason |
|---|---|
| Same-month target | Direct outcome leakage |
| Botswana food CPI | Directly constructs the target |
| Botswana general CPI | Contemporaneous release timing unresolved; trending level |
| Policy rate | Unresolved 221-month constant run and reverse-causality risk |
| Kenya food inflation | Weaker safe-lag evidence than selected regional candidates |
| Zimbabwe price variables | Food inflation reaches 980.41%; regime and scaling risk |
| Remaining BDI fields | Deterministic, highly correlated, sparse or weak lag evidence |
| Calendar encoding | Potentially redundant with target lag 12; not needed initially |

The leakage audit confirms positive target lags, past-only rolling windows, lag-12 exogenous values, no centred windows, no fitted full-sample preprocessing, no random split and no actual 2024 predictor data. Chronological splitting belongs to the shared evaluation module.

## Limitations

- Raw daily BDI rows and long-form country price files are intentionally absent, so upstream aggregation and merge mechanics cannot be re-executed here.
- Full-sample and split-period correlations are descriptive. They do not establish causality and were not used alone for inclusion.
- Lag 12 guarantees availability but may miss shorter economic transmission delays.
- Only 264 complete modelling rows remain, so feature count is deliberately small.
- The policy-rate history requires source-owner confirmation before future use.
- Strong residual autocorrelation remains in the selected SARIMA, indicating unmodelled dynamics and structural shifts.

## Evidence files

| Evidence area | Repository file |
|---|---|
| Merge validation | `outputs/metrics/merge_validation_summary.csv` |
| Candidate screening | `outputs/metrics/feature_candidate_evidence.csv` |
| Redundancy | `outputs/metrics/feature_redundancy.csv` |
| Stationarity and lags | `outputs/metrics/stationarity_results.csv`; `lag_relationships.csv` |
| Final feature interface | `outputs/metrics/final_feature_decisions.csv`; `feature_dictionary.csv` |
| Leakage controls | `outputs/metrics/leakage_audit.csv` |
| Classical evidence | `outputs/metrics/classical_candidate_comparison.csv` |

**Team review required:** confirm upstream source descriptions, Botswana-specific economic wording and the policy-rate provenance note before submission.
