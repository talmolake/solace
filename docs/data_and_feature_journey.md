# Data and feature journey

## Starting point and provenance

The repository begins with `data/monthly_master_descriptive.csv`, a separately audited monthly merge. It does not include or rebuild the five raw source files. Direct repository checks cover the merged table's grain, sequence, missingness, ranges and deterministic relationships; upstream daily aggregation, reshaping and joins remain inherited evidence.

The table has 288 unique monthly rows, 33 columns and complete coverage from 2000-01 to 2023-12. The first 12 values of each year-over-year food-inflation series are structurally absent. No other target gap is silently interpolated. The Botswana target matches the 12-month percentage change in Botswana food CPI to rounding precision, establishing that same-month food CPI is target leakage.

The frozen dataset's canonical-text SHA-256 is `b10f5a9adce667bd4836cae3a28f890af2ba24eb50dc782394fe9a321354e150`. Line endings are normalised to LF before hashing so Windows and POSIX checkouts agree. A change to this hash requires a documented, verified defect review rather than routine feature experimentation.

## Supplied variable groups

The table contains Botswana CPI and policy fields, regional price indicators for South Africa, Namibia, Zimbabwe and Kenya, Brent crude prices, and 15 monthly BDI summaries. The BDI summaries represent level, direction, dispersion, trend and extreme behaviour, but the raw daily observations are not available for re-aggregation here.

The policy-rate series has only eight unique values and a 221-month constant run at 12.0. Its provenance remains unresolved, so it is excluded. Zimbabwe food inflation reaches 980.41%, creating a distinct regime and scaling risk. These findings are documented rather than repaired speculatively.

## EDA evidence

The executed notebook contains 16 code cells and generates only the retained figures listed in `docs/figure_manifest.md`. Important observations include:

- target Spearman persistence of 0.973, 0.877, 0.764 and 0.474 at lags 1, 3, 6 and 12;
- mixed level stationarity evidence (ADF p=0.220; KPSS p=0.078) and stationary first differences;
- strong duplication among BDI level variables, including mean-median correlation of 0.9992;
- exact BDI identities for range and within-month return;
- stronger short-lag regional relationships that cannot be used throughout a 12-month forecast without forecasting those predictors separately;
- weak or unstable safe-lag evidence for BDI return, trend and volatility fields.

Correlations are descriptive screening evidence. Inclusion follows economic rationale, data quality, availability, lag evidence, redundancy, leakage risk and chronological validation.

## Forecast-safe transformation path

`analysis.feature_engineering.build_features()` is the reusable transformation boundary. It reads the frozen table, validates its input schema, engineers features and returns aligned dates, `X`, `y`, ordered feature names and explicitly removed rows. The notebook does not serve as the runtime model transformation layer.

The interface contains 264 rows and these 11 ordered features:

1. `target_lag_1`
2. `target_lag_3`
3. `target_lag_6`
4. `target_lag_12`
5. `target_rolling_mean_3_prior`
6. `target_rolling_mean_12_prior`
7. `target_rolling_std_12_prior`
8. `bdi_mean_log_lag12`
9. `brent_usd_per_barrel_lag12`
10. `zaf_food_inflation_lag12`
11. `nam_food_inflation_lag12`

Every rolling statistic shifts the target first. During recursive forecasting, predictions rather than unseen actual targets update the target history. Every exogenous candidate uses lag 12, so January-December 2024 can use January-December 2023 inputs already known at the 2023-12 origin.

BDI mean uses `log1p` before lagging to reduce scale. No fitted scaler is applied in the feature module. The classical SARIMAX experiment fits exogenous standardisation separately inside each training fold.

## Rejections and refinement

Same-month target and Botswana food CPI are removed as direct leakage. General CPI is excluded because same-month release timing is unresolved and its level trends strongly. Policy rate is excluded for provenance and reverse-causality concerns. Kenya and Zimbabwe regional variables are not retained initially. Deterministic, redundant, sparse or weak BDI summaries are removed instead of passing all 15 fields to a small-data model.

The forecast-safe exogenous features remained candidates long enough to be tested. SARIMAX recorded RMSE 4.537 against SARIMA's 4.368 and won only one of five folds, so the selected classical model is univariate. Feature construction and final model selection are therefore separate decisions.

## Human-capital data boundary

The approved HCP indicators enter through the separate source-documented `data/hcp/` dataset. They do not alter the frozen forecasting table and are not model features. CPI, food CPI and food inflation are never relabelled as human-capital outcomes.

The primary HCP table contains seven irregular Statistics Botswana survey rounds for youth unemployment (ages 15-35) and LFPR (ages 15+); missing quarters are not interpolated. Supporting 15+, 18+, NEET, EPR and derived 18+ LFPR evidence is descriptive only. `models/hcp_linkage.py` aligns each retained round to exact three-month current- and prior-quarter food-inflation means and consumes the locked 2024 forecast only after its historical coefficients are frozen.
