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

## Initial LSTM experiment: preserved evidence

The supplied `featuresV2code.ipynb` is preserved byte-for-byte at `analysis/experiments/featuresV2code.ipynb` with raw SHA-256 `95a43db2323809611dab113d3268aca34cc7b84dfbfc6e9bb94421c8f5b5f99f`. It is evidence of the first modelling attempt, not the runtime model. Its saved outputs report LSTM RMSE 6.576 and MAE 5.412 after stopping at 26 epochs on a 2022-2023 holdout. Those values are not comparable with the shared five-fold results because that same holdout drove early stopping and final scoring. The notebook's 2024 cell trained gradient boosting; its values are not treated as LSTM evidence and were not integrated.

The following are limitations discovered during review, not teammate errors.

| Review area | Initial approach | Observed limitation | Why it mattered | Refinement made | Result after refinement | Remaining limitation |
|---|---|---|---|---|---|---|
| Data preparation | Read and merged the five raw CSVs inside the notebook. | It independently recreated data preparation instead of consuming the frozen merged dataset. | Model evidence could drift from the separately audited authoritative table. | Load `data/monthly_master_descriptive.csv` through `load_merged_data()` and `build_features()`. | The LSTM now starts from the same hashed 288 x 33 source and 264 x 11 feature interface as the classical family. | The upstream five-source merge remains outside this repository's reproduction boundary. |
| Paths | Set `DATA_DIR` to `E:\literature review`. | The absolute machine-specific path could not run elsewhere. | Reviewers could not reproduce the experiment from the repository root. | Resolve all runtime paths from `models/deep_learning_model.py`; preserve the original path only inside immutable experiment evidence. | The authoritative command is repository-relative. | The preserved notebook is intentionally not a runnable pipeline step. |
| Outer validation | Used one 24-month 2022-2023 holdout. | Validation months differed from the five annual classical folds. | Scores were not like-for-like and hid forecast-origin variation. | Reuse the exact five 12-month expanding-window folds from `models/evaluate_models.py`. | The result contract contains the same 60 prediction months and nine columns as the classical output. | Five annual horizons still provide only five horizon-level comparisons. |
| Early stopping | Monitored the 2022-2023 holdout used for the reported score. | The same observations selected the epoch and evaluated final performance. | This made the reported holdout score optimistic as an estimate of untouched performance. | Reserve the last 12 months inside every outer training fold for recursive early stopping; keep the outer 12 months untouched. | Early stopping and final scoring now use disjoint periods in every fold. | The inner tail reduces the data available for gradient updates. |
| Best weights | Stored the best RMSE and prediction array, but not the model `state_dict`. | The final in-memory weights were not restored to the best epoch. | Later forecasts could come from a worse epoch than the reported validation predictions. | Deep-copy the best `state_dict`, hash it, restore it, and re-score it before outer forecasting. | Every fold record verifies exact restoration; a fixed-seed fold replay provides an additional check. | Weights are retained in memory rather than published as a deployment checkpoint because Phase 8 is evaluation-only. |
| Optimisation | Used Adam at learning rate 0.01 without gradient clipping; stopped after 26 epochs. | The high rate and short run showed training instability for this small series. | Unstable updates weaken repeatability and can dominate architecture conclusions. | Use Adam at 0.001, weight decay 0.0001, clipping at 1.0, a 300-epoch cap and patience 20. | Training histories, best epochs and three-seed stability are now recorded. | Three seeds are a lightweight stability check, not an exhaustive uncertainty study. |
| Feature interface | Used six level sequence columns: target, South Africa, food CPI, Brent, BDI and policy rate. | These choices did not match the approved features and included a policy-rate field with unresolved provenance. | Feature differences would confound the model-family comparison and could weaken forecast availability. | Use all 11 ordered forecast-safe features from `FEATURE_NAMES`. | Classical and LSTM models now share the same target-derived and lag-12 exogenous definitions. | Lag-12 exogenous availability intentionally caps recursive horizons at 12 months. |
| Metrics | Reported RMSE and MAE only. | Common training-scaled seasonal MASE was absent. | The result could not be compared with the benchmark and classical family under the approved metric contract. | Call the shared `evaluate_predictions()` implementation. | Fold and aggregate RMSE, MAE and MASE are written from the same formulas. | MASE still depends on each fold's seasonal-naive scale. |
| Result contract | Kept results in notebook outputs and wrote an unrelated spreadsheet/submission file. | It did not create the repository's predictions, metrics, hyperparameters or diagnostic figures. | Results could not be validated automatically or traced into later comparison work. | Write the four required machine-readable files and four decision-relevant figures, then verify shapes and values in tests. | Phase 8 artifacts now have formal paths, schemas and figure lineage. | No deployment checkpoint or service contract is part of this prototype phase. |
| 2024 forecast | The final forecast cell fitted a `GradientBoostingRegressor`. | The cell did not produce a 2024 LSTM forecast. | Calling it an LSTM forecast would misstate model provenance and bypass final selection. | Exclude the cell from authoritative evidence; make the Phase 8 module backtest-only. | No 2024 forecast or winner decision is produced by the LSTM command. | At the Phase 8 boundary, final selection and the winning 2024 forecast were intentionally deferred; both are now complete. |

## Authoritative compact LSTM refinement

The formal model uses a 12-row monthly sequence of all 11 shared features, one LSTM layer with 16 hidden units, dropout 0.2 after the recurrent output and a one-unit linear head: 1,873 trainable parameters. Twelve months preserve annual recurrent context while each row already carries target lags, past-only rolling summaries and lag-12 exogenous information.

For each outer fold, the last 12 training months form an internal recursive validation tail. Feature and target z-score scalers are fitted only on the earlier inner-training rows. Mini-batches may shuffle already-constructed training sequences, but every sequence remains chronological and stops before the inner-validation boundary. Validation and outer forecasts are recursive; actual future targets are never appended. Horizons longer than 12 months are rejected because their lag-12 exogenous inputs would not all be known at origin.

Adam uses learning rate 0.001, weight decay 0.0001, batch size 16 and gradient clipping at 1.0. Training allows at most 300 epochs with patience 20 and minimum RMSE improvement 0.0001. The primary seed is 2026; seeds 2027 and 2028 measure computational stability. CPU execution, deterministic Torch algorithms and one Torch thread support exact replay.

## Refined LSTM result

The primary seed produced the following untouched outer-fold results:

| Fold | Validation year | RMSE | MAE | MASE |
|---:|---:|---:|---:|---:|
| 1 | 2019 | 1.838 | 1.811 | 0.427 |
| 2 | 2020 | 0.471 | 0.355 | 0.086 |
| 3 | 2021 | 4.158 | 3.461 | 0.862 |
| 4 | 2022 | 6.773 | 5.771 | 1.449 |
| 5 | 2023 | 4.724 | 4.308 | 1.044 |

Across all 60 predictions, RMSE was 4.221, MAE 3.141 and mean fold MASE 0.774. Fold performance deteriorated sharply in the later inflation regimes, so the aggregate score does not imply uniform reliability. Primary-fold training took 153.7 seconds; seeds 2026, 2027 and 2028 recorded RMSE 4.221, 3.663 and 4.258, respectively. Their RMSE standard deviation was 0.272 and range 0.595. All three seeds plus the fixed-seed replay took 482.8 seconds on the tested CPU.

The replay reproduced all fold-1 forecasts exactly with maximum absolute difference 0.0. The pooled residual mean was 0.572 percentage points. Ljung-Box lag-12 p-value was `8.25e-21`, and the residual ACF shows strong early-lag persistence, so important temporal structure remains. At the Phase 8 boundary the implementation and evidence were approved for final model comparison, but no winner or 2024 forecast had yet been produced.

## Phase 9: frozen final comparison

Phase 9 did not refit, tune or ensemble either model. It first verified the hashes of both implementation modules and both prediction files, then confirmed the same target, five folds, 12-month horizons, prediction keys, actual values and shared metric implementation. Both inputs contain exactly the 60 months from 2019-01 through 2023-12, and neither the source nor prediction evidence extends beyond 2023-12.

| Fold | Year | SARIMA RMSE | LSTM RMSE | RMSE winner | SARIMA MAE | LSTM MAE | MAE winner |
|---:|---:|---:|---:|---|---:|---:|---|
| 1 | 2019 | 1.050 | 1.838 | SARIMA | 0.813 | 1.811 | SARIMA |
| 2 | 2020 | 0.779 | 0.471 | LSTM | 0.628 | 0.355 | LSTM |
| 3 | 2021 | 5.101 | 4.158 | LSTM | 4.401 | 3.461 | LSTM |
| 4 | 2022 | 6.544 | 6.773 | SARIMA | 5.180 | 5.771 | SARIMA |
| 5 | 2023 | 4.982 | 4.724 | LSTM | 4.545 | 4.308 | LSTM |

The primary-seed LSTM has the lower aggregate RMSE, 4.221 versus 4.368, a relative improvement of 3.35%. SARIMA is slightly better on MAE, 3.113 versus 3.141, and MASE, 0.768 versus 0.774. Monthly absolute-error wins split 30-30. On the combined 2022-2023 window SARIMA is narrowly better by RMSE, 5.816 versus 5.839, while the LSTM wins the latest 2023 fold and has lower RMSE in the predeclared high-inflation and volatile-period slices.

The overall advantage is not broad statistical evidence. The LSTM's net squared-error advantage is concentrated in 2021: the fold contributions to SARIMA-minus-LSTM squared error are -27.3, +4.6, +104.8, -36.7 and +30.0. A horizon-adjusted, Newey-West lag-11 Diebold-Mariano-style comparison gives statistic 0.633 and two-sided p-value 0.529. A 20,000-replicate moving-block bootstrap with 12-month blocks and seed 2029 gives a 95% interval of [-1.614, 4.858] for the mean squared-error difference and p-value 0.387. Both results are supporting diagnostics only and do not establish statistical superiority.

Residual diagnostics also remain imperfect. SARIMA residuals have mean 1.053, standard deviation 4.274 and maximum absolute error 11.338; LSTM residuals have mean 0.572, standard deviation 4.217 and maximum absolute error 11.095. Both fail the lag-12 Ljung-Box diagnostic strongly (`p < 1e-17`), so neither has removed the serial structure. The LSTM's official score is always seed 2026. Seeds 2026, 2027 and 2028 have RMSE 4.221, 3.663 and 4.258, with mean 4.047, standard deviation 0.272 and range 0.595; the stronger seed 2027 result was not substituted into selection. SARIMA specification choice was stable within a small family: `(1,1,1) x (1,0,0,12)` was selected in three folds and `(1,1,0) x (1,0,0,12)` in two, with all fits converged.

The selected model is the compact seed-2026 LSTM, with qualified confidence. Aggregate RMSE is the declared primary criterion; the LSTM also wins three folds including 2023, has lower absolute bias and maximum error, and performs better in the high-inflation and volatile slices. The decision is not based on RMSE alone: SARIMA's slightly better MAE and MASE, near-tied recent performance, 30-30 monthly split, much lower runtime and simpler 3-4-coefficient form are material counterevidence. The LSTM is therefore the model preferred for a later 2024 forecasting run, not a statistically superior model. Forecast generation remains blocked until the Phase 9 decision is reviewed and Phase 10 is explicitly approved.

## Remaining limitations

The monthly sample is small for deep learning. Five annual folds provide only five independent horizon-level comparisons. Structural shifts after 2020 dominate errors, lag-12 exogenous inputs may miss shorter transmission, and pooled residual diagnostics combine forecast origins. The high-inflation and volatility thresholds are descriptive, post-evaluation slices rather than independent confirmation. The comparison cannot rule out practical equivalence, and a later 2024 forecast should be presented with these limitations rather than as proof that the LSTM universally dominates SARIMA.

## Phase 10: final fitting and 2024 forecast

The Phase 9 model-selection decision and seed-2026 LSTM configuration were frozen. The final procedure reserved 2023-01 through 2023-12 as a chronological internal validation tail. Feature and target scalers were fitted only on 2002-01 through 2022-12, and recursive validation selected epoch 5 after evaluating 25 epochs; the best validation-tail RMSE was 4.366. The model was then reinitialised with seed 2026, both scalers were refitted on all 264 feature rows through 2023-12, and all 253 available sequences were trained for exactly five epochs.

The final model state hash is `5fb20415ef1eb059d46d974a6d71b27be10b715d80114c6d149926cd9202d515`; the combined feature-and-target scaler hash is `d709254c254b12fd78b39e213e8b2665ab4f6a4a249aa41fbba0f8308c377da8`. A complete reinitialisation and replay reproduced the model hash, scaler hash and all 12 forecasts exactly, with maximum absolute difference 0.0.

The recursive forecast covers 2024-01 through 2024-12 and declines from 10.168 to 6.994 percentage points. Target lags and rolling features use observed values through 2023-12 followed only by earlier recursive forecasts. Every lag-12 exogenous value maps to the corresponding 2023 month; no 2024 target or external observation is present in the source or accessed by the command. The canonical-text SHA-256 of the two-column submission is `ccf7ac9af27a95353d7f22c8ed85992b3e6d214807b8ef32a66afa67d4723fb4`.

The result is shareable only with caveats. Model-selection confidence remains qualified; statistical superiority over SARIMA was not established; residual autocorrelation remains; both models under-predicted the 2022 shock; seed sensitivity remains; and unprecedented shocks cannot be represented reliably. The 2024 path is conditional on historical relationships continuing and is not an observed series or a calibrated uncertainty interval.

## Phase 11: Botswana HCP linkage and projection

The approved HCP workbook was reconciled against the original Statistics Botswana Q4 2022 and Q3 2023 survey reports. The primary analysis retains exactly seven irregular rounds and two indicators: youth unemployment (ages 15-35) and the official LFPR (ages 15+). No missing quarter was interpolated, and the supporting 15+, 18+, NEET, EPR and derived 18+ LFPR series remain descriptive. The 15+ LFPR is a working-age measure, not an adult-only measure.

Each survey observation was aligned to exact three-month current- and previous-quarter means from the frozen monthly target. The prespecified one-variable OLS equation uses previous-quarter inflation; a same-quarter equation is retained as sensitivity evidence. Youth unemployment has a primary coefficient of 0.424 (p=0.0356, R2=0.620), while LFPR 15+ has a coefficient of 0.187 (p=0.1078, R2=0.434). Same-quarter coefficients are 0.407 (p=0.0903) and 0.080 (p=0.5798), respectively. These are exploratory associations and are not causal estimates.

All seven leave-one-out coefficients remain positive. The youth coefficient ranges from 0.316 to 0.489; the LFPR coefficient ranges from 0.006 to 0.301. Removing 2019-Q3 changes the youth coefficient most, while removing 2023-Q3 changes the LFPR coefficient most and nearly eliminates it. Nominal 5% significance changes under omission for both indicators, which confirms that p-values, magnitude and intervals are unstable even though no single round reverses the coefficient direction.

The locked monthly 2024 forecast was not changed. Its quarterly means are 9.615%, 8.534%, 7.613% and 7.141%, with an annual mean of 8.226%. The frozen primary equations project youth unemployment at 31.67%, 32.94%, 32.48% and 32.09% and LFPR 15+ at 60.21%, 60.76%, 60.56% and 60.39% for Q1-Q4. Q1 uses observed 2023-Q4 inflation; later quarters use the preceding forecast quarter. These conditional values use no actual 2024 HCP outcome. Their statistically defined OLS intervals are retained but are wide and unstable because n=7, survey rounds are irregular, quarters differ seasonally, COVID-era gaps remain and important variables are omitted.
