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
| 2024 forecast | The final forecast cell fitted a `GradientBoostingRegressor`. | The cell did not produce a 2024 LSTM forecast. | Calling it an LSTM forecast would misstate model provenance and bypass final selection. | Exclude the cell from authoritative evidence; make the Phase 8 module backtest-only. | No 2024 forecast or winner decision is produced by the LSTM command. | Final selection and the winning 2024 forecast remain approval-gated future work. |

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

The replay reproduced all fold-1 forecasts exactly with maximum absolute difference 0.0. The pooled residual mean was 0.572 percentage points. Ljung-Box lag-12 p-value was `8.25e-21`, and the residual ACF shows strong early-lag persistence, so important temporal structure remains. The implementation and evidence are approved for final model comparison, but Phase 8 neither selects the overall winner nor generates a 2024 forecast.

## Remaining limitations

The monthly sample is small for deep learning. Five annual folds provide only five independent horizon-level comparisons. Structural shifts after 2020 dominate errors, lag-12 exogenous inputs may miss shorter transmission, and pooled residual diagnostics combine forecast origins. These limitations must remain in the final comparison regardless of which model wins.
