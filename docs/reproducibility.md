# Reproducibility

## Verified environment

The completed command surface supports Python 3.11 or 3.12. `requirements.txt` contains directly used analytical, notebook, reporting and test packages. `requirements-dl.txt` references that base file, adds PyTorch's official CPU wheel index and pins the only additional direct dependency, `torch==2.3.1+cpu`. Unused `pmdarima`, `scikit-learn` and `shap` dependencies remain excluded.

Fresh-environment verification uses a newly created virtual environment and a clean copy of the repository without `.git`, `.venv` or caches. The verification record should be refreshed whenever dependencies, commands or the authoritative data hash change.

The complete tested installation command is `python -m pip install --only-binary=:all: -r requirements-dl.txt`. The base-reference structure means a preceding `requirements.txt` installation is not required. Requiring wheels prevents an accidental compiler-dependent source build. The Torch build is CPU-only by design: this 1,873-parameter model does not benefit from GPU setup overhead, and the same path is available on review machines without CUDA.

## Tested command sequence

| Order | Command | Expected result |
|---:|---|---|
| 1 | `python analysis/run_eda.py` | 16 of 16 code cells execute; four EDA metric tables and seven figures regenerate |
| 2 | `python analysis/feature_engineering.py` | 264 rows x 11 features; 24 removed rows reported |
| 3 | `python models/evaluate_models.py` | Five expanding-window folds printed and written |
| 4 | `python models/classical_model.py` | Three classical candidates evaluated; 60 selected-model predictions written |
| 5 | `python models/deep_learning_model.py` | Three fixed seeds, five folds and one replay run; 60 primary predictions, metrics and four figures written |
| 6 | `python models/compare_models.py` | Frozen inputs match; exactly 60 common months are compared; selection evidence and four figures are written without refitting |
| 7 | `python reports/generate_reports.py --report feature-engineering` | Four-page feature report PDF regenerated |
| 8 | `python reports/generate_reports.py --report model-comparison` | Five-page model-comparison report PDF regenerated |
| 9 | `python models/generate_best_forecast.py` | Epoch 5 selected from the 2023 tail; all-history seed-2026 refit and exact replay produce 12 audited 2024 forecasts |
| 10 | `python scripts/verify_reproducibility.py` | Frozen hashes, features, folds, comparison evidence and final-forecast contracts pass |
| 11 | `python -m pytest -q -p no:cacheprovider` | All completed-phase tests, including the four active submission tests, pass |

The EDA command runs the notebook non-interactively without changing the tracked notebook unless `--write` is explicitly provided. The runtime feature and model commands rely on Python modules, not manual notebook steps.

## Deep-learning runtime contract

The tested runtime is Python 3.12.13 with PyTorch 2.3.1+cpu, NumPy 1.26.4 and SciPy 1.16.3. CUDA is unavailable and intentionally unused; Torch runs one deterministic CPU thread. The primary seed is 2026, stability seeds are 2026, 2027 and 2028, and fixed-seed fold-1 replay must have maximum absolute forecast difference no greater than `1e-8`.

On the tested CPU, the primary five-fold result takes about 154 seconds. All three seeds plus replay take about 483 seconds, while end-to-end command wall time including setup and figure writing is approximately 8.5 minutes. Successful completion reports `model_name: lstm`, `folds: 5`, `validation_observations: 60`, `status: success` and `reproduced_within_tolerance: true`.

The command writes:

- `outputs/metrics/deep_learning_fold_metrics.csv` (5 x 11);
- `outputs/metrics/deep_learning_summary_metrics.json`;
- `outputs/metrics/deep_learning_hyperparameters.json`;
- `outputs/predictions/deep_learning_backtest_predictions.csv` (60 x 9);
- four figures under `outputs/figures/deep_learning/`.

## Clean-environment verification record

On 2026-07-23, the current repository was copied without Git metadata, virtual environments or caches to a new temporary directory. A new Python 3.12.13 virtual environment was created with system-site packages disabled. The remote PyTorch CPU mirror timed out while transferring its 162 MB wheel, so the previously downloaded and SHA-256-verified Torch, MKL, NumPy and SciPy wheels were staged locally first. The documented wheel-only requirements command then completed for the full dependency graph, imports succeeded on CPU, and `pip check` reported no broken requirements.

The eight Phase 8 commands completed in order in the clean environment. The notebook executed 16 of 16 code cells; feature engineering produced 264 rows x 11 columns; the evaluation command produced five folds; and the classical pipeline reproduced RMSE 4.367543599987398 from 60 predictions. The LSTM reproduced RMSE 4.221096272458079, MAE 3.1410327387586787 and MASE 0.7735425264815792 from 60 predictions, with a fixed-seed replay maximum absolute forecast difference of 0.0. The feature report PDF regenerated, 53 manifest checks passed, and the final Phase 8 pytest run reported 37 passed with four approval-gated Phase 10 tests skipped. The Phase 9 record below is refreshed after its final validation run.

On 2026-07-24, the Phase 9 additions were copied into a second clean repository directory and tested in a newly created Python 3.12 virtual environment. Because comparison and reporting consume the frozen model artifacts without importing PyTorch, the environment installed the pinned `requirements.txt` base set; the full CPU-Torch model pipeline remains covered by the preceding Phase 8 clean-environment record. `pip check` found no broken requirements. The clean copy reproduced the comparison with 60 paired months, seed 2026, LSTM selected, no statistical-superiority claim and the forecast gate closed; regenerated the five-page PDF; passed 84 manifest checks; and reported 15 focused comparison/document/report tests passed with four Phase 10 forecast tests skipped. The final full-suite run in the validated project environment reported 43 passed and the same four gated skips.

On 2026-07-24, the complete Phase 10 repository was copied without Git metadata, virtual environments or caches into a third temporary directory. A new Python 3.12.13 virtual environment was created with system-site packages disabled. Slow package-index transfer required the official 228,499,609-byte MKL 2021.4.0 Windows wheel to be downloaded in resumable byte ranges; the assembled wheel matched PyPI's published SHA-256 `ceef3cafce4c009dd25f65d7ad0d833a0fbadc3d8903991ec92351fe5de1e718`. The pinned `requirements-dl.txt` graph then installed successfully, the documented wheel-only install command completed exactly as written, and `pip check` reported no broken requirements. From that clean copy, `models/generate_best_forecast.py` reproduced seed 2026, epoch 5, the 2023-12 cutoff, all 12 forecast months, exact replay and submission hash `ccf7ac9af27a95353d7f22c8ed85992b3e6d214807b8ef32a66afa67d4723fb4`, with both 2024-access flags false. The verifier passed 121 checks and the full suite reported 54 passed with zero skips or failures.

## Frozen hashes

Core text artifacts use canonical-text SHA-256: CRLF and CR line endings are normalised to LF before hashing. This avoids false drift between Windows and POSIX checkouts. The experimental notebook is marked binary and uses its raw byte hash because it must be preserved exactly. The four Phase 9 frozen comparison inputs also use raw-byte hashes because the comparison command intentionally locks the exact approved implementation and prediction artifacts.

| Artifact | SHA-256 |
|---|---|
| `data/monthly_master_descriptive.csv` | `b10f5a9adce667bd4836cae3a28f890af2ba24eb50dc782394fe9a321354e150` |
| `analysis/eda_feature_engineering.ipynb` | `6b654dd340248dc37033effd2ff8f1db17c4e8bea8b81a39e2a7cbc3f15ce193` |
| `analysis/experiments/featuresV2code.ipynb` | `95a43db2323809611dab113d3268aca34cc7b84dfbfc6e9bb94421c8f5b5f99f` |
| `outputs/metrics/evaluation_folds.csv` | `f2eda36ac31306d4f26c609a476e47cfa798c93a1a778250f1f7d6ab743ee56f` |
| `models/classical_model.py` | `9bbebb1b10fa6d55241db9e9de62d546f8e4d6d96ab8f792274512c183e61af6` |
| `models/deep_learning_model.py` | `7bab4e27156ada753417068d0aa6ef0f35c63317bf616fee7ad4771aa8a89ab1` |
| `outputs/predictions/classical_backtest_predictions.csv` | `f0658d21b09a2b60da7ef3ddf5e6bab5dee313962bac6c2c255b6ef45105fed0` |
| `outputs/predictions/deep_learning_backtest_predictions.csv` | `648ce245e38bd8231c3599586ec505d8f8fc0591388e10b8ef85c7e74d3da7bf` |

The machine-readable source is `docs/reproducibility_manifest.json`; `scripts/verify_reproducibility.py` fails if these artifacts or their contracts drift.

## Feature contract

Expected `X` shape: `(264, 11)`. Expected target shape: `(264,)`. Ordered features:

```text
target_lag_1
target_lag_3
target_lag_6
target_lag_12
target_rolling_mean_3_prior
target_rolling_mean_12_prior
target_rolling_std_12_prior
bdi_mean_log_lag12
brent_usd_per_barrel_lag12
zaf_food_inflation_lag12
nam_food_inflation_lag12
```

## Validation folds

| Fold | Train end | Forecast origin | Validation | Horizon |
|---:|---|---|---|---:|
| 1 | 2018-12 | 2018-12 | 2019-01 to 2019-12 | 12 |
| 2 | 2019-12 | 2019-12 | 2020-01 to 2020-12 | 12 |
| 3 | 2020-12 | 2020-12 | 2021-01 to 2021-12 | 12 |
| 4 | 2021-12 | 2021-12 | 2022-01 to 2022-12 | 12 |
| 5 | 2022-12 | 2022-12 | 2023-01 to 2023-12 | 12 |

All folds begin training in 2002-01 and use the `expanding-window recursive` strategy. Each completed model must return 60 prediction rows in the common nine-column schema.

## Randomness and fitting controls

- EDA and feature engineering use no random sampling.
- SARIMA uses deterministic data and no random initialisation or stochastic sampling; no seed applies.
- SARIMAX scaling parameters are fitted inside each training fold only.
- The LSTM fixes Python, NumPy and Torch to seed 2026 for the primary result and repeats all five folds with seeds 2027 and 2028.
- Torch deterministic algorithms and one CPU thread are enforced. Fold 1 is retrained with seed 2026 and must reproduce all 12 forecasts within `1e-8`.
- Feature and target scalers are fitted on inner-training rows only; the last 12 outer-training months are reserved for early stopping.
- The final comparison uses no model-fitting randomness. Its 20,000-replicate moving-block bootstrap fixes seed 2029, uses 12-month blocks and reports the result as supporting evidence only.
- The final fit uses seed 2026 for epoch selection, all-history retraining and a complete replay. Deterministic CPU algorithms and one Torch thread are enforced; model, scaler and forecast equality must all pass.

## Final-comparison contract

`models/compare_models.py` verifies the frozen implementations and prediction files before calculating results. It requires the same target, five folds, forecast origins, 12-month horizons, prediction months and actual values; uses the shared `evaluate_predictions()` metric implementation; requires exactly 60 paired months from 2019-01 through 2023-12; and rejects any actual information after 2023-12. It does not refit either model or create a final forecast.

The authoritative LSTM input is seed 2026. Seeds 2027 and 2028 are sensitivity evidence only. High-inflation and volatile-period slices use the 75th percentiles of actual inflation and absolute month-on-month actual change within the common comparison sample. The Diebold-Mariano-style diagnostic uses Newey-West/Bartlett autocorrelation handling with lag 11 and a 12-month horizon adjustment. The moving-block bootstrap uses the configuration recorded above. `outputs/metrics/model_selection_decision.json` preserves the complete Phase 9 evidence and records that forecast generation moved from blocked at the Phase 9 boundary to completed under the approved Phase 10 contract.

## Final-forecast contract

`models/generate_best_forecast.py` validates the frozen LSTM implementation, selection, seed, hyperparameters, feature order and authoritative data hash before fitting. The 2002-01 to 2022-12 rows select the stopping epoch against a recursive 2023-01 to 2023-12 validation tail; both selection scalers stop at 2022-12. The model is then reinitialised with seed 2026, feature and target scalers are fitted on all 264 rows from 2002-01 through 2023-12, and all 253 available sequences train for exactly the selected five epochs.

The forecast is recursive from 2024-01 through 2024-12. Target lags and past-only rolling features use observed history followed by earlier forecasts; lag-12 external features map only to 2023-01 through 2023-12. The source table ends at 2023-12, and the audit explicitly records no actual 2024 target or predictor access. A second seed-2026 final fit must reproduce the model hash, scaler hash and forecasts with maximum absolute forecast difference no greater than `1e-8`.

The final model state SHA-256 is `5fb20415ef1eb059d46d974a6d71b27be10b715d80114c6d149926cd9202d515`; the combined scaler SHA-256 is `d709254c254b12fd78b39e213e8b2665ab4f6a4a249aa41fbba0f8308c377da8`; and the submission canonical-text SHA-256 is `ccf7ac9af27a95353d7f22c8ed85992b3e6d214807b8ef32a66afa67d4723fb4`.

## Expected completed output shapes

| Output | Shape |
|---|---:|
| `merge_validation_summary.csv` | 22 x 6 |
| `feature_candidate_evidence.csv` | 15 x 10 |
| `feature_redundancy.csv` | 24 x 7 |
| `stationarity_results.csv` | 4 x 9 |
| `lag_relationships.csv` | 67 x 10 |
| `final_feature_decisions.csv` | 40 x 11 |
| `leakage_audit.csv` | 12 x 5 |
| `feature_dictionary.csv` | 11 x 8 |
| `evaluation_folds.csv` | 5 x 8 |
| `seasonal_naive_fold_metrics.csv` | 5 x 11 |
| `classical_fold_metrics.csv` | 5 x 11 |
| `classical_candidate_comparison.csv` | 3 x 8 |
| `deep_learning_fold_metrics.csv` | 5 x 11 |
| `classical_backtest_predictions.csv` | 60 x 9 |
| `deep_learning_backtest_predictions.csv` | 60 x 9 |
| `model_comparison.csv` | 2 x 19 |
| `model_fold_comparison.csv` | 5 x 14 |
| `paired_error_analysis.csv` | 60 x 20 |
| `final_2024_forecast.csv` | 12 x 2 |
| `final_2024_forecast_audit.csv` | 12 x 32 |

`model_selection_decision.json` must contain the frozen comparison evidence plus the approved final-fit hashes, timestamp, output checksum and closed HCP gate. `final_2024_forecast_metadata.json` contains the epoch history, fitting periods, environment, feature-access audit and replay record. The review-ready `model_comparison_report.pdf` remains exactly five pages and describes model selection rather than presenting the 2024 values as observations.

## Output locations

Metrics live in `outputs/metrics/`, backtest and final predictions in `outputs/predictions/`, and retained diagnostics in `outputs/figures/`. Report sources and review PDFs live under `reports/`. Figure provenance is listed in `docs/figure_manifest.md`.

## Known reproduction boundary

The raw five-source merge cannot be reproduced from this repository. The authoritative monthly file is separately audited and frozen. The final forecast is conditional on historical relationships continuing and does not include a calibrated uncertainty interval. HCP work remains unavailable until its separate data prerequisites and approval are satisfied.
