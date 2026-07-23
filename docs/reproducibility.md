# Reproducibility

## Verified environment

The completed command surface is pinned in `requirements.txt` and supports Python 3.11 or 3.12. It includes only directly used analytical, notebook, reporting and test packages. Unused `pmdarima`, `scikit-learn` and `shap` dependencies were removed. Torch remains isolated in `requirements-dl.txt` because only the blocked teammate-owned skeleton imports it.

Fresh-environment verification uses a newly created virtual environment and a clean copy of the repository without `.git`, `.venv` or caches. The verification record should be refreshed whenever dependencies, commands or the authoritative data hash change.

The tested installation command is `python -m pip install --only-binary=:all: -r requirements.txt`. Requiring wheels prevents an accidental compiler-dependent source build and succeeded under Python 3.12.13.

## Tested command sequence

| Order | Command | Expected result |
|---:|---|---|
| 1 | `python analysis/run_eda.py` | 16 of 16 code cells execute; four EDA metric tables and seven figures regenerate |
| 2 | `python analysis/feature_engineering.py` | 264 rows x 11 features; 24 removed rows reported |
| 3 | `python models/evaluate_models.py` | Five expanding-window folds printed and written |
| 4 | `python models/classical_model.py` | Three classical candidates evaluated; 60 selected-model predictions written |
| 5 | `python reports/generate_reports.py --report feature-engineering` | Four-page feature report PDF regenerated |
| 6 | `python scripts/verify_reproducibility.py` | Frozen hashes, ordered features, folds and output shapes pass |
| 7 | `python -m pytest -q -p no:cacheprovider` | Completed-phase tests pass; Phase 10 prediction tests skip while selection is blocked |

The EDA command runs the notebook non-interactively without changing the tracked notebook unless `--write` is explicitly provided. The runtime feature and model commands rely on Python modules, not manual notebook steps.

## Clean-environment verification record

On 2026-07-23, the current repository was copied without Git metadata, virtual environments or caches to a new temporary directory. A new Python 3.12.13 virtual environment was created, the pinned wheel-only requirements were installed, and `pip check` reported no broken requirements.

The seven documented commands then completed in order. The notebook executed 16 of 16 code cells; feature engineering produced 264 rows x 11 columns; the evaluation command produced five folds; the classical pipeline reproduced RMSE 4.367543599987398 from 60 predictions; the report PDF regenerated; 36 manifest checks passed; and the final pytest run reported 25 passed with four Phase 10 tests skipped. No system-site packages were enabled.

## Frozen hashes

These are canonical-text SHA-256 values: CRLF and CR line endings are normalised to LF before hashing. This avoids false drift between Windows and POSIX checkouts.

| Artifact | SHA-256 |
|---|---|
| `data/monthly_master_descriptive.csv` | `b10f5a9adce667bd4836cae3a28f890af2ba24eb50dc782394fe9a321354e150` |
| `analysis/eda_feature_engineering.ipynb` | `6b654dd340248dc37033effd2ff8f1db17c4e8bea8b81a39e2a7cbc3f15ce193` |
| `outputs/metrics/evaluation_folds.csv` | `f2eda36ac31306d4f26c609a476e47cfa798c93a1a778250f1f7d6ab743ee56f` |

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
- The LSTM must record Python, NumPy and Torch seeds after handoff. No seed is currently claimed.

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
| `classical_backtest_predictions.csv` | 60 x 9 |

DL outputs, final comparison outputs and the 12-row winning forecast are deliberately absent from the verified manifest until the prerequisites exist.

## Output locations

Metrics live in `outputs/metrics/`, backtest and final predictions in `outputs/predictions/`, and retained diagnostics in `outputs/figures/`. Report sources and review PDFs live under `reports/`. Figure provenance is listed in `docs/figure_manifest.md`.

## Known reproduction boundary

The raw five-source merge cannot be reproduced from this repository. The authoritative monthly file is separately audited and frozen. The deep-learning, final-comparison, winning-forecast and HCP commands cannot be certified until their required implementation or data is formally supplied.
