# Team Solace — Botswana Food-Price Inflation Forecasting

This repository contains Team Solace's Phase 1 solution for forecasting Botswana's monthly year-on-year food-price inflation for January to December 2024.

The project includes the two model implementations required for submission:

1. **Classical model:** Seasonal ARIMA (SARIMA)
2. **Deep-learning model:** Long Short-Term Memory network (LSTM)

Both models are evaluated on the same five expanding-window validation folds, each with a 12-month recursive forecast horizon.

## Model implementations

### 1. Classical model — SARIMA

**Implementation file**

[`models/classical_model.py`](models/classical_model.py)

This script evaluates:

- A seasonal-naive benchmark
- Several SARIMA candidates
- A forecast-safe SARIMAX candidate using lagged external variables

The final classical model is selected using training-only information within each validation fold.

**Run the classical model**

```bash
python analysis/feature_engineering.py
python models/evaluate_models.py
python models/classical_model.py
```

**Expected output**

- Five expanding-window validation folds
- 60 monthly out-of-sample predictions
- Classical-model metrics and diagnostic files in:
  - `outputs/metrics/`
  - `outputs/predictions/`
  - `outputs/figures/`

### 2. Deep-learning model — LSTM

**Implementation file**

[`models/deep_learning_model.py`](models/deep_learning_model.py)

The LSTM uses:

- 12-month input sequences
- One LSTM layer
- 16 hidden units
- Dropout of 0.2
- Adam optimiser
- Learning rate of 0.001
- Batch size of 16
- Primary random seed of 2026

Feature and target scalers are fitted using training data only. Early stopping is based on a chronological validation tail, and forecasts are produced recursively.

**Run the LSTM**

```bash
python analysis/feature_engineering.py
python models/evaluate_models.py
python models/deep_learning_model.py
```

**Expected output**

- Five expanding-window validation folds
- 60 monthly out-of-sample predictions
- Seed-sensitivity and deterministic-replay results
- Deep-learning metrics and diagnostic files in:
  - `outputs/metrics/`
  - `outputs/predictions/`
  - `outputs/figures/`

On the tested CPU environment, the full LSTM run may take several minutes.

## Environment setup

Python 3.11 or 3.12 is supported.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

Install all dependencies, including PyTorch:

```bash
python -m pip install --only-binary=:all: -r requirements-dl.txt
```

`requirements-dl.txt` includes the packages in `requirements.txt` and adds the pinned CPU build of PyTorch used by the LSTM model.

## Compare the two models

After both model scripts have completed, run:

```bash
python models/compare_models.py
```

This compares SARIMA and LSTM using the same 60 validation months and reports RMSE, MAE, MASE, fold-level performance, residual diagnostics and paired-error evidence.

## Final model results

| Model | RMSE | MAE | MASE |
|---|---:|---:|---:|
| SARIMA | 4.368 | 3.113 | 0.768 |
| LSTM, seed 2026 | 4.221 | 3.141 | 0.774 |

The LSTM was selected because RMSE was the primary model-selection metric and it achieved the lower aggregate RMSE.

The decision remains qualified because:

- SARIMA achieved slightly lower MAE and MASE.
- Each model recorded lower absolute error in 30 of the 60 validation months.
- Paired statistical tests did not establish a significant difference.
- Both models under-predicted the 2022 inflation surge.

## Generate the final 2024 forecast

Run:

```bash
python models/generate_best_forecast.py
```

The final submission file is written to:

[`outputs/predictions/final_2024_forecast.csv`](outputs/predictions/final_2024_forecast.csv)

It contains:

- Two columns: `year_month` and `forecast`
- Twelve rows covering January to December 2024
- No actual 2024 target or predictor values

Expected SHA-256 checksum:

```text
ccf7ac9af27a95353d7f22c8ed85992b3e6d214807b8ef32a66afa67d4723fb4
```

## Main submission files

| Deliverable | Repository path |
|---|---|
| Final 2024 forecast | `outputs/predictions/final_2024_forecast.csv` |
| Feature Engineering Report | `reports/final/feature_engineering_report.pdf` |
| Model Comparison Report | `reports/final/model_comparison_report.pdf` |
| HCP Linkage Memo | `reports/final/hcp_linkage_memo.pdf` |
| Historical HCP visualisation | `outputs/figures/hcp/historical_linkage.png` |
| Forward HCP projection | `outputs/figures/hcp/hcp_2024_projection.png` |

## Reproducibility checks

Run:

```bash
python scripts/verify_reproducibility.py
```

Expected result:

```text
174 checks passed
```

Run the automated tests:

```bash
python -m pytest -q -p no:cacheprovider
```

Expected result:

```text
63 passed
```

## Repository structure

```text
analysis/              exploratory analysis and feature engineering
data/                  validated monthly forecasting data and HCP inputs
docs/                  methodology and reproducibility documentation
models/                SARIMA, LSTM, forecast and HCP implementations
outputs/figures/        analytical and diagnostic figures
outputs/metrics/        feature, validation, model and HCP evidence
outputs/predictions/    backtest outputs and final forecasts
reports/final/          final submission reports
scripts/                reproducibility verification
tests/                  automated tests
requirements.txt        base analytical dependencies
requirements-dl.txt     complete environment including PyTorch
```

## Scope and limitations

This repository focuses on forecasting, model comparison and exploratory human-capital linkage.

Important limitations include:

- The modelling sample is small for deep learning.
- Both models struggled during the 2022 inflation surge.
- Residual autocorrelation remains in both models.
- The selected LSTM's RMSE advantage is modest and statistically inconclusive.
- The HCP analysis uses seven irregular survey rounds.
- HCP projections are conditional scenarios, not causal forecasts.

## Team

**Team Solace**

Deep Learning IndabaX Botswana Hackathon 2026
