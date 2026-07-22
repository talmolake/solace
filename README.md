# Team Solace — Botswana Food-Price Inflation Forecast

IndabaX Botswana Hackathon 2026 — Phase 1 code repository.

## Project description

Forecasts Botswana's monthly food-price inflation 12 months forward
(January–December 2024). Two models are built and compared honestly:

- **Model 1 — Classical baseline**: `models/classical_model.py` (SARIMA)
- **Model 2 — Deep learning**: `models/deep_learning_model.py` (LSTM)

The stronger model on validation data (see `outputs/metrics/model_comparison.csv`)
produces the final forecast at `outputs/predictions/best_model_2024_forecast.csv`.

> **Status**: repository structure and model logic are in place; feature
> engineering and training are in progress. See TODOs in each file for
> what's outstanding.

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing results — run in this order, from the repo root

1. **Build the dataset:**
   ```bash
   python analysis/feature_engineering.py
   ```
   Produces `data/monthly_master_descriptive.csv` from the 5 provided source datasets.

2. **Run Model 1 — classical baseline:**
   ```bash
   python models/classical_model.py
   ```
   Prints stationarity test (ADF), model summary, residual diagnostics (Ljung-Box).

3. **Run Model 2 — deep learning:**
   ```bash
   python models/deep_learning_model.py
   ```
   Trains with early stopping on a time-respecting split.

4. **Compare both models head-to-head:**
   ```bash
   python models/evaluate_models.py
   ```
   Saves `outputs/metrics/model_comparison.csv` and figures under `outputs/figures/`.

5. **Generate the final forecast from the winning model:**
   ```bash
   python models/generate_best_forecast.py
   ```
   Saves `outputs/predictions/best_model_2024_forecast.csv`.

6. **Sanity-check the output format:**
   ```bash
   pytest tests/test_prediction_format.py
   ```

## Folder structure

```
├── data/                      # merged, cleaned modelling dataset
├── analysis/                  # EDA + feature engineering
├── models/
│   ├── classical_model.py     # Model 1
│   ├── deep_learning_model.py # Model 2
│   ├── evaluate_models.py     # head-to-head comparison
│   └── generate_best_forecast.py
├── outputs/
│   ├── metrics/                # model_comparison.csv
│   ├── figures/                # residual plots, forecast-vs-actual
│   └── predictions/            # final 12-month forecast CSV
├── reports/                    # backup copies of written reports
├── tests/                      # output-format sanity checks
├── requirements.txt
└── README.md
```

## Notes

- No 2024 values for BDI, Brent, or Policy Rate are used as known inputs —
  see `data/README.md` for the handling strategy.
- Written reports (Feature Engineering, Model Comparison, HCP Linkage
  Memo) are submitted per the hackathon portal's instructions; copies are
  kept in `reports/` for reference alongside the code that produced them.
