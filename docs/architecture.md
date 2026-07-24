# Architecture

## Analytical pipeline

The forecasting pipeline has explicit evidence and ownership gates. The frozen merged data feeds reusable Python transformations; the notebook explains decisions but is not a runtime dependency of model training.

```mermaid
flowchart LR
    A["Frozen monthly dataset<br/>288 x 33"] --> B["Merged-data validation"]
    A --> C["Executed EDA notebook"]
    B --> D["Forecast-safe feature module<br/>264 x 11"]
    C --> D
    D --> E["Five expanding-window folds<br/>12 months each"]
    E --> F["Seasonal naive"]
    E --> G["SARIMA / safe SARIMAX"]
    E --> H["Compact LSTM<br/>Phase 8 validated"]
    F --> I["Common RMSE / MAE / MASE"]
    G --> I
    H --> I
    I --> J["Phase 9 frozen comparison<br/>paired errors and diagnostics"]
    J --> K["Seed-2026 compact LSTM selected<br/>qualified confidence"]
    K --> L["Phase 10 seed-2026 final fit<br/>12-month 2024 forecast"]
    L -. "locked forecast input" .-> M["Phase 11 HCP linkage"]
```

The authoritative Mermaid source is [`diagrams/forecast_pipeline.mmd`](diagrams/forecast_pipeline.mmd), with a report-ready export at [`diagrams/forecast_pipeline.svg`](diagrams/forecast_pipeline.svg).

## System layers and future boundary

```mermaid
flowchart TB
    subgraph P["Current prototype"]
        D["Data layer<br/>frozen CSV and provenance"]
        T["Transformation layer<br/>feature_engineering.py"]
        M["Model layer<br/>evaluation and model families"]
        E["Evidence layer<br/>metrics, predictions, figures"]
        R["Review layer<br/>Markdown and final PDFs"]
        D --> T --> M --> E --> R
    end
    subgraph F["Future product layers"]
        DB["Versioned database"]
        API["Forecast API"]
        UI["Decision-support dashboard"]
        DB --> API --> UI
    end
    E -. "approved forecast contract" .-> DB
    HCP["Separate approved HCP dataset"] -. "separate linkage analysis" .-> R
```

The authoritative Mermaid source is [`diagrams/system_layers.mmd`](diagrams/system_layers.mmd), with a report-ready export at [`diagrams/system_layers.svg`](diagrams/system_layers.svg).

## Component responsibilities

| Layer | Primary files | Responsibility |
|---|---|---|
| Data | `data/monthly_master_descriptive.csv`, `data/README.md` | Frozen monthly source and provenance boundary |
| EDA | `analysis/eda_feature_engineering.ipynb`, `analysis/run_eda.py` | Reproducible descriptive evidence and figures |
| Transformation | `analysis/feature_engineering.py` | Forecast-safe reusable feature construction |
| Evaluation | `models/evaluate_models.py` | Folds, prediction contract and metric formulas |
| Classical model | `models/classical_model.py` | Benchmark, compact SARIMA selection and diagnostics |
| Deep learning | `models/deep_learning_model.py` | Compact LSTM, training-only scaling, inner early stopping, fixed-seed checks and recursive backtests |
| Final comparison | `models/compare_models.py` | Frozen-input validation, paired analysis, supporting statistical tests, model selection and four figures |
| Final forecast | `models/generate_best_forecast.py` | Chronological epoch selection, all-history refit, recursive 2024 forecast, audit, hashes and replay |
| HCP linkage | `models/hcp_linkage.py`, `data/hcp/` | Approved source validation, exact-quarter alignment, sparse OLS evidence, sensitivity analysis and conditional projections |
| Evidence | `outputs/metrics/`, `outputs/predictions/`, `outputs/figures/` | Machine-readable results and diagnostics |
| Reporting | `reports/`, `reports/generate_reports.py` | Submission-ready reports generated from repository evidence |
| Verification | `scripts/verify_reproducibility.py`, `tests/` | Hash, shape, leakage, model and documentation checks |

## Data and ownership controls

The data layer is immutable by default. A verified source defect requires an explicit hash update, a rerun of downstream evidence and team review. HCP inputs belong to a separate source-documented dataset and analysis path; they do not enter the forecasting feature matrix.

The supplied LSTM notebook remains immutable experimental evidence. The authoritative module owns the contract-compliant implementation and uses the same shared features, folds and metrics as the classical family. Phase 9 selects the predefined seed-2026 compact LSTM with qualified confidence; Phase 10 generates its audited 2024 forecast without changing that selection. Phase 11 consumes that locked forecast in a separate HCP linkage path without refitting it or adding HCP fields to the forecasting data.
