# data/

Put `monthly_master_descriptive.csv` here — the merged, cleaned dataset
produced by `analysis/feature_engineering.py`. Required columns:

- `date` — monthly, YYYY-MM-DD
- `food_inflation_pct` — target variable
- feature columns from at least 3-4 of the 5 provided source datasets

Do NOT include real 2024 values for BDI, Brent, or Policy Rate — those are
unknown at forecast time per the competition rules. Any 2024 values for
those columns must come from a documented lag/forecast strategy, not the
actual historical figure.
