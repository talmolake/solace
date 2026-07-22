# Authoritative merged monthly dataset

This repository begins from `monthly_master_descriptive.csv`, the authoritative
merged monthly dataset for the Team Solace forecasting prototype. The file has
288 monthly observations from January 2000 through December 2023 and 33 columns.

The original five source files and the raw-data cleaning and merge pipeline are
outside this repository. Their preparation was audited separately. Work in this
repository verifies properties that can be established from the merged table
itself, including its monthly grain, completeness, duplicate status, missingness,
deterministic relationships, numeric ranges, redundancy, and leakage risks. It
does not claim to reproduce raw-source transformations that are not present.

## Key fields

- `year_month`: unique calendar-month key in `YYYY-MM` format.
- `bwa_food_inflation`: forecasting target, expressed as year-over-year percent
  change in Botswana's food CPI.
- `bdi_*`: monthly aggregates derived upstream from daily Baltic Dry Index data.
- `brent_usd_per_barrel`: monthly Brent crude-oil price.
- `policy_rate`: Botswana policy-rate field; its unusually long constant period
  remains a source-provenance concern and must be treated cautiously.
- `bwa_*`, `ken_*`, `nam_*`, `zaf_*`, `zwe_*`: Botswana and regional CPI,
  food-CPI, and food-inflation fields.

The five food-inflation columns are missing for January-December 2000 because a
12-month historical comparison is unavailable. These structural gaps must not be
silently imputed. The modelling workflow must not use actual 2024 predictors or
same-month Botswana food CPI to predict the target.
