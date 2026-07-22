"""
GENERATE FINAL FORECAST — best model only
============================================
Reads outputs/metrics/model_comparison.csv, picks whichever model scored
lower RMSE on validation, retrains/uses it to forecast Jan-Dec 2024, and
saves outputs/predictions/best_model_2024_forecast.csv.

This is the file that Criterion A (accuracy) actually scores.

Run standalone (from repo root), AFTER evaluate_models.py has run:
    python models/generate_best_forecast.py
"""

import pandas as pd


def pick_best_model(comparison_path: str = "outputs/metrics/model_comparison.csv") -> str:
    df = pd.read_csv(comparison_path)
    best_row = df.sort_values("rmse").iloc[0]
    return best_row["model"]


def generate_forecast(best_model_name: str) -> pd.DataFrame:
    """TODO: call the winning model's forecast function for 12 months,
    Jan-2024 through Dec-2024. Must return exactly 12 rows."""
    raise NotImplementedError


if __name__ == "__main__":
    best_model = pick_best_model()
    print(f"Best model on validation RMSE: {best_model}")

    forecast_df = generate_forecast(best_model)

    assert len(forecast_df) == 12, "Forecast must have exactly 12 monthly rows"

    forecast_df.to_csv("outputs/predictions/best_model_2024_forecast.csv", index=False)
    print("Saved outputs/predictions/best_model_2024_forecast.csv")
