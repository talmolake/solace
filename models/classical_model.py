"""
CLASSICAL BASELINE MODEL — SARIMA
==================================
Rubric Criterion C requires: order selection, stationarity testing,
residual diagnostics. Fill in the TODOs — this is the skeleton, not the
finished model.

Run standalone (from repo root):
    python models/classical_model.py
"""

import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox


def load_data(path: str = "data/monthly_master_descriptive.csv") -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"], index_col="date")
    return df


def test_stationarity(series: pd.Series) -> dict:
    """Augmented Dickey-Fuller test. Report this in your comparison report —
    it's required for Criterion C 'properly specified' points."""
    result = adfuller(series.dropna())
    return {
        "adf_statistic": result[0],
        "p_value": result[1],
        "is_stationary": result[1] < 0.05,
    }


def fit_sarima(series: pd.Series, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12)):
    """TODO: replace hardcoded order with actual order selection
    (e.g. auto_arima from pmdarima, or grid search on AIC/BIC).
    Document HOW you chose these numbers in the report — 'properly specified'
    is a scored rubric line, not just 'it ran'."""
    model = sm.tsa.SARIMAX(
        series,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    return model.fit(disp=False)


def diagnose_residuals(fitted_model) -> dict:
    """Ljung-Box test on residuals — required diagnostic for Criterion C."""
    residuals = fitted_model.resid
    lb_test = acorr_ljungbox(residuals, lags=[10], return_df=True)
    return {
        "ljung_box_pvalue": lb_test["lb_pvalue"].iloc[0],
        "residuals_white_noise": lb_test["lb_pvalue"].iloc[0] > 0.05,
    }


def forecast(fitted_model, steps: int = 12) -> pd.Series:
    return fitted_model.forecast(steps=steps)


if __name__ == "__main__":
    df = load_data()
    target = df["food_inflation_pct"]  # TODO: match your actual column name

    stationarity = test_stationarity(target)
    print("Stationarity test:", stationarity)

    fitted = fit_sarima(target)
    print(fitted.summary())

    diagnostics = diagnose_residuals(fitted)
    print("Residual diagnostics:", diagnostics)

    forecast_result = forecast(fitted, steps=12)
    print("12-month forecast:\n", forecast_result)
