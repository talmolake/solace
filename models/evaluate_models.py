"""
MODEL EVALUATION — head-to-head comparison
============================================
Runs both classical and deep learning models on the SAME held-out
validation split, computes RMSE/MAE/+1 metric for both, and saves the
comparison table + plots that outputs/ and reports/ reference.

Run standalone (from repo root):
    python models/evaluate_models.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.array(y_true) - np.array(y_pred)) ** 2)))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.array(y_true) - np.array(y_pred))))


def evaluate(y_true, y_pred, model_name: str) -> dict:
    """TODO: add a third metric (e.g. MAPE) — Criterion C requires
    RMSE, MAE, and at least one more."""
    return {
        "model": model_name,
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
    }


def plot_forecast_vs_actual(dates, y_true, y_pred, model_name: str, out_path: str):
    plt.figure(figsize=(10, 4))
    plt.plot(dates, y_true, label="Actual")
    plt.plot(dates, y_pred, label="Predicted")
    plt.title(f"{model_name}: forecast vs actual")
    plt.xlabel("Month")
    plt.ylabel("Food inflation (%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


if __name__ == "__main__":
    # TODO:
    # 1. Load the same validation split used by both models
    # 2. Get predictions from classical_model.py and deep_learning_model.py
    # 3. Call evaluate() for each, save results to outputs/metrics/model_comparison.csv
    # 4. Call plot_forecast_vs_actual() for each, save to outputs/figures/<model>/
    # 5. Save a combined comparison plot to outputs/figures/comparison/
    print("TODO: wire up real evaluation once both models produce predictions")
