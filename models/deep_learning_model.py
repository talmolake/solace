"""
DEEP LEARNING MODEL — LSTM
============================
Rubric Criterion C requires evidence of small-data awareness: regularisation,
early stopping, an architecture that isn't absurdly oversized for the amount
of data available (a few hundred monthly rows, not millions). This skeleton
has those hooks built in on purpose — fill in the TODOs, don't remove them.

Run standalone (from repo root):
    python models/deep_learning_model.py
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


def load_data(path: str = "data/monthly_master_descriptive.csv") -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"], index_col="date")
    return df


def make_sequences(series: np.ndarray, lookback: int = 12):
    """Turns a 1D series into (X, y) sliding-window sequences.
    lookback=12 means: use the last 12 months to predict the next one.
    TODO: swap in your real feature set (not just the target column) once
    feature engineering (Criterion B) is done — this univariate version is
    a placeholder."""
    X, y = [], []
    for i in range(len(series) - lookback):
        X.append(series[i : i + lookback])
        y.append(series[i + lookback])
    return np.array(X), np.array(y)


class SequenceDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(-1)  # (N, lookback, 1)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(-1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class SmallLSTM(nn.Module):
    """Deliberately small — with only a few hundred monthly rows, a large
    LSTM will overfit immediately. Keep hidden_size modest and dropout on;
    document this reasoning in the comparison report, it's a scored point."""

    def __init__(self, input_size=1, hidden_size=16, num_layers=1, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers, batch_first=True, dropout=0.0
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]  # last time step
        out = self.dropout(out)
        return self.fc(out)


def train_with_early_stopping(
    model, train_loader, val_loader, epochs=200, patience=15, lr=1e-3
):
    """Early stopping is required here, not optional — without it a model
    this size will memorise a few hundred rows almost immediately."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    best_val_loss = float("inf")
    epochs_without_improvement = 0
    best_state = None

    for epoch in range(epochs):
        model.train()
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = loss_fn(pred, y_batch)
            loss.backward()
            optimizer.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                pred = model(X_batch)
                val_losses.append(loss_fn(pred, y_batch).item())
        val_loss = float(np.mean(val_losses))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print(f"Early stopping at epoch {epoch}, best val loss {best_val_loss:.4f}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


if __name__ == "__main__":
    df = load_data()
    target = df["food_inflation_pct"].values  # TODO: match your actual column name

    X, y = make_sequences(target, lookback=12)

    # TODO: replace with a proper time-respecting split (no shuffling —
    # this is time series, a random split leaks future into training)
    split = int(len(X) * 0.8)
    train_ds = SequenceDataset(X[:split], y[:split])
    val_ds = SequenceDataset(X[split:], y[split:])

    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)

    model = SmallLSTM()
    model = train_with_early_stopping(model, train_loader, val_loader)

    print("Training complete. TODO: forecast 12 months forward and save to CSV.")
