"""LSTM close-price forecast — same pipeline as Pytorch_Sales/pythonTEST.py."""

from __future__ import annotations

import torch
import torch.nn as nn
import pandas as pd

FEATURE_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "rsi",
    "macd",
    "custom_signal",
    "news_sent",
    "news_count",
    "social_sent",
    "social_vol",
    "inflation",
    "interest",
    "gdp",
]

SEQUENCE_LENGTH = 10
CLOSE_INDEX = 3
DEFAULT_EPOCHS = 200


class PriceLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out)


def _validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if "date" not in df.columns:
        raise ValueError("CSV must include a 'date' column.")

    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required feature columns: {missing}")

    out = df.copy()
    out.columns = out.columns.str.strip()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values("date").reset_index(drop=True)

    min_rows = SEQUENCE_LENGTH + 1
    if len(out) < min_rows:
        raise ValueError(
            f"Need at least {min_rows} daily rows (10-day window + 1 target day). "
            f"Got {len(out)}."
        )

    return out


def _create_sequences(X: torch.Tensor, y: torch.Tensor, seq_len: int):
    X_seq, y_seq = [], []
    for i in range(len(X) - seq_len):
        X_seq.append(X[i : i + seq_len])
        y_seq.append(y[i + seq_len])
    return torch.stack(X_seq), torch.stack(y_seq)


def forecast_close_price(df: pd.DataFrame, epochs: int = DEFAULT_EPOCHS) -> dict:
    """
    Min-max normalize features, train PriceLSTM on sliding windows,
    then predict the next day's close from the last 10 days.
    """
    hist = _validate_dataframe(df)

    X_all = torch.tensor(hist[FEATURE_COLUMNS].values, dtype=torch.float32)
    X_min = X_all.min(dim=0).values
    X_max = X_all.max(dim=0).values
    X_norm = (X_all - X_min) / (X_max - X_min + 1e-8)
    y_all = X_norm[:, CLOSE_INDEX]

    X_seq, y_seq = _create_sequences(X_norm, y_all, SEQUENCE_LENGTH)
    if len(X_seq) == 0:
        raise ValueError("Not enough rows to build training sequences.")

    model = PriceLSTM(input_size=X_seq.shape[2])
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    model.train()
    final_loss = 0.0
    for _ in range(epochs):
        optimizer.zero_grad()
        preds = model(X_seq).squeeze()
        loss = criterion(preds, y_seq)
        loss.backward()
        optimizer.step()
        final_loss = float(loss.item())

    X_last = X_norm[-SEQUENCE_LENGTH:].unsqueeze(0)
    model.eval()
    with torch.no_grad():
        pred_norm = model(X_last).item()

    close_min = float(X_min[CLOSE_INDEX])
    close_max = float(X_max[CLOSE_INDEX])
    pred_real = pred_norm * (close_max - close_min) + close_min

    last_date = hist["date"].iloc[-1]
    next_date = (last_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    return {
        "last_date": last_date.strftime("%Y-%m-%d"),
        "predicted_date": next_date,
        "predicted_close": round(pred_real, 4),
        "last_close": round(float(hist["close"].iloc[-1]), 4),
        "history_rows": len(hist),
        "training_sequences": len(X_seq),
        "sequence_length": SEQUENCE_LENGTH,
        "feature_count": len(FEATURE_COLUMNS),
        "epochs": epochs,
        "final_loss": round(final_loss, 6),
    }
