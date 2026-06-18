# LSTM Close Price Forecast

PyTorch LSTM that predicts the **next day's close price** from daily market features.  
Includes a tutorial script, a reusable module, and a small FastAPI web UI for CSV upload.

## What it does

1. Load a daily CSV (`date` + 15 numeric features per row)
2. Min-max normalize features to 0–1
3. Build **10-day sliding windows** (10 days in → next day's `close` as target)
4. Train a small **LSTM** (hidden size 32, Adam, MSE, 200 epochs)
5. Predict the close for the day **after** your last CSV row

Sample data: `data_120_days.csv` (120 days) → forecast for day 121.

## Features

| Area | Details |
|------|---------|
| Model | `PriceLSTM` — LSTM(15→32) + linear head |
| Features | OHLCV, RSI/MACD, news/social sentiment, macro |
| Tutorial | `Pytorch_Sales/pythonTEST.py` — step-by-step script |
| Web UI | Upload CSV → train → see predicted close |
| Docs | `Pytorch_Sales/pythonTest.html` — visual workflow guide |

## Project structure

```text
PyTorch_sales_forecasting/
├── api/
│   └── api.py                 # FastAPI upload UI
├── src/
│   └── lstm_price.py          # LSTM pipeline (used by API)
├── templates/
│   └── upload.html            # Web page
├── Pytorch_Sales/
│   ├── pythonTEST.py          # Tutorial / reference script
│   └── pythonTest.html        # Workflow documentation
├── data_120_days.csv          # Sample dataset (120 days)
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone git@github.com:filkin1912/sales-forecasting-ml.git
cd sales-forecasting-ml

python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / Mac
source .venv/bin/activate

pip install -r requirements.txt
```

**Requirements:** Python 3.10+, PyTorch, pandas, FastAPI, uvicorn.

## Run the tutorial script

From `Pytorch_Sales/` (or point `data_120_days.csv` at the repo root):

```bash
cd Pytorch_Sales
python pythonTEST.py
```

Prints tensor shapes during training and ends with:

```text
Predicted close price for day 121: ...
```

## Web UI

```bash
uvicorn api.api:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000/** → upload `data_120_days.csv` → click **Train & predict**.

> **Note:** The first upload loads PyTorch and trains 200 epochs — it can take several minutes on a cold start. The home page loads immediately.

## CSV columns

`date` plus 15 features:

- **OHLCV** — open, high, low, close, volume
- **Technical** — rsi, macd, custom_signal
- **Sentiment** — news_sent, news_count, social_sent, social_vol
- **Macro** — inflation, interest, gdp

Minimum **11 rows** (10-day window + 1 target day).

## Docker (optional)

```bash
docker build -t lstm-forecast .
docker run -p 8000:8000 lstm-forecast
```

## Learn more

- **`Pytorch_Sales/pythonTest.html`** — open in a browser for a full pipeline walkthrough
- **`architecture.html`** — broader project architecture notes
