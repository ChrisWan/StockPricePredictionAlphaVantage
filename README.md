# Stock Price Prediction with LSTM & News Sentiment

A Jupyter Notebook project that predicts the next-day closing price of a stock using an LSTM neural network. The model combines **log-transformed price history** with **daily news sentiment** as input features.

## Overview

The notebook downloads historical daily prices from **Yahoo Finance**, enriches them with per-day news sentiment scores from the **Alpha Vantage News Sentiment API**, trains a PyTorch LSTM, and produces a one-step-ahead price forecast.

### Pipeline

```
Yahoo Finance (prices)  ──►  log-transform  ──┐
                                               ├──►  normalize  ──►  sliding window  ──►  LSTM  ──►  predicted log-price  ──►  exp  ──►  $
Alpha Vantage (news)    ──►  sentiment ±1/0 ──┘
```

1. **Data retrieval** — `yfinance` downloads 2 years of daily OHLC data (configurable via `period`). Alpha Vantage's `NEWS_SENTIMENT` endpoint fetches ticker-specific articles over the same date range.
2. **Feature engineering**
   - **Log-price**: `ln(close)` — stabilises variance and makes the series closer to stationary, improving gradient behaviour during training.
   - **News sentiment**: each trading day is classified as +1 (positive), −1 (negative), or 0 (neutral / no coverage), based on the average ticker-specific sentiment score with a ±0.15 threshold.
3. **Normalisation** — z-score normalisation (zero mean, unit variance) is applied to the 2-feature matrix. A separate scaler is kept for the target (log-price) to allow inverse transformation at inference time.
4. **Windowing** — a rolling window of 20 days (configurable) creates input sequences of shape `(window_size, 2)`. The label is the next day's normalised log-price.
5. **Train / validation split** — 80 / 20 chronological split (no shuffling across time).
6. **Model** — a 2-layer LSTM (hidden size 32, dropout 0.2) with a linear projection head. Trained with MSE loss, Adam optimiser, and a step learning-rate scheduler.
7. **Inference** — the last unseen window is fed through the trained model. The output is inverse-transformed (`exp(scaler.inverse_transform(...))`) back to an actual dollar price.

## Model Architecture

```
Input (window_size, 2)
  │
  ▼
Linear(2 → 32) + ReLU
  │
  ▼
LSTM(32, 2 layers, dropout=0.2)
  │
  ▼
Dropout(0.2)
  │
  ▼
Linear(64 → 1)
  │
  ▼
Predicted next-day log-price
```

Weight initialisation: LSTM biases are zeroed, input-hidden weights use Kaiming normal, hidden-hidden weights use orthogonal init.

## Setup

### Prerequisites

- Python ≥ 3.13
- An [Alpha Vantage API key](https://www.alphavantage.co/support/#api-key) (free tier works — only used for news, not price data)

### Installation

```bash
# clone and enter the project
cd Misc/alphavantage

# install dependencies (using uv)
uv sync

# or with pip
pip install -r pyproject.toml
```

### Environment variables

Create a `.env` file (see `.env_example`):

```
ALPHAVANTAGE_API_KEY=<your-key>
```

## Usage

Open `notebook.ipynb` and run all cells in order. The key configuration lives in the `config` dict (cell 2):

| Parameter | Default | Description |
|-----------|---------|-------------|
| `yfinance.symbol` | `TSLA` | Ticker symbol to analyse |
| `yfinance.period` | `2y` | How much history to download |
| `data.window_size` | `20` | Number of past days used as input |
| `data.train_split_size` | `0.80` | Fraction of data used for training |
| `model.lstm_size` | `32` | LSTM hidden dimension |
| `model.num_lstm_layers` | `2` | Number of stacked LSTM layers |
| `training.num_epoch` | `100` | Training epochs |
| `training.learning_rate` | `0.01` | Initial learning rate |

## Outputs

The notebook produces the following visualisations:

1. **Raw price vs log-price** — side-by-side comparison showing the variance-stabilising effect of the log transform.
2. **Train / validation split** — price chart colour-coded by split.
3. **Predicted vs actual (full)** — overlay of model predictions on the entire dataset.
4. **Predicted vs actual (validation zoom)** — zoomed view on the held-out portion.
5. **Next-day forecast** — the model's prediction for the next trading day, plotted alongside recent actuals.

## Dependencies

| Package | Purpose |
|---------|---------|
| `yfinance` | Download historical stock prices (free, no API key) |
| `alpha-vantage` / `requests` | Fetch news sentiment via Alpha Vantage API |
| `torch` | LSTM model, training loop |
| `numpy` / `pandas` | Data manipulation |
| `matplotlib` | Plotting |
| `python-dotenv` | Load API key from `.env` |

## Limitations

- This is an **educational / exploratory project**, not a trading system. LSTM price predictions on a single stock are not reliable enough for live trading.
- The Alpha Vantage free tier has a limited number of API calls per day. If you hit the limit, the sentiment feature will return all zeros (neutral).
- The model predicts only one step ahead and does not account for transaction costs, slippage, or risk management.
