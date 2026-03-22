# Stock Return Prediction with LSTM & Multi-Factor Features

A Jupyter Notebook project that predicts the **next-day log-return** of a stock using an LSTM neural network. The model combines **12 engineered features** spanning price momentum, volume dynamics, news sentiment, and macroeconomic context.

## Overview

The notebook downloads historical daily prices and volume from **Yahoo Finance** (including S&P 500 and T-bill rate for market context), enriches them with per-day news sentiment from the **Alpha Vantage News Sentiment API**, engineers 12 input features, and trains a PyTorch LSTM to forecast next-day returns. Predicted returns are then converted back to dollar prices for evaluation and visualisation.

### Pipeline

```
Yahoo Finance (OHLCV + ^GSPC + ^IRX)  ──►  log-transform  ──►  feature engineering (12 features)  ──┐
                                                                                                      ├──►  normalize  ──►  sliding window (20d)  ──►  LSTM (128)  ──►  predicted return  ──►  price
Alpha Vantage (news sentiment)         ──►  rolling sentiment + article count  ──────────────────────┘
```

### Why predict returns instead of prices?

Predicting **log-returns** instead of raw prices avoids the common failure mode where the model learns to simply copy yesterday's price as its prediction (the "lag-1 strategy"). By targeting the *change*, the LSTM is forced to learn meaningful patterns rather than exploiting the high autocorrelation in price levels. This approach is also supported by academic literature (e.g., Gu, Kelly & Xiu, 2020).

### Notebook Cells

| Cell | Purpose |
|------|---------|
| 1 | **Imports** — `yfinance`, `requests`, `torch`, `pandas`, `numpy`, `matplotlib`, `dotenv` |
| 2 | **Configuration** — all hyperparameters and settings in a single `config` dict |
| 3 | **Data download** — fetches daily OHLCV for the target stock, S&P 500 (`^GSPC`), and 13-week T-bill (`^IRX`) via `yfinance` |
| 4 | **Price plot** — side-by-side raw price vs log-price visualisation |
| 5 | **News sentiment** — fetches per-day average sentiment and article count from Alpha Vantage |
| 6 | **Feature engineering** — computes 12 features + normalisation + target (next-day log-return) |
| 7 | **Train/val split** — 80/20 chronological split with windowed sequences |
| 8 | **Train/val price plot** — colour-coded split visualisation; defines `returns_to_prices()` helper |
| 9 | **Dataset & DataLoader** — PyTorch `TimeSeriesDataset` class |
| 10 | **LSTM model** — model architecture definition |
| 11 | **Training loop** — training with early stopping and best-model restoration |
| 12 | **Predictions (full)** — predicted vs actual prices across the entire dataset |
| 13 | **Predictions (zoom)** — zoomed view on validation set |
| 14 | **Evaluation** — regression metrics, directional accuracy, naive baseline comparison, return-level metrics |
| 15 | **Next-day forecast** — one-step-ahead prediction for the next trading day |

## Features (12 inputs)

| # | Feature | Source | Rationale |
|---|---------|--------|-----------|
| 1 | Log-price | Yahoo Finance | Price level context |
| 2 | 1-day log-return | Derived | Short-term momentum |
| 3 | 5-day log-return | Derived | Weekly momentum |
| 4 | 20-day log-return | Derived | Monthly momentum |
| 5 | Realized volatility | Derived (20d rolling σ) | Recent risk regime |
| 6 | Raw volume | Yahoo Finance | Trading activity level |
| 7 | Volume ratio | Derived (vol / 20d MA) | Volume spike detection |
| 8 | Rolling sentiment | Alpha Vantage (5d avg) | Smoothed news tone |
| 9 | Article count | Alpha Vantage | News attention / coverage |
| 10 | Bollinger z-score | Derived (20d) | Mean-reversion signal |
| 11 | S&P 500 returns | Yahoo Finance (`^GSPC`) | Market direction context |
| 12 | T-bill rate | Yahoo Finance (`^IRX`) | Interest rate environment |

All features are z-score normalised (zero mean, unit variance). A separate scaler is maintained for the target variable (log-returns) to allow inverse transformation at inference time.

## Model Architecture

```
Input (20, 12)
  │
  ▼
Linear(12 → 128) + ReLU
  │
  ▼
LSTM(128, 2 layers, dropout=0.2)
  │
  ▼
Dropout(0.2)
  │
  ▼
Linear(256 → 1)
  │
  ▼
Predicted next-day log-return
  │
  ▼
price = last_price × exp(predicted_return)
```

**Weight initialisation**: LSTM biases zeroed, input-hidden weights use Kaiming normal, hidden-hidden weights use orthogonal init.

### Training

- **Optimiser**: Adam (lr=0.001, betas=(0.9, 0.98))
- **Scheduler**: StepLR (step=60, gamma=0.1)
- **Loss**: MSE on normalised returns
- **Early stopping**: Patience of 15 epochs — training halts if validation loss does not improve for 15 consecutive epochs. The best model state is restored automatically.
- **Max epochs**: 200 (typically stops earlier via early stopping)

## Evaluation Metrics

The evaluation cell (cell 14) reports:

| Metric | Level | Description |
|--------|-------|-------------|
| MAE | Price | Mean absolute price error |
| RMSE | Price | Root mean squared price error |
| MAPE | Price | Mean absolute percentage error |
| R² | Price | Coefficient of determination |
| Directional accuracy | Return | % of days the predicted direction (up/down) matches actual |
| Naive RMSE | Price | Baseline: assume tomorrow's price = today's price |
| Return MAE / RMSE | Return | Error on the raw log-return predictions |

**Directional accuracy** is the most important metric for a return-prediction model — above 50% means the model is better than a coin flip at predicting market direction.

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
| `yfinance.symbol` | `AAPL` | Ticker symbol to analyse |
| `yfinance.period` | `2y` | How much history to download |
| `data.window_size` | `20` | Number of past days used as input |
| `data.train_split_size` | `0.80` | Fraction of data used for training |
| `model.input_size` | `12` | Number of input features |
| `model.lstm_size` | `128` | LSTM hidden dimension |
| `model.num_lstm_layers` | `2` | Number of stacked LSTM layers |
| `model.dropout` | `0.2` | Dropout rate |
| `training.num_epoch` | `200` | Maximum training epochs |
| `training.learning_rate` | `0.001` | Initial learning rate |
| `training.early_stopping_patience` | `15` | Epochs without improvement before stopping |
| `training.scheduler_step_size` | `60` | LR decay step interval |
| `training.batch_size` | `64` | Training batch size |

## Outputs

The notebook produces the following visualisations and metrics:

1. **Raw price vs log-price** — side-by-side comparison showing the variance-stabilising effect of the log transform.
2. **Train / validation split** — price chart colour-coded by split.
3. **Predicted vs actual (full)** — overlay of model predictions (converted from returns to prices) on the entire dataset.
4. **Predicted vs actual (validation zoom)** — zoomed view on the held-out portion.
5. **Evaluation report** — regression metrics (MAE, RMSE, MAPE, R²), directional accuracy, naive baseline comparison, and return-level error metrics.
6. **Next-day forecast** — the model's predicted price, log-return, and last known price for the next trading day, plotted alongside recent actuals.

## Dependencies

| Package | Purpose |
|---------|---------|
| `yfinance` | Download stock prices, S&P 500, T-bill rate (free, no API key) |
| `requests` | Fetch news sentiment via Alpha Vantage API |
| `torch` | LSTM model, training loop, early stopping |
| `numpy` / `pandas` | Data manipulation, feature engineering |
| `matplotlib` | Plotting |
| `python-dotenv` | Load API key from `.env` |

## Limitations

- This is an **educational / exploratory project**, not a trading system. Single-stock LSTM predictions are not reliable enough for live trading.
- The Alpha Vantage free tier has a limited number of API calls per day. If you hit the limit, the sentiment features will return zeros.
- The model predicts only one step ahead and does not account for transaction costs, slippage, or risk management.
- Feature importance is not explicitly computed — further work could add SHAP or permutation importance analysis.
- The model does not use attention mechanisms or transformer architectures, which may capture longer-range dependencies more effectively.
