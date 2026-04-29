# 📈 Stock Forecast — Time Series Transformer Forecasting

A web application that performs **one-step-ahead forecasting** and **rolling backtesting** on univariate time series data using Transformer-based models (PatchTST / Informer). Upload an Excel file and get instant predictions — no manual model selection required.

**Live Demo**: Deploy to [Streamlit Community Cloud](https://streamlit.io/cloud) for free.

---

## Features

- **Auto One-step Forecast**: Upload → immediate prediction for the next time point
- **Rolling Backtest**: 80/20 walk-forward evaluation with RMSE, MAE, MAPE
- **Auto Model Selection**: Trains PatchTST and Informer simultaneously, picks the best
- **Confidence Interval**: MC Dropout-based 95% CI for one-step forecast
- **Excel Download**: Export prediction results with metrics
- **No Data Leakage**: Scaler fitted on training set only; backtest uses only historical data

---

## Model Architecture

| Model | Role | Key Idea |
|-------|------|----------|
| **PatchTST** | Primary | Patches the series into segments → linear embedding → Transformer Encoder |
| **Informer** | Backup | ProbSparse self-attention, O(L log L) complexity |
| **Naive Drift** | Fallback | Used when data is too scarce or Transformer training fails |

The app automatically selects the model with the lowest validation loss.

---

## Input Format

Your `.xlsx` file must follow this format:

| date (optional) | y (required) |
|------------------|--------------|
| 2020-01-31 | 10.99 |
| 2020-02-29 | 12.72 |
| 2020-03-31 | 16.63 |

- Read from the **first sheet** (sheet name is ignored)
- Column `y` is **required** — numeric, no missing values
- Column `date` is **optional** — used for display only, not for modeling
- Data must be sorted from **oldest to newest**
- Minimum **15 data points** required

---

## Output

The app produces:

1. **One-step forecast** — predicted y_{N+1} with 95% confidence interval
2. **Backtest metrics** — RMSE, MAE, MAPE on the test segment
3. **Visualization** — full series plot + backtest comparison + error chart
4. **Excel file** — downloadable results with two sheets:
   - `Predictions`: date (if available) and predicted y
   - `Metrics`: RMSE, MAE, MAPE values

---

## Quick Start

### Local Installation

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Deploy to Streamlit Cloud

1. Push this repo to GitHub (public)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Set main file path to `app.py`
5. Click Deploy — you'll get a public URL like `https://your-app.streamlit.app`

---

## Project Structure

```
├── app.py                 # Streamlit web interface
├── forecast.py            # Core forecasting pipeline
├── data_utils.py          # Data validation & preprocessing
├── metrics.py             # RMSE, MAE, MAPE computation
├── requirements.txt       # Python dependencies
├── models/
│   ├── patchtst.py        # PatchTST model
│   ├── informer.py        # Informer model
│   └── baseline.py        # Naive drift fallback
└── .streamlit/
    └── config.toml        # Streamlit server config
```

---

## Technical Details

### Data Preprocessing
- Auto-detects `y` and optional `date` columns
- Validates: no missing values, no infinities, numeric type check
- `StandardScaler` fitted on **training segment only** — strict no-leakage guarantee

### One-step Forecast
- Uses the last `window_size` observations as input
- MC Dropout (30 forward passes) to estimate prediction uncertainty
- Reports mean prediction + 95% confidence interval

### Rolling Backtest
- 80% train / 20% test split
- Walk-forward: each test point predicted using only prior data
- Model retrained periodically (frequency adapts to data size)
- StandardScaler re-fitted on each retrain window

### Adaptive Configuration
The model hyperparameters automatically scale with data size:

| Data Size | Window | d_model | Layers | Patch Size |
|-----------|--------|---------|--------|------------|
| ≥ 500 | 96 | 64 | 3 | 16 |
| ≥ 200 | 48 | 32 | 2 | 12 |
| ≥ 100 | 24 | 16 | 1 | 8 |
| < 100 | 6-12 | 8 | 1 | 4 |

### No Data Leakage Guarantee
- Scaler fitted only on training segment
- Each backtest step uses only historical data
- No future statistics or look-ahead features
- Lag features and rolling statistics computed within known windows only

---

## Dependencies

- **PyTorch** — model implementation and training
- **Streamlit** — web interface
- **pandas / openpyxl** — Excel file I/O
- **scikit-learn** — StandardScaler
- **matplotlib** — visualization
- **numpy** — numerical computation

---

## License

MIT
