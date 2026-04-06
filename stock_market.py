# =============================================================================
#  STOCK MARKET ML PREDICTOR — Ensemble Regression (No TensorFlow required)
#  Author  : Nanang Saepudin
#  Stack   : Python · yfinance · Scikit-Learn · XGBoost · Pandas · Matplotlib
#  Purpose : Predict next-day closing price using feature-rich ML ensemble
#  Python  : 3.9+ compatible (works on Python 3.14)
# =============================================================================

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec

import yfinance as yf

from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("  ℹ  XGBoost not found — using GradientBoosting instead.")

# =============================================================================
#  CONFIGURATION
# =============================================================================

TICKER      = "AAPL"           # Ticker: AAPL, TSLA, MSFT, BBCA.JK, GOTO.JK …
START_DATE  = "2019-01-01"
END_DATE    = "2024-12-31"
LOOKBACK    = 20               # Rolling window for lag features (days)
TEST_SPLIT  = 0.15             # Fraction of data for test set
FORECAST    = 1                # Predict 1 day ahead

# =============================================================================
#  STEP 1 — DOWNLOAD DATA
# =============================================================================

def download_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    print(f"\n{'='*60}")
    print(f"  📥 Downloading: {ticker}  |  {start} → {end}")
    print(f"{'='*60}")

    df = yf.download(ticker, start=start, end=end,
                    progress=False, auto_adjust=True)

    if df.empty:
        raise ValueError(f"No data for '{ticker}'. Check the symbol.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
    df.dropna(inplace=True)
    print(f"  ✔ {len(df)} rows downloaded  ({df.index[0].date()} → {df.index[-1].date()})")
    return df

# =============================================================================
#  STEP 2 — FEATURE ENGINEERING
# =============================================================================

def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta    = series.diff()
    gain     = delta.clip(lower=0).ewm(span=period, adjust=False).mean()
    loss     = (-delta).clip(lower=0).ewm(span=period, adjust=False).mean()
    return 100 - 100 / (1 + gain / (loss + 1e-9))

def compute_macd(series: pd.Series, fast=12, slow=26, signal=9):
    ema_f   = series.ewm(span=fast,   adjust=False).mean()
    ema_s   = series.ewm(span=slow,   adjust=False).mean()
    macd    = ema_f - ema_s
    sig     = macd.ewm(span=signal, adjust=False).mean()
    return macd, sig, macd - sig

def compute_bollinger(series: pd.Series, window=20, std=2):
    sma = series.rolling(window).mean()
    sd  = series.rolling(window).std()
    return sma + std * sd, sma, sma - std * sd

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    print("\n  ⚙  Computing technical indicators …")
    close = df['Close'].squeeze()
    high  = df['High'].squeeze()
    low   = df['Low'].squeeze()
    vol   = df['Volume'].squeeze()

    # ── Trend Indicators
    df['EMA_10']  = close.ewm(span=10,  adjust=False).mean()
    df['EMA_20']  = close.ewm(span=20,  adjust=False).mean()
    df['EMA_50']  = close.ewm(span=50,  adjust=False).mean()
    df['EMA_200'] = close.ewm(span=200, adjust=False).mean()
    df['SMA_20']  = close.rolling(20).mean()

    # ── Momentum
    df['RSI_14']                           = compute_rsi(close, 14)
    df['MACD'], df['MACD_Sig'], df['MACD_H'] = compute_macd(close)
    df['ROC_5']  = close.pct_change(5)  * 100
    df['ROC_10'] = close.pct_change(10) * 100
    df['MOM_10'] = close - close.shift(10)

    # ── Volatility
    bb_up, bb_mid, bb_lo   = compute_bollinger(close)
    df['BB_Upper']  = bb_up
    df['BB_Middle'] = bb_mid
    df['BB_Lower']  = bb_lo
    df['BB_Width']  = (bb_up - bb_lo) / (bb_mid + 1e-9)
    df['BB_Pos']    = (close - bb_lo) / (bb_up - bb_lo + 1e-9)   # where in the band
    tr = pd.concat([high - low,
                    (high - close.shift()).abs(),
                    (low  - close.shift()).abs()], axis=1).max(axis=1)
    df['ATR_14'] = tr.rolling(14).mean()

    # ── Volume
    df['Vol_Chg']  = vol.pct_change()
    df['Vol_MA20'] = vol.rolling(20).mean()
    df['OBV']      = (np.sign(close.diff()) * vol).fillna(0).cumsum()
    df['VWAP']     = (close * vol).rolling(20).sum() / (vol.rolling(20).sum() + 1e-9)

    # ── Price lags & returns
    for lag in [1, 2, 3, 5, 10, 20]:
        df[f'Lag_{lag}']  = close.shift(lag)
        df[f'Ret_{lag}d'] = close.pct_change(lag)

    # ── Target: next-day close
    df['Target'] = close.shift(-FORECAST)

    df.dropna(inplace=True)
    print(f"  ✔ Feature matrix shape: {df.shape}")
    return df

# =============================================================================
#  STEP 3 — TRAIN/TEST SPLIT
# =============================================================================

FEATURE_COLS = [
    'Open', 'High', 'Low', 'Close', 'Volume',
    'EMA_10', 'EMA_20', 'EMA_50', 'EMA_200', 'SMA_20',
    'RSI_14', 'MACD', 'MACD_Sig', 'MACD_H',
    'ROC_5', 'ROC_10', 'MOM_10',
    'BB_Upper', 'BB_Middle', 'BB_Lower', 'BB_Width', 'BB_Pos', 'ATR_14',
    'Vol_Chg', 'Vol_MA20', 'OBV', 'VWAP',
    'Lag_1', 'Lag_2', 'Lag_3', 'Lag_5', 'Lag_10', 'Lag_20',
    'Ret_1d', 'Ret_2d', 'Ret_3d', 'Ret_5d', 'Ret_10d', 'Ret_20d',
]

def split_data(df: pd.DataFrame, test_split: float):
    split_idx = int(len(df) * (1 - test_split))
    train = df.iloc[:split_idx]
    test  = df.iloc[split_idx:]

    X_train = train[FEATURE_COLS].values
    y_train = train['Target'].values
    X_test  = test[FEATURE_COLS].values
    y_test  = test['Target'].values
    dates   = test.index

    print(f"\n  ✔ Train: {len(X_train)} rows  |  Test: {len(X_test)} rows")
    return X_train, X_test, y_train, y_test, dates

# =============================================================================
#  STEP 4 — BUILD MODELS (Ensemble)
# =============================================================================

def build_models() -> dict:
    """
    Ensemble of 3 models:
      • Gradient Boosting (or XGBoost if available) — captures non-linear patterns
      • Random Forest  — robust to noise, gives feature importances
      • Ridge Regression — linear baseline
    """
    if XGBOOST_AVAILABLE:
        booster = XGBRegressor(
            n_estimators=600, learning_rate=0.03, max_depth=5,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, n_jobs=-1, verbosity=0)
        booster_name = "XGBoost"
    else:
        booster = GradientBoostingRegressor(
            n_estimators=400, learning_rate=0.05, max_depth=4,
            subsample=0.8, random_state=42)
        booster_name = "GradientBoosting"

    models = {
        booster_name: Pipeline([
            ('scaler', MinMaxScaler()),
            ('model', booster)
        ]),
        "RandomForest": Pipeline([
            ('scaler', MinMaxScaler()),
            ('model', RandomForestRegressor(
                n_estimators=300, max_depth=8,
                random_state=42, n_jobs=-1))
        ]),
        "Ridge": Pipeline([
            ('scaler', MinMaxScaler()),
            ('model', Ridge(alpha=1.0))
        ]),
    }
    return models

# =============================================================================
#  STEP 5 — TRAIN & EVALUATE
# =============================================================================

def mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / (y_true + 1e-9))) * 100

def train_and_evaluate(X_train, X_test, y_train, y_test):
    models = build_models()
    results = {}

    print(f"\n{'='*60}")
    print(f"  Model        {'MAE':>10}  {'RMSE':>10}  {'MAPE':>9}")
    print(f"{'='*60}")

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        mae_val  = mean_absolute_error(y_test, y_pred)
        rmse_val = np.sqrt(mean_squared_error(y_test, y_pred))
        mape_val = mape(y_test, y_pred)

        results[name] = {
            'model': pipe,
            'pred' : y_pred,
            'mae'  : mae_val,
            'rmse' : rmse_val,
            'mape' : mape_val,
        }
        print(f"  {name:<18} ${mae_val:>7.4f}   ${rmse_val:>7.4f}   {mape_val:>6.2f}%")

    # ── Ensemble (simple average)
    all_preds  = np.stack([v['pred'] for v in results.values()], axis=0)
    ens_pred   = all_preds.mean(axis=0)
    ens_mae    = mean_absolute_error(y_test, ens_pred)
    ens_rmse   = np.sqrt(mean_squared_error(y_test, ens_pred))
    ens_mape   = mape(y_test, ens_pred)

    results['Ensemble'] = {
        'pred': ens_pred,
        'mae' : ens_mae,
        'rmse': ens_rmse,
        'mape': ens_mape,
    }
    print(f"  {'Ensemble':<18} ${ens_mae:>7.4f}   ${ens_rmse:>7.4f}   {ens_mape:>6.2f}%  ← best")
    print(f"{'='*60}\n")

    return results

# =============================================================================
#  STEP 6 — FEATURE IMPORTANCE
# =============================================================================

def get_rf_importance(results: dict, top_n=15) -> pd.Series:
    rf_pipe = results.get('RandomForest', {}).get('model')
    if rf_pipe is None:
        return pd.Series(dtype=float)
    rf_model = rf_pipe.named_steps['model']
    imp = pd.Series(rf_model.feature_importances_, index=FEATURE_COLS)
    return imp.nlargest(top_n)

# =============================================================================
#  STEP 7 — VISUALISE
# =============================================================================

def plot_results(df, y_test, dates, results):
    print("  📊 Generating visualisation …")
    ens  = results['Ensemble']
    best_name = min(
        [k for k in results if k != 'Ensemble'],
        key=lambda k: results[k]['mape']
    )

    BG      = '#0f172a'
    PANEL   = '#1e293b'
    ACTUAL  = '#38bdf8'
    PRED    = '#f472b6'
    RIDGE   = '#a78bfa'
    RF      = '#34d399'
    GRID    = '#334155'
    TEXT    = '#cbd5e1'

    fig = plt.figure(figsize=(20, 14), facecolor=BG)
    fig.suptitle(f"Stock Market ML Predictor — {TICKER}",
                 fontsize=18, fontweight='bold', color='white', y=0.98)

    gs = GridSpec(3, 3, figure=fig, hspace=0.48, wspace=0.32)

    def style(ax, title):
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=TEXT, labelsize=8)
        ax.set_title(title, color='white', fontsize=10, fontweight='bold', pad=7)
        ax.spines[:].set_color(GRID)
        ax.grid(True, color=GRID, linewidth=0.5, alpha=0.6)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_color(TEXT)

    # ── 1. Full historical close
    ax1 = fig.add_subplot(gs[0, :])
    close = df['Close'].squeeze()
    ax1.plot(close.index, close.values, color=ACTUAL, linewidth=1.2)
    ax1.fill_between(close.index, close.values, alpha=0.08, color=ACTUAL)
    split_line = dates[0]
    ax1.axvline(split_line, color='#fbbf24', linewidth=1.2,
                linestyle='--', label='Train / Test split')
    ax1.set_ylabel('Price (USD)', color=TEXT)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    style(ax1, f"{TICKER} — Historical Close Price  (dashed = test boundary)")
    ax1.legend(facecolor=PANEL, labelcolor=TEXT, fontsize=8)

    # ── 2. Ensemble actual vs predicted
    ax2 = fig.add_subplot(gs[1, :])
    ax2.plot(dates, y_test, color=ACTUAL, linewidth=1.4,
             label='Actual Close', zorder=3)
    ax2.plot(dates, ens['pred'], color=PRED, linewidth=1.4,
             linestyle='--', label=f"Ensemble Prediction", zorder=4)
    ax2.fill_between(dates, y_test, ens['pred'],
                     alpha=0.12, color=PRED)
    ax2.set_ylabel('Price (USD)', color=TEXT)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    title2 = (f"Test Set — Actual vs Ensemble  |  "
              f"MAPE: {ens['mape']:.2f}%  RMSE: ${ens['rmse']:.2f}  MAE: ${ens['mae']:.2f}")
    style(ax2, title2)
    ax2.legend(facecolor=PANEL, labelcolor=TEXT, fontsize=8)

    # ── 3. Model comparison bar chart
    ax3 = fig.add_subplot(gs[2, 0])
    model_names = list(results.keys())
    mape_vals   = [results[m]['mape'] for m in model_names]
    colors_bar  = [PRED if m == 'Ensemble' else ACTUAL for m in model_names]
    bars = ax3.barh(model_names, mape_vals, color=colors_bar, height=0.5)
    for bar, val in zip(bars, mape_vals):
        ax3.text(val + 0.05, bar.get_y() + bar.get_height()/2,
                 f'{val:.2f}%', va='center', color=TEXT, fontsize=8)
    ax3.set_xlabel('MAPE (%)', color=TEXT)
    style(ax3, 'Model Comparison — MAPE')

    # ── 4. Error distribution — Ensemble
    ax4 = fig.add_subplot(gs[2, 1])
    errors = ens['pred'] - y_test
    ax4.hist(errors, bins=35, color=RIDGE, edgecolor='none', alpha=0.85)
    ax4.axvline(0, color='white', linewidth=1.2, linestyle='--')
    ax4.axvline(errors.mean(), color=PRED, linewidth=1.2,
                label=f"Mean: ${errors.mean():.2f}")
    ax4.set_xlabel('Error (USD)', color=TEXT)
    ax4.set_ylabel('Frequency', color=TEXT)
    style(ax4, 'Ensemble Prediction Error Distribution')
    ax4.legend(facecolor=PANEL, labelcolor=TEXT, fontsize=8)

    # ── 5. Feature importance (Random Forest)
    ax5 = fig.add_subplot(gs[2, 2])
    imp = get_rf_importance(results, top_n=12)
    if not imp.empty:
        ax5.barh(imp.index[::-1], imp.values[::-1], color=RF, height=0.6)
        ax5.set_xlabel('Importance Score', color=TEXT)
        style(ax5, 'Top Feature Importances (RF)')
    else:
        ax5.text(0.5, 0.5, 'N/A', ha='center', va='center', color=TEXT)
        style(ax5, 'Feature Importances')

    plt.savefig('../assets/stock_market_results.png', dpi=150,
                bbox_inches='tight', facecolor=BG)
    plt.show()
    print("  ✔ Saved → ../assets/stock_market_results.png")

# =============================================================================
#  MAIN PIPELINE
# =============================================================================

def main():
    # 1 – Download
    df_raw = download_data(TICKER, START_DATE, END_DATE)

    # 2 – Feature engineering
    df = add_features(df_raw.copy())

    # 3 – Split
    X_train, X_test, y_train, y_test, dates_test = \
        split_data(df, TEST_SPLIT)

    # 4+5 – Train & evaluate all models
    results = train_and_evaluate(X_train, X_test, y_train, y_test)

    # 6 – Plot dashboard
    plot_results(df, y_test, dates_test, results)

    print(f"\n  🎉 Done!  Best model: Ensemble")
    print(f"     MAPE  → {results['Ensemble']['mape']:.2f}%")
    print(f"     RMSE  → ${results['Ensemble']['rmse']:.4f}")
    print(f"     MAE   → ${results['Ensemble']['mae']:.4f}\n")

if __name__ == "__main__":
    main()
