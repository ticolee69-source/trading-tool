"""
ML backtester v4.
Adds VIX, Treasury yield, and earnings proximity as features.
"""

import time
import numpy as np
import yfinance as yf
import pandas as pd
from datetime import timedelta
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from main import add_indicators
from macro import get_spy_regime_series

TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "META", "NFLX",
    "AMD", "INTC", "DIS", "BA", "JPM", "GS", "WMT", "TGT",
    "COST", "NKE", "KO", "PEP", "PFE", "JNJ", "XOM", "CVX",
    "SPY", "QQQ", "GLD", "ARKK", "PLTR", "BABA"
]

FEATURE_COLS = [
    "RSI", "SMA20_ratio", "SMA50_ratio", "SMA200_ratio",
    "MACD_spread", "BB_pos", "Vol_ratio", "ROC5", "ROC20",
    "OBV_norm", "Stoch_K", "ATR_ratio", "Range_52w", "RS_vs_SPY",
    "regime", "VIX", "VIX_MA_ratio", "TNX", "near_earnings"
]


def build_features(df, spy_close, regime, vix, tnx, earnings_dates=None):
    close = df["Close"]
    high  = df["High"]
    low   = df["Low"]
    out   = pd.DataFrame(index=df.index)

    out["RSI"]          = df["RSI"]
    out["SMA20_ratio"]  = close / df["SMA20"] - 1
    out["SMA50_ratio"]  = close / df["SMA50"] - 1
    out["SMA200_ratio"] = close / df["SMA200"] - 1
    bb_range = (df["BB_upper"] - df["BB_lower"]).replace(0, np.nan)
    out["MACD_spread"]  = (df["MACD"] - df["Signal"]) / close
    out["BB_pos"]       = (close - df["BB_lower"]) / bb_range
    out["Vol_ratio"]    = df["Vol_ratio"]
    out["ROC5"]         = df["ROC5"]
    out["ROC20"]        = close.pct_change(20) * 100
    out["OBV_norm"]     = df["OBV_trend"] / df["Volume"].rolling(20).mean()
    out["Stoch_K"]      = df["Stoch_K"]

    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low  - close.shift(1)).abs()
    ], axis=1).max(axis=1)
    out["ATR_ratio"]  = tr.rolling(14).mean() / close

    h52 = high.rolling(252).max()
    l52 = low.rolling(252).min()
    out["Range_52w"]  = (close - l52) / (h52 - l52 + 1e-10)

    spy_a = spy_close.reindex(close.index, method="ffill")
    out["RS_vs_SPY"]  = close.pct_change(20) - spy_a.pct_change(20)

    out["regime"]     = regime.reindex(close.index, method="ffill").fillna(0)

    # VIX: raw level + ratio to its 20-day MA (spike detection)
    vix_a = vix.reindex(close.index, method="ffill")
    out["VIX"]        = vix_a
    out["VIX_MA_ratio"] = vix_a / vix_a.rolling(20).mean()

    # 10-year Treasury yield
    tnx_a = tnx.reindex(close.index, method="ffill")
    out["TNX"]        = tnx_a
    out["TNX_delta"]  = tnx_a.diff(10)   # rising rates = bearish for growth

    # Earnings proximity: 1 if within 14 days of an earnings date, else 0
    out["near_earnings"] = 0
    if earnings_dates:
        for date in out.index:
            for ed in earnings_dates:
                if abs((date - ed).days) <= 14:
                    out.loc[date, "near_earnings"] = 1
                    break

    out["target"] = (close.shift(-5) > close).astype(int)
    return out.dropna()


def fetch_macro():
    print("Fetching macro data: VIX + 10Y Treasury yield...")
    vix_df = yf.download("^VIX", period="2y", auto_adjust=True, progress=False)
    if isinstance(vix_df.columns, pd.MultiIndex):
        vix_df.columns = vix_df.columns.get_level_values(0)
    vix = vix_df["Close"].squeeze()

    tnx_df = yf.download("^TNX", period="2y", auto_adjust=True, progress=False)
    if isinstance(tnx_df.columns, pd.MultiIndex):
        tnx_df.columns = tnx_df.columns.get_level_values(0)
    tnx = tnx_df["Close"].squeeze()

    return vix, tnx


def get_earnings_dates(ticker):
    try:
        hist = yf.Ticker(ticker).earnings_dates
        if hist is not None and len(hist) > 0:
            return [d.to_pydatetime().replace(tzinfo=None) for d in hist.index]
    except Exception:
        pass
    return []


def fetch_all(spy_close, regime, vix, tnx):
    print("Downloading 2 years of stock data...")
    frames = {}
    for ticker in TICKERS:
        try:
            df = yf.download(ticker, period="2y", auto_adjust=True, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = add_indicators(df)
            earnings = get_earnings_dates(ticker)
            features = build_features(df, spy_close, regime, vix, tnx, earnings)
            if len(features) > 60:
                frames[ticker] = features
        except Exception:
            pass
        time.sleep(0.3)
    print(f"  Got {len(frames)} tickers\n")
    return frames


def cv_accuracy(X, y):
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model",  GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42
        ))
    ])
    tscv = TimeSeriesSplit(n_splits=5)
    scores = []
    for train_idx, test_idx in tscv.split(X):
        model.fit(X[train_idx], y[train_idx])
        scores.append(accuracy_score(y[test_idx], model.predict(X[test_idx])))
    return round(np.mean(scores) * 100, 1)


def run(frames):
    all_data = pd.concat(frames.values()).sort_index().iloc[::5]
    y = all_data["target"].values

    base_cols = [c for c in FEATURE_COLS if c not in ("VIX", "VIX_MA_ratio", "TNX", "near_earnings", "regime")]
    combos = {
        "Baseline (14 tech features)":        base_cols,
        "+ Regime":                            base_cols + ["regime"],
        "+ VIX":                               base_cols + ["VIX", "VIX_MA_ratio"],
        "+ TNX (yields)":                      base_cols + ["TNX"],
        "+ Earnings filter":                   base_cols + ["near_earnings"],
        "ALL features":                        [c for c in FEATURE_COLS if c in all_data.columns],
    }

    print(f"{'Feature set':<35} {'Accuracy':>10}   {'vs baseline'}")
    print("-" * 58)

    baseline_acc = None
    for label, cols in combos.items():
        available = [c for c in cols if c in all_data.columns]
        X = all_data[available].values
        acc = cv_accuracy(X, y)
        delta = f"  {acc - baseline_acc:+.1f}%" if baseline_acc else ""
        if baseline_acc is None:
            baseline_acc = acc
        print(f"{label:<35} {acc}%{delta}")

    # Earnings proximity breakdown
    if "near_earnings" in all_data.columns:
        near  = all_data[all_data["near_earnings"] == 1]
        far   = all_data[all_data["near_earnings"] == 0]
        all_cols = [c for c in FEATURE_COLS if c in all_data.columns and c != "near_earnings"]
        acc_near = cv_accuracy(near[all_cols].values, near["target"].values) if len(near) > 80 else None
        acc_far  = cv_accuracy(far[all_cols].values,  far["target"].values)  if len(far)  > 80 else None
        print(f"\nAccuracy near earnings:  {acc_near}%  ({len(near)} samples)" if acc_near else "")
        print(f"Accuracy away earnings:  {acc_far}%   ({len(far)} samples)"  if acc_far  else "")
        if acc_near and acc_far:
            print(f"  --> Skip near-earnings signals: saves {round(acc_far - acc_near, 1)}% accuracy")


if __name__ == "__main__":
    spy_df = yf.download("SPY", period="2y", auto_adjust=True, progress=False)
    if isinstance(spy_df.columns, pd.MultiIndex):
        spy_df.columns = spy_df.columns.get_level_values(0)
    spy_close = spy_df["Close"].squeeze()
    regime = get_spy_regime_series("2y")

    vix, tnx = fetch_macro()
    frames = fetch_all(spy_close, regime, vix, tnx)
    run(frames)
