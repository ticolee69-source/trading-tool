"""
Test whether focusing on individual sectors improves ML accuracy.
Trains and tests a model per sector, compares to the all-sector baseline.
"""

import time
import numpy as np
import yfinance as yf
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from main import add_indicators

SECTORS = {
    "Technology":  ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "NFLX", "AMD", "INTC", "TSLA", "PLTR", "ARKK"],
    "Finance":     ["JPM", "GS", "WMT", "BRK-B", "BAC", "V", "MA"],
    "Energy":      ["XOM", "CVX", "COP", "SLB", "MPC", "PSX", "OXY"],
    "Consumer":    ["WMT", "TGT", "COST", "NKE", "KO", "PEP", "MCD", "SBUX"],
    "Healthcare":  ["PFE", "JNJ", "UNH", "ABBV", "MRK", "LLY", "CVS"],
    "All 30":      ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "META", "NFLX",
                    "AMD", "INTC", "DIS", "BA", "JPM", "GS", "WMT", "TGT",
                    "COST", "NKE", "KO", "PEP", "PFE", "JNJ", "XOM", "CVX",
                    "SPY", "QQQ", "GLD", "ARKK", "PLTR", "BABA"],
}

FEATURE_COLS = [
    "RSI", "SMA20_ratio", "SMA50_ratio", "SMA200_ratio",
    "MACD_spread", "BB_pos", "Vol_ratio", "ROC5", "ROC20",
    "OBV_norm", "Stoch_K", "ATR_ratio", "Range_52w", "RS_vs_SPY"
]


def build_features(df: pd.DataFrame, spy_close: pd.Series) -> pd.DataFrame:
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

    high_52 = high.rolling(252).max()
    low_52  = low.rolling(252).min()
    out["Range_52w"]  = (close - low_52) / (high_52 - low_52 + 1e-10)

    spy_aligned = spy_close.reindex(close.index, method="ffill")
    out["RS_vs_SPY"]  = close.pct_change(20) - spy_aligned.pct_change(20)

    out["target"] = (close.shift(-5) > close).astype(int)
    return out.dropna()


def fetch_tickers(tickers, spy_close):
    frames = {}
    for ticker in tickers:
        try:
            df = yf.download(ticker, period="2y", auto_adjust=True, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = add_indicators(df)
            features = build_features(df, spy_close)
            if len(features) > 60:
                frames[ticker] = features
        except Exception:
            pass
        time.sleep(0.2)
    return frames


def test_sector(frames):
    if not frames:
        return None, 0

    all_data = pd.concat(frames.values()).sort_index().iloc[::5]
    X = all_data[FEATURE_COLS].values
    y = all_data["target"].values

    if len(X) < 100:
        return None, 0

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42))
    ])

    tscv = TimeSeriesSplit(n_splits=5)
    scores = []
    for train_idx, test_idx in tscv.split(X):
        model.fit(X[train_idx], y[train_idx])
        scores.append(accuracy_score(y[test_idx], model.predict(X[test_idx])))

    return round(np.mean(scores) * 100, 1), len(X)


if __name__ == "__main__":
    print("Fetching SPY reference data...")
    spy_df = yf.download("SPY", period="2y", auto_adjust=True, progress=False)
    if isinstance(spy_df.columns, pd.MultiIndex):
        spy_df.columns = spy_df.columns.get_level_values(0)
    spy_close = spy_df["Close"].squeeze()

    print("\nRunning sector-by-sector ML backtest...\n")
    print(f"{'Sector':<14} {'Tickers':>8} {'Samples':>9} {'Accuracy':>10}")
    print("-" * 46)

    results = []
    seen = set()

    for sector, tickers in SECTORS.items():
        unique = [t for t in tickers if t not in seen or sector == "All 30"]
        print(f"  Fetching {sector}...", end="\r")
        frames = fetch_tickers(unique, spy_close)
        acc, n_samples = test_sector(frames)
        if acc:
            results.append((sector, len(frames), n_samples, acc))
            if sector != "All 30":
                seen.update(unique)

    results.sort(key=lambda x: -x[3])
    for sector, n_tickers, n_samples, acc in results:
        bar = "#" * int((acc - 45) * 2)
        print(f"{sector:<14} {n_tickers:>8} {n_samples:>9}    {acc}%  {bar}")

    print("\nHighest accuracy sector = best focus area for live trading.")
