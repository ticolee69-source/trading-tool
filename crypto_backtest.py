"""
Crypto vs Stocks comparison backtest.
Runs identical ML + P&L tests on crypto and stocks, compares results.
Uses BTC as the market reference (equivalent of SPY for crypto).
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

CRYPTO_TICKERS = [
    "BTC-USD", "ETH-USD", "SOL-USD", "BNB-USD", "XRP-USD",
    "ADA-USD", "AVAX-USD", "DOGE-USD", "LINK-USD", "MATIC-USD",
    "DOT-USD", "UNI-USD", "ATOM-USD", "LTC-USD", "BCH-USD",
]

STOCK_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "META", "NFLX",
    "AMD", "INTC", "JPM", "GS", "WMT", "KO", "XOM",
]

FEATURE_COLS = [
    "RSI", "SMA20_ratio", "SMA50_ratio", "SMA200_ratio",
    "MACD_spread", "BB_pos", "Vol_ratio", "ROC5", "ROC20",
    "OBV_norm", "Stoch_K", "ATR_ratio", "Range_52w", "RS_vs_REF"
]

STARTING_CASH  = 10_000
POSITION_SIZE  = 1_000
HOLD_DAYS      = 5


def build_features(df, ref_close):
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
    out["ATR_ratio"]    = tr.rolling(14).mean() / close

    h52 = high.rolling(252).max()
    l52 = low.rolling(252).min()
    out["Range_52w"]    = (close - l52) / (h52 - l52 + 1e-10)

    ref_a = ref_close.reindex(close.index, method="ffill")
    out["RS_vs_REF"]    = close.pct_change(20) - ref_a.pct_change(20)

    out["close"]        = close
    out["future_ret"]   = (close.shift(-5) - close) / close * 100
    out["target"]       = (close.shift(-5) > close).astype(int)
    return out.dropna()


def fetch_group(tickers, ref_close, label):
    print(f"  Fetching {label}...")
    frames = {}
    for ticker in tickers:
        try:
            df = yf.download(ticker, period="2y", auto_adjust=True, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = add_indicators(df)
            features = build_features(df, ref_close)
            if len(features) > 100:
                frames[ticker] = features
        except Exception:
            pass
        time.sleep(0.2)
    print(f"    Got {len(frames)}/{len(tickers)} tickers")
    return frames


def ml_accuracy(frames):
    all_data = pd.concat(frames.values()).sort_index().iloc[::5]
    X = all_data[FEATURE_COLS].values
    y = all_data["target"].values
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


def pnl_sim(frames, confidence=0.55):
    all_data = pd.concat(frames.values()).sort_index()
    weekly   = all_data.iloc[::5].copy()
    split    = int(len(weekly) * 0.70)
    train    = weekly.iloc[:split]
    test     = weekly.iloc[split:]

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model",  GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42
        ))
    ])
    model.fit(train[FEATURE_COLS].values, train["target"].values)
    probs = model.predict_proba(test[FEATURE_COLS].values)[:, 1]

    test = test.copy()
    test["prob"] = probs
    trades = test[test["prob"] >= confidence]

    wins, losses = [], []
    equity = STARTING_CASH
    equity_curve = [equity]

    for _, row in trades.iterrows():
        ret = float(row["future_ret"])
        equity += POSITION_SIZE * ret / 100
        equity_curve.append(equity)
        (wins if ret > 0 else losses).append(ret)

    n  = len(trades)
    wr = len(wins) / n * 100 if n else 0
    aw = np.mean(wins)   if wins   else 0
    al = np.mean(losses) if losses else 0
    pf = sum(wins) / abs(sum(losses)) if losses and sum(losses) != 0 else 999
    ev = (wr/100 * aw) + ((1 - wr/100) * al)

    peak = equity_curve[0]
    mdd  = max((peak - v) / peak for v in equity_curve) * 100
    for v in equity_curve:
        if v > peak:
            peak = v

    total_ret = (equity - STARTING_CASH) / STARTING_CASH * 100

    return {
        "trades": n, "win_rate": round(wr, 1),
        "avg_win": round(aw, 2), "avg_loss": round(al, 2),
        "profit_factor": round(pf, 2), "ev": round(ev, 3),
        "total_ret": round(total_ret, 1), "max_dd": round(mdd, 1),
        "equity": round(equity, 2),
    }


def buy_and_hold_ret(ticker):
    df = yf.download(ticker, period="2y", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    close = df["Close"].squeeze()
    split = int(len(close) * 0.70)
    return round((float(close.iloc[-1]) - float(close.iloc[split])) / float(close.iloc[split]) * 100, 1)


if __name__ == "__main__":
    print("Fetching reference assets (SPY + BTC)...")
    spy_df = yf.download("SPY", period="2y", auto_adjust=True, progress=False)
    if isinstance(spy_df.columns, pd.MultiIndex):
        spy_df.columns = spy_df.columns.get_level_values(0)
    spy_close = spy_df["Close"].squeeze()

    btc_df = yf.download("BTC-USD", period="2y", auto_adjust=True, progress=False)
    if isinstance(btc_df.columns, pd.MultiIndex):
        btc_df.columns = btc_df.columns.get_level_values(0)
    btc_close = btc_df["Close"].squeeze()

    print("\nFetching tickers...")
    stock_frames = fetch_group(STOCK_TICKERS, spy_close, "Stocks")
    crypto_frames = fetch_group(CRYPTO_TICKERS, btc_close, "Crypto")

    print("\nRunning ML accuracy tests...")
    stock_acc  = ml_accuracy(stock_frames)
    crypto_acc = ml_accuracy(crypto_frames)

    print("\nRunning P&L simulations...")
    stock_pnl  = pnl_sim(stock_frames,  confidence=0.55)
    crypto_pnl = pnl_sim(crypto_frames, confidence=0.55)

    spy_bh = buy_and_hold_ret("SPY")
    btc_bh = buy_and_hold_ret("BTC-USD")

    print("\n" + "=" * 68)
    print(f"  {'Metric':<28} {'STOCKS':>16}   {'CRYPTO':>16}")
    print("=" * 68)
    print(f"  {'ML Accuracy':<28} {stock_acc:>15}%   {crypto_acc:>15}%")
    print(f"  {'Trades taken':<28} {stock_pnl['trades']:>16}   {crypto_pnl['trades']:>16}")
    print(f"  {'Win rate':<28} {stock_pnl['win_rate']:>15}%   {crypto_pnl['win_rate']:>15}%")
    print(f"  {'Avg win':<28} {stock_pnl['avg_win']:>+15.2f}%   {crypto_pnl['avg_win']:>+15.2f}%")
    print(f"  {'Avg loss':<28} {stock_pnl['avg_loss']:>+15.2f}%   {crypto_pnl['avg_loss']:>+15.2f}%")
    print(f"  {'Profit factor':<28} {stock_pnl['profit_factor']:>16}   {crypto_pnl['profit_factor']:>16}")
    print(f"  {'Expected value / trade':<28} {stock_pnl['ev']:>+15.3f}%   {crypto_pnl['ev']:>+15.3f}%")
    print(f"  {'Strategy total return':<28} {stock_pnl['total_ret']:>+15.1f}%   {crypto_pnl['total_ret']:>+15.1f}%")
    print(f"  {'Buy & Hold return':<28} {spy_bh:>+15.1f}%   {btc_bh:>+15.1f}%")
    print(f"  {'Max drawdown':<28} {stock_pnl['max_dd']:>15.1f}%   {crypto_pnl['max_dd']:>15.1f}%")
    print(f"  {'Final portfolio ($10k start)':<28} ${stock_pnl['equity']:>14}   ${crypto_pnl['equity']:>14}")
    print("=" * 68)
    print(f"\n  Winner: ", end="")
    if crypto_pnl['total_ret'] > stock_pnl['total_ret']:
        print(f"CRYPTO (+{crypto_pnl['total_ret']}% vs stocks +{stock_pnl['total_ret']}%)")
    else:
        print(f"STOCKS (+{stock_pnl['total_ret']}% vs crypto +{crypto_pnl['total_ret']}%)")
