"""
P&L Backtest — the only metric that matters.

Simulates $10,000 portfolio trading our ML signals.
Measures: win rate, avg win, avg loss, profit factor,
expected value per trade, total return vs SPY buy-and-hold,
Sharpe ratio, and max drawdown.

Trains on first 70% of data, tests on last 30% (no cheating).
"""

import time
import numpy as np
import yfinance as yf
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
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
    "OBV_norm", "Stoch_K", "ATR_ratio", "Range_52w", "RS_vs_SPY"
]

STARTING_CASH    = 10_000
POSITION_SIZE    = 1_000   # per trade
HOLD_DAYS        = 5       # exit after 5 trading days


def build_features(df, spy_close, regime):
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

    spy_a = spy_close.reindex(close.index, method="ffill")
    out["RS_vs_SPY"]    = close.pct_change(20) - spy_a.pct_change(20)

    out["close"]        = close
    out["target"]       = (close.shift(-5) > close).astype(int)
    out["future_ret"]   = (close.shift(-5) - close) / close * 100
    return out.dropna()


def fetch_all(spy_close, regime):
    frames = {}
    for ticker in TICKERS:
        try:
            df = yf.download(ticker, period="2y", auto_adjust=True, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = add_indicators(df)
            features = build_features(df, spy_close, regime)
            if len(features) > 100:
                frames[ticker] = features
        except Exception:
            pass
        time.sleep(0.3)
    return frames


def sharpe(returns: list[float]) -> float:
    r = np.array(returns)
    if r.std() == 0:
        return 0.0
    return round(r.mean() / r.std() * np.sqrt(52), 2)


def max_drawdown(equity_curve: list[float]) -> float:
    peak = equity_curve[0]
    worst = 0.0
    for v in equity_curve:
        if v > peak:
            peak = v
        dd = (peak - v) / peak
        if dd > worst:
            worst = dd
    return round(worst * 100, 1)


def run_pnl(frames, confidence_threshold=0.0):
    all_data = pd.concat(frames.values()).sort_index()
    weekly   = all_data.iloc[::5].copy()

    split = int(len(weekly) * 0.70)
    train = weekly.iloc[:split]
    test  = weekly.iloc[split:]

    X_train = train[FEATURE_COLS].values
    y_train = train["target"].values
    X_test  = test[FEATURE_COLS].values

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model",  GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42
        ))
    ])
    model.fit(X_train, y_train)

    probs      = model.predict_proba(X_test)[:, 1]
    test       = test.copy()
    test["prob"]   = probs
    test["signal"] = np.where(probs >= confidence_threshold, "BUY",
                     np.where(probs <= (1 - confidence_threshold), "SELL", "HOLD"))

    # Only trade BUY signals (no shorting for simplicity)
    trades = test[test["signal"] == "BUY"].copy()

    wins, losses = [], []
    equity = STARTING_CASH
    equity_curve = [equity]
    weekly_returns = []

    for _, row in trades.iterrows():
        ret = float(row["future_ret"])
        pnl = POSITION_SIZE * ret / 100
        equity += pnl
        equity_curve.append(equity)
        weekly_returns.append(ret)
        if ret > 0:
            wins.append(ret)
        else:
            losses.append(ret)

    n_trades   = len(trades)
    win_rate   = len(wins) / n_trades * 100 if n_trades else 0
    avg_win    = np.mean(wins)    if wins   else 0
    avg_loss   = np.mean(losses)  if losses else 0
    profit_f   = (sum(wins) / abs(sum(losses))) if losses and sum(losses) != 0 else float("inf")
    exp_value  = (win_rate/100 * avg_win) + ((1 - win_rate/100) * avg_loss)
    total_ret  = (equity - STARTING_CASH) / STARTING_CASH * 100
    sh         = sharpe(weekly_returns)
    mdd        = max_drawdown(equity_curve)

    return {
        "n_trades":   n_trades,
        "win_rate":   round(win_rate, 1),
        "avg_win":    round(avg_win, 2),
        "avg_loss":   round(avg_loss, 2),
        "profit_factor": round(profit_f, 2),
        "exp_value":  round(exp_value, 3),
        "total_ret":  round(total_ret, 1),
        "sharpe":     sh,
        "max_dd":     mdd,
        "equity":     round(equity, 2),
    }


def spy_buy_and_hold(test_period_days=130):
    df = yf.download("SPY", period="2y", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    close = df["Close"].squeeze()
    entry = float(close.iloc[-test_period_days])
    exit_ = float(close.iloc[-1])
    return round((exit_ - entry) / entry * 100, 1)


if __name__ == "__main__":
    print("Fetching data...")
    spy_df = yf.download("SPY", period="2y", auto_adjust=True, progress=False)
    if isinstance(spy_df.columns, pd.MultiIndex):
        spy_df.columns = spy_df.columns.get_level_values(0)
    spy_close = spy_df["Close"].squeeze()
    regime = get_spy_regime_series("2y")

    print("Downloading 30 tickers...")
    frames = fetch_all(spy_close, regime)
    print(f"Got {len(frames)} tickers\n")

    spy_ret = spy_buy_and_hold()

    print("=" * 62)
    print(f"  P&L BACKTEST — $10,000 portfolio, $1,000 per BUY signal")
    print(f"  Training: first 70% of data | Testing: last 30%")
    print("=" * 62)

    thresholds = [0.50, 0.53, 0.55, 0.57, 0.60]
    print(f"\n{'Confidence':>11} {'Trades':>7} {'Win%':>6} {'AvgWin':>8} {'AvgLoss':>9} "
          f"{'ProfFact':>9} {'EV/trade':>9} {'Return':>8} {'Sharpe':>7} {'MaxDD':>7}")
    print("-" * 100)

    for thresh in thresholds:
        r = run_pnl(frames, thresh)
        label = f">= {int(thresh*100)}%" if thresh > 0.50 else "any (50%+)"
        print(f"{label:>11} {r['n_trades']:>7} {r['win_rate']:>5}% {r['avg_win']:>+7.2f}%"
              f" {r['avg_loss']:>+8.2f}% {r['profit_factor']:>9.2f} {r['exp_value']:>+8.3f}%"
              f" {r['total_ret']:>+7.1f}% {r['sharpe']:>7.2f} {r['max_dd']:>6.1f}%")

    print(f"\n  SPY buy-and-hold over same test period: {spy_ret:+.1f}%")
    print(f"  Starting capital: $10,000")
    print("=" * 62)
    print("\nKey metrics explained:")
    print("  Profit Factor > 1.0  = strategy makes money overall")
    print("  EV/trade > 0         = positive expected value per trade")
    print("  Sharpe > 1.0         = good risk-adjusted returns")
    print("  Max Drawdown         = worst peak-to-trough loss")
