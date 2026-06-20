"""
Advanced P&L optimizer — stop losses, hold periods, Kelly sizing.
Trains on first 70% per ticker, tests on last 30%.
"""

import time
import numpy as np
import yfinance as yf
import pandas as pd
from itertools import product
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from main import add_indicators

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

STARTING_CASH = 10_000
POSITION_SIZE = 1_000


def make_features(df, spy_close):
    close = df["Close"]; high = df["High"]; low = df["Low"]
    out = pd.DataFrame(index=df.index)
    out["RSI"]          = df["RSI"]
    out["SMA20_ratio"]  = close / df["SMA20"] - 1
    out["SMA50_ratio"]  = close / df["SMA50"] - 1
    out["SMA200_ratio"] = close / df["SMA200"] - 1
    bb = (df["BB_upper"] - df["BB_lower"]).replace(0, np.nan)
    out["MACD_spread"]  = (df["MACD"] - df["Signal"]) / close
    out["BB_pos"]       = (close - df["BB_lower"]) / bb
    out["Vol_ratio"]    = df["Vol_ratio"]
    out["ROC5"]         = df["ROC5"]
    out["ROC20"]        = close.pct_change(20) * 100
    out["OBV_norm"]     = df["OBV_trend"] / df["Volume"].rolling(20).mean()
    out["Stoch_K"]      = df["Stoch_K"]
    tr = pd.concat([high - low, (high - close.shift(1)).abs(),
                    (low - close.shift(1)).abs()], axis=1).max(axis=1)
    out["ATR_ratio"]    = tr.rolling(14).mean() / close
    h52 = high.rolling(252).max(); l52 = low.rolling(252).min()
    out["Range_52w"]    = (close - l52) / (h52 - l52 + 1e-10)
    spy_a = spy_close.reindex(close.index, method="ffill")
    out["RS_vs_SPY"]    = close.pct_change(20) - spy_a.pct_change(20)
    out["close_price"]  = close
    out["target"]       = (close.shift(-5) > close).astype(int)
    return out.dropna()


def simulate_exit(raw_df, entry_date, entry_price, hold_days, stop_loss, take_profit):
    """Walk forward day by day checking stop/target. Returns actual % return."""
    dates = raw_df.index.tolist()
    try:
        i = dates.index(entry_date) + 1
    except ValueError:
        return None

    for d in range(hold_days):
        idx = i + d
        if idx >= len(dates):
            break
        day_low   = float(raw_df["Low"].iloc[idx])
        day_high  = float(raw_df["High"].iloc[idx])
        day_close = float(raw_df["Close"].iloc[idx])

        if stop_loss and day_low <= entry_price * (1 - stop_loss):
            return -stop_loss * 100
        if take_profit and day_high >= entry_price * (1 + take_profit):
            return take_profit * 100

    exit_idx = min(i + hold_days - 1, len(dates) - 1)
    return (float(raw_df["Close"].iloc[exit_idx]) - entry_price) / entry_price * 100


def fetch_all(spy_close):
    raw, feats = {}, {}
    for ticker in TICKERS:
        try:
            df = yf.download(ticker, period="2y", auto_adjust=True, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df_ind = add_indicators(df.copy())
            f = make_features(df_ind, spy_close)
            if len(f) > 100:
                raw[ticker] = df
                feats[ticker] = f
        except Exception:
            pass
        time.sleep(0.25)
    return raw, feats


def build_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model",  GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42))
    ])


def run_sim(raw, feats, hold_days=5, stop_loss=None, take_profit=None,
            confidence=0.55, use_kelly=False):
    """Pool training across all tickers, simulate trades on test period."""

    # Build pooled train set (first 70% of each ticker's weekly samples)
    train_X, train_y = [], []
    test_signals = []  # list of (ticker, date, entry_price, prob)

    for ticker, df in feats.items():
        weekly = df.iloc[::5]
        split  = int(len(weekly) * 0.70)
        train_X.append(weekly.iloc[:split][FEATURE_COLS].values)
        train_y.append(weekly.iloc[:split]["target"].values)

    train_X = np.vstack(train_X)
    train_y = np.concatenate(train_y)

    model = build_model()
    model.fit(train_X, train_y)

    # Generate test signals per ticker
    for ticker, df in feats.items():
        weekly = df.iloc[::5]
        split  = int(len(weekly) * 0.70)
        test   = weekly.iloc[split:]
        if len(test) == 0:
            continue
        probs = model.predict_proba(test[FEATURE_COLS].values)[:, 1]
        for (date, _), prob, (_, row) in zip(
            test.iterrows(), probs, test.iterrows()
        ):
            if prob >= confidence:
                test_signals.append((ticker, date, float(row["close_price"]), prob))

    # Simulate trades
    wins, losses, equity = [], [], STARTING_CASH
    equity_curve = [equity]

    # Estimate early win/loss stats for Kelly (from training predictions)
    train_probs = model.predict_proba(train_X)[:, 1]
    tw = [1 for p, t in zip(train_probs, train_y) if p >= confidence and t == 1]
    tl = [1 for p, t in zip(train_probs, train_y) if p >= confidence and t == 0]
    est_wr  = len(tw) / max(len(tw) + len(tl), 1)
    est_avg_win  = (take_profit * 100) if take_profit else 3.5
    est_avg_loss = (stop_loss  * 100) if stop_loss  else 3.2

    for ticker, date, entry_price, prob in sorted(test_signals, key=lambda x: x[1]):
        if ticker not in raw:
            continue
        ret = simulate_exit(raw[ticker], date, entry_price, hold_days, stop_loss, take_profit)
        if ret is None:
            continue

        if use_kelly:
            b   = est_avg_win / max(est_avg_loss, 0.01)
            k   = (est_wr * b - (1 - est_wr)) / b
            pos = equity * max(0.02, min(k / 2, 0.20))
        else:
            pos = POSITION_SIZE

        pos = min(pos, equity * 0.25)
        equity += pos * ret / 100
        equity_curve.append(equity)
        (wins if ret > 0 else losses).append(ret)

    n = len(wins) + len(losses)
    if n == 0:
        return None

    wr = len(wins) / n * 100
    aw = np.mean(wins)   if wins   else 0
    al = np.mean(losses) if losses else 0
    pf = sum(wins) / abs(sum(losses)) if losses and sum(losses) != 0 else 999

    peak = equity_curve[0]
    mdd  = 0.0
    for v in equity_curve:
        if v > peak: peak = v
        mdd = max(mdd, (peak - v) / peak)

    return {
        "trades": n, "win_rate": round(wr, 1),
        "avg_win": round(aw, 2), "avg_loss": round(al, 2),
        "profit_factor": round(pf, 2),
        "ev": round((wr/100 * aw) + ((1 - wr/100) * al), 3),
        "total_ret": round((equity - STARTING_CASH) / STARTING_CASH * 100, 1),
        "max_dd": round(mdd * 100, 1), "equity": round(equity, 2),
    }


if __name__ == "__main__":
    print("Fetching SPY...")
    spy_df = yf.download("SPY", period="2y", auto_adjust=True, progress=False)
    if isinstance(spy_df.columns, pd.MultiIndex):
        spy_df.columns = spy_df.columns.get_level_values(0)
    spy_close = spy_df["Close"].squeeze()
    spy_prices = spy_df["Close"].tolist()
    spy_split  = int(len(spy_prices) * 0.70)
    spy_bh     = round((spy_prices[-1] - spy_prices[spy_split]) / spy_prices[spy_split] * 100, 1)

    print("Fetching 30 tickers...")
    raw, feats = fetch_all(spy_close)
    print(f"Got {len(raw)} tickers\n")

    # ── PHASE 1: Hold period ────────────────────────────────────────────────
    print("=" * 72)
    print("  PHASE 1 — Best hold period  (no stops, flat $1k/trade, conf 55%)")
    print("=" * 72)
    print(f"{'Hold':>6} {'Trades':>7} {'Win%':>6} {'AvgW':>7} {'AvgL':>7} {'PF':>6} {'Return':>8} {'MaxDD':>7}")
    print("-" * 62)
    best_hold, best_hold_ret = 5, -999
    for hd in [3, 5, 7, 10, 14]:
        r = run_sim(raw, feats, hold_days=hd, confidence=0.55)
        if r:
            print(f"{hd:>6}d {r['trades']:>7} {r['win_rate']:>5}%"
                  f" {r['avg_win']:>+6.2f}% {r['avg_loss']:>+6.2f}%"
                  f" {r['profit_factor']:>6.2f} {r['total_ret']:>+7.1f}% {r['max_dd']:>6.1f}%")
            if r["total_ret"] > best_hold_ret:
                best_hold_ret = r["total_ret"]
                best_hold = hd
    print(f"\n  Best hold period: {best_hold} days | SPY B&H: {spy_bh:+.1f}%")

    # ── PHASE 2: Stop loss + take profit ────────────────────────────────────
    print("\n" + "=" * 72)
    print(f"  PHASE 2 — Stop + Target combos  (hold={best_hold}d, conf=55%)")
    print("=" * 72)
    print(f"{'Stop':>6} {'Target':>7} {'Trades':>7} {'Win%':>6} {'PF':>6} {'Return':>8} {'MaxDD':>7}")
    print("-" * 52)
    best_sl, best_tp, best_st_ret = None, None, -999
    for sl, tp in product([None, 0.02, 0.03, 0.05], [None, 0.04, 0.06, 0.08]):
        r = run_sim(raw, feats, hold_days=best_hold, stop_loss=sl,
                    take_profit=tp, confidence=0.55)
        if r:
            sl_s = f"{int(sl*100)}%" if sl else "none"
            tp_s = f"{int(tp*100)}%" if tp else "none"
            print(f"{sl_s:>6} {tp_s:>7} {r['trades']:>7} {r['win_rate']:>5}%"
                  f" {r['profit_factor']:>6.2f} {r['total_ret']:>+7.1f}% {r['max_dd']:>6.1f}%")
            if r["total_ret"] > best_st_ret:
                best_st_ret = r["total_ret"]
                best_sl, best_tp = sl, tp
    sl_label = f"{int(best_sl*100)}%" if best_sl else "none"
    tp_label = f"{int(best_tp*100)}%" if best_tp else "none"
    print(f"\n  Best: stop={sl_label}, target={tp_label}")

    # ── PHASE 3: Kelly sizing ────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print(f"  PHASE 3 — Kelly vs flat sizing  (hold={best_hold}d, stop={sl_label}, target={tp_label})")
    print("=" * 72)
    print(f"{'Sizing':<22} {'Trades':>7} {'Win%':>6} {'PF':>6} {'Return':>8} {'MaxDD':>7} {'Final $':>10}")
    print("-" * 68)
    for kelly, label in [(False, "Flat $1,000/trade"), (True, "Half-Kelly sizing")]:
        r = run_sim(raw, feats, hold_days=best_hold, stop_loss=best_sl,
                    take_profit=best_tp, confidence=0.55, use_kelly=kelly)
        if r:
            print(f"{label:<22} {r['trades']:>7} {r['win_rate']:>5}%"
                  f" {r['profit_factor']:>6.2f} {r['total_ret']:>+7.1f}%"
                  f" {r['max_dd']:>6.1f}% ${r['equity']:>9,.2f}")

    print(f"\n  SPY buy-and-hold (test period): {spy_bh:+.1f}%")
    print("=" * 72)
