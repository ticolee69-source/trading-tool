"""
Backtest: what did the signal say on June 12, and was it right by June 19?
BUY  = correct if price went UP over the week
SELL = correct if price went DOWN over the week
HOLD = correct if price moved less than 2% either way
"""

import time
import yfinance as yf
import pandas as pd
from main import add_indicators, generate_signal

SIGNAL_DATE = "2026-06-11"
RESULT_DATE = "2026-06-18"

TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "META", "NFLX",
    "AMD", "INTC", "BABA", "DIS", "BA", "JPM", "GS", "WMT", "TGT",
    "COST", "NKE", "KO", "PEP", "PFE", "JNJ", "XOM", "CVX",
    "SPY", "QQQ", "GLD", "ARKK", "PLTR"
]


def run_backtest():
    results = []

    print("Fetching data for 30 tickers...\n")

    for ticker in TICKERS:
        try:
            df = yf.download(ticker, start="2025-12-01", end="2026-06-20", auto_adjust=True, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            df = add_indicators(df)
            df = df.dropna()

            # Get signal as of June 12
            signal_row = df[df.index <= SIGNAL_DATE].iloc[-1]
            signal = generate_signal(signal_row)
            price_then = round(float(signal_row["Close"]), 2)

            # Get price on June 19
            result_row = df[df.index >= RESULT_DATE].iloc[0]
            price_now = round(float(result_row["Close"]), 2)

            change_pct = round((price_now - price_then) / price_then * 100, 2)

            if signal == "BUY":
                correct = change_pct > 0
            elif signal == "SELL":
                correct = change_pct < 0
            else:  # HOLD
                correct = abs(change_pct) < 2

            results.append({
                "ticker": ticker,
                "signal": signal,
                "price_then": price_then,
                "price_now": price_now,
                "change_pct": change_pct,
                "correct": correct,
            })

        except Exception as e:
            results.append({
                "ticker": ticker,
                "signal": f"ERROR: {e}",
                "price_then": None,
                "price_now": None,
                "change_pct": None,
                "correct": None,
            })

        time.sleep(0.5)

    # Print results
    print(f"{'Ticker':<8} {'Signal':<6} {'Jun 11':>8} {'Jun 18':>8} {'Change':>8}  Result")
    print("-" * 58)

    correct_count = 0
    total = 0

    for r in results:
        if r["price_then"] is None:
            print(f"{r['ticker']:<8} {r['signal']}")
            continue

        tick = "YES" if r["correct"] else "NO"
        if r["correct"]:
            correct_count += 1
        total += 1

        print(
            f"{r['ticker']:<8} {r['signal']:<6} ${r['price_then']:>7} ${r['price_now']:>7}"
            f" {r['change_pct']:>+7.2f}%  {tick}"
        )

    print("-" * 58)
    print(f"\nAccuracy: {correct_count}/{total} signals correct ({round(correct_count/total*100)}%)")


if __name__ == "__main__":
    run_backtest()
