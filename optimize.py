"""
Multi-week backtest optimizer.
Tests every combination of score thresholds across 52 weeks of data
to find which settings produce the best accuracy.
"""

import time
import yfinance as yf
import pandas as pd
from main import add_indicators, score_row

TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "META", "NFLX",
    "AMD", "INTC", "DIS", "BA", "JPM", "GS", "WMT", "TGT",
    "COST", "NKE", "KO", "PEP", "PFE", "JNJ", "XOM", "CVX",
    "SPY", "QQQ", "GLD", "ARKK", "PLTR", "BABA"
]



def signal_from_score(score: int, buy_thresh: int, sell_thresh: int) -> str:
    if score >= buy_thresh:
        return "BUY"
    elif score <= sell_thresh:
        return "SELL"
    return "HOLD"


def fetch_all(tickers):
    print("Downloading 1 year of data for all 30 tickers (this takes ~30 seconds)...")
    frames = {}
    for ticker in tickers:
        try:
            df = yf.download(ticker, period="2y", auto_adjust=True, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = add_indicators(df)
            df = df.dropna()
            frames[ticker] = df
        except Exception:
            pass
        time.sleep(0.3)
    return frames


def run_optimization(frames):
    # Build weekly signal dates (every 5 trading days, skip last week)
    # Use SPY as the calendar reference
    ref = list(frames.values())[0]
    all_dates = ref.index.tolist()
    signal_dates = all_dates[::5][:-2]  # step every 5 days, leave room for result week

    results = []  # (buy_thresh, sell_thresh, correct, total)

    thresholds = [(b, s) for b in [1, 2, 3, 4, 5] for s in [-1, -2, -3, -4, -5]]

    print(f"Testing {len(thresholds)} threshold combinations across {len(signal_dates)} weeks x {len(frames)} tickers...\n")

    for buy_thresh, sell_thresh in thresholds:
        correct = 0
        total = 0

        for sig_date in signal_dates:
            sig_idx = all_dates.index(sig_date)
            if sig_idx + 5 >= len(all_dates):
                continue
            result_date = all_dates[sig_idx + 5]

            for ticker, df in frames.items():
                try:
                    sig_row = df.loc[sig_date]
                    result_row = df.loc[result_date]
                    score = score_row(sig_row)
                    signal = signal_from_score(score, buy_thresh, sell_thresh)
                    price_then = float(sig_row["Close"])
                    price_now  = float(result_row["Close"])
                    change_pct = (price_now - price_then) / price_then * 100

                    if signal == "BUY":
                        ok = change_pct > 0
                    elif signal == "SELL":
                        ok = change_pct < 0
                    else:
                        ok = abs(change_pct) < 2

                    correct += int(ok)
                    total += 1
                except Exception:
                    pass

        pct = round(correct / total * 100, 1) if total else 0
        results.append((buy_thresh, sell_thresh, correct, total, pct))

    return results


def print_results(results):
    print(f"{'Buy >=':<8} {'Sell <=':<9} {'Correct':<10} {'Total':<8} {'Accuracy'}")
    print("-" * 50)
    results.sort(key=lambda x: x[4], reverse=True)
    for buy_thresh, sell_thresh, correct, total, pct in results:
        print(f"{buy_thresh:<8} {sell_thresh:<9} {correct:<10} {total:<8} {pct}%")

    best = results[0]
    print(f"\nBest settings: BUY when score >= {best[0]}, SELL when score <= {best[1]}")
    print(f"Accuracy: {best[4]}% over {best[3]} weekly predictions")


if __name__ == "__main__":
    frames = fetch_all(TICKERS)
    results = run_optimization(frames)
    print_results(results)
