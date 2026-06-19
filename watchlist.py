"""Run the trading signal tool across multiple tickers at once."""

import sys
from main import fetch_data, add_indicators, backtest


DEFAULT_WATCHLIST = ["AAPL", "MSFT", "GOOGL", "AMZN", "SPY", "QQQ"]


def scan_watchlist(tickers: list[str], period: str = "6mo") -> None:
    print(f"\n{'Ticker':<8} {'Last Close':<12} {'Signal':<6} {'Buy':>5} {'Sell':>5} {'Hold':>5}")
    print("-" * 46)

    for ticker in tickers:
        try:
            df = fetch_data(ticker, period)
            df = add_indicators(df)
            r = backtest(df)
            print(
                f"{ticker:<8} ${r['last_close']:<11} {r['last_signal']:<6}"
                f" {r['buy_signals']:>5} {r['sell_signals']:>5} {r['hold_signals']:>5}"
            )
        except Exception as e:
            print(f"{ticker:<8} ERROR: {e}")


if __name__ == "__main__":
    tickers = sys.argv[1:] if len(sys.argv) > 1 else DEFAULT_WATCHLIST
    scan_watchlist(tickers)
