"""Full signal scanner: technicals + sentiment + fundamentals + Kelly sizing."""

import sys
import time
import yfinance as yf
import pandas as pd
from main import fetch_data, add_indicators, backtest, score_row
from sentiment import get_sentiment_score, sentiment_signal
from fundamentals import get_fundamental_score
from macro import get_current_regime, regime_threshold_adjust

DEFAULT_WATCHLIST = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "SPY", "QQQ"]

BASE_BUY  =  2
BASE_SELL = -2

# Optimal params from advanced_pnl backtest
HOLD_DAYS    = 14    # 14-day hold outperformed all shorter periods
WIN_RATE_EST = 0.555 # from backtest
AVG_WIN_EST  = 6.89  # % avg win at 14 days
AVG_LOSS_EST = 5.04  # % avg loss at 14 days
PORTFOLIO    = 10_000


def kelly_size(portfolio: float) -> float:
    """Half-Kelly position size based on backtested win/loss stats."""
    b = AVG_WIN_EST / AVG_LOSS_EST
    p = WIN_RATE_EST
    k = (p * b - (1 - p)) / b
    half_k = max(0.02, min(k / 2, 0.20))
    return round(portfolio * half_k, 2)


def combined_signal(tech, sent, fund, buy_thresh, sell_thresh):
    total = tech + sent + fund
    if total >= buy_thresh:
        return "BUY"
    elif total <= sell_thresh:
        return "SELL"
    return "HOLD"


def scan_watchlist(tickers: list[str], portfolio: float = PORTFOLIO, period: str = "2y") -> None:
    regime, details = get_current_regime()
    buy_adj, sell_adj = regime_threshold_adjust(regime)
    buy_thresh  = BASE_BUY  + buy_adj
    sell_thresh = BASE_SELL + sell_adj
    position_size = kelly_size(portfolio)

    print(f"\nMarket Regime : {regime}  |  SPY ${details['SPY']} vs SMA200 ${details['SMA200']}"
          f"  |  Momentum {details['Mom20d']:+.1f}%")
    print(f"Thresholds    : BUY >= {buy_thresh}, SELL <= {sell_thresh}")
    print(f"Kelly sizing  : ${position_size:,.2f} per BUY trade  (hold {HOLD_DAYS} days)")
    print(f"Portfolio     : ${portfolio:,.2f}\n")

    print(f"{'Ticker':<8} {'Price':<10} {'Signal':<6} {'Score':>6} {'Action'}")
    print("-" * 60)

    for ticker in tickers:
        try:
            df = fetch_data(ticker, period)
            df = add_indicators(df)
            df = df.dropna()
            r  = backtest(df)

            tech = score_row(df.iloc[-1])
            sent_score, _ = get_sentiment_score(ticker)
            sent = sentiment_signal(sent_score)
            fund, fund_details = get_fundamental_score(ticker)
            total  = tech + sent + fund
            signal = combined_signal(tech, sent, fund, buy_thresh, sell_thresh)

            if signal == "BUY":
                action = f"Buy ${position_size:,.0f} worth, hold {HOLD_DAYS} days"
            elif signal == "SELL":
                action = "Avoid / consider exiting"
            else:
                action = "Wait"

            print(f"{ticker:<8} ${r['last_close']:<9} {signal:<6} {total:>+5}   {action}")

        except Exception as e:
            print(f"{ticker:<8} ERROR: {e}")
        time.sleep(0.5)

    print(f"\nBased on backtest: strategy returned +35.9% vs SPY +10.2% (14-day hold, Kelly sizing)")
    print(f"Past performance does not guarantee future results.\n")


if __name__ == "__main__":
    args = sys.argv[1:]
    portfolio = PORTFOLIO
    tickers = DEFAULT_WATCHLIST

    if args and args[0].startswith("$"):
        portfolio = float(args[0].replace("$", "").replace(",", ""))
        tickers = args[1:] if len(args) > 1 else DEFAULT_WATCHLIST
    elif args:
        tickers = args

    scan_watchlist(tickers, portfolio)
