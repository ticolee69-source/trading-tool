"""Pull and score fundamental data + analyst ratings from yfinance."""

import yfinance as yf


def get_fundamental_score(ticker: str) -> tuple[int, dict]:
    """
    Returns (score, details).
    score: sum of bullish (+1) / bearish (-1) fundamental signals
    """
    try:
        info = yf.Ticker(ticker).info
    except Exception:
        return 0, {}

    score = 0
    details = {}

    # Forward P/E vs Trailing P/E — if forward < trailing, growth expected
    trailing_pe = info.get("trailingPE")
    forward_pe  = info.get("forwardPE")
    if trailing_pe and forward_pe and trailing_pe > 0 and forward_pe > 0:
        if forward_pe < trailing_pe * 0.9:
            score += 1
            details["PE"] = "improving"
        elif forward_pe > trailing_pe * 1.1:
            score -= 1
            details["PE"] = "declining"

    # Revenue growth
    rev_growth = info.get("revenueGrowth")
    if rev_growth is not None:
        if rev_growth > 0.10:
            score += 1
            details["revenue"] = f"+{round(rev_growth*100)}%"
        elif rev_growth < 0:
            score -= 1
            details["revenue"] = f"{round(rev_growth*100)}%"

    # Profit margin
    margin = info.get("profitMargins")
    if margin is not None:
        if margin > 0.15:
            score += 1
            details["margin"] = f"{round(margin*100)}%"
        elif margin < 0:
            score -= 1
            details["margin"] = f"{round(margin*100)}%"

    # Return on equity
    roe = info.get("returnOnEquity")
    if roe is not None:
        if roe > 0.15:
            score += 1
            details["ROE"] = f"{round(roe*100)}%"
        elif roe < 0:
            score -= 1
            details["ROE"] = f"{round(roe*100)}%"

    # Analyst recommendation (1=strong buy, 2=buy, 3=hold, 4=sell, 5=strong sell)
    rec = info.get("recommendationMean")
    if rec is not None:
        if rec <= 2.0:
            score += 1
            details["analysts"] = "BUY"
        elif rec >= 4.0:
            score -= 1
            details["analysts"] = "SELL"
        else:
            details["analysts"] = "HOLD"

    # Short ratio — high short interest = bearish
    short_ratio = info.get("shortRatio")
    if short_ratio is not None:
        if short_ratio > 8:
            score -= 1
            details["short"] = f"{round(short_ratio, 1)}d"
        elif short_ratio < 2:
            score += 1
            details["short"] = f"{round(short_ratio, 1)}d"

    return score, details
