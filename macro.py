"""
Market regime detection.
Classifies current market as BULL, BEAR, or NEUTRAL based on SPY.
Used to adjust signal thresholds and train regime-specific models.
"""

import yfinance as yf
import pandas as pd
import numpy as np


def get_spy_regime_series(period: str = "2y") -> pd.Series:
    """
    Returns a daily Series of regime labels: 1=BULL, -1=BEAR, 0=NEUTRAL
    covering the full period — used as a feature in ML backtest.
    """
    df = yf.download("SPY", period=period, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    close  = df["Close"].squeeze()
    sma50  = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    rsi    = _rsi(close, 14)
    roc20  = close.pct_change(20)

    regime = pd.Series(0, index=close.index)

    bull = (close > sma200) & (sma50 > sma200) & (roc20 > 0)
    bear = (close < sma200) & (sma50 < sma200) & (roc20 < 0)

    regime[bull] =  1
    regime[bear] = -1

    return regime


def get_current_regime() -> tuple[str, dict]:
    """
    Returns (regime_label, details) for right now.
    regime_label: 'BULL', 'BEAR', or 'NEUTRAL'
    """
    df = yf.download("SPY", period="1y", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    close  = df["Close"].squeeze()
    sma50  = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    rsi    = _rsi(close, 14)
    roc20  = close.pct_change(20)

    last = close.iloc[-1]
    s50  = sma50.iloc[-1]
    s200 = sma200.iloc[-1]
    r    = float(rsi.iloc[-1])
    mom  = float(roc20.iloc[-1]) * 100

    details = {
        "SPY":     round(float(last), 2),
        "SMA50":   round(float(s50), 2),
        "SMA200":  round(float(s200), 2),
        "RSI":     round(r, 1),
        "Mom20d":  round(mom, 2),
    }

    cross = "golden" if s50 > s200 else "death"
    above = last > s200

    if above and cross == "golden" and mom > 0:
        return "BULL", details
    elif not above and cross == "death" and mom < 0:
        return "BEAR", details
    else:
        return "NEUTRAL", details


def regime_threshold_adjust(regime: str) -> tuple[int, int]:
    """
    Returns (buy_adjust, sell_adjust) to add to base thresholds.
    BULL:    easier to BUY, harder to SELL
    BEAR:    easier to SELL, harder to BUY
    NEUTRAL: no change
    """
    if regime == "BULL":
        return -1, +1   # lower buy bar, raise sell bar
    elif regime == "BEAR":
        return +1, -1   # raise buy bar, lower sell bar
    return 0, 0


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / loss
    return 100 - (100 / (1 + rs))
