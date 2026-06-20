import argparse
import yfinance as yf
import pandas as pd


def fetch_data(ticker: str, period: str = "6mo") -> pd.DataFrame:
    df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    close = df["Close"].squeeze()
    volume = df["Volume"].squeeze()
    high = df["High"].squeeze()
    low = df["Low"].squeeze()

    # Trend
    df["SMA20"] = close.rolling(20).mean()
    df["SMA50"] = close.rolling(50).mean()
    df["SMA200"] = close.rolling(200).mean()

    # RSI
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss
    df["RSI"] = 100 - (100 / (1 + rs))

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    # Bollinger Bands
    bb_std = close.rolling(20).std()
    df["BB_upper"] = df["SMA20"] + 2 * bb_std
    df["BB_lower"] = df["SMA20"] - 2 * bb_std

    # Volume ratio (current vs 20-day avg)
    df["Vol_ratio"] = volume / volume.rolling(20).mean()

    # Rate of change (5-day momentum)
    df["ROC5"] = close.pct_change(5) * 100

    # On-balance volume trend
    obv = (volume * ((close.diff() > 0).astype(int) * 2 - 1)).cumsum()
    df["OBV_trend"] = obv.rolling(5).mean() - obv.rolling(20).mean()

    # Stochastic %K
    lowest_low = low.rolling(14).min()
    highest_high = high.rolling(14).max()
    df["Stoch_K"] = 100 * (close - lowest_low) / (highest_high - lowest_low + 1e-10)

    return df


def score_row(row) -> int:
    close    = float(row["Close"])
    rsi      = float(row["RSI"])
    sma20    = float(row["SMA20"])
    sma50    = float(row["SMA50"])
    sma200   = float(row["SMA200"])
    macd     = float(row["MACD"])
    signal   = float(row["Signal"])
    bb_upper = float(row["BB_upper"])
    bb_lower = float(row["BB_lower"])
    vol_r    = float(row["Vol_ratio"])
    roc5     = float(row["ROC5"])
    obv_t    = float(row["OBV_trend"])
    stoch    = float(row["Stoch_K"])

    score = 0

    # RSI
    score += 1 if rsi < 45 else (-1 if rsi > 55 else 0)

    # Price vs SMA20
    score += 1 if close > sma20 else (-1 if close < sma20 else 0)

    # Price vs SMA50
    score += 1 if close > sma50 else (-1 if close < sma50 else 0)

    # Price vs SMA200 (long-term trend)
    score += 1 if close > sma200 else (-1 if close < sma200 else 0)

    # MACD crossover
    score += 1 if macd > signal else (-1 if macd < signal else 0)

    # Bollinger Band position
    bb_range = bb_upper - bb_lower
    if bb_range > 0:
        bb_pos = (close - bb_lower) / bb_range
        score += 1 if bb_pos < 0.2 else (-1 if bb_pos > 0.8 else 0)

    # Volume confirmation
    if vol_r > 1.5:
        score += 1 if roc5 > 0 else -1

    # Short-term momentum
    score += 1 if roc5 > 1 else (-1 if roc5 < -1 else 0)

    # OBV trend
    score += 1 if obv_t > 0 else (-1 if obv_t < 0 else 0)

    # Stochastic
    score += 1 if stoch < 20 else (-1 if stoch > 80 else 0)

    return score


def generate_signal(row) -> str:
    score = score_row(row)
    if score >= 3:
        return "BUY"
    elif score <= -3:
        return "SELL"
    else:
        return "HOLD"


def backtest(df: pd.DataFrame) -> dict:
    signals = df.dropna().copy()
    signals["Action"] = signals.apply(generate_signal, axis=1)

    buys = signals[signals["Action"] == "BUY"]
    sells = signals[signals["Action"] == "SELL"]

    return {
        "total_days": len(signals),
        "buy_signals": len(buys),
        "sell_signals": len(sells),
        "hold_signals": len(signals[signals["Action"] == "HOLD"]),
        "last_signal": signals.iloc[-1]["Action"] if len(signals) else "N/A",
        "last_close": round(float(signals.iloc[-1]["Close"]), 2) if len(signals) else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Stock signal tool")
    parser.add_argument("--ticker", required=True, help="Stock ticker, e.g. AAPL")
    parser.add_argument("--period", default="6mo", help="Data period (e.g. 3mo, 6mo, 1y)")
    args = parser.parse_args()

    print(f"\nFetching data for {args.ticker.upper()}...")
    df = fetch_data(args.ticker, args.period)
    df = add_indicators(df)
    results = backtest(df)

    print(f"\n--- {args.ticker.upper()} Signal Report ---")
    print(f"Period analyzed : {results['total_days']} trading days")
    print(f"Buy signals     : {results['buy_signals']}")
    print(f"Sell signals    : {results['sell_signals']}")
    print(f"Hold signals    : {results['hold_signals']}")
    print(f"Last close      : ${results['last_close']}")
    print(f"Current signal  : {results['last_signal']}")


if __name__ == "__main__":
    main()
