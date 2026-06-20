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

    df["SMA20"] = close.rolling(20).mean()
    df["SMA50"] = close.rolling(50).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss
    df["RSI"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    return df


def generate_signal(row) -> str:
    rsi = float(row["RSI"])
    sma20 = float(row["SMA20"])
    sma50 = float(row["SMA50"])
    close = float(row["Close"])
    macd = float(row["MACD"])
    signal = float(row["Signal"])

    if rsi < 35 and close > sma20 and macd > signal:
        return "BUY"
    elif rsi > 65 and close < sma20 and macd < signal:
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
