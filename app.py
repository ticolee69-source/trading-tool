from flask import Flask, render_template_string
from main import fetch_data, add_indicators, backtest, generate_signal

app = Flask(__name__)

WATCHLIST = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "SPY", "QQQ"]

HTML = """
<!DOCTYPE html>
<html>
<head>
  <title>Trading Signals</title>
  <style>
    body { background: #0d1117; color: #e6edf3; font-family: Arial, sans-serif; padding: 40px; }
    h1 { color: #58a6ff; }
    p.sub { color: #8b949e; margin-top: -10px; }
    table { width: 100%; border-collapse: collapse; margin-top: 30px; }
    th { background: #161b22; color: #8b949e; padding: 12px 16px; text-align: left; border-bottom: 1px solid #30363d; }
    td { padding: 12px 16px; border-bottom: 1px solid #21262d; font-size: 15px; }
    tr:hover td { background: #161b22; }
    .buy  { color: #3fb950; font-weight: bold; }
    .sell { color: #f85149; font-weight: bold; }
    .hold { color: #d29922; font-weight: bold; }
    .error { color: #8b949e; }
  </style>
</head>
<body>
  <h1>Trading Signals</h1>
  <p class="sub">Live signals based on RSI, SMA, and MACD — refreshes every time you reload</p>
  <table>
    <tr>
      <th>Ticker</th>
      <th>Last Close</th>
      <th>Signal</th>
      <th>Buy Days</th>
      <th>Sell Days</th>
      <th>Hold Days</th>
    </tr>
    {% for row in rows %}
    <tr>
      <td><strong>{{ row.ticker }}</strong></td>
      <td>{% if row.error %}—{% else %}${{ row.last_close }}{% endif %}</td>
      <td class="{{ row.signal|lower }}">{{ row.signal }}</td>
      <td>{{ row.buy }}</td>
      <td>{{ row.sell }}</td>
      <td>{{ row.hold }}</td>
    </tr>
    {% endfor %}
  </table>
</body>
</html>
"""

@app.route("/")
def index():
    rows = []
    for ticker in WATCHLIST:
        try:
            df = fetch_data(ticker)
            df = add_indicators(df)
            r = backtest(df)
            rows.append({
                "ticker": ticker,
                "last_close": r["last_close"],
                "signal": r["last_signal"],
                "buy": r["buy_signals"],
                "sell": r["sell_signals"],
                "hold": r["hold_signals"],
                "error": False,
            })
        except Exception as e:
            rows.append({"ticker": ticker, "signal": "ERROR", "buy": "—", "sell": "—", "hold": "—", "last_close": "—", "error": True})
    return render_template_string(HTML, rows=rows)

if __name__ == "__main__":
    app.run(debug=False)
