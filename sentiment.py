"""News sentiment scoring using VADER + yfinance headlines."""

import yfinance as yf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_analyzer = SentimentIntensityAnalyzer()


def get_sentiment_score(ticker: str) -> tuple[float, int]:
    """
    Returns (compound_score, num_articles).
    compound_score: -1 (very negative) to +1 (very positive)
    """
    try:
        news = yf.Ticker(ticker).news
        if not news:
            return 0.0, 0

        scores = []
        for item in news[:10]:
            content = item.get("content", {})
            title = content.get("title", "") if isinstance(content, dict) else ""
            if title:
                scores.append(_analyzer.polarity_scores(title)["compound"])

        if not scores:
            return 0.0, 0

        return round(sum(scores) / len(scores), 3), len(scores)
    except Exception:
        return 0.0, 0


def sentiment_signal(score: float) -> int:
    """Convert sentiment score to +1 / 0 / -1."""
    if score > 0.15:
        return 1
    elif score < -0.15:
        return -1
    return 0
