"""Load daily prices from a Kaggle per-ticker CSV and build price changes.

Uses only the standard library, so the loading step does not hide any
algorithmic work.
"""

import csv
from pathlib import Path
from typing import List, Tuple

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_prices(path) -> Tuple[List[str], List[float]]:
    """Return (dates, adjusted_closes) sorted by date.

    The file needs Date and Adj Close columns. Rows with a missing or
    non-numeric Adj Close are skipped.
    """
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if "Date" not in reader.fieldnames or "Adj Close" not in reader.fieldnames:
            raise ValueError(f"{path} needs Date and Adj Close columns")
        for row in reader:
            try:
                rows.append((row["Date"], float(row["Adj Close"])))
            except (TypeError, ValueError):
                continue
    rows.sort(key=lambda r: r[0])  # ISO dates sort correctly as text
    dates = [r[0] for r in rows]
    prices = [r[1] for r in rows]
    return dates, prices


def price_changes(prices: List[float]) -> List[float]:
    """Day-to-day change in dollars: changes[i] = prices[i + 1] - prices[i]."""
    return [prices[i + 1] - prices[i] for i in range(len(prices) - 1)]


def log_returns(prices: List[float]) -> List[float]:
    """Daily log return: log(prices[i + 1] / prices[i]).

    The sum of log returns over a block equals the log of the block's total
    growth factor. A maximum subarray on log returns therefore finds the
    buy and sell window with the largest percentage gain, which avoids the
    bias dollar changes have toward the whole history of a rising stock.
    """
    from math import log

    for p in prices:
        if p <= 0:
            raise ValueError("log returns need strictly positive prices")
    return [log(prices[i + 1] / prices[i]) for i in range(len(prices) - 1)]


def pooled_log_returns(tickers=("AAPL", "INTC", "MSFT", "TSLA")) -> List[float]:
    """All daily log returns of the given tickers in one list (real data)."""
    pooled: List[float] = []
    for t in tickers:
        _, prices = load_prices(DATA_DIR / f"{t.upper()}.csv")
        pooled.extend(log_returns(prices))
    return pooled


def trade_window(dates: List[str], left: int, right: int) -> Tuple[str, str]:
    """Map a subarray of changes to (buy_date, sell_date).

    Block l..r of the changes means buy at the close of day l and sell at
    the close of day r + 1.
    """
    return dates[left], dates[right + 1]


def load_ticker(ticker: str):
    """Convenience: load data/<TICKER>.csv and return (dates, prices, changes)."""
    dates, prices = load_prices(DATA_DIR / f"{ticker.upper()}.csv")
    return dates, prices, price_changes(prices)
