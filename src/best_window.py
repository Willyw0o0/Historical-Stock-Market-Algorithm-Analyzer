"""Print the best buy and sell window for a ticker, found by all three algorithms.

Usage:
    python src/best_window.py TSLA
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import DATA_DIR, load_prices, log_returns, trade_window  # noqa: E402
from src.max_subarray import ALGORITHMS  # noqa: E402


def main():
    ticker = (sys.argv[1] if len(sys.argv) > 1 else "TSLA").upper()
    dates, prices = load_prices(DATA_DIR / f"{ticker}.csv")
    returns = log_returns(prices)
    print(f"{ticker}: {len(returns):,} daily log returns")
    for name, fn in ALGORITHMS.items():
        best, left, right = fn(returns)
        buy, sell = trade_window(dates, left, right)
        print(f"{name:20s} buy {buy}  sell {sell}  growth x{math.exp(best):,.1f}")


if __name__ == "__main__":
    main()
