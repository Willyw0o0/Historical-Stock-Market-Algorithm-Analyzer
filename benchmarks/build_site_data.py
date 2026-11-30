"""Write docs/site_data.js, the data behind the interactive demo on the project site.

For each ticker: dates and adjusted closes (every 5th day, plus the window ends)
and the best buy and sell window found by Kadane's algorithm.

Run:
    python benchmarks/build_site_data.py
"""

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_loader import DATA_DIR, load_prices, log_returns  # noqa: E402
from src.max_subarray import kadane  # noqa: E402

STEP = 5


def main():
    out = {}
    for t in ("AAPL", "INTC", "MSFT", "TSLA"):
        dates, prices = load_prices(DATA_DIR / f"{t}.csv")
        best, left, right = kadane(log_returns(prices))
        buy_i, sell_i = left, right + 1  # buy at close of day l, sell at close of day r + 1
        keep = sorted(set(range(0, len(prices), STEP)) | {buy_i, sell_i, len(prices) - 1})
        out[t] = {
            "dates": [dates[i] for i in keep],
            "prices": [round(prices[i], 4) for i in keep],
            "buy": dates[buy_i],
            "sell": dates[sell_i],
            "growth": round(math.exp(best), 1),
            "days": sell_i - buy_i,
            "n": len(prices) - 1,
        }
    path = ROOT / "docs" / "site_data.js"
    path.write_text("const SITE_DATA = " + json.dumps(out, separators=(",", ":")) + ";\n")
    print(f"wrote {path} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
