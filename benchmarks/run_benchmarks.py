"""Benchmark the three maximum subarray algorithms across input sizes.

Input data
----------
Real daily log returns from the four Kaggle tickers are pooled into one
list (about 31,000 values). An input of size N is a bootstrap sample of N
values drawn with replacement from that pool, with a fixed seed. The values
are real market data. The order is random. This does not change the work
of the three algorithms: brute force and divide and conquer count the same
steps for any order, and Kadane makes one pass for any order. Only the
number of times a new best is stored changes, which is minor.

Metrics
-------
runtime_ms   median, min, and max of repeated trials (perf_counter)
comparisons  exact element visits counted by the algorithm (one extra run)
calls        recursive calls (divide and conquer)

Run:
    python benchmarks/run_benchmarks.py            # full run
    python benchmarks/run_benchmarks.py --quick    # small smoke test
"""

import argparse
import csv
import json
import math
import platform
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_loader import pooled_log_returns  # noqa: E402
from src.max_subarray import brute_force, divide_and_conquer, kadane  # noqa: E402

ALGOS = [
    ("brute_force", brute_force),
    ("divide_and_conquer", divide_and_conquer),
    ("kadane", kadane),
]

SIZES = [1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000, 500_000, 1_000_000]
QUICK_SIZES = [500, 1_000, 2_000, 5_000]
SEED = 42


def trials_for(name: str, n: int, base_trials: int) -> int:
    """Fewer repeats for the slow cases so the full run finishes."""
    if name == "brute_force":
        if n >= 100_000:
            return 1
        if n >= 20_000:
            return 2
        return base_trials
    return base_trials


def time_once(fn, data):
    t0 = time.perf_counter()
    result = fn(data)
    return time.perf_counter() - t0, result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--max-brute", type=int, default=100_000,
                    help="largest N for brute force")
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--algos", default="",
                    help="comma list to run, for example kadane,divide_and_conquer")
    ap.add_argument("--merge", action="store_true",
                    help="replace only the chosen algorithms in an existing results file")
    args = ap.parse_args()
    chosen = {a for a in args.algos.split(",") if a}

    sizes = QUICK_SIZES if args.quick else SIZES
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    pool = pooled_log_returns()
    print(f"pool of real log returns: {len(pool):,} values", flush=True)

    rows = []
    for n in sizes:
        rng = random.Random(SEED + n)
        data = rng.choices(pool, k=n)
        sums = {}
        for name, fn in ALGOS:
            if chosen and name not in chosen:
                continue
            if name == "brute_force" and n > args.max_brute:
                continue
            k = trials_for(name, n, args.trials)
            times = []
            result = None
            for _ in range(k):
                dt, result = time_once(fn, data)
                times.append(dt * 1000.0)
            stats = {}
            fn(data, stats)  # separate counted run, not timed
            sums[name] = result[0]
            rows.append({
                "n": n,
                "algorithm": name,
                "trials": k,
                "median_ms": statistics.median(times),
                "min_ms": min(times),
                "max_ms": max(times),
                "comparisons": stats.get("comparisons", 0),
                "calls": stats.get("calls", 0),
                "best_sum": result[0],
            })
            print(f"N={n:>9,} {name:19s} median {statistics.median(times):12.3f} ms "
                  f"comparisons {stats.get('comparisons', 0):>16,}", flush=True)
        ref = next(iter(sums.values()))
        assert all(math.isclose(ref, s, rel_tol=1e-9, abs_tol=1e-9) for s in sums.values()), \
            f"algorithms disagree at N={n}: {sums}"

    csv_path = out_dir / "benchmark_results.csv"
    if args.merge and csv_path.exists():
        with open(csv_path, newline="") as f:
            old = [r for r in csv.DictReader(f) if r["algorithm"] not in chosen]
        for r in old:
            r["n"] = int(r["n"])
            r["trials"] = int(r["trials"])
        rows = old + rows
        rows.sort(key=lambda r: (int(r["n"]), r["algorithm"]))
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    env = {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "seed": SEED,
        "sizes": sizes,
        "base_trials": args.trials,
        "pool_size": len(pool),
    }
    with open(out_dir / "environment.json", "w") as f:
        json.dump(env, f, indent=2)
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
