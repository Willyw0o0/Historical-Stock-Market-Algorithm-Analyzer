# Historical Stock Market Algorithm Analyzer

Compares three maximum subarray algorithms on real daily stock returns. Finds the best single buy and sell window in a price history, measures how each algorithm scales, and uses the result as a hindsight ceiling for two trading rules.

CPS 3440 Analysis of Algorithms, Fall 2026, New Jersey City University.
The project analyzes past data and does not predict prices.

## Problem description

Given N daily log returns, find the contiguous block with the largest sum. The block marks the buy and sell window with the highest growth in hindsight. For a block from day l to day r, buy at the close of day l and sell at the close of day r + 1. One dollar grows by a factor of e raised to the block sum.

The question is how three correct algorithms compare as N grows from 1,000 to 1,000,000, and whether measured runtime matches Big-O theory.

## Screenshot

![Median runtime against input size](figures/runtime_vs_n.png)

More figures are in `figures/`.

## Dataset and source

Daily prices for AAPL, INTC, MSFT, and TSLA through 1 April 2020. The files hold 31,048 rows and yield 31,044 daily log returns. The code reads the Date and Adj Close columns.

Source: Kaggle, "[DATASET TITLE]" by [AUTHOR], [URL]. License: [LICENSE].

Benchmark inputs above 31,044 values are bootstrap samples drawn with replacement from the pooled real returns, with seed 42 plus N.

## Algorithms implemented

| Algorithm | Role | File |
|---|---|---|
| Brute force with a running sum | Baseline | `src/max_subarray.py` |
| Divide and conquer | Course algorithm | `src/max_subarray.py` |
| Kadane's algorithm | Optimized | `src/max_subarray.py` |

Pseudocode and correctness arguments are in `docs/ALGORITHMS.md`.

The repo also holds the earlier case study, `src/stock_analyzer.py`, which backtests a 50 and 200 day moving average crossover and a 14 day RSI rule against buy and hold. Each rule trades one day after its signal, so the test never uses future prices.

## Complexity summary

| Algorithm | Best | Average | Worst | Extra space |
|---|---|---|---|---|
| Brute force | Θ(N²) | Θ(N²) | Θ(N²) | O(1) |
| Divide and conquer | Θ(N log N) | Θ(N log N) | Θ(N log N) | O(log N) |
| Kadane | Θ(N) | Θ(N) | Θ(N) | O(1) |

No algorithm solves the problem in o(N) time, so Kadane's algorithm is asymptotically optimal.

## Major experimental results

Median runtime in milliseconds on real-return bootstrap inputs:

| N | Brute force | Divide and conquer | Kadane |
|---|---|---|---|
| 1,000 | 15.2 | 1.22 | 0.075 |
| 10,000 | 1,548 | 11.0 | 0.47 |
| 100,000 | 158,822 | 129.9 | 8.08 |
| 1,000,000 | not run | 1,357 | 41.5 |

Fitted log-log slopes: brute force 1.96 (predicted 2), divide and conquer 1.05 (predicted 1 to 1.09), Kadane 0.995 (predicted 1).

At N = 100,000, Kadane ran about 19,650 times faster than brute force. Brute force at N = 1,000,000 needs about 5 × 10¹¹ steps, an estimated 4.4 hours, so the run stops at 100,000.

Case study, 2011-04-13 to 2020-04-01: buy and hold earned 47 to 75 percent of the best single-trade growth. Neither the crossover rule nor the RSI rule beat buy and hold on any stock.

Raw numbers: `results/benchmark_results.csv`, `results/scaling_exponents.csv`, `results/summary_table.md`.
The benchmarks ran on a shared two-core cloud machine. Rerun them on your own machine for your own timings.

## Technologies used

Python 3.11 or newer, the standard library for the algorithms and the loader, pytest for tests, matplotlib for figures, pandas and NumPy for the trading-rule case study.

## Installation

    git clone https://github.com/Willyw0o0/Historical-Stock-Market-Algorithm-Analyzer.git
    cd Historical-Stock-Market-Algorithm-Analyzer
    python -m pip install -r requirements.txt

## How to run

Find the best window for one stock with all three algorithms:

    python src/best_window.py TSLA

Run the full benchmark, then build the figures:

    python benchmarks/run_benchmarks.py
    python benchmarks/make_figures.py

Run a short smoke test of the benchmark:

    python benchmarks/run_benchmarks.py --quick

Run the trading-rule case study:

    python src/stock_analyzer.py

The full benchmark takes about 10 minutes on a similar machine. Brute force at 100,000 values takes most of the time.

## Testing

    python -m pytest

The suite has 25 tests. They cover single-element, empty, all-negative, all-positive, and all-zero inputs, random arrays on which all three algorithms must agree, exhaustive checks on small arrays, exact step counts, a 100,000-element recursion test, and a run on real TSLA data.

## Project structure

    Historical-Stock-Market-Algorithm-Analyzer/
    |-- README.md
    |-- LICENSE
    |-- .gitignore
    |-- requirements.txt
    |-- CONTRIBUTIONS.md
    |-- src/
    |   |-- max_subarray.py     three algorithms
    |   |-- data_loader.py      CSV loader, log returns
    |   |-- best_window.py      best window for one ticker
    |   `-- stock_analyzer.py   trading-rule case study
    |-- tests/                  pytest suite
    |-- data/                   four price files
    |-- benchmarks/             benchmark and figure scripts
    |-- results/                CSV results, environment record
    |-- figures/                charts
    |-- docs/                   pseudocode, correctness notes
    `-- presentation/

## Contributors and roles

William Andujar, solo project. Designed the study, ran the experiments, and wrote the paper

## Links

- Project website: https://willyw0o0.github.io/Historical-Stock-Market-Algorithm-Analyzer/
- Technical paper: [docs/Maximum_Subarray_Paper.pdf](docs/Maximum_Subarray_Paper.pdf)
- Presentation: [presentation/Max_Subarray_Presentation.pptx](presentation/Max_Subarray_Presentation.pptx)

## Limits

- All four stocks rose from 2011 to 2020, so the case study favors buy and hold.
- The test ignores trading costs and taxes.
- The best window uses future knowledge. No trader reaches the ceiling.
- Benchmarks ran in CPython on a shared machine. Compiled code lowers the constants and keeps the exponents.
- Past results do not predict future results.

## License

MIT. See `LICENSE`.
