"""Turn results/benchmark_results.csv into figures and a scaling summary.

Outputs
-------
figures/runtime_vs_n.png          runtime, log-log, all three algorithms
figures/comparisons_vs_n.png      measured steps against theory curves
figures/normalized_runtime.png    runtime divided by the predicted growth
results/scaling_exponents.csv     fitted log-log slope for each algorithm
results/summary_table.md          table of median runtimes by size
"""

import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

LABEL = {
    "brute_force": "Brute force, O(N^2)",
    "divide_and_conquer": "Divide and conquer, O(N log N)",
    "kadane": "Kadane, O(N)",
}
COLOR = {"brute_force": "#c0392b", "divide_and_conquer": "#2471a3", "kadane": "#1e8449"}
THEORY = {
    "brute_force": lambda n: n * n,
    "divide_and_conquer": lambda n: n * math.log2(n),
    "kadane": lambda n: n,
}


def load():
    data = defaultdict(list)
    with open(RES / "benchmark_results.csv") as f:
        for r in csv.DictReader(f):
            data[r["algorithm"]].append({
                "n": int(r["n"]),
                "median_ms": float(r["median_ms"]),
                "comparisons": int(r["comparisons"]),
                "calls": int(r["calls"]),
                "trials": int(r["trials"]),
            })
    for k in data:
        data[k].sort(key=lambda r: r["n"])
    return data


def slope(xs, ys):
    """Least squares slope of log(y) against log(x)."""
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    num = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
    den = sum((a - mx) ** 2 for a in lx)
    return num / den


def main():
    data = load()

    # 1. runtime versus N
    plt.figure(figsize=(7, 4.5))
    for name, rows in data.items():
        plt.plot([r["n"] for r in rows], [r["median_ms"] for r in rows],
                 marker="o", color=COLOR[name], label=LABEL[name])
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Input size N (daily log returns)")
    plt.ylabel("Median runtime (ms)")
    plt.title("Runtime versus input size")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "runtime_vs_n.png", dpi=160)
    plt.close()

    # 2. measured comparisons versus theory
    plt.figure(figsize=(7, 4.5))
    for name, rows in data.items():
        ns = [r["n"] for r in rows]
        plt.plot(ns, [r["comparisons"] for r in rows], marker="o",
                 color=COLOR[name], label=f"{LABEL[name]} (measured)")
        plt.plot(ns, [THEORY[name](n) for n in ns], linestyle="--",
                 color=COLOR[name], alpha=0.6)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Input size N")
    plt.ylabel("Element visits")
    plt.title("Measured steps (solid) and theory (dashed)")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / "comparisons_vs_n.png", dpi=160)
    plt.close()

    # 3. runtime divided by the predicted growth: flat line means theory fits
    plt.figure(figsize=(7, 4.5))
    for name, rows in data.items():
        ns = [r["n"] for r in rows]
        norm = [r["median_ms"] / THEORY[name](r["n"]) for r in rows]
        base = norm[0]
        plt.plot(ns, [v / base for v in norm], marker="o", color=COLOR[name],
                 label=LABEL[name])
    plt.xscale("log")
    plt.xlabel("Input size N")
    plt.ylabel("Runtime / predicted growth, relative to N = 1,000")
    plt.title("Does theory fit? A flat line means yes")
    plt.axhline(1.0, color="gray", linewidth=0.8)
    plt.grid(True, which="both", alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / "normalized_runtime.png", dpi=160)
    plt.close()

    # fitted exponents, using sizes of at least 5,000 to reduce start-up noise
    with open(RES / "scaling_exponents.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["algorithm", "predicted_exponent", "fitted_exponent_runtime",
                    "fitted_exponent_comparisons", "n_range_used"])
        pred = {"brute_force": 2.0, "divide_and_conquer": 1.0, "kadane": 1.0}
        for name, rows in data.items():
            use = [r for r in rows if r["n"] >= 5_000]
            ns = [r["n"] for r in use]
            w.writerow([
                name, pred[name],
                round(slope(ns, [r["median_ms"] for r in use]), 3),
                round(slope(ns, [r["comparisons"] for r in use]), 3),
                f"{ns[0]}-{ns[-1]}",
            ])

    # markdown table of medians
    sizes = sorted({r["n"] for rows in data.values() for r in rows})
    lookup = {(name, r["n"]): r for name, rows in data.items() for r in rows}
    with open(RES / "summary_table.md", "w") as f:
        f.write("| N | Brute force (ms) | Divide and conquer (ms) | Kadane (ms) |\n")
        f.write("|---|---|---|---|\n")
        for n in sizes:
            cells = []
            for name in ("brute_force", "divide_and_conquer", "kadane"):
                r = lookup.get((name, n))
                cells.append(f"{r['median_ms']:,.3f}" if r else "not run")
            f.write(f"| {n:,} | " + " | ".join(cells) + " |\n")
    print("figures and tables written")


if __name__ == "__main__":
    main()
