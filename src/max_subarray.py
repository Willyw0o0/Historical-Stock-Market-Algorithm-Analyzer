"""Three maximum subarray algorithms for historical stock analysis.

Problem
-------
Given a list `a` of daily price changes, find the contiguous, non-empty
block a[l..r] with the largest sum. On stock data this block is the best
single buy and sell window in the history: buy at the close of day l,
sell at the close of day r + 1.

Every function takes the same input and returns the same output:

    (best_sum, left_index, right_index)

Indices are inclusive and refer to positions in `a`.
If several blocks tie, the algorithms may return different blocks with
the same sum.

Each function accepts an optional `stats` dict. When you pass one, the
function adds to these counters so you can measure work without a timer:

    stats["comparisons"]   element visits that feed a comparison
    stats["calls"]         recursive calls (divide and conquer only)

Algorithms
----------
1. brute_force        baseline            O(N^2) time, O(1) space
2. divide_and_conquer course algorithm    O(N log N) time, O(log N) space
3. kadane             optimized linear    O(N) time, O(1) space
"""

from typing import Dict, List, Optional, Sequence, Tuple

Result = Tuple[float, int, int]


def _check(a: Sequence[float]) -> None:
    if len(a) == 0:
        raise ValueError("input must hold at least one value")


# ---------------------------------------------------------------------------
# Algorithm 1: brute force
# ---------------------------------------------------------------------------
def brute_force(a: Sequence[float], stats: Optional[Dict[str, int]] = None) -> Result:
    """Try every start index and extend the block one element at a time.

    A running sum avoids recomputing each block from scratch, so the cost is
    N + (N-1) + ... + 1 = N(N+1)/2 additions, which is Theta(N^2).
    (Re-summing every block from scratch would cost Theta(N^3).)
    """
    _check(a)
    n = len(a)
    best = a[0]
    best_l = best_r = 0
    visits = 0
    for i in range(n):
        running = 0
        for j in range(i, n):
            running += a[j]
            if running > best:
                best = running
                best_l, best_r = i, j
        visits += n - i
    if stats is not None:
        stats["comparisons"] = stats.get("comparisons", 0) + visits
    return best, best_l, best_r


# ---------------------------------------------------------------------------
# Algorithm 2: divide and conquer
# ---------------------------------------------------------------------------
def _crossing(a: Sequence[float], lo: int, mid: int, hi: int) -> Result:
    """Best block that contains both a[mid] and a[mid + 1]."""
    total = 0
    left_best = float("-inf")
    left_idx = mid
    for i in range(mid, lo - 1, -1):
        total += a[i]
        if total > left_best:
            left_best = total
            left_idx = i

    total = 0
    right_best = float("-inf")
    right_idx = mid + 1
    for j in range(mid + 1, hi + 1):
        total += a[j]
        if total > right_best:
            right_best = total
            right_idx = j

    return left_best + right_best, left_idx, right_idx


def _solve(a: Sequence[float], lo: int, hi: int, stats: Optional[Dict[str, int]]) -> Result:
    if stats is not None:
        stats["calls"] = stats.get("calls", 0) + 1
    if lo == hi:
        return a[lo], lo, lo

    mid = (lo + hi) // 2
    left = _solve(a, lo, mid, stats)
    right = _solve(a, mid + 1, hi, stats)
    cross = _crossing(a, lo, mid, hi)
    if stats is not None:
        # The crossing scan visits every element in lo..hi once.
        stats["comparisons"] = stats.get("comparisons", 0) + (hi - lo + 1)

    best = left
    if right[0] > best[0]:
        best = right
    if cross[0] > best[0]:
        best = cross
    return best


def divide_and_conquer(a: Sequence[float], stats: Optional[Dict[str, int]] = None) -> Result:
    """Split in half, solve each half, then check blocks that cross the middle.

    The best block lies fully in the left half, fully in the right half, or
    across the middle. Recurrence: T(N) = 2 T(N/2) + Theta(N), which gives
    Theta(N log N) by case 2 of the Master Theorem.
    Recursion depth is about log2(N), so the call stack stays small even for
    one million values.
    """
    _check(a)
    return _solve(a, 0, len(a) - 1, stats)


# ---------------------------------------------------------------------------
# Algorithm 3: Kadane's algorithm
# ---------------------------------------------------------------------------
def kadane(a: Sequence[float], stats: Optional[Dict[str, int]] = None) -> Result:
    """One pass. Track the best block that ends at the current index.

    If the best block ending at the previous index has a negative sum, it
    only hurts, so start a new block at the current index. Otherwise extend
    it. Theta(N) time, O(1) space.
    """
    _check(a)
    best = current = a[0]
    best_l = best_r = start = 0
    for i in range(1, len(a)):
        if current < 0:
            current = a[i]
            start = i
        else:
            current += a[i]
        if current > best:
            best = current
            best_l, best_r = start, i
    if stats is not None:
        stats["comparisons"] = stats.get("comparisons", 0) + (len(a) - 1)
    return best, best_l, best_r


ALGORITHMS = {
    "brute_force": brute_force,
    "divide_and_conquer": divide_and_conquer,
    "kadane": kadane,
}
