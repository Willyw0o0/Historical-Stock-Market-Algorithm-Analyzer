import math
import random

import pytest

from src.max_subarray import ALGORITHMS, brute_force, divide_and_conquer, kadane
from src.data_loader import DATA_DIR, load_ticker, price_changes, trade_window

ALL = list(ALGORITHMS.items())


def block_sum(a, l, r):
    return sum(a[l : r + 1])


@pytest.mark.parametrize("name,fn", ALL)
def test_single_element(name, fn):
    assert fn([5]) == (5, 0, 0)
    assert fn([-5]) == (-5, 0, 0)


@pytest.mark.parametrize("name,fn", ALL)
def test_empty_input_raises(name, fn):
    with pytest.raises(ValueError):
        fn([])


@pytest.mark.parametrize("name,fn", ALL)
def test_all_negative_returns_largest_single_value(name, fn):
    best, l, r = fn([-8, -3, -6, -2, -5, -4])
    assert best == -2 and l == r == 3


@pytest.mark.parametrize("name,fn", ALL)
def test_all_positive_returns_whole_array(name, fn):
    assert fn([1, 2, 3, 4]) == (10, 0, 3)


@pytest.mark.parametrize("name,fn", ALL)
def test_textbook_example(name, fn):
    # Example from Cormen et al.: the best block is 18, 20, -7, 12 with sum 43.
    a = [13, -3, -25, 20, -3, -16, -23, 18, 20, -7, 12, -5, -22, 15, -4, 7]
    best, l, r = fn(a)
    assert best == 43
    assert (l, r) == (7, 10)


@pytest.mark.parametrize("name,fn", ALL)
def test_zeros(name, fn):
    best, l, r = fn([0, 0, 0])
    assert best == 0


def test_all_algorithms_agree_on_random_integers():
    rng = random.Random(1)
    for _ in range(500):
        n = rng.randint(1, 60)
        a = [rng.randint(-20, 20) for _ in range(n)]
        results = {name: fn(a) for name, fn in ALL}
        sums = {name: res[0] for name, res in results.items()}
        assert len(set(sums.values())) == 1, (a, results)
        for name, (best, l, r) in results.items():
            assert 0 <= l <= r < n
            assert block_sum(a, l, r) == best, (name, a)


def test_returned_block_is_truly_best_against_exhaustive_check():
    rng = random.Random(2)
    for _ in range(200):
        n = rng.randint(1, 30)
        a = [rng.randint(-10, 10) for _ in range(n)]
        truth = max(block_sum(a, i, j) for i in range(n) for j in range(i, n))
        for name, fn in ALL:
            assert fn(a)[0] == truth, (name, a)


def test_floats_agree_within_tolerance():
    rng = random.Random(3)
    a = [rng.uniform(-5, 5) for _ in range(500)]
    sums = [fn(a)[0] for _, fn in ALL]
    assert all(math.isclose(sums[0], s, rel_tol=1e-9, abs_tol=1e-9) for s in sums)


def test_stats_counters():
    a = list(range(1, 17))  # N = 16
    s = {}
    brute_force(a, s)
    assert s["comparisons"] == 16 * 17 // 2  # N(N+1)/2

    s = {}
    kadane(a, s)
    assert s["comparisons"] == 15  # N - 1

    s = {}
    divide_and_conquer(a, s)
    assert s["calls"] == 2 * 16 - 1  # full binary tree with N leaves
    assert s["comparisons"] == 16 * 4  # N per level, log2(N) levels


def test_deep_input_does_not_overflow_recursion():
    a = [1.0, -1.0] * 50_000  # N = 100,000
    assert divide_and_conquer(a)[0] == kadane(a)[0] == 1.0


def test_price_changes_and_trade_window():
    prices = [10, 8, 12, 9, 15]
    changes = price_changes(prices)
    assert changes == [-2, 4, -3, 6]
    best, l, r = kadane(changes)
    assert best == 7  # buy at 8, sell at 15
    assert trade_window(["d0", "d1", "d2", "d3", "d4"], l, r) == ("d1", "d4")


@pytest.mark.skipif(not (DATA_DIR / "TSLA.csv").exists(), reason="data file missing")
def test_real_data_three_algorithms_agree_on_tsla():
    dates, prices, changes = load_ticker("TSLA")
    sums = [fn(changes)[0] for _, fn in ALL]
    assert all(math.isclose(sums[0], s, rel_tol=1e-9) for s in sums)
