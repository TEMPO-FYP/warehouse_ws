"""Unit tests for the Hungarian (Kuhn-Munkres) LSAP implementation."""

import itertools
import math
import random

import pytest
from solver_node.hungarian import solve_assignment


def _brute_force(cost):
    n, m = len(cost), len(cost[0])
    best = math.inf
    if n <= m:
        for cols in itertools.permutations(range(m), n):
            total = sum(cost[i][c] for i, c in enumerate(cols))
            best = min(best, total)
    else:
        for rows in itertools.permutations(range(n), m):
            total = sum(cost[r][j] for j, r in enumerate(rows))
            best = min(best, total)
    return best


def test_geeksforgeeks_example():
    # Worked example from the GeeksforGeeks Hungarian algorithm article.
    cost = [
        [2500, 4000, 3500],
        [4000, 6000, 3500],
        [2000, 4000, 2500],
    ]
    result = solve_assignment(cost)
    assert result.feasible
    assert result.total_cost == 9500
    assert result.row_to_col() == {0: 1, 1: 2, 2: 0}


def test_classic_4x4():
    cost = [
        [9, 2, 7, 8],
        [6, 4, 3, 7],
        [5, 8, 1, 8],
        [7, 6, 9, 4],
    ]
    result = solve_assignment(cost)
    assert result.total_cost == 13
    assert result.row_to_col() == {0: 1, 1: 0, 2: 2, 3: 3}


def test_empty_matrix():
    result = solve_assignment([])
    assert result.pairs == []
    assert result.feasible


def test_rectangular_more_cols():
    cost = [
        [10, 1, 7],
        [3, 9, 2],
    ]
    result = solve_assignment(cost)
    assert result.total_cost == 3
    assert result.row_to_col() == {0: 1, 1: 2}


def test_rectangular_more_rows():
    cost = [
        [4, 1],
        [2, 8],
        [3, 3],
    ]
    result = solve_assignment(cost)
    assert len(result.pairs) == 2
    assert result.total_cost == 3
    assert set(result.row_to_col().values()) == {0, 1}


def test_distinct_columns():
    random.seed(1)
    cost = [[random.randint(0, 5) for _ in range(6)] for _ in range(6)]
    result = solve_assignment(cost)
    cols = [c for _, c in result.pairs]
    assert len(cols) == len(set(cols)) == 6


@pytest.mark.parametrize('seed', range(40))
def test_matches_brute_force(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 6)
    m = rng.randint(1, 6)
    cost = [[rng.uniform(-50.0, 100.0) for _ in range(m)] for _ in range(n)]
    result = solve_assignment(cost)
    assert len(result.pairs) == min(n, m)
    assert result.total_cost == pytest.approx(_brute_force(cost))


def test_forbidden_pairs_avoided():
    inf = math.inf
    cost = [
        [1, inf, inf],
        [1, 100, inf],
        [inf, 1, 50],
    ]
    result = solve_assignment(cost)
    assert result.feasible
    assert result.row_to_col() == {0: 0, 1: 1, 2: 2}
    assert result.total_cost == 151


def test_forbidden_none_supported():
    cost = [[None, 5], [3, None]]
    result = solve_assignment(cost)
    assert result.feasible
    assert result.total_cost == 8


def test_infeasible_detected():
    inf = math.inf
    # Both rows can only use column 0.
    cost = [
        [1, inf],
        [2, inf],
    ]
    result = solve_assignment(cost)
    assert not result.feasible
    assert len(result.forbidden_pairs) == 1


def test_rejects_nan_and_ragged():
    with pytest.raises(ValueError):
        solve_assignment([[1.0, float('nan')]])
    with pytest.raises(ValueError):
        solve_assignment([[1, 2], [3]])
