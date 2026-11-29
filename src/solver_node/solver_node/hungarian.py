"""
Hungarian (Kuhn-Munkres) algorithm for the Linear Sum Assignment Problem (LSAP).

Given an ``n x m`` cost matrix ``C`` (rows = tasks, columns = agents), find a
one-to-one assignment of every row to a distinct column that minimises the
total cost ``sum_i C[i][sigma(i)]``. Rectangular matrices are supported: when
``n <= m`` every row is assigned and ``m - n`` columns stay idle; when
``n > m`` the matrix is transposed internally so every column is assigned.

Implementation notes
--------------------
This is the O(n^2 m) shortest-augmenting-path formulation of the Hungarian
method (Kuhn 1955, Munkres 1957, with the potential-based speed-up of
Edmonds-Karp / Tomizawa). It is mathematically identical to the classic
"reduce rows, reduce columns, cover zeros with the minimum number of lines,
shift by the smallest uncovered value" procedure:

* ``u[i]`` and ``v[j]`` are the row / column *reductions* (dual potentials).
  The reduced cost ``C[i][j] - u[i] - v[j]`` is always >= 0, and a reduced
  cost of 0 is a "zero" of the reduced matrix.
* Each outer iteration adds one row to the matching. It grows an alternating
  tree over zeros; when no zero leads to a free column, it takes the smallest
  reduced cost ``delta`` outside the tree (the "smallest uncovered value"),
  subtracts it from uncovered entries and adds it at line intersections (done
  implicitly by updating ``u`` and ``v``), which creates a new zero.
* When the tree reaches a free column the alternating path is flipped,
  increasing the matching by one.

Forbidden pairs (a robot that cannot execute a task) are given as ``math.inf``
(or ``None``). They are replaced by a big-M penalty larger than the cost of
any assignment that uses only allowed pairs. The penalty therefore only
appears in the result when no complete feasible assignment exists, and the
result reports that case through :attr:`AssignmentResult.feasible`.
"""

from dataclasses import dataclass, field
import math
from typing import List, Optional, Sequence, Tuple

CostMatrix = Sequence[Sequence[Optional[float]]]


@dataclass
class AssignmentResult:
    """Result of a linear sum assignment."""

    # (row, col) pairs, sorted by row index. Contains min(n, m) pairs.
    pairs: List[Tuple[int, int]] = field(default_factory=list)
    # Sum of the original costs over assigned, allowed pairs.
    total_cost: float = 0.0
    # False if any assigned pair is forbidden (no full feasible matching exists).
    feasible: bool = True
    # (row, col) pairs that were forced onto forbidden entries.
    forbidden_pairs: List[Tuple[int, int]] = field(default_factory=list)

    def row_to_col(self) -> dict:
        """Return the assignment as a ``{row: col}`` mapping."""
        return dict(self.pairs)


def _is_forbidden(value: Optional[float]) -> bool:
    return value is None or (isinstance(value, float) and math.isinf(value) and value > 0)


def _validate(cost: CostMatrix) -> Tuple[int, int]:
    n = len(cost)
    if n == 0:
        return 0, 0
    m = len(cost[0])
    for i, row in enumerate(cost):
        if len(row) != m:
            raise ValueError(
                f'Cost matrix is ragged: row 0 has {m} entries, row {i} has {len(row)}.'
            )
        for j, value in enumerate(row):
            if _is_forbidden(value):
                continue
            if not isinstance(value, (int, float)) or math.isnan(value) or math.isinf(value):
                raise ValueError(f'Invalid cost at ({i}, {j}): {value!r}')
    return n, m


def _hungarian_rows_le_cols(cost: List[List[float]]) -> List[int]:
    """
    Solve LSAP for an ``n x m`` matrix with ``n <= m`` and finite entries.

    Returns ``row_to_col`` where ``row_to_col[i]`` is the column assigned to row ``i``.
    Uses 1-indexed internal arrays; index 0 is a virtual "root" column.
    """
    n = len(cost)
    m = len(cost[0])
    inf = math.inf

    u = [0.0] * (n + 1)      # row potentials (row reductions)
    v = [0.0] * (m + 1)      # column potentials (column reductions)
    p = [0] * (m + 1)        # p[j] = row matched to column j (0 = free)
    way = [0] * (m + 1)      # way[j] = previous column on the alternating path

    for i in range(1, n + 1):
        # Insert row i: start an alternating tree rooted at virtual column 0.
        p[0] = i
        j0 = 0
        minv = [inf] * (m + 1)   # smallest reduced cost reaching column j
        used = [False] * (m + 1)  # columns already in the tree ("covered")

        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            row = cost[i0 - 1]
            ui0 = u[i0]
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = row[j - 1] - ui0 - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j

            # Shift potentials by the smallest uncovered reduced cost.
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta

            j0 = j1
            if p[j0] == 0:
                break  # reached a free column -> augmenting path found

        # Flip the alternating path back to the root.
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_to_col = [-1] * n
    for j in range(1, m + 1):
        if p[j] != 0:
            row_to_col[p[j] - 1] = j - 1
    return row_to_col


def solve_assignment(cost: CostMatrix) -> AssignmentResult:
    """
    Solve a (possibly rectangular) min-cost linear sum assignment problem.

    :param cost: ``n x m`` matrix. Entries may be ``math.inf`` or ``None`` to
        mark forbidden pairs.
    :return: :class:`AssignmentResult` with ``min(n, m)`` assigned pairs.
    """
    n, m = _validate(cost)
    if n == 0 or m == 0:
        return AssignmentResult()

    finite_abs_sum = 0.0
    for row in cost:
        for value in row:
            if not _is_forbidden(value):
                finite_abs_sum += abs(float(value))
    # Any assignment using only allowed pairs costs at most finite_abs_sum, so a
    # single forbidden pair (big_m) is always worse than every feasible solution.
    big_m = 2.0 * finite_abs_sum + 1.0

    dense = [
        [big_m if _is_forbidden(value) else float(value) for value in row]
        for row in cost
    ]

    transposed = n > m
    if transposed:
        dense = [list(col) for col in zip(*dense)]

    row_to_col = _hungarian_rows_le_cols(dense)

    if transposed:
        pairs = sorted((c, r) for r, c in enumerate(row_to_col))
    else:
        pairs = [(r, c) for r, c in enumerate(row_to_col)]

    result = AssignmentResult(pairs=pairs)
    for r, c in pairs:
        value = cost[r][c]
        if _is_forbidden(value):
            result.feasible = False
            result.forbidden_pairs.append((r, c))
        else:
            result.total_cost += float(value)
    return result
