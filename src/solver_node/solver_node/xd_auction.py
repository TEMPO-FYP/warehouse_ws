"""
XD[ST-SR-IA] auction solver: a centralized simulation of M+ with MacKenzie bundle bids.

It solves the same problem as :mod:`solver_node.xd_st_sr_ia` (same jobs, duration
table, timing rows, side rows and interference zones) with a different search, so
the two solvers can be compared directly.

* **M+** (Botelho & Alami, 1999): robots negotiate only on *executable* tasks. Here
  a unit (a job, or a bundle of jobs) is in the **frontier** when every unit it
  depends on (cross ``after`` rows) already has an award. Each round, every free
  robot bids on every frontier unit; the lowest valid bid wins and the award is
  final (sequential single-item auction, one award per round).
* **MacKenzie** (2003): tightly coupled tasks are bid together. Jobs that a
  ``same_time`` or cross-job ``within`` row connects form a **bundle**; the
  auctioneer tries every combination of distinct free robots and keeps the
  cheapest one whose times obey the constraints.

A bid is the estimated finish time of the unit: each step starts after the
previous step of its job and after the committed finish of its cross-edge
predecessors; the first step of a job in an interference zone gets the delay for
``n + 1`` robots in the zone. A bid is not valid if the pair is forbidden or a
side row (resource capacity, conflict) would be exceeded.

Two additions keep the auction from getting stuck where a plan exists:

* **Look-ahead.** Before an award, the auctioneer checks that every job still
  without a robot can get a different free robot without exceeding a side row.
  The check is an assignment problem (``scipy.optimize.linear_sum_assignment``).
  It is exact for forbidden pairs plus one side row that can bind; with more rows
  it is a necessary condition only (finding any plan is NP-hard then). An award
  that fails the check is skipped and the next lowest bid is tried.
* **Backtracking** (bounded by ``max_backtracks``). If a unit has no valid bid,
  the last award is undone and its unit takes its next valid bid. With enough
  backtracks the search is complete: it finds a plan whenever one exists, or
  proves that none exists.

When every job has an award, the reported schedule comes from
:func:`solver_node.xd_st_sr_ia.evaluate_schedule`, the same LP the MILP solver
uses, so the makespans of the two solvers compare directly.
"""

import copy
from dataclasses import dataclass, field, fields
import heapq
import itertools
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment
from solver_node.lsap_solver import (
    CostModelConfig,
    normalize_fleet,
    RobotSpec,
    SolverOutcome,
    subtask_durations,
)
from solver_node.world_model import WorldModel
from solver_node.xd_jobs import Job, JobSplit, JobSplitError, split_jobs
from solver_node.xd_st_sr_ia import (
    AFTER,
    DurationTable,
    evaluate_schedule,
    InterferenceZone,
    SAME_TIME,
    SideConstraint,
    TimingConstraint,
    WITHIN,
    XdSolution,
)

SOLVER_METHOD = 'auction_mplus'
OBJECTIVE = 'sequential auction, bid = unit finish time'
DEFAULT_MAX_BUNDLE_COMBINATIONS = 200_000
DEFAULT_MAX_BACKTRACKS = 1000
_EPS = 1e-9
_BIG = 1e9

# stats['outcome'] values
PLAN = 'plan'
PROVED_INFEASIBLE = 'proved_infeasible'     # search exhausted: no plan exists
BACKTRACK_LIMIT = 'backtrack_limit'         # stopped; a plan can still exist


@dataclass
class AuctionSolution(XdSolution):
    """:class:`XdSolution` plus auction statistics and the reason for a failure."""

    stats: Dict[str, Any] = field(default_factory=dict)


@dataclass
class _Unit:
    """A job, or a bundle of jobs awarded together."""

    index: int
    jobs: List[int]                      # job indices, ascending
    order: List[str]                     # the unit's steps in a topological order
    preds: Set[int] = field(default_factory=set)   # predecessor units


class _TooManyCombos(Exception):
    """A bundle needs more robot tuples than ``max_bundle_combinations`` allows."""


class _Ranking:
    """A unit's bids as ``(bid, robots)`` in ascending order, produced on demand."""

    def __init__(self, source):
        self.items: List[Tuple[float, Tuple[int, ...]]] = []
        self._source = source
        self._done = False

    def get(self, k: int) -> Optional[Tuple[float, Tuple[int, ...]]]:
        """Entry ``k`` (calculating more bids if needed), or None past the end."""
        while len(self.items) <= k and not self._done:
            item = next(self._source, None)
            if item is None:
                self._done = True
            else:
                self.items.append(item)
        return self.items[k] if k < len(self.items) else None


def _as_timing(items: Sequence[Any]) -> List[TimingConstraint]:
    return [item if isinstance(item, TimingConstraint) else TimingConstraint(*item, AFTER)
            for item in items]


# --------------------------------------------------------------------------- units
def _build_units(jobs: Sequence[Job], timing: Sequence[TimingConstraint],
                 job_of: Dict[str, int]) -> List[_Unit]:
    """Group jobs into units: bundles of jobs that timing rows tie together."""
    parent = {j.index: j.index for j in jobs}

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        parent[find(b)] = find(a)

    for tc in timing:
        if tc.kind in (SAME_TIME, WITHIN) and job_of[tc.p] != job_of[tc.q]:
            union(job_of[tc.p], job_of[tc.q])

    # Units that wait for each other through cross edges must be awarded together.
    graph = nx.DiGraph()
    graph.add_nodes_from({find(j.index) for j in jobs})
    for tc in timing:
        a, b = find(job_of[tc.p]), find(job_of[tc.q])
        if tc.kind == AFTER and a != b:
            graph.add_edge(a, b)
    for scc in nx.strongly_connected_components(graph):
        members = sorted(scc)
        for other in members[1:]:
            union(members[0], other)

    groups: Dict[int, List[int]] = {}
    for j in jobs:
        groups.setdefault(find(j.index), []).append(j.index)
    ordered = sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])
    unit_of_job = {j: u for u, g in enumerate(ordered) for j in g}

    by_index = {j.index: j for j in jobs}
    units: List[_Unit] = []
    for u, members in enumerate(ordered):
        steps = nx.DiGraph()
        for j in members:
            ids = by_index[j].subtask_ids
            steps.add_nodes_from(ids)
            steps.add_edges_from(zip(ids, ids[1:]))
        for tc in timing:
            if tc.kind == AFTER and tc.p in steps and tc.q in steps:
                steps.add_edge(tc.p, tc.q)
        rank = {tid: k for j in members for k, tid in enumerate(by_index[j].subtask_ids)}
        order = list(nx.lexicographical_topological_sort(
            steps, key=lambda t: (rank[t], job_of[t])))
        units.append(_Unit(index=u, jobs=members, order=order))
    for tc in timing:
        a, b = unit_of_job[job_of[tc.p]], unit_of_job[job_of[tc.q]]
        if tc.kind == AFTER and a != b:
            units[b].preds.add(a)
    return units


# --------------------------------------------------------------------------- times
def _earliest_times(
    order: Sequence[str],
    duration: Dict[str, float],
    preds: Dict[str, List[str]],
    fixed_finish: Dict[str, float],
    same_time: Sequence[Tuple[str, str]],
    within: Sequence[Tuple[str, str, float]],
) -> Optional[Tuple[Dict[str, float], Dict[str, float]]]:
    """
    Earliest start/finish of the steps in ``order`` (None if timing cannot hold).

    A step starts at the latest of its lower bound and the finish of each
    predecessor (a step of this unit, or a committed step in ``fixed_finish``).
    ``same_time`` raises the earlier step's bound to the later start; ``within``
    (``S_q <= S_p + d_p + gap``) raises ``p``'s bound to ``S_q - d_p - gap``.
    Bounds only go up, so the loop either settles or the constraints conflict.
    """
    lower = {tid: 0.0 for tid in order}
    for _ in range(4 * len(order) + 10):
        start: Dict[str, float] = {}
        finish: Dict[str, float] = {}
        for tid in order:
            s = lower[tid]
            for p in preds.get(tid, ()):
                s = max(s, finish[p] if p in finish else fixed_finish.get(p, 0.0))
            start[tid] = s
            finish[tid] = s + duration[tid]
        changed = False
        for p, q in same_time:
            if abs(start[p] - start[q]) > _EPS:
                early = p if start[p] < start[q] else q
                lower[early] = max(start[p], start[q])
                changed = True
        for p, q, gap in within:
            latest = start[q] - duration[p] - gap
            if latest > start[p] + _EPS:
                lower[p] = latest
                changed = True
        if not changed:
            return start, finish
    return None


# --------------------------------------------------------------------------- auction
class _Auction:
    """State of one auction run (see :func:`auction_xd_core`)."""

    use_cache = True          # tests turn it off to show that the cache changes nothing
    lazy_bundles = True       # tests turn it off to show that the lazy order is the same

    def __init__(self, jobs, n_robots, durations, timing, side_constraints, interference,
                 max_bundle_combinations, max_backtracks=DEFAULT_MAX_BACKTRACKS,
                 lookahead=True):
        self.max_backtracks = max_backtracks
        self.lookahead = lookahead
        self.jobs = {j.index: j for j in jobs}
        self.n_robots = n_robots
        self.durations = durations
        self.timing = timing
        self.side = list(side_constraints)
        self.zones = list(interference)
        self.max_combos = max_bundle_combinations
        self.job_of = {tid: j.index for j in jobs for tid in j.subtask_ids}
        self.pos_of = {tid: k for j in jobs for k, tid in enumerate(j.subtask_ids)}

        self.preds: Dict[str, List[str]] = {}
        for j in jobs:
            ids = j.subtask_ids
            for prev, nxt in zip(ids, ids[1:]):
                self.preds.setdefault(nxt, []).append(prev)
        for tc in timing:
            if tc.kind == AFTER and tc.p not in self.preds.get(tc.q, []):
                self.preds.setdefault(tc.q, []).append(tc.p)

        self.units = _build_units(jobs, timing, self.job_of)
        self.unit_same: Dict[int, List[Tuple[str, str]]] = {}
        self.unit_within: Dict[int, List[Tuple[str, str, float]]] = {}
        unit_of_job = {j: u.index for u in self.units for j in u.jobs}
        for tc in timing:
            u = unit_of_job[self.job_of[tc.q]]
            if tc.kind == SAME_TIME:
                self.unit_same.setdefault(u, []).append((tc.p, tc.q))
            elif tc.kind == WITHIN:
                self.unit_within.setdefault(u, []).append((tc.p, tc.q, tc.gap))

        self.rows_of_pair: Dict[Tuple[int, int], List[Tuple[int, float]]] = {}
        for k, sc in enumerate(self.side):
            for pair, coef in sc.coeffs.items():
                self.rows_of_pair.setdefault(pair, []).append((k, float(coef)))
        self.used = [0.0] * len(self.side)
        self.zone_count = [0] * len(self.zones)
        # Look-ahead data: allowed pairs and the entries of each side row.
        self.job_ids = sorted(self.jobs)
        self.allowed = np.array([[durations[j][i] is not None for i in range(n_robots)]
                                 for j in self.job_ids], dtype=bool).reshape(
                                     len(self.job_ids), n_robots)
        self.row_entries: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        pos = {j: r for r, j in enumerate(self.job_ids)}
        for sc in self.side:
            items = [(pos[j], i, float(c)) for (j, i), c in sc.coeffs.items()
                     if j in pos and 0 <= i < n_robots]
            self.row_entries.append((np.array([a for a, _, _ in items], dtype=int),
                                     np.array([b for _, b, _ in items], dtype=int),
                                     np.array([c for _, _, c in items], dtype=float)))

        # Bid cache: a unit's bid for a robot tuple changes only when the committed
        # finish of an outside predecessor step or the count of one of its zones changes.
        self.ext_preds: Dict[int, Set[str]] = {}
        self.unit_zones: Dict[int, Set[int]] = {}
        for unit in self.units:
            inside = set(unit.order)
            self.ext_preds[unit.index] = {p for tid in unit.order for p in self.preds.get(tid, ())
                                          if p not in inside}
            self.unit_zones[unit.index] = {z for z, zone in enumerate(self.zones)
                                           if any(j in zone.jobs for j in unit.jobs)}
        # ranked[u]: the unit's valid bids as (bid, robots), lowest first; head[u] skips
        # entries that can never win again. With coefficients >= 0, a taken robot or a
        # side row that is full stays so, so skipped entries never come back.
        self.ranked: Dict[int, _Ranking] = {}
        self.head: Dict[int, int] = {}
        self.monotone = all(c >= 0 for sc in self.side for c in sc.coeffs.values())

        self.robot_of_job: Dict[int, int] = {}
        self.free: Set[int] = set(range(n_robots))
        self.awarded: List[int] = []                 # unit indices, in award order
        self.finish: Dict[str, float] = {}           # committed estimated finish times
        self.rounds = 0
        self.bids = 0                                # bids calculated
        self.cache_hits = 0                          # rounds a unit reused its ranked bids
        self.lookahead_checks = 0
        self.lookahead_rejects = 0                   # winning bids skipped by the look-ahead
        self.backtracks = 0
        self.dead_end = ''                           # first reason the search got stuck

    # ---- helpers
    def _zone_jobs(self, assign: Dict[int, int]) -> List[Tuple[int, int, str]]:
        """(zone, job, first step in the zone) for every job whose robot's route uses it."""
        out = []
        for z, zone in enumerate(self.zones):
            for j, i in assign.items():
                entry = zone.jobs.get(j)
                if entry is not None and i in entry[1]:
                    out.append((z, j, entry[0]))
        return out

    def _unit_times(self, unit: _Unit, assign: Dict[int, int], extra_in_zone: bool,
                    finish: Optional[Dict[str, float]] = None,
                    zone_count: Optional[List[int]] = None):
        """
        Estimated times of ``unit``'s steps under ``assign`` (None if timing fails).

        ``finish`` / ``zone_count`` default to the current committed state; a lazy
        ranking passes the state it was created in.
        """
        finish = self.finish if finish is None else finish
        zone_count = self.zone_count if zone_count is None else zone_count
        duration = {}
        for tid in unit.order:
            j = self.job_of[tid]
            duration[tid] = float(self.durations[j][assign[j]][self.pos_of[tid]])
        entries = self._zone_jobs(assign)
        added = [0] * len(self.zones)
        if extra_in_zone:
            for z, _j, _step in entries:
                added[z] += 1
        for z, _j, step in entries:
            duration[step] += self.zones[z].delay(zone_count[z] + added[z])
        return _earliest_times(unit.order, duration, self.preds, finish,
                               self.unit_same.get(unit.index, []),
                               self.unit_within.get(unit.index, []))

    def _side_ok(self, assign: Dict[int, int]) -> Optional[str]:
        """None if the side rows allow ``assign``; else the name of the row it breaks."""
        add: Dict[int, float] = {}
        for pair in assign.items():
            for k, coef in self.rows_of_pair.get(pair, ()):
                add[k] = add.get(k, 0.0) + coef
        for k, extra in add.items():
            if self.used[k] + extra > self.side[k].bound + _EPS:
                return self.side[k].name
        return None

    def _candidates(self, unit: _Unit) -> Tuple[List[Tuple[int, ...]], int]:
        """Robot tuples (one free robot per job, distinct) and their count bound."""
        eligible = [sorted(i for i in self.free if self.durations[j][i] is not None)
                    for j in unit.jobs]
        bound = 1
        for e in eligible:
            bound *= len(e)
        if bound > self.max_combos:
            return [], bound
        combos = [c for c in itertools.product(*eligible) if len(set(c)) == len(c)]
        return combos, bound

    def _recommit(self) -> None:
        """Recompute the committed times of all awarded units (zone counts changed)."""
        self.finish = {}
        for u in self.awarded:
            unit = self.units[u]
            assign = {j: self.robot_of_job[j] for j in unit.jobs}
            times = self._unit_times(unit, assign, extra_in_zone=False)
            if times is None:            # cannot happen: bounds only grow uniformly
                times = ({}, {})
            self.finish.update(times[1])

    # ---- main loop
    def _rank(self, unit: _Unit) -> None:
        """
        Make the unit's ranking: its bids for the free robots, lowest first.

        A single job has few bids, so they are all calculated and sorted. A bundle
        has one bid per tuple of distinct robots (about N^k), so its bids are made
        lazily in best-first order of a lower bound (see :meth:`_bundle_bids`).
        """
        eligible = [sorted(i for i in self.free if self.durations[j][i] is not None)
                    for j in unit.jobs]
        if len(unit.jobs) == 1 or not self.lazy_bundles:
            ranked = []
            for combo in itertools.product(*eligible):
                if len(set(combo)) < len(combo):
                    continue
                self.bids += 1
                times = self._unit_times(unit, dict(zip(unit.jobs, combo)), extra_in_zone=True)
                if times is not None:
                    ranked.append((max(times[1].values(), default=0.0), combo))
            ranked.sort()
            source = iter(ranked)
        else:
            source = self._bundle_bids(unit, eligible, self.finish, list(self.zone_count))
        self.ranked[unit.index] = _Ranking(source)
        self.head[unit.index] = 0

    def _job_alone(self, j: int, i: int, finish: Dict[str, float],
                   zone_count: List[int]) -> Dict[str, float]:
        """
        Step finishes of job ``j`` on robot ``i`` without the bundle's coupling rows.

        ``finish`` gives the finish of every outside predecessor step: committed
        steps, and for steps of the other jobs in the bundle a lower bound.
        """
        ids = self.jobs[j].subtask_ids
        duration = {tid: float(self.durations[j][i][k]) for k, tid in enumerate(ids)}
        for z, zone in enumerate(self.zones):
            entry = zone.jobs.get(j)
            if entry is not None and i in entry[1]:
                duration[entry[0]] += zone.delay(zone_count[z] + 1)
        times = _earliest_times(ids, duration, self.preds, finish, (), ())
        return times[1] if times else {tid: float('inf') for tid in ids}

    def _alone_bounds(self, unit: _Unit, eligible: List[List[int]],
                      finish: Dict[str, float], zone_count: List[int]):
        """
        For each job of the bundle: ``(lower bound, robot)`` pairs, lowest first.

        A handoff inside the bundle (a cross ``after`` row from job p to job q) makes
        q wait for p. The bound of q therefore uses, for p's step, the earliest finish
        that p can reach with *any* robot: no real tuple can be earlier, so the bound
        stays valid, and it is close to the real bid. One pass per job is enough for
        a chain of handoffs through all the bundle's jobs.
        """
        best: Dict[str, float] = {}
        alone: List[List[Tuple[float, int]]] = []
        for _ in range(len(unit.jobs)):
            fixed = dict(finish)
            fixed.update(best)
            new_best: Dict[str, float] = {}
            alone = []
            for j, robots in zip(unit.jobs, eligible):
                rows = []
                for i in robots:
                    fin = self._job_alone(j, i, fixed, zone_count)
                    rows.append((max(fin.values(), default=0.0), i))
                    for tid, f in fin.items():
                        if f < new_best.get(tid, float('inf')):
                            new_best[tid] = f
                alone.append(sorted(rows))
            if new_best == best:
                break
            best = new_best
        return alone

    def _bundle_bids(self, unit: _Unit, eligible: List[List[int]],
                     finish: Dict[str, float], zone_count: List[int]):
        """
        Yield the bundle's bids in ascending ``(bid, robots)`` order, lazily.

        Lower bound of a tuple = the latest of its jobs' bounds from
        :meth:`_alone_bounds` (the coupling rows and a larger zone count only delay
        steps, and no robot can beat the best case of a handoff partner). Tuples are
        visited in order of that bound; a bid is yielded only when no unvisited tuple
        can have a lower (or equal) bid, so the order is the same as a full sort.
        """
        k = len(unit.jobs)
        alone = self._alone_bounds(unit, eligible, finish, zone_count)
        if any(not a for a in alone):
            return
        start = (0,) * k
        bounds = [(max(alone[t][0][0] for t in range(k)), start)]
        seen = {start}
        exact: List[Tuple[float, Tuple[int, ...]]] = []
        evaluated = 0
        while bounds or exact:
            while bounds and (not exact or bounds[0][0] <= exact[0][0]):
                _lb, idx = heapq.heappop(bounds)
                for t in range(k):
                    if idx[t] + 1 < len(alone[t]):
                        nxt = idx[:t] + (idx[t] + 1,) + idx[t + 1:]
                        if nxt not in seen:
                            seen.add(nxt)
                            heapq.heappush(bounds, (max(alone[q][nxt[q]][0] for q in range(k)),
                                                    nxt))
                combo = tuple(alone[t][idx[t]][1] for t in range(k))
                if len(set(combo)) < k:
                    continue
                evaluated += 1
                self.bids += 1
                if evaluated > self.max_combos:
                    raise _TooManyCombos(
                        f'bundle of jobs {unit.jobs} needed more than {self.max_combos} '
                        f'robot combinations')
                times = self._unit_times(unit, dict(zip(unit.jobs, combo)), True,
                                         finish, zone_count)
                if times is not None:
                    heapq.heappush(exact, (max(times[1].values(), default=0.0), combo))
            if exact:
                yield heapq.heappop(exact)

    def _stale(self, unit: _Unit) -> bool:
        """
        Return True if a bundle ranking should be made again from the free robots.

        A bundle ranking is made from the robots that are free at that time. When
        its best remaining entry uses a robot that is now taken, walking on would
        create (and skip) many tuples with taken robots; a new ranking over the free
        robots gives the same order of valid tuples for far fewer bids.
        """
        if len(unit.jobs) == 1:
            return False
        item = self.ranked[unit.index].get(self.head[unit.index])
        return item is not None and any(i not in self.free for i in item[1])

    def _valid_from(self, unit: _Unit, k: int) -> Optional[int]:
        """Index of the first entry at or after ``k`` that is valid now (None if none)."""
        ranking = self.ranked[unit.index]
        while True:
            item = ranking.get(k)
            if item is None:
                return None
            combo = item[1]
            if all(i in self.free for i in combo) and \
                    self._side_ok(dict(zip(unit.jobs, combo))) is None:
                return k
            k += 1

    def _no_bid_reason(self, unit: _Unit) -> str:
        """Why no robot tuple gives the unit a valid bid (only for the failure text)."""
        combos, bound = self._candidates(unit)
        causes: Set[str] = set()
        if bound > self.max_combos:
            return f'jobs {unit.jobs} get no valid bid ({bound} robot tuples, causes not listed)'
        if not combos:
            causes.add('no free robot can do it')
        for combo in combos:
            assign = dict(zip(unit.jobs, combo))
            broken = self._side_ok(assign)
            if broken is not None:
                causes.add(f"side row '{broken}' would be exceeded")
            elif self._unit_times(unit, assign, extra_in_zone=True) is None:
                causes.add('its timing constraints cannot hold')
            elif self.lookahead:
                causes.add('each robot choice leaves another job without a valid robot')
        return f"jobs {unit.jobs} get no valid bid: {'; '.join(sorted(causes))}"

    def _completable(self, tentative: Dict[int, int]) -> bool:
        """
        Look-ahead check: every job still without a robot must be able to get one.

        Pairs whose coefficient exceeds a row's remaining capacity are removed.
        A complete assignment of the remaining jobs must exist, and for each side
        row its minimum use must fit the remaining capacity. Exact with at most
        one row that can bind; a necessary condition otherwise.
        """
        self.lookahead_checks += 1
        rem = [r for r, j in enumerate(self.job_ids)
               if j not in self.robot_of_job and j not in tentative]
        if not rem:
            return True
        taken = set(tentative.values())
        cols = [i for i in sorted(self.free) if i not in taken]
        if len(cols) < len(rem):
            return False
        cap = [sc.bound - self.used[k] for k, sc in enumerate(self.side)]
        for pair in tentative.items():
            for k, coef in self.rows_of_pair.get(pair, ()):
                cap[k] -= coef
        if any(c < -_EPS for c in cap):
            return False
        row_of = np.full(len(self.job_ids), -1)
        row_of[rem] = np.arange(len(rem))
        col_of = np.full(self.n_robots, -1)
        col_of[cols] = np.arange(len(cols))
        allowed = self.allowed[np.ix_(rem, cols)].copy()
        local = []                       # (k, rows, cols, coefs) restricted to rem x cols
        for k, (rr, cc, vv) in enumerate(self.row_entries):
            if not len(rr):
                continue
            a, b = row_of[rr], col_of[cc]
            keep = (a >= 0) & (b >= 0)
            a, b, v = a[keep], b[keep], vv[keep]
            if not len(a):
                continue
            over = v > cap[k] + _EPS
            allowed[a[over], b[over]] = False
            a, b, v = a[~over], b[~over], v[~over]
            if not len(a):
                continue
            # Can the row bind at all? (largest use: each job takes its largest entry)
            most = np.zeros(len(rem))
            np.maximum.at(most, a, v)
            if most.sum() > cap[k] + _EPS:
                local.append((k, a, b, v))
        cost = np.where(allowed, 0.0, _BIG)
        for k, a, b, v in local:
            np.add.at(cost, (a, b), v / max(cap[k], _EPS))
        r_idx, c_idx = linear_sum_assignment(cost)
        if not allowed[r_idx, c_idx].all():
            return False
        chosen = set(zip(r_idx.tolist(), c_idx.tolist()))
        for k, a, b, v in local:
            use = sum(val for x, y, val in zip(a.tolist(), b.tolist(), v.tolist())
                      if (x, y) in chosen)
            if use <= cap[k] + _EPS:
                continue
            row_cost = np.where(allowed, 0.0, _BIG)
            np.add.at(row_cost, (a, b), v)
            r2, c2 = linear_sum_assignment(row_cost)
            if not allowed[r2, c2].all() or row_cost[r2, c2].sum() > cap[k] + _EPS:
                return False
        return True

    def _choose(self, frontier: List[int], tried: Set[Tuple[int, ...]]):
        """
        Lowest valid bid over the frontier that passes the look-ahead.

        Returns ``(bid, unit, combo)``, or ``None`` if some unit can get no award (a dead
        end); raises :class:`_TooManyCombos` if a bundle needs too many robot tuples.
        ``tried`` holds combos already tried at this level (then the frontier is a single
        unit).
        """
        heap = []
        for u in frontier:
            unit = self.units[u]
            if self.use_cache and u in self.ranked and not self._stale(unit):
                self.cache_hits += 1
            else:
                self._rank(unit)
            k = self._valid_from(unit, self.head[u])
            if self.monotone and k is not None:
                self.head[u] = k          # entries before k can never be valid again here
            while k is not None and self.ranked[u].get(k)[1] in tried:
                k = self._valid_from(unit, k + 1)
            if k is None:
                self.dead_end = self.dead_end or self._no_bid_reason(unit)
                return None
            bid, combo = self.ranked[u].get(k)
            heap.append((bid, u, combo, k))
        heapq.heapify(heap)
        while heap:
            bid, u, combo, k = heapq.heappop(heap)
            unit = self.units[u]
            if not self.lookahead or self._completable(dict(zip(unit.jobs, combo))):
                return bid, u, combo
            self.lookahead_rejects += 1
            k = self._valid_from(unit, k + 1)
            while k is not None and self.ranked[u].get(k)[1] in tried:
                k = self._valid_from(unit, k + 1)
            if k is None:
                # Every choice for this unit strands another job: a dead end.
                self.dead_end = self.dead_end or self._no_bid_reason(unit)
                return None
            nbid, ncombo = self.ranked[u].get(k)
            heapq.heappush(heap, (nbid, u, ncombo, k))
        return None

    def _snapshot(self):
        return (dict(self.robot_of_job), set(self.free), list(self.used),
                list(self.zone_count), list(self.awarded), dict(self.finish),
                dict(self.ranked), dict(self.head))

    def _restore(self, snap) -> None:
        (self.robot_of_job, self.free, self.used, self.zone_count, self.awarded,
         self.finish, self.ranked, self.head) = (
            dict(snap[0]), set(snap[1]), list(snap[2]), list(snap[3]), list(snap[4]),
            dict(snap[5]), dict(snap[6]), dict(snap[7]))

    def run(self) -> Tuple[str, str, str]:
        """Award every unit; return ``(status, outcome, reason)``."""
        if self.lookahead and not self._completable({}):
            return ('infeasible', PROVED_INFEASIBLE,
                    'no complete assignment exists: the jobs cannot all get different '
                    'allowed robots within the side rows')
        stack: List[Tuple[Any, int, Set[Tuple[int, ...]]]] = []
        n_units = len(self.units)
        while len(self.awarded) < n_units:
            self.rounds += 1
            done = set(self.awarded)
            frontier = sorted(u.index for u in self.units if u.index not in done
                              and all(p in done for p in u.preds))
            if not frontier:
                return 'error', '', 'auction frontier is empty (cyclic unit dependencies)'
            try:
                choice = self._choose(frontier, set())
            except _TooManyCombos as exc:
                return 'error', '', str(exc)
            tried: Set[Tuple[int, ...]] = set()
            while choice is None or isinstance(choice, str):
                if isinstance(choice, str):
                    return 'error', '', choice
                if not stack and not (self.max_backtracks == 0 and self.awarded):
                    return ('infeasible', PROVED_INFEASIBLE,
                            'no complete assignment exists (search exhausted); '
                            f'first dead end: {self.dead_end}')
                if not stack or self.backtracks >= self.max_backtracks:
                    return ('infeasible', BACKTRACK_LIMIT,
                            f'stopped after {self.backtracks} backtracks; '
                            f'first dead end: {self.dead_end}')
                snap, u, tried = stack.pop()
                self._restore(snap)
                self.backtracks += 1
                try:
                    choice = self._choose([u], tried)
                except _TooManyCombos as exc:
                    return 'error', '', str(exc)
            _bid, u, combo = choice
            if self.max_backtracks > 0:
                stack.append((self._snapshot(), u, tried | {combo}))
            self._award(self.units[u], dict(zip(self.units[u].jobs, combo)))
        return 'ok', PLAN, ''

    def _award(self, unit: _Unit, assign: Dict[int, int]) -> None:
        for j, i in assign.items():
            self.robot_of_job[j] = i
            self.free.discard(i)
            for k, coef in self.rows_of_pair.get((j, i), ()):
                self.used[k] += coef
        old_finish, old_count = self.finish, list(self.zone_count)
        for z, _j, _step in self._zone_jobs(assign):
            self.zone_count[z] += 1
        self.awarded.append(unit.index)
        self._recommit()
        moved = {t for t, f in old_finish.items() if abs(self.finish.get(t, f) - f) > _EPS}
        zones = {z for z, n in enumerate(old_count) if self.zone_count[z] != n}
        self.ranked.pop(unit.index, None)
        for u in list(self.ranked):
            if self.ext_preds[u] & moved or self.unit_zones[u] & zones:
                del self.ranked[u]


def auction_xd_core(
    jobs: Sequence[Job],
    n_robots: int,
    durations: DurationTable,
    timing: Sequence[Any],
    side_constraints: Sequence[SideConstraint] = (),
    interference: Sequence[InterferenceZone] = (),
    max_bundle_combinations: int = DEFAULT_MAX_BUNDLE_COMBINATIONS,
    max_backtracks: int = DEFAULT_MAX_BACKTRACKS,
    lookahead: bool = True,
) -> AuctionSolution:
    """
    Allocate XD[ST-SR-IA] jobs with a sequential frontier auction (M+ / MacKenzie).

    Takes the same inputs as :func:`solver_node.xd_st_sr_ia.solve_xd_core`. The
    result's ``stats`` holds ``outcome`` (``plan``, ``proved_infeasible`` or
    ``backtrack_limit``), ``search_s``, ``schedule_lp_s``, ``rounds``, ``bids`` (bids
    calculated), ``cache_hits`` (rounds in which a unit reused its sorted bids),
    ``lookahead_checks``, ``lookahead_rejects`` and ``backtracks``; ``message``
    explains a failure. ``optimal`` is always False. ``max_backtracks=0`` and
    ``lookahead=False`` give the plain sequential auction (no recovery).
    """
    t0 = time.perf_counter()
    if not jobs:
        return AuctionSolution(status='ok', stats={'outcome': PLAN, 'search_s': 0.0,
                                                   'schedule_lp_s': 0.0, 'rounds': 0,
                                                   'bids': 0})
    timing = _as_timing(timing)
    auction = _Auction(jobs, n_robots, durations, timing, side_constraints, interference,
                       max_bundle_combinations, max_backtracks, lookahead)
    status, outcome, reason = auction.run()
    t1 = time.perf_counter()
    stats = {'outcome': outcome or 'error', 'search_s': t1 - t0, 'schedule_lp_s': 0.0,
             'rounds': auction.rounds, 'bids': auction.bids,
             'cache_hits': auction.cache_hits,
             'lookahead_checks': auction.lookahead_checks,
             'lookahead_rejects': auction.lookahead_rejects,
             'backtracks': auction.backtracks}
    if status != 'ok':
        return AuctionSolution(status=status, message=reason,
                               robot_of_job=dict(auction.robot_of_job), stats=stats)

    sol = evaluate_schedule(jobs, durations, timing, robot_of_job=auction.robot_of_job,
                            interference=interference)
    stats['schedule_lp_s'] = time.perf_counter() - t1
    result = AuctionSolution(**{f.name: getattr(sol, f.name) for f in fields(XdSolution)},
                             stats=stats)
    result.optimal = False
    if sol.status != 'ok':
        result.message = ('the awarded plan has no feasible schedule '
                          f'(timing rows cannot hold): {sol.message}')
    return result


# --------------------------------------------------------------------------- wrapper
def _job_reasons(job: Job, reasons: List[str]) -> str:
    why = '; '.join(sorted({r for r in reasons if r})) or 'no eligible robot'
    return f'{job.label} {job.subtask_ids}: {why}'


def _zone_report(zone: InterferenceZone, sol: XdSolution) -> Dict[str, Any]:
    users = [j for j, (_step, robots) in zone.jobs.items() if sol.robot_of_job.get(j) in robots]
    return {
        'name': zone.name,
        'jobs_in_zone': len(users),
        'delay_per_job_s': round(zone.delay(len(users)), 3),
    }


def solve_xd_st_sr_ia_auction(
    subtasks: List[Dict[str, Any]],
    fleet: Any,
    world: Optional[WorldModel] = None,
    cfg: Optional[CostModelConfig] = None,
) -> SolverOutcome:
    """
    Allocate an XD[ST-SR-IA] mission with the frontier auction.

    Same inputs, early exits and output format as
    :func:`solver_node.xd_st_sr_ia.solve_xd_st_sr_ia`; only the search differs.
    ``extras['solver_stats']`` adds the auction statistics.
    """
    from solver_node.xd_builders import (   # local import, as in xd_st_sr_ia
        build_conflict_rows,
        build_interference_zones,
        build_resource_rows,
        load_shared_resources,
    )
    from solver_node.xd_st_sr_ia import build_timing_constraints

    world = world or WorldModel()
    cfg = cfg or CostModelConfig()
    robots: List[RobotSpec] = normalize_fleet(fleet)
    robot_ids = [r.robot_id for r in robots]
    outcome = SolverOutcome(status='infeasible', solver_method=SOLVER_METHOD, robots=robot_ids)

    try:
        split: JobSplit = split_jobs(subtasks, world=world)
    except JobSplitError as exc:
        outcome.reason = f'Cannot form XD[ST-SR-IA] jobs: {exc}'
        return outcome
    jobs = split.jobs

    if not jobs:
        outcome.status = 'ok'
        return outcome
    if not robots:
        outcome.reason = 'No robots available in the fleet.'
        return outcome
    if len(jobs) > len(robots):
        outcome.reason = (
            f'XD[ST-SR-IA] requires at most one job per robot, but the plan has '
            f'{len(jobs)} jobs and only {len(robots)} robots. '
            f'The mission is time-extended (TA) and must be reclassified.'
        )
        return outcome

    walks = [[subtask_durations(job.subtasks, r, world, cfg,
                                object_locations=split.object_locations) for r in robots]
             for job in jobs]
    durations: DurationTable = [[w.durations for w in row] for row in walks]
    reasons: List[List[str]] = [[w.reason for w in row] for row in walks]
    outcome.cost_matrix = [
        [None if d is None else round(sum(d), 3) for d in row] for row in durations
    ]
    outcome.cost_matrix_rows = [job.label for job in jobs]

    stuck = [job for job in jobs if all(d is None for d in durations[job.index])]
    if stuck:
        outcome.reason = 'No eligible robot for: ' + ' | '.join(
            _job_reasons(job, reasons[job.index]) for job in stuck)
        return outcome

    timing, problems = build_timing_constraints(subtasks, split)
    if problems:
        outcome.reason = 'Timing constraints cannot hold: ' + '; '.join(problems)
        return outcome

    spec = cfg.shared_resources if cfg.shared_resources is not None else load_shared_resources()
    resource_rows = build_resource_rows(jobs, walks, world, spec, split.object_locations)
    conflict_rows = build_conflict_rows(jobs, robots, walks, world, spec,
                                        split.object_locations)
    zones = build_interference_zones(jobs, walks, world, spec, split.object_locations)

    sol = auction_xd_core(jobs, len(robots), durations, timing,
                          resource_rows + conflict_rows, zones)
    if sol.status != 'ok':
        outcome.status = 'infeasible' if sol.status == 'infeasible' else 'error'
        if sol.stats.get('outcome') == PROVED_INFEASIBLE:
            tail = ('The search is complete, so no assignment obeys the side rows: '
                    'reclassify the mission (e.g. as TA) or relax a resource.')
        else:
            tail = 'A feasible assignment can still exist.'
        outcome.reason = f'The XD[ST-SR-IA] auction found no complete assignment: ' \
                         f'{sol.message}. {tail}'
        outcome.extras = {'solver_stats': dict(sol.stats)}
        return outcome

    # ---- assignment output (same format as the MILP wrapper)
    robot_for_subtask: Dict[str, str] = {}
    prev_in_job: Dict[str, Optional[str]] = {}
    for job in jobs:
        robot_id = robot_ids[sol.robot_of_job[job.index]]
        prev = None
        for tid in job.subtask_ids:
            robot_for_subtask[tid] = robot_id
            prev_in_job[tid] = prev
            prev = tid
        outcome.assignment.append({
            'task_index': job.index,
            'job_index': job.index,
            'objects': list(job.objects),
            'subtask_ids': job.subtask_ids,
            'robot': robot_id,
            'estimated_cost_s': round(sum(durations[job.index][sol.robot_of_job[job.index]]), 3),
            'estimated_finish_s': round(sol.job_finish[job.index], 3),
        })

    assigned: List[Dict[str, Any]] = []
    for st in subtasks:
        st_copy = copy.deepcopy(st)
        st_copy['robot'] = robot_for_subtask[st['id']]
        deps = list(st_copy.get('dependencies', []) or [])
        prev = prev_in_job[st['id']]
        if prev is not None and prev not in deps:
            deps.append(prev)   # serialize the robot's own steps for the dispatcher
        st_copy['dependencies'] = deps
        assigned.append(st_copy)

    outcome.status = 'ok'
    outcome.subtasks = assigned
    outcome.total_cost = round(sol.makespan, 3)
    outcome.extras = {
        'objective': OBJECTIVE,
        'makespan_s': round(sol.makespan, 3),
        'sum_job_finish_s': round(sol.sum_finish, 3),
        'optimal': False,
        'cross_edges': [list(e) for e in split.cross_edges],
        'timing_constraints': [
            {'p': tc.p, 'q': tc.q, 'kind': tc.kind,
             **({'gap_s': tc.gap} if tc.kind == WITHIN else {})}
            for tc in timing
        ],
        'side_constraints': [
            {'name': sc.name, 'bound': sc.bound} for sc in resource_rows
        ] + ([{'name': name, 'pairs': sum(1 for c in conflict_rows if c.name == name)}
              for name in sorted({c.name for c in conflict_rows})]),
        'interference': [_zone_report(zone, sol) for zone in zones],
        'schedule': [
            {
                'id': tid,
                'robot': robot_for_subtask[tid],
                'job_index': split.job_of[tid],
                'planned_start_s': round(sol.start[tid], 3),
                'planned_finish_s': round(sol.finish[tid], 3),
            }
            for tid in split.order
        ],
        'solver_stats': dict(sol.stats),
    }
    return outcome
