"""
Non-LLM allocation methods and the exact reference.

Every method has the same shape: ``fn(instance, referee) -> MethodResult``.
The result holds a plan ``{subtask id: robot id}`` (or ``None`` when the method
gives up) and how long the method took. The referee scores the plan later.

ours             TEMPO routing by the gold iTax label: Hungarian (ND) or the exact
                 MILP (XD), with the deployment time limit (10 s).
ours_auction     NOT the TEMPO method: an alternative solver that uses the M+ auction
                 instead of the MILP for XD missions (ND stays Hungarian).
greedy_pair      repeatedly take the cheapest still-valid (job, robot) pair.
greedy_seq       take the jobs in DAG order, give each the cheapest valid robot.
roundrobin       the repo's ``naive_solver`` (chains dealt to robots in turn).
reference        the exact makespan MILP with a long time limit (also for ND missions):
                 the best-known makespan. For ND missions the reference sum of finish
                 times also takes the Hungarian optimum, which is what LSAP minimises.

Both greedy methods are constraint-aware on purpose (skills, payload, capability,
reach, one job per robot, resource and conflict rows). They do not look at the
cross-robot timing (handoff waits) or at interference delay, because a greedy rule
has no model of them. That is the real weakness of greedy, not a handicap.
"""

import copy
import math
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'solver_node'))

from missions import Instance  # noqa: E402
from scoring import Referee  # noqa: E402
from solver_node.lsap_solver import CostModelConfig, solve_nd_st_sr_ia  # noqa: E402
from solver_node.naive_solver import allocate_subtasks  # noqa: E402
from solver_node.xd_auction import solve_xd_st_sr_ia_auction  # noqa: E402
from solver_node.xd_st_sr_ia import solve_xd_st_sr_ia  # noqa: E402

DEPLOYMENT_MILP_LIMIT_S = 10.0     # the solver_node default (milp_time_limit_s)
REFERENCE_MILP_LIMIT_S = 120.0


@dataclass
class MethodResult:
    """What a method returns."""

    method: str
    plan: Optional[Dict[str, str]]            # None = no plan produced
    time_s: float = 0.0
    note: str = ''                            # why there is no plan, or a remark
    claimed_infeasible: bool = False          # the method itself says "no valid plan"
    extras: Dict[str, Any] = field(default_factory=dict)   # tokens, calls, retries ...


def _plan_of(subtasks: List[Dict[str, Any]]) -> Dict[str, str]:
    return {st['id']: st['robot'] for st in subtasks if st.get('robot')}


def _with_limit(cfg: CostModelConfig, seconds: float) -> CostModelConfig:
    new = copy.copy(cfg)
    new.milp_time_limit_s = seconds
    return new


def _route(inst: Instance, xd_solver: Callable) -> Callable:
    return solve_nd_st_sr_ia if inst.gold_subclass.startswith('ND') else xd_solver


def _run_solver(name: str, solver: Callable, inst: Instance, limit: float) -> MethodResult:
    t0 = time.perf_counter()
    out = solver(copy.deepcopy(inst.subtasks), inst.fleet, inst.world.copy(),
                 _with_limit(inst.cfg, limit))
    dt = time.perf_counter() - t0
    if out.status != 'ok':
        return MethodResult(name, None, dt, note=out.reason[:300], claimed_infeasible=True)
    return MethodResult(name, _plan_of(out.subtasks), dt,
                        extras={'solver_method': out.solver_method,
                                'claimed_makespan': out.extras.get('makespan_s', ''),
                                'optimal': out.extras.get('optimal')})


def ours(inst: Instance, ref: Referee) -> MethodResult:
    return _run_solver('ours', _route(inst, solve_xd_st_sr_ia), inst, DEPLOYMENT_MILP_LIMIT_S)


def ours_auction(inst: Instance, ref: Referee) -> MethodResult:
    return _run_solver('ours_auction', _route(inst, solve_xd_st_sr_ia_auction), inst,
                       DEPLOYMENT_MILP_LIMIT_S)


def reference(inst: Instance, ref: Referee) -> MethodResult:
    """Exact minimum makespan for every mission (the XD MILP also handles ND missions)."""
    return _run_solver('reference', solve_xd_st_sr_ia, inst, REFERENCE_MILP_LIMIT_S)


def roundrobin(inst: Instance, ref: Referee) -> MethodResult:
    t0 = time.perf_counter()
    assigned = allocate_subtasks(copy.deepcopy(inst.subtasks), list(inst.fleet))
    return MethodResult('roundrobin', _plan_of(assigned), time.perf_counter() - t0)


# --------------------------------------------------------------------------- greedy
class _SideState:
    """Tracks the side rows (resources, conflicts) while a greedy method assigns."""

    def __init__(self, ref: Referee) -> None:
        self.rows = list(ref.resource_rows) + list(ref.conflict_rows)
        self.chosen: List[tuple] = []

    def fits(self, j: int, i: int) -> bool:
        for row in self.rows:
            c = row.coeffs.get((j, i))
            if c is None:
                continue
            used = sum(row.coeffs.get(p, 0.0) for p in self.chosen)
            if used + c > row.bound + 1e-9:
                return False
        return True

    def add(self, j: int, i: int) -> None:
        self.chosen.append((j, i))


def _plan_from_jobs(ref: Referee, robot_of_job: Dict[int, int]) -> Dict[str, str]:
    plan: Dict[str, str] = {}
    for job in ref.jobs:
        for tid in job.subtask_ids:
            plan[tid] = ref.robot_ids[robot_of_job[job.index]]
    return plan


def greedy_seq(inst: Instance, ref: Referee) -> MethodResult:
    t0 = time.perf_counter()
    side, taken, robot_of_job = _SideState(ref), set(), {}
    for job in ref.jobs:
        best, best_cost = None, math.inf
        for i in range(len(ref.robots)):
            if i in taken or not ref.eligible(job.index, i) or not side.fits(job.index, i):
                continue
            c = ref.job_cost(job.index, i)
            if c < best_cost:
                best, best_cost = i, c
        if best is None:
            return MethodResult('greedy_seq', None, time.perf_counter() - t0,
                                note=f'dead end at {job.label}')
        robot_of_job[job.index] = best
        taken.add(best)
        side.add(job.index, best)
    return MethodResult('greedy_seq', _plan_from_jobs(ref, robot_of_job),
                        time.perf_counter() - t0)


def greedy_pair(inst: Instance, ref: Referee) -> MethodResult:
    t0 = time.perf_counter()
    side, taken, robot_of_job = _SideState(ref), set(), {}
    left = {job.index for job in ref.jobs}
    while left:
        best, best_cost = None, math.inf
        for j in left:
            for i in range(len(ref.robots)):
                if i in taken or not ref.eligible(j, i) or not side.fits(j, i):
                    continue
                c = ref.job_cost(j, i)
                if c < best_cost:
                    best, best_cost = (j, i), c
        if best is None:
            return MethodResult('greedy_pair', None, time.perf_counter() - t0,
                                note=f'dead end with {len(left)} jobs left')
        j, i = best
        robot_of_job[j] = i
        taken.add(i)
        side.add(j, i)
        left.discard(j)
    return MethodResult('greedy_pair', _plan_from_jobs(ref, robot_of_job),
                        time.perf_counter() - t0)


NON_LLM_METHODS: Dict[str, Callable[[Instance, Referee], MethodResult]] = {
    'ours': ours,
    'ours_auction': ours_auction,
    'greedy_pair': greedy_pair,
    'greedy_seq': greedy_seq,
    'roundrobin': roundrobin,
}
