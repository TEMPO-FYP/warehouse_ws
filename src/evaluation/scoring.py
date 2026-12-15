"""
Referee for the allocation comparison: scores ANY robot assignment of a mission.

Every method (TEMPO solvers, greedy, round-robin, direct LLM) hands in the same thing:
a map ``subtask id -> robot id``. The referee decides if the plan is feasible and,
if it is, computes its makespan. It knows nothing about how the plan was made.

Shared physics
--------------
The referee reuses the cost model of ``solver_node`` (travel time = distance / speed,
fixed pick / place / navigate times, payload, skill and capability rules, shared
resource rows, interference delay, handoff timing) so that all methods are judged by
the same yardstick. It does not call any allocation algorithm. Makespans therefore
compare directly with the numbers in ``results/xd_ia_bench*``.

Violation codes (each one is a way to fail):
    MISSING_ASSIGNMENT  a subtask got no robot
    UNKNOWN_SUBTASK     the plan names a subtask that does not exist (hallucination)
    UNKNOWN_ROBOT       the plan names a robot that does not exist (hallucination)
    JOB_SPLIT           the steps of one pick-and-place job are on different robots
    ROBOT_REUSED        one robot got two jobs (the mission is IA: one job per robot)
    SKILL               the robot lacks a skill the job needs
    PAYLOAD             the object is heavier than the robot payload
    CAPABILITY          the robot lacks a capability (for example ramp_traversal)
    REACH               a stationary arm cannot reach the target
    INACTIVE            the robot is not active
    RESOURCE_LIMIT      a shared resource is used above its capacity (ramp)
    CONFLICT            two robots that must not share a zone do so
    TIMING              the timing rows (handoff, same_time, within) cannot hold
"""

import math
import os
import statistics
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'solver_node'))

from solver_node.lsap_solver import (  # noqa: E402
    CostModelConfig,
    normalize_fleet,
    RobotSpec,
    subtask_durations,
)
from solver_node.world_model import WorldModel  # noqa: E402
from solver_node.xd_builders import (  # noqa: E402
    build_conflict_rows,
    build_interference_zones,
    build_resource_rows,
    load_shared_resources,
)
from solver_node.xd_jobs import JobSplit, split_jobs  # noqa: E402
from solver_node.xd_st_sr_ia import build_timing_constraints, evaluate_schedule  # noqa: E402

VIOLATION_CODES = (
    'MISSING_ASSIGNMENT', 'UNKNOWN_SUBTASK', 'UNKNOWN_ROBOT', 'JOB_SPLIT', 'ROBOT_REUSED',
    'SKILL', 'PAYLOAD', 'CAPABILITY', 'REACH', 'INACTIVE', 'RESOURCE_LIMIT', 'CONFLICT',
    'TIMING', 'OTHER',
)
# Violations that mean the plan is not even a well-formed answer (hallucination class).
HALLUCINATION_CODES = ('UNKNOWN_SUBTASK', 'UNKNOWN_ROBOT', 'MISSING_ASSIGNMENT')


@dataclass
class Score:
    """Outcome of scoring one plan."""

    feasible: bool
    violations: List[Tuple[str, str]] = field(default_factory=list)  # (code, detail)
    makespan: Optional[float] = None
    sum_finish: Optional[float] = None
    total_busy_s: Optional[float] = None          # sum of the robots' own work time
    busy_by_robot: Dict[str, float] = field(default_factory=dict)
    robots_used: int = 0

    @property
    def codes(self) -> List[str]:
        return sorted({c for c, _ in self.violations})

    @property
    def load_balance(self) -> Optional[float]:
        """Coefficient of variation of the busy time of the robots used (0 = even)."""
        vals = list(self.busy_by_robot.values())
        if len(vals) < 2 or not statistics.mean(vals):
            return 0.0 if vals else None
        return statistics.pstdev(vals) / statistics.mean(vals)

    @property
    def utilization(self) -> Optional[float]:
        """Busy time of the used robots over (robots used x makespan)."""
        if not self.feasible or not self.makespan or not self.robots_used:
            return None
        return (self.total_busy_s or 0.0) / (self.robots_used * self.makespan)


class Referee:
    """Holds everything about one mission that does not depend on the plan."""

    def __init__(self, subtasks: List[Dict[str, Any]], fleet: Any, world: WorldModel,
                 cfg: Optional[CostModelConfig] = None) -> None:
        self.subtasks = subtasks
        self.fleet = fleet
        self.world = world
        self.cfg = cfg or CostModelConfig()
        self.robots: List[RobotSpec] = normalize_fleet(fleet)
        self.robot_ids = [r.robot_id for r in self.robots]
        self.subtask_ids = [st['id'] for st in subtasks]

        self.split: JobSplit = split_jobs(subtasks, world=world)   # raises on a bad DAG
        self.jobs = self.split.jobs
        self.walks = [[subtask_durations(job.subtasks, r, world, self.cfg,
                                         object_locations=self.split.object_locations)
                       for r in self.robots] for job in self.jobs]
        self.durations = [[w.durations for w in row] for row in self.walks]
        self.timing, self.timing_problems = build_timing_constraints(subtasks, self.split)
        spec = (self.cfg.shared_resources if self.cfg.shared_resources is not None
                else load_shared_resources())
        self.resource_rows = build_resource_rows(
            self.jobs, self.walks, world, spec, self.split.object_locations)
        self.conflict_rows = build_conflict_rows(
            self.jobs, self.robots, self.walks, world, spec, self.split.object_locations)
        self.zones = build_interference_zones(
            self.jobs, self.walks, world, spec, self.split.object_locations)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _code_of(reason: str) -> str:
        if 'not active' in reason:
            return 'INACTIVE'
        if 'lacks skill' in reason:
            return 'SKILL'
        if 'payload' in reason:
            return 'PAYLOAD'
        if 'lacks capability' in reason:
            return 'CAPABILITY'
        if 'stationary' in reason:
            return 'REACH'
        return 'OTHER'

    def eligible(self, job_index: int, robot_index: int) -> bool:
        """True if the robot can do the job at all (skill, payload, capability, reach)."""
        return self.durations[job_index][robot_index] is not None

    def job_cost(self, job_index: int, robot_index: int) -> float:
        d = self.durations[job_index][robot_index]
        return math.inf if d is None else sum(d)

    # ------------------------------------------------------------------ scoring
    def score(self, robot_of_subtask: Dict[str, str]) -> Score:
        """Score a plan given as ``{subtask id: robot id}``."""
        out = Score(feasible=False)
        v = out.violations
        known = set(self.subtask_ids)
        for tid in robot_of_subtask:
            if tid not in known:
                v.append(('UNKNOWN_SUBTASK', f"plan names subtask '{tid}'"))
        for tid in self.subtask_ids:
            if tid not in robot_of_subtask or robot_of_subtask[tid] in (None, ''):
                v.append(('MISSING_ASSIGNMENT', f"subtask '{tid}' has no robot"))
        index_of = {rid: i for i, rid in enumerate(self.robot_ids)}
        for tid, rid in robot_of_subtask.items():
            if tid in known and rid not in index_of and rid not in (None, ''):
                v.append(('UNKNOWN_ROBOT', f"subtask '{tid}' -> unknown robot '{rid}'"))
        if v:
            return out

        robot_of_job: Dict[int, int] = {}
        for job in self.jobs:
            used = {robot_of_subtask[t] for t in job.subtask_ids}
            if len(used) > 1:
                v.append(('JOB_SPLIT', f'{job.label} is split over {sorted(used)}'))
            else:
                robot_of_job[job.index] = index_of[next(iter(used))]
        if v:
            return out

        per_robot: Dict[int, List[int]] = {}
        for j, i in robot_of_job.items():
            per_robot.setdefault(i, []).append(j)
        for i, js in per_robot.items():
            if len(js) > 1:
                v.append(('ROBOT_REUSED',
                          f'{self.robot_ids[i]} got {len(js)} jobs (IA: one job per robot)'))
        for j, i in robot_of_job.items():
            if self.durations[j][i] is None:
                reason = self.walks[j][i].reason
                v.append((self._code_of(reason), f'{self.jobs[j].label}: {reason}'))
        for row in self.resource_rows:
            used_amount = sum(c for (j, i), c in row.coeffs.items()
                              if robot_of_job.get(j) == i)
            if used_amount > row.bound + 1e-9:
                v.append(('RESOURCE_LIMIT',
                          f"'{row.name}' used by {used_amount:.0f} jobs, limit {row.bound:.0f}"))
        for row in self.conflict_rows:
            used_amount = sum(c for (j, i), c in row.coeffs.items()
                              if robot_of_job.get(j) == i)
            if used_amount > row.bound + 1e-9:
                v.append(('CONFLICT', f"'{row.name}' conflict"))
        if self.timing_problems:
            v.extend(('TIMING', p) for p in self.timing_problems)
        if v:
            return out

        sol = evaluate_schedule(self.jobs, self.durations, self.timing,
                                robot_of_job=robot_of_job, interference=self.zones)
        if sol.status != 'ok':
            v.append(('TIMING', sol.message))
            return out
        out.feasible = True
        out.makespan = sol.makespan
        out.sum_finish = sol.sum_finish
        busy: Dict[str, float] = {}
        for j, i in robot_of_job.items():
            busy[self.robot_ids[i]] = busy.get(self.robot_ids[i], 0.0) + sum(self.durations[j][i])
        out.busy_by_robot = busy
        out.total_busy_s = sum(busy.values())
        out.robots_used = len(busy)
        return out
