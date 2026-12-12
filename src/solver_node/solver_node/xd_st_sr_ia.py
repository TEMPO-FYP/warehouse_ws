"""
XD[ST-SR-IA] solver: assignment with side constraints and cross-robot precedence.

iTax semantics (Korsah et al., 2013): ``XD`` means a robot's effective cost for
a task depends on other robots' schedules. Here the coupling comes from
*cross edges* - dependencies between subtasks of different jobs (e.g. "place
blue only after red is placed") - and, optionally, from Mazzola-Neebe side
constraints on shared resources (the ramp).

Model (a MILP; see Mazzola & Neebe 1986 for the APSC core)::

    min  M                      then, with M fixed at its optimum,  min sum_j C_j
    s.t. sum_i x_ij = 1                          for every job j          (2)
         sum_j x_ij <= 1                         for every robot i        (3)
         x_ij = 0                                for forbidden pairs      (4)
         sum_ij r_ijk x_ij <= b_k                for every side row k     (5)
         S_s >= 0                                                         (6)
         S_s' >= S_s + sum_i d_is x_ij           consecutive s -> s' in j (7)
         S_q  >= S_p + sum_i d_ip x_i,job(p)     every cross edge p -> q  (8)
         C_j  >= S_last(j) + sum_i d_i,last x_ij                          (9)
         M    >= C_j                                                      (10)
         x binary; S, C, M continuous

``d_is`` is the duration of subtask ``s`` on robot ``i`` (travel + action
time, from :func:`lsap_solver.subtask_durations`). Each ``sum_i d x`` term is
linear because exactly one ``x_ij`` of a job is 1, so it equals the chosen
robot's duration. The objective is lexicographic (two solves, no epsilon):
first the makespan, then total job finish time as a tie-breaker.

The solver's ``S`` values may contain arbitrary slack, so reported planned
times come from an earliest-start forward pass over the chosen assignment.
"""

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from solver_node.lsap_solver import (
    CostModelConfig,
    normalize_fleet,
    RobotSpec,
    SolverOutcome,
    subtask_durations,
)
from solver_node.world_model import WorldModel
from solver_node.xd_jobs import Edge, Job, JobSplit, JobSplitError, split_jobs

SOLVER_METHOD = 'milp_highs_makespan'
OBJECTIVE = 'lexicographic(makespan, sum_job_finish)'

# durations[j][i]: per-step durations of job j on robot i, or None if forbidden.
DurationTable = List[List[Optional[List[float]]]]


@dataclass
class SideConstraint:
    """One Mazzola-Neebe row: ``sum_{(j,i)} coeffs[(j,i)] * x_ij <= bound``."""

    name: str
    coeffs: Dict[Tuple[int, int], float]
    bound: float


@dataclass
class XdSolution:
    """Result of :func:`solve_xd_core`."""

    status: str                                  # ok | infeasible | error
    message: str = ''
    robot_of_job: Dict[int, int] = field(default_factory=dict)
    makespan: float = 0.0
    sum_finish: float = 0.0
    start: Dict[str, float] = field(default_factory=dict)
    finish: Dict[str, float] = field(default_factory=dict)
    job_finish: Dict[int, float] = field(default_factory=dict)
    optimal: bool = False


# --------------------------------------------------------------------------- schedule
def evaluate_schedule(
    jobs: Sequence[Job],
    durations: DurationTable,
    cross_edges: Sequence[Edge],
    order: Sequence[str],
    robot_of_job: Dict[int, int],
) -> XdSolution:
    """
    Earliest start/finish of every subtask for a fixed assignment.

    A subtask starts when the previous step of its own job and every cross-edge
    predecessor have finished. ``order`` must be a topological order of the
    DAG (all in-job and cross edges point forward in it).
    """
    job_of: Dict[str, int] = {}
    pos_in_job: Dict[str, int] = {}
    prev_in_job: Dict[str, Optional[str]] = {}
    for job in jobs:
        prev = None
        for k, tid in enumerate(job.subtask_ids):
            job_of[tid] = job.index
            pos_in_job[tid] = k
            prev_in_job[tid] = prev
            prev = tid
    cross_preds: Dict[str, List[str]] = {}
    for p, q in cross_edges:
        cross_preds.setdefault(q, []).append(p)

    start: Dict[str, float] = {}
    finish: Dict[str, float] = {}
    for tid in order:
        j = job_of[tid]
        steps = durations[j][robot_of_job[j]]
        preds = list(cross_preds.get(tid, []))
        if prev_in_job[tid] is not None:
            preds.append(prev_in_job[tid])
        start[tid] = max((finish[p] for p in preds), default=0.0)
        finish[tid] = start[tid] + steps[pos_in_job[tid]]

    job_finish = {job.index: finish[job.subtask_ids[-1]] for job in jobs}
    return XdSolution(
        status='ok',
        robot_of_job=dict(robot_of_job),
        makespan=max(job_finish.values(), default=0.0),
        sum_finish=sum(job_finish.values()),
        start=start,
        finish=finish,
        job_finish=job_finish,
    )


# --------------------------------------------------------------------------- MILP
class _Rows:
    """Sparse row accumulator for ``lb <= A x <= ub``."""

    def __init__(self) -> None:
        self.rows: List[int] = []
        self.cols: List[int] = []
        self.vals: List[float] = []
        self.lb: List[float] = []
        self.ub: List[float] = []

    def add(self, coeffs: Dict[int, float], lb: float, ub: float) -> None:
        r = len(self.lb)
        for c, v in coeffs.items():
            if v != 0.0:
                self.rows.append(r)
                self.cols.append(c)
                self.vals.append(v)
        self.lb.append(lb)
        self.ub.append(ub)

    def constraint(self, n_vars: int) -> LinearConstraint:
        a = coo_matrix((self.vals, (self.rows, self.cols)), shape=(len(self.lb), n_vars))
        return LinearConstraint(a.tocsr(), np.array(self.lb), np.array(self.ub))


def solve_xd_core(
    jobs: Sequence[Job],
    n_robots: int,
    durations: DurationTable,
    cross_edges: Sequence[Edge],
    order: Sequence[str],
    side_constraints: Sequence[SideConstraint] = (),
    time_limit_s: float = 10.0,
) -> XdSolution:
    """Build and solve the XD[ST-SR-IA] MILP for given per-step durations."""
    if not jobs:
        return XdSolution(status='ok', optimal=True)

    # ---- variable layout: [x_(j,i) feasible pairs | S_s | C_j | M]
    pairs = [(j.index, i) for j in jobs for i in range(n_robots)
             if durations[j.index][i] is not None]
    x_idx = {p: k for k, p in enumerate(pairs)}
    sub_ids = [tid for j in jobs for tid in j.subtask_ids]
    s_idx = {tid: len(pairs) + k for k, tid in enumerate(sub_ids)}
    c_idx = {j.index: len(pairs) + len(sub_ids) + k for k, j in enumerate(jobs)}
    m_idx = len(pairs) + len(sub_ids) + len(jobs)
    n_vars = m_idx + 1

    job_of = {tid: j.index for j in jobs for tid in j.subtask_ids}
    pos_of = {tid: k for j in jobs for k, tid in enumerate(j.subtask_ids)}

    def duration_terms(tid: str) -> Dict[int, float]:
        """Return ``{x index: -d}`` so a row reads ``... - sum_i d_is x_ij``."""
        j = job_of[tid]
        return {x_idx[(j, i)]: -durations[j][i][pos_of[tid]]
                for i in range(n_robots) if (j, i) in x_idx}

    rows = _Rows()
    for j in jobs:                                                    # (2)
        rows.add({x_idx[(j.index, i)]: 1.0 for i in range(n_robots)
                  if (j.index, i) in x_idx}, 1.0, 1.0)
    for i in range(n_robots):                                         # (3)
        coeffs = {x_idx[(j.index, i)]: 1.0 for j in jobs if (j.index, i) in x_idx}
        if coeffs:
            rows.add(coeffs, -np.inf, 1.0)
    for sc in side_constraints:                                       # (5)
        coeffs = {x_idx[p]: float(v) for p, v in sc.coeffs.items() if p in x_idx}
        rows.add(coeffs, -np.inf, float(sc.bound))
    for j in jobs:                                                    # (7)
        ids = j.subtask_ids
        for prev, nxt in zip(ids, ids[1:]):
            coeffs = duration_terms(prev)
            coeffs[s_idx[nxt]] = 1.0
            coeffs[s_idx[prev]] = -1.0
            rows.add(coeffs, 0.0, np.inf)
    for p, q in cross_edges:                                          # (8)
        coeffs = duration_terms(p)
        coeffs[s_idx[q]] = 1.0
        coeffs[s_idx[p]] = -1.0
        rows.add(coeffs, 0.0, np.inf)
    for j in jobs:                                                    # (9)
        last = j.subtask_ids[-1]
        coeffs = duration_terms(last)
        coeffs[c_idx[j.index]] = 1.0
        coeffs[s_idx[last]] = -1.0
        rows.add(coeffs, 0.0, np.inf)
    for j in jobs:                                                    # (10)
        rows.add({m_idx: 1.0, c_idx[j.index]: -1.0}, 0.0, np.inf)

    integrality = np.zeros(n_vars)
    integrality[:len(pairs)] = 1
    lb = np.zeros(n_vars)                                             # (6)
    ub = np.full(n_vars, np.inf)
    ub[:len(pairs)] = 1.0
    bounds = Bounds(lb, ub)
    options = {'time_limit': float(time_limit_s), 'mip_rel_gap': 1e-7, 'disp': False}

    # ---- solve 1: minimise makespan
    c1 = np.zeros(n_vars)
    c1[m_idx] = 1.0
    res1 = milp(c1, constraints=[rows.constraint(n_vars)], integrality=integrality,
                bounds=bounds, options=options)
    if res1.x is None:
        status = 'infeasible' if res1.status == 2 else 'error'
        return XdSolution(status=status, message=f'HiGHS: {res1.message}')
    optimal = res1.status == 0

    # ---- solve 2: fix makespan, minimise total job finish time
    best_x = res1.x
    m_star = float(res1.x[m_idx])
    rows.add({m_idx: 1.0}, -np.inf, m_star * (1.0 + 1e-6) + 1e-6)
    c2 = np.zeros(n_vars)
    for j in jobs:
        c2[c_idx[j.index]] = 1.0
    res2 = milp(c2, constraints=[rows.constraint(n_vars)], integrality=integrality,
                bounds=bounds, options=options)
    if res2.x is not None:
        best_x = res2.x
        optimal = optimal and res2.status == 0

    robot_of_job: Dict[int, int] = {}
    for (j, i), k in x_idx.items():
        if best_x[k] > 0.5:
            robot_of_job[j] = i
    if len(robot_of_job) != len(jobs):
        return XdSolution(status='error', message='HiGHS returned a non-integral assignment.')

    sol = evaluate_schedule(jobs, durations, cross_edges, order, robot_of_job)
    sol.optimal = optimal
    return sol


# --------------------------------------------------------------------------- resources
def build_side_constraints(
    jobs: Sequence[Job],
    ramp_use: List[List[bool]],
    cfg: CostModelConfig,
) -> List[SideConstraint]:
    """
    Mazzola-Neebe side rows from the declared resources.

    Ramp: ``r_ij = 1`` if robot ``i``'s route for job ``j`` changes floor; at
    most ``cfg.ramp_capacity`` jobs may use the ramp (IA: over the whole mission).
    """
    capacity = int(cfg.ramp_capacity or 0)
    if capacity <= 0:
        return []
    coeffs = {(j.index, i): 1.0
              for j in jobs for i, uses in enumerate(ramp_use[j.index]) if uses}
    if not coeffs:
        return []
    return [SideConstraint(name='ramp', coeffs=coeffs, bound=float(capacity))]


# --------------------------------------------------------------------------- wrapper
def _job_reasons(job: Job, reasons: List[str]) -> str:
    why = '; '.join(sorted({r for r in reasons if r})) or 'no eligible robot'
    return f'{job.label} {job.subtask_ids}: {why}'


def solve_xd_st_sr_ia(
    subtasks: List[Dict[str, Any]],
    fleet: Any,
    world: Optional[WorldModel] = None,
    cfg: Optional[CostModelConfig] = None,
) -> SolverOutcome:
    """
    Allocate an XD[ST-SR-IA] mission (one job per robot, cross-robot precedence).

    :param subtasks: Validated Stage 1 subtask list (robot-agnostic).
    :param fleet: ``fleet`` block of the ``/mission/plan`` envelope.
    :param world: Positions/weights; an empty model disables travel/payload terms.
    :param cfg: Cost model parameters (also ``ramp_capacity``).
    """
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

    durations: DurationTable = []
    reasons: List[List[str]] = []
    ramp_use: List[List[bool]] = []
    for job in jobs:
        steps = [subtask_durations(job.subtasks, r, world, cfg,
                                   object_locations=split.object_locations) for r in robots]
        durations.append([s.durations for s in steps])
        reasons.append([s.reason for s in steps])
        ramp_use.append([s.feasible and s.changes_level for s in steps])
    outcome.cost_matrix = [
        [None if d is None else round(sum(d), 3) for d in row] for row in durations
    ]
    outcome.cost_matrix_rows = [job.label for job in jobs]

    stuck = [job for job in jobs if all(d is None for d in durations[job.index])]
    if stuck:
        outcome.reason = 'No eligible robot for: ' + ' | '.join(
            _job_reasons(job, reasons[job.index]) for job in stuck)
        return outcome

    side = build_side_constraints(jobs, ramp_use, cfg)
    sol = solve_xd_core(jobs, len(robots), durations, split.cross_edges, split.order, side,
                        time_limit_s=cfg.milp_time_limit_s)
    if sol.status != 'ok':
        outcome.status = 'infeasible' if sol.status == 'infeasible' else 'error'
        outcome.reason = 'No feasible XD[ST-SR-IA] assignment. ' + sol.message
        if sol.status == 'infeasible' and side:
            relaxed = solve_xd_core(jobs, len(robots), durations, split.cross_edges,
                                    split.order, time_limit_s=cfg.milp_time_limit_s)
            if relaxed.status == 'ok':
                need = [job.label for job in jobs
                        if all(ramp_use[job.index][i] for i in range(len(robots))
                               if durations[job.index][i] is not None)]
                outcome.reason = (
                    f'Ramp capacity {cfg.ramp_capacity} exceeded: jobs {need} all '
                    f'require the ramp for every eligible robot.'
                )
        return outcome

    # ---- assignment output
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
        'optimal': sol.optimal,
        'cross_edges': [list(e) for e in split.cross_edges],
        'side_constraints': [
            {'name': sc.name, 'bound': sc.bound} for sc in side
        ],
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
    }
    return outcome
