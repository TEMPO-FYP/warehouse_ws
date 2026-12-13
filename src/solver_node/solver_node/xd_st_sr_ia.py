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
from solver_node.xd_jobs import Job, JobSplit, JobSplitError, split_jobs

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


# --------------------------------------------------------------------------- rows
AFTER = 'after'
SAME_TIME = 'same_time'
WITHIN = 'within'
TIMING_KINDS = (AFTER, SAME_TIME, WITHIN)


@dataclass(frozen=True)
class TimingConstraint:
    """
    One timing row between subtask ``p`` and subtask ``q`` (``d_p`` = p's duration).

    * ``after``:     S_q >= S_p + d_p          (q starts after p finishes)
    * ``same_time``: S_q == S_p                (q and p start together)
    * ``within``:    S_q <= S_p + d_p + gap    (q starts at most ``gap`` s after p
      finishes; the "after" part comes from the DAG arrow p -> q)
    """

    p: str
    q: str
    kind: str = AFTER
    gap: float = 0.0


@dataclass
class InterferenceZone:
    """
    Congestion zone (Nam & Shell convex penalty, modelled as a delay).

    ``jobs`` maps a job index to ``(step id, robots)``: the job's first step in
    the zone and the robots for which the job's route uses the zone. When ``n``
    jobs use the zone, each of them is delayed by ``delay_s[n-1]`` seconds at
    that step (convex, non-decreasing; the last slope is extended).
    """

    name: str
    jobs: Dict[int, Tuple[str, Tuple[int, ...]]]
    delay_s: Sequence[float]

    def delay(self, n: int) -> float:
        if n <= 0:
            return 0.0
        d = list(self.delay_s) or [0.0]
        if n <= len(d):
            return float(d[n - 1])
        slope = d[-1] - d[-2] if len(d) > 1 else 0.0
        return float(d[-1] + slope * (n - len(d)))

    def pieces(self) -> List[Tuple[float, float]]:
        """Lines ``a*n + b`` whose maximum equals :meth:`delay` for integers n >= 1."""
        d = list(self.delay_s) or [0.0]
        lines = [(0.0, float(d[0]))]
        for k in range(1, len(d)):
            a = float(d[k] - d[k - 1])
            lines.append((a, float(d[k - 1]) - a * k))
        return lines


def _as_timing(items: Sequence[Any]) -> List[TimingConstraint]:
    out = []
    for item in items:
        if isinstance(item, TimingConstraint):
            out.append(item)
        else:
            p, q = item
            out.append(TimingConstraint(p, q, AFTER))
    return out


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


@dataclass
class _Model:
    rows: _Rows
    n_vars: int
    x_idx: Dict[Tuple[int, int], int]
    s_idx: Dict[str, int]
    c_idx: Dict[int, int]
    m_idx: int
    d_of_step: Dict[str, List[int]]          # interference delay vars added to a step
    d_idx: List[int]


def _build_model(
    jobs: Sequence[Job],
    n_robots: int,
    durations: DurationTable,
    timing: Sequence[TimingConstraint],
    side_constraints: Sequence[SideConstraint],
    interference: Sequence[InterferenceZone],
    fixed: Optional[Dict[int, int]] = None,
) -> _Model:
    """Variables ``[x | S | C | M | D]`` and every row of the XD[ST-SR-IA] model."""
    pairs = [(j.index, i) for j in jobs for i in range(n_robots)
             if durations[j.index][i] is not None
             and (fixed is None or fixed.get(j.index) == i)]
    x_idx = {p: k for k, p in enumerate(pairs)}
    sub_ids = [tid for j in jobs for tid in j.subtask_ids]
    s_idx = {tid: len(pairs) + k for k, tid in enumerate(sub_ids)}
    c_idx = {j.index: len(pairs) + len(sub_ids) + k for k, j in enumerate(jobs)}
    m_idx = len(pairs) + len(sub_ids) + len(jobs)
    n_vars = m_idx + 1

    d_of_step: Dict[str, List[int]] = {}
    d_idx: List[int] = []
    zone_vars: List[Tuple[InterferenceZone, Dict[int, int]]] = []
    for zone in interference:
        per_job = {}
        for j, (step, _robots) in zone.jobs.items():
            per_job[j] = n_vars
            d_of_step.setdefault(step, []).append(n_vars)
            d_idx.append(n_vars)
            n_vars += 1
        zone_vars.append((zone, per_job))

    job_of = {tid: j.index for j in jobs for tid in j.subtask_ids}
    pos_of = {tid: k for j in jobs for k, tid in enumerate(j.subtask_ids)}

    def duration_terms(tid: str) -> Dict[int, float]:
        """Return ``{var: -coef}`` so a row reads ``... - (d_s + delay_s)``."""
        j = job_of[tid]
        terms = {x_idx[(j, i)]: -durations[j][i][pos_of[tid]]
                 for i in range(n_robots) if (j, i) in x_idx}
        for d in d_of_step.get(tid, []):
            terms[d] = -1.0
        return terms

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
    for tc in timing:                                                 # (8)
        if tc.kind == SAME_TIME:
            rows.add({s_idx[tc.q]: 1.0, s_idx[tc.p]: -1.0}, 0.0, 0.0)
            continue
        coeffs = duration_terms(tc.p)
        coeffs[s_idx[tc.q]] = 1.0
        coeffs[s_idx[tc.p]] = -1.0
        if tc.kind == WITHIN:
            rows.add(coeffs, -np.inf, float(tc.gap))
        else:
            rows.add(coeffs, 0.0, np.inf)
    for j in jobs:                                                    # (9)
        last = j.subtask_ids[-1]
        coeffs = duration_terms(last)
        coeffs[c_idx[j.index]] = 1.0
        coeffs[s_idx[last]] = -1.0
        rows.add(coeffs, 0.0, np.inf)
    for j in jobs:                                                    # (10)
        rows.add({m_idx: 1.0, c_idx[j.index]: -1.0}, 0.0, np.inf)

    # (11) interference: D_jz >= a*n_z + b - M*(1 - y_jz), n_z = sum_j y_jz,
    #      y_jz = sum_{i using z} x_ij  (exact for a convex, non-decreasing delay).
    for zone, per_job in zone_vars:
        y_terms = {j: {x_idx[(j, i)]: 1.0 for i in robots if (j, i) in x_idx}
                   for j, (_step, robots) in zone.jobs.items()}
        n_max = len(zone.jobs)
        big_m = max(0.0, max(a * n_max + b for a, b in zone.pieces()))
        for j, d_var in per_job.items():
            for a, b in zone.pieces():
                coeffs: Dict[int, float] = {d_var: 1.0}
                for jj, terms in y_terms.items():
                    for var, v in terms.items():
                        coeffs[var] = coeffs.get(var, 0.0) - a * v
                for var, v in y_terms[j].items():
                    coeffs[var] = coeffs.get(var, 0.0) - big_m * v
                rows.add(coeffs, b - big_m, np.inf)

    return _Model(rows, n_vars, x_idx, s_idx, c_idx, m_idx, d_of_step, d_idx)


# --------------------------------------------------------------------------- schedule
def evaluate_schedule(
    jobs: Sequence[Job],
    durations: DurationTable,
    timing: Sequence[Any],
    order: Sequence[str] = (),
    robot_of_job: Optional[Dict[int, int]] = None,
    interference: Sequence[InterferenceZone] = (),
) -> XdSolution:
    """
    Earliest feasible start/finish of every subtask for a fixed assignment.

    Solves the timing rows as an LP with ``x`` fixed (minimise the sum of start
    times, finish times and delays), which gives each subtask its earliest
    start even with ``same_time`` / ``within`` rows. ``order`` is accepted for
    backward compatibility and not needed.
    """
    robot_of_job = dict(robot_of_job or {})
    timing = _as_timing(timing)
    n_robots = 1 + max(robot_of_job.values(), default=0)
    model = _build_model(jobs, n_robots, durations, timing, (), interference, fixed=robot_of_job)
    if len(model.x_idx) != len(jobs):
        return XdSolution(status='infeasible', message='assignment uses a forbidden pair')
    c = np.zeros(model.n_vars)
    for idx in list(model.s_idx.values()) + list(model.c_idx.values()) + model.d_idx:
        c[idx] = 1.0
    lb = np.zeros(model.n_vars)
    ub = np.full(model.n_vars, np.inf)
    for k in model.x_idx.values():
        lb[k] = ub[k] = 1.0
    res = milp(c, constraints=[model.rows.constraint(model.n_vars)],
               integrality=np.zeros(model.n_vars), bounds=Bounds(lb, ub),
               options={'disp': False})
    if res.x is None:
        return XdSolution(status='infeasible', message=f'HiGHS: {res.message}',
                          robot_of_job=robot_of_job)
    return _extract(jobs, durations, model, res.x, robot_of_job)


def _extract(
    jobs: Sequence[Job],
    durations: DurationTable,
    model: _Model,
    xvec: np.ndarray,
    robot_of_job: Dict[int, int],
) -> XdSolution:
    start: Dict[str, float] = {}
    finish: Dict[str, float] = {}
    for job in jobs:
        steps = durations[job.index][robot_of_job[job.index]]
        for k, tid in enumerate(job.subtask_ids):
            delay = sum(float(xvec[d]) for d in model.d_of_step.get(tid, []))
            start[tid] = round(float(xvec[model.s_idx[tid]]), 9)
            finish[tid] = round(start[tid] + steps[k] + delay, 9)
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
def solve_xd_core(
    jobs: Sequence[Job],
    n_robots: int,
    durations: DurationTable,
    timing: Sequence[Any],
    order: Sequence[str] = (),
    side_constraints: Sequence[SideConstraint] = (),
    time_limit_s: float = 10.0,
    interference: Sequence[InterferenceZone] = (),
) -> XdSolution:
    """
    Build and solve the XD[ST-SR-IA] MILP for given per-step durations.

    ``timing`` holds :class:`TimingConstraint` rows (plain ``(p, q)`` pairs mean
    ``after``). Objective: minimise the makespan, then (with the makespan fixed)
    the total job finish time. Reported times come from :func:`evaluate_schedule`.
    """
    if not jobs:
        return XdSolution(status='ok', optimal=True)
    timing = _as_timing(timing)
    model = _build_model(jobs, n_robots, durations, timing, side_constraints, interference)
    n_vars, rows = model.n_vars, model.rows

    integrality = np.zeros(n_vars)
    integrality[list(model.x_idx.values())] = 1
    lb = np.zeros(n_vars)                                             # (6)
    ub = np.full(n_vars, np.inf)
    ub[list(model.x_idx.values())] = 1.0
    bounds = Bounds(lb, ub)
    options = {'time_limit': float(time_limit_s), 'mip_rel_gap': 1e-7, 'disp': False}

    # ---- solve 1: minimise makespan
    c1 = np.zeros(n_vars)
    c1[model.m_idx] = 1.0
    res1 = milp(c1, constraints=[rows.constraint(n_vars)], integrality=integrality,
                bounds=bounds, options=options)
    if res1.x is None:
        status = 'infeasible' if res1.status == 2 else 'error'
        return XdSolution(status=status, message=f'HiGHS: {res1.message}')
    optimal = res1.status == 0

    # ---- solve 2: fix makespan, minimise total job finish time
    best_x = res1.x
    m_star = float(res1.x[model.m_idx])
    rows.add({model.m_idx: 1.0}, -np.inf, m_star * (1.0 + 1e-6) + 1e-6)
    c2 = np.zeros(n_vars)
    for idx in model.c_idx.values():
        c2[idx] = 1.0
    res2 = milp(c2, constraints=[rows.constraint(n_vars)], integrality=integrality,
                bounds=bounds, options=options)
    if res2.x is not None:
        best_x = res2.x
        optimal = optimal and res2.status == 0

    robot_of_job = {j: i for (j, i), k in model.x_idx.items() if best_x[k] > 0.5}
    if len(robot_of_job) != len(jobs):
        return XdSolution(status='error', message='HiGHS returned a non-integral assignment.')

    sol = evaluate_schedule(jobs, durations, timing, robot_of_job=robot_of_job,
                            interference=interference)
    sol.optimal = optimal
    return sol


# --------------------------------------------------------------------------- timing
def build_timing_constraints(
    subtasks: List[Dict[str, Any]],
    split: JobSplit,
) -> Tuple[List[TimingConstraint], List[str]]:
    """
    Build timing rows from the DAG and the optional ``temporal_constraints`` field.

    * Every cross-job DAG arrow p -> q becomes ``after``.
    * ``{"type": "same_time", "with": p}`` on q becomes ``same_time``.
    * ``{"type": "within", "after": p, "max_gap_s": w}`` on q becomes ``within``
      (the "after" part is the DAG arrow p -> q, in-job or cross).

    :return: ``(rows, problems)``; ``problems`` lists constraints that cannot
        hold under ST, e.g. two steps of one job that must start together.
    """
    rows = [TimingConstraint(p, q, AFTER) for p, q in split.cross_edges]
    problems: List[str] = []
    for st in subtasks:
        q = st['id']
        for tc in st.get('temporal_constraints', []) or []:
            kind = tc.get('type')
            p = tc.get('with') if kind == SAME_TIME else tc.get('after')
            if kind not in (SAME_TIME, WITHIN) or p not in split.job_of:
                problems.append(f'{q}: unsupported temporal constraint {tc!r}')
                continue
            if kind == SAME_TIME:
                if split.job_of[p] == split.job_of[q]:
                    problems.append(
                        f'{q} and {p} must start at the same time but belong to one job '
                        f'(one robot does one step at a time)'
                    )
                    continue
                rows.append(TimingConstraint(p, q, SAME_TIME))
            else:
                rows.append(TimingConstraint(p, q, WITHIN, float(tc.get('max_gap_s', 0.0))))
    return rows, problems


# --------------------------------------------------------------------------- reporting
def _diagnose_side_rows(
    jobs: Sequence[Job],
    resource_rows: Sequence[SideConstraint],
    conflict_rows: Sequence[SideConstraint],
    solve,
) -> str:
    """Name the side rows that make the mission infeasible (leave-one-group-out)."""
    if solve(()).status != 'ok':
        return ''
    label = {j.index: j.label for j in jobs}
    culprits: List[str] = []
    for res in resource_rows:
        others = [r for r in resource_rows if r is not res] + list(conflict_rows)
        if solve(others).status == 'ok':
            users = sorted({label[j] for j, _ in res.coeffs})
            culprits.append(
                f"capacity of '{res.name}' ({int(res.bound)}) exceeded: jobs {users} need it; "
                f"the jobs must use '{res.name}' one after another"
            )
    for name in sorted({c.name for c in conflict_rows}):
        others = list(resource_rows) + [c for c in conflict_rows if c.name != name]
        if solve(others).status == 'ok':
            culprits.append(f"conflict '{name}' cannot be avoided at the same time")
    if not culprits:
        culprits.append('the shared-resource and conflict rows together exclude every plan')
    return ('Shared resources block instantaneous assignment: ' + '; '.join(culprits)
            + '. The mission is time-extended (TA) and must be reclassified.')


def _zone_report(zone: InterferenceZone, sol: XdSolution) -> Dict[str, Any]:
    users = [j for j, (_step, robots) in zone.jobs.items() if sol.robot_of_job.get(j) in robots]
    return {
        'name': zone.name,
        'jobs_in_zone': len(users),
        'delay_per_job_s': round(zone.delay(len(users)), 3),
    }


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
    :param cfg: Cost model parameters (``shared_resources`` overrides the KB file).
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

    from solver_node.xd_builders import (   # local import: the builders use this module
        build_conflict_rows,
        build_interference_zones,
        build_resource_rows,
        load_shared_resources,
    )
    spec = cfg.shared_resources if cfg.shared_resources is not None else load_shared_resources()
    resource_rows = build_resource_rows(jobs, walks, world, spec, split.object_locations)
    conflict_rows = build_conflict_rows(jobs, robots, walks, world, spec,
                                        split.object_locations)
    zones = build_interference_zones(jobs, walks, world, spec, split.object_locations)
    side = resource_rows + conflict_rows

    def solve(rows: Sequence[SideConstraint]) -> XdSolution:
        return solve_xd_core(jobs, len(robots), durations, timing, split.order, rows,
                             time_limit_s=cfg.milp_time_limit_s, interference=zones)

    sol = solve(side)
    if sol.status != 'ok':
        outcome.status = 'infeasible' if sol.status == 'infeasible' else 'error'
        outcome.reason = 'No feasible XD[ST-SR-IA] assignment. ' + sol.message
        if sol.status == 'infeasible' and side:
            outcome.reason = _diagnose_side_rows(jobs, resource_rows, conflict_rows, solve) \
                or outcome.reason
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
    }
    return outcome
