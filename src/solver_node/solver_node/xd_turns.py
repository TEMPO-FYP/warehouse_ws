"""
XD[ST-SR-IA] with shared resources used in turn ("one robot at a time").

The MILP in :mod:`solver_node.xd_st_sr_ia` models a shared resource as a count
over the whole mission (Mazzola-Neebe row: at most ``capacity`` jobs may use
it). Under that model two legs that both need the single-lane ramp cannot both
be assigned, so the mission had to be called time-extended (TA).

A ramp, a door or an elevator is not used up: robots take turns. Here every
resource in ``shared_resources.json`` means "at most ``capacity`` robots use it
at the same time". Each job still gets its own robot (IA); a robot that waits
for another robot at the resource is a cross-schedule dependency (XD).

Model: the rows of the XD[ST-SR-IA] MILP, built by its own ``_build_model``
without resource rows (the existing solver is not changed), plus for every
resource r with capacity c that more than c jobs can use::

    u_j     = sum_{i : robot i's route for job j uses r} x_ij      (j uses r)
    lanes   z_jl binary, sum_l z_jl = u_j    (c lanes; for c = 1, z_j1 = u_j)
    order   y_abl binary, for use a of job j, use b of job k (j < k), lane l:
            A_b >= B_a - H (1 - y_abl) - H (2 - z_jl - z_kl)
            A_a >= B_b - H  y_abl      - H (2 - z_jl - z_kl)

A use is an interval of steps [A, B]: B is the finish of its last step. Two
jobs in one lane never use r at the same time; with c lanes at most c robots
use r at once (for intervals, c lanes exist exactly when at most c overlap).
Uses: ``route_between_levels`` - every step whose travel changes floor is one
use (the ramp is crossed during that drive); ``visits_zone`` - one use from the
first to the last step in the zone. The steps are taken over every robot that
may do the job, so a window can be wider than one robot needs (conservative).

``H`` is a horizon: every start time is bounded by it, so the big-M rows are
valid. It is twice the sum of the longest duration of every job plus all
interference delays, more than any schedule that runs the jobs one by one.
"""

import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import Bounds, milp

from solver_node.lsap_solver import (
    _target_entity,
    CostModelConfig,
    normalize_fleet,
    RobotSpec,
    SolverOutcome,
    StepDurations,
    subtask_durations,
)
from solver_node.world_model import WorldModel
from solver_node.xd_builders import (
    build_conflict_rows,
    build_interference_zones,
    job_zone_steps,
    load_shared_resources,
    ObjectLocations,
)
from solver_node.xd_jobs import Job, JobSplit, JobSplitError, split_jobs
from solver_node.xd_st_sr_ia import (
    _as_timing,
    _build_model,
    _extract,
    _job_reasons,
    _Model,
    _zone_report,
    build_timing_constraints,
    DurationTable,
    InterferenceZone,
    SideConstraint,
    WITHIN,
    XdSolution,
)

SOLVER_METHOD = 'milp_highs_makespan_turns'
OBJECTIVE = 'lexicographic(makespan, sum_job_finish)'


@dataclass
class TurnResource:
    """A resource that at most ``capacity`` robots use at the same time."""

    name: str
    capacity: int
    # job index -> (uses as (first step id, last step id), robots whose route uses it)
    users: Dict[int, Tuple[List[Tuple[str, str]], Tuple[int, ...]]]


# --------------------------------------------------------------------------- uses
def _level_crossings(job: Job, robot: RobotSpec, world: WorldModel,
                     object_locations: Optional[ObjectLocations]) -> List[str]:
    """Return the steps of ``job`` whose travel changes floor when ``robot`` does it."""
    if not robot.is_mobile or world.position_of(robot.robot_id) is None:
        return []
    level = world.level_of(robot.robot_id)
    out = []
    for st in job.subtasks:
        skill, target = _target_entity(st)
        moved = (object_locations or {}).get(st.get('id'), {})
        entity = moved.get(target, target) if skill == 'pick' else target
        if world.position_of(entity) is None:
            continue
        target_level = world.level_of(entity)
        if target_level != level:
            out.append(st['id'])
        level = target_level
    return out


def build_turn_resources(
    jobs: Sequence[Job],
    robots: Sequence[RobotSpec],
    walks: List[List[StepDurations]],
    world: WorldModel,
    spec: Dict[str, Any],
    object_locations: Optional[ObjectLocations] = None,
) -> List[TurnResource]:
    """Turn-taking resources that more jobs can use than their capacity."""
    out: List[TurnResource] = []
    for res in spec.get('resources', []) or []:
        capacity = int(res.get('capacity', 0) or 0)
        rule = res.get('used_when', {}) or {}
        if capacity <= 0 or not rule:
            continue
        users: Dict[int, Tuple[List[Tuple[str, str]], Tuple[int, ...]]] = {}
        for job in jobs:
            pos = {tid: k for k, tid in enumerate(job.subtask_ids)}
            steps: set = set()
            who: List[int] = []
            for i, walk in enumerate(walks[job.index]):
                if not walk.feasible:
                    continue
                if 'route_between_levels' in rule:
                    if not walk.changes_level:
                        continue
                    hit = _level_crossings(job, robots[i], world, object_locations)
                elif 'visits_zone' in rule:
                    hit = job_zone_steps(job, world, rule['visits_zone'], object_locations)
                else:
                    hit = []
                if hit:
                    steps.update(hit)
                    who.append(i)
            if not who:
                continue
            ordered = sorted(steps, key=pos.get)
            if 'visits_zone' in rule:
                uses = [(ordered[0], ordered[-1])]       # in the zone from first to last
            else:
                uses = [(s, s) for s in ordered]         # each floor change is one use
            users[job.index] = (uses, tuple(who))
        if len(users) > capacity:
            out.append(TurnResource(str(res.get('name', 'resource')), capacity, users))
    return out


# --------------------------------------------------------------------------- model
def _finish_terms(model: _Model, jobs_by_index: Dict[int, Job], durations: DurationTable,
                  n_robots: int, tid: str, job: int, sign: float) -> Dict[int, float]:
    """``sign * (S_tid + d_tid(x) + delay_tid)`` as ``{var: coef}``."""
    k = jobs_by_index[job].subtask_ids.index(tid)
    terms = {model.s_idx[tid]: sign}
    for i in range(n_robots):
        if (job, i) in model.x_idx:
            terms[model.x_idx[(job, i)]] = sign * durations[job][i][k]
    for d in model.d_of_step.get(tid, []):
        terms[d] = terms.get(d, 0.0) + sign
    return terms


def _horizon(jobs: Sequence[Job], durations: DurationTable,
             interference: Sequence[InterferenceZone]) -> float:
    total = 0.0
    for j in jobs:
        totals = [sum(d) for d in durations[j.index] if d is not None]
        total += max(totals, default=0.0)
    for zone in interference:
        total += zone.delay(len(zone.jobs)) * len(zone.jobs)
    return 2.0 * total + 1.0


def _add(acc: Dict[int, float], terms: Dict[int, float]) -> Dict[int, float]:
    for var, v in terms.items():
        acc[var] = acc.get(var, 0.0) + v
    return acc


def _add_turn_rows(model: _Model, jobs: Sequence[Job], n_robots: int,
                   durations: DurationTable, resources: Sequence[TurnResource],
                   horizon: float) -> Tuple[int, List[int], List[Tuple]]:
    """Append lane/order variables and rows; return (n_vars, binary vars, order vars)."""
    n_vars = model.n_vars
    rows = model.rows
    by_index = {j.index: j for j in jobs}
    binaries: List[int] = []
    orders: List[Tuple] = []
    big = 2.0 * horizon
    for res in resources:
        lanes = range(res.capacity)
        user_jobs = sorted(res.users)

        def uses_terms(j: int) -> Dict[int, float]:
            return {model.x_idx[(j, i)]: 1.0 for i in res.users[j][1] if (j, i) in model.x_idx}

        lane_terms: Dict[Tuple[int, int], Dict[int, float]] = {}
        if res.capacity == 1:
            for j in user_jobs:
                lane_terms[(j, 0)] = uses_terms(j)
        else:
            for j in user_jobs:
                row = {var: -v for var, v in uses_terms(j).items()}
                for lane in lanes:
                    lane_terms[(j, lane)] = {n_vars: 1.0}
                    row[n_vars] = 1.0
                    binaries.append(n_vars)
                    n_vars += 1
                rows.add(row, 0.0, 0.0)                     # sum_l z_jl = u_j
        for a_pos, j in enumerate(user_jobs):
            for k in user_jobs[a_pos + 1:]:
                for (a_first, a_last) in res.users[j][0]:
                    for (b_first, b_last) in res.users[k][0]:
                        for lane in lanes:
                            y = n_vars
                            n_vars += 1
                            binaries.append(y)
                            orders.append((res.name, j, k, a_first, b_first, y))
                            both = _add(dict(lane_terms[(j, lane)]), lane_terms[(k, lane)])
                            # A_b - B_a - H y - H z_j - H z_k >= -3H  (y = 1: a before b)
                            r1 = {model.s_idx[b_first]: 1.0}
                            _add(r1, _finish_terms(model, by_index, durations, n_robots,
                                                   a_last, j, -1.0))
                            _add(r1, {y: -big})
                            _add(r1, {var: -big * v for var, v in both.items()})
                            rows.add(r1, -3.0 * big, np.inf)
                            # A_a - B_b + H y - H z_j - H z_k >= -2H  (y = 0: b before a)
                            r2 = {model.s_idx[a_first]: 1.0}
                            _add(r2, _finish_terms(model, by_index, durations, n_robots,
                                                   b_last, k, -1.0))
                            _add(r2, {y: big})
                            _add(r2, {var: -big * v for var, v in both.items()})
                            rows.add(r2, -2.0 * big, np.inf)
    return n_vars, binaries, orders


def solve_turns_core(
    jobs: Sequence[Job],
    n_robots: int,
    durations: DurationTable,
    timing: Sequence[Any],
    side_constraints: Sequence[SideConstraint] = (),
    turn_resources: Sequence[TurnResource] = (),
    time_limit_s: float = 10.0,
    interference: Sequence[InterferenceZone] = (),
) -> XdSolution:
    """Solve the XD[ST-SR-IA] MILP with turn-taking resources (makespan, then sum)."""
    if not jobs:
        return XdSolution(status='ok', optimal=True)
    timing = _as_timing(timing)
    model = _build_model(jobs, n_robots, durations, timing, side_constraints, interference)
    horizon = _horizon(jobs, durations, interference)
    n_vars, binaries, _orders = _add_turn_rows(model, jobs, n_robots, durations,
                                               turn_resources, horizon)
    rows = model.rows

    integer = list(model.x_idx.values()) + binaries
    integrality = np.zeros(n_vars)
    integrality[integer] = 1
    lb = np.zeros(n_vars)
    ub = np.full(n_vars, np.inf)
    ub[integer] = 1.0
    ub[list(model.s_idx.values())] = horizon
    options = {'time_limit': float(time_limit_s), 'mip_rel_gap': 1e-7, 'disp': False}

    def run(c, lo, hi):
        return milp(c, constraints=[rows.constraint(n_vars)], integrality=integrality,
                    bounds=Bounds(lo, hi), options=options)

    c1 = np.zeros(n_vars)
    c1[model.m_idx] = 1.0
    res1 = run(c1, lb, ub)
    if res1.x is None:
        status = 'infeasible' if res1.status == 2 else 'error'
        return XdSolution(status=status, message=f'HiGHS: {res1.message}')
    optimal = res1.status == 0
    best = res1.x
    m_star = float(res1.x[model.m_idx])
    rows.add({model.m_idx: 1.0}, -np.inf, m_star * (1.0 + 1e-6) + 1e-6)
    c2 = np.zeros(n_vars)
    c2[list(model.c_idx.values())] = 1.0
    res2 = run(c2, lb, ub)
    if res2.x is not None:
        best = res2.x
        optimal = optimal and res2.status == 0

    robot_of_job = {j: i for (j, i), k in model.x_idx.items() if best[k] > 0.5}
    if len(robot_of_job) != len(jobs):
        return XdSolution(status='error', message='HiGHS returned a non-integral assignment.')

    # Earliest start times for the chosen assignment and turn order (all binaries fixed).
    lo, hi = lb.copy(), ub.copy()
    for k in integer:
        lo[k] = hi[k] = round(float(best[k]))
    c3 = np.zeros(n_vars)
    c3[list(model.s_idx.values()) + list(model.c_idx.values()) + model.d_idx] = 1.0
    res3 = run(c3, lo, hi)
    xvec = res3.x if res3.x is not None else best
    sol = _extract(jobs, durations, model, xvec, robot_of_job)
    sol.optimal = optimal
    return sol


# --------------------------------------------------------------------------- wrapper
def _turn_report(res: TurnResource, sol: XdSolution, labels: Dict[int, str]) -> Dict[str, Any]:
    uses = []
    for j, (spans, robots) in res.users.items():
        if sol.robot_of_job.get(j) not in robots:
            continue
        for first, last in spans:
            uses.append({'job': labels[j], 'from_step': first, 'to_step': last,
                         'start_s': round(sol.start[first], 3),
                         'finish_s': round(sol.finish[last], 3)})
    uses.sort(key=lambda u: u['start_s'])
    return {'name': res.name, 'capacity': res.capacity, 'uses_in_order': uses}


def solve_xd_st_sr_ia_turns(
    subtasks: List[Dict[str, Any]],
    fleet: Any,
    world: Optional[WorldModel] = None,
    cfg: Optional[CostModelConfig] = None,
) -> SolverOutcome:
    """
    Allocate an XD[ST-SR-IA] mission; shared resources are used in turn.

    Same inputs and output shape as :func:`solver_node.xd_st_sr_ia.solve_xd_st_sr_ia`;
    ``extras['resource_turns']`` lists who uses each resource and when.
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
            f'The mission is time-extended (TA) and must be reclassified.')
        return outcome

    walks = [[subtask_durations(job.subtasks, r, world, cfg,
                                object_locations=split.object_locations) for r in robots]
             for job in jobs]
    durations: DurationTable = [[w.durations for w in row] for row in walks]
    outcome.cost_matrix = [
        [None if d is None else round(sum(d), 3) for d in row] for row in durations]
    outcome.cost_matrix_rows = [job.label for job in jobs]
    stuck = [job for job in jobs if all(d is None for d in durations[job.index])]
    if stuck:
        outcome.reason = 'No eligible robot for: ' + ' | '.join(
            _job_reasons(job, [w.reason for w in walks[job.index]]) for job in stuck)
        return outcome

    timing, problems = build_timing_constraints(subtasks, split)
    if problems:
        outcome.reason = 'Timing constraints cannot hold: ' + '; '.join(problems)
        return outcome

    spec = cfg.shared_resources if cfg.shared_resources is not None else load_shared_resources()
    turns = build_turn_resources(jobs, robots, walks, world, spec, split.object_locations)
    conflict_rows = build_conflict_rows(jobs, robots, walks, world, spec,
                                        split.object_locations)
    zones = build_interference_zones(jobs, walks, world, spec, split.object_locations)

    sol = solve_turns_core(jobs, len(robots), durations, timing, conflict_rows, turns,
                           time_limit_s=cfg.milp_time_limit_s, interference=zones)
    if sol.status != 'ok':
        outcome.status = 'infeasible' if sol.status == 'infeasible' else 'error'
        outcome.reason = 'No feasible XD[ST-SR-IA] assignment. ' + sol.message
        return outcome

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

    # Turn order at a resource becomes a dependency for the dispatcher, so the
    # robot that goes second really waits (the plan's times alone do not hold it).
    waits: Dict[str, List[str]] = {}
    labels = {j.index: j.label for j in jobs}
    reports = [_turn_report(res, sol, labels) for res in turns]
    for res, rep in zip(turns, reports):
        lane_end: List[Tuple[float, str]] = []           # (finish, last step) per lane
        for use in rep['uses_in_order']:
            free = [k for k, (end, _s) in enumerate(lane_end) if end <= use['start_s'] + 1e-6]
            if len(lane_end) < res.capacity:
                lane_end.append((use['finish_s'], use['to_step']))
                continue
            k = min(free, key=lambda n: lane_end[n][0]) if free else \
                min(range(len(lane_end)), key=lambda n: lane_end[n][0])
            before = lane_end[k][1]
            if robot_for_subtask[before] != robot_for_subtask[use['from_step']]:
                waits.setdefault(use['from_step'], []).append(before)
            lane_end[k] = (use['finish_s'], use['to_step'])

    assigned: List[Dict[str, Any]] = []
    for st in subtasks:
        st_copy = copy.deepcopy(st)
        st_copy['robot'] = robot_for_subtask[st['id']]
        deps = list(st_copy.get('dependencies', []) or [])
        prev = prev_in_job[st['id']]
        if prev is not None and prev not in deps:
            deps.append(prev)
        for w in waits.get(st['id'], []):
            if w not in deps:
                deps.append(w)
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
            for tc in timing],
        'resource_turns': reports,
        'resource_waits': dict(waits),
        'side_constraints': [
            {'name': name, 'pairs': sum(1 for c in conflict_rows if c.name == name)}
            for name in sorted({c.name for c in conflict_rows})],
        'interference': [_zone_report(zone, sol) for zone in zones],
        'schedule': [
            {'id': tid, 'robot': robot_for_subtask[tid], 'job_index': split.job_of[tid],
             'planned_start_s': round(sol.start[tid], 3),
             'planned_finish_s': round(sol.finish[tid], 3)}
            for tid in split.order],
    }
    return outcome
