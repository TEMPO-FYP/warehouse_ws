#!/usr/bin/env python3
"""
Runtime and quality benchmark: XD[ST-SR-IA] MILP (HiGHS) vs the frontier auction.

Both methods get the same instance (jobs, duration table, timing rows, side rows,
interference zones) and both report times from the same schedule LP, so their
makespans compare directly. Nothing in the solvers is changed or instrumented;
the MILP is timed from outside.

Levels
------
core     (default) synthetic jobs and duration tables go straight to
         ``solve_xd_core`` and ``auction_xd_core`` (algorithm only).
mission  synthetic pick-and-place missions with handoffs on a flat WorldModel go
         through the full wrappers (job split, durations, rows included).

Usage (no ROS needed; run where scipy/networkx are installed, e.g. the container):
    python3 src/solver_node/scripts/bench_xd_ia.py --sizes 2 4 8 16 32 --seeds 5
    (add --out /tmp/xd_bench.csv --plot /tmp/xd_bench.png to keep the results)
    Tightness sweep: --capacity-frac 0.05 0.1 0.3 --resources 3 --conflicts 20

Outcome of a run (column ``outcome``)
-------------------------------------
MILP     optimal | plan_no_proof (time limit, plan found) | no_plan_time_limit |
         proved_infeasible | error
auction  plan | proved_infeasible (search exhausted) | backtrack_limit | error

Columns of the CSV: level, n_robots, n_jobs, seed, capacity_frac, n_resources,
n_conflicts, method, status, outcome, makespan, sum_finish, gap_pct (auction vs
MILP, same instance), search_s, schedule_lp_s, total_s, time_limit_hit, n_vars,
n_rows, nnz, rounds, bids, lookahead_rejects, backtracks, message.
"""

import argparse
import csv
import json
import math
import os
import random
import statistics
import sys
import time
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import networkx as nx  # noqa: E402
from solver_node.lsap_solver import CostModelConfig  # noqa: E402
from solver_node.world_model import WorldModel  # noqa: E402
from solver_node.xd_auction import (  # noqa: E402
    auction_xd_core,
    solve_xd_st_sr_ia_auction,
)
from solver_node.xd_jobs import Job  # noqa: E402
from solver_node.xd_st_sr_ia import (  # noqa: E402
    _build_model,
    evaluate_schedule,
    InterferenceZone,
    SideConstraint,
    solve_xd_core,
    solve_xd_st_sr_ia,
    TimingConstraint,
)

FIELDS = ['level', 'n_robots', 'n_jobs', 'seed', 'capacity_frac', 'n_resources',
          'n_conflicts', 'method', 'status', 'outcome', 'makespan', 'sum_finish', 'gap_pct',
          'search_s', 'schedule_lp_s', 'total_s', 'time_limit_hit', 'n_vars', 'n_rows', 'nnz',
          'rounds', 'bids', 'lookahead_rejects', 'backtracks', 'message']
MANIP = ['navigate_to', 'pick', 'place']
PICK_S, PLACE_S, NAV_S = 30.0, 25.0, 5.0
MILP_OUTCOMES = ['optimal', 'plan_no_proof', 'no_plan_time_limit', 'proved_infeasible', 'error']
AUCTION_OUTCOMES = ['plan', 'proved_infeasible', 'backtrack_limit', 'error']


def milp_outcome(status: str, optimal: bool, message: str) -> str:
    """Classify a MILP result: with or without a plan, with or without proof."""
    if status == 'ok':
        return 'optimal' if optimal else 'plan_no_proof'
    if 'time limit' in (message or '').lower():
        return 'no_plan_time_limit'
    return 'proved_infeasible' if status == 'infeasible' else 'error'


def auction_outcome(status: str, stats: Dict[str, Any]) -> str:
    """Classify an auction result from its ``stats['outcome']``."""
    if status == 'ok':
        return 'plan'
    out = stats.get('outcome', 'error')
    return out if out in AUCTION_OUTCOMES and out != 'plan' else 'error'


# --------------------------------------------------------------------------- core instances
def make_core_instance(n_robots: int, n_jobs: int, rng: random.Random,
                       args: argparse.Namespace) -> Dict[str, Any]:
    """
    Random XD[ST-SR-IA] instance with 4-step jobs (go, pick, carry, place).

    Robots and objects lie in a 40 m x 40 m hall; a robot's step durations are
    travel / speed + action time. Cross edges are handoffs (place of p before the
    pick of q, p < q). ``same_time`` / ``within`` pairs never share a job, so every
    bundle has two jobs. For one (N, seed), only the resource capacity changes with
    ``--capacity-frac``: the rest of the instance is the same.
    """
    def pt():
        return (rng.uniform(0, 40), rng.uniform(0, 40))

    robots = [(pt(), rng.uniform(0.5, 1.5)) for _ in range(n_robots)]
    jobs = [Job(j, [{'id': f'j{j}s{k}'} for k in range(4)]) for j in range(n_jobs)]
    durations: List[List[Optional[List[float]]]] = []
    for _j in range(n_jobs):
        src, dst = pt(), pt()
        carry = math.dist(src, dst)
        row = []
        for (pos, speed) in robots:
            if rng.random() < args.forbidden:
                row.append(None)
                continue
            row.append([math.dist(pos, src) / speed + NAV_S, PICK_S,
                        carry / speed + NAV_S, PLACE_S])
        if all(d is None for d in row):                 # every job keeps a robot
            i = rng.randrange(n_robots)
            pos, speed = robots[i]
            row[i] = [math.dist(pos, src) / speed + NAV_S, PICK_S,
                      carry / speed + NAV_S, PLACE_S]
        durations.append(row)

    timing: List[TimingConstraint] = []
    graph = nx.DiGraph()
    graph.add_nodes_from(range(n_jobs))
    p_edge = min(1.0, args.edges_per_job / max(1, n_jobs - 1))
    edges = [(p, q) for p in range(n_jobs) for q in range(p + 1, n_jobs) if rng.random() < p_edge]
    for p, q in edges:
        timing.append(TimingConstraint(f'j{p}s3', f'j{q}s1'))
        graph.add_edge(p, q)

    paired: set = set()
    for p, q in edges:
        if rng.random() < args.within and p not in paired and q not in paired:
            timing.append(TimingConstraint(f'j{p}s3', f'j{q}s1', 'within', rng.uniform(10, 60)))
            paired.update((p, q))
    free = [j for j in range(n_jobs) if j not in paired]
    rng.shuffle(free)
    made = 0
    for a_idx in range(0, len(free) - 1, 2):
        if made >= args.same_time:
            break
        a, b = free[a_idx], free[a_idx + 1]
        if nx.has_path(graph, a, b) or nx.has_path(graph, b, a):
            continue
        timing.append(TimingConstraint(f'j{a}s3', f'j{b}s3', 'same_time'))
        made += 1

    side: List[SideConstraint] = []
    cap = float(max(1, round(args.capacity_frac * n_jobs)))
    for k in range(args.resources):
        coeffs = {(j, i): 1.0 for j in range(n_jobs) if rng.random() < args.resource_use
                  for i in range(n_robots)
                  if durations[j][i] is not None and rng.random() < 0.5}
        if coeffs:
            side.append(SideConstraint(f'resource_{k}', coeffs, cap))
    pairs = [(j, i) for j in range(n_jobs) for i in range(n_robots)
             if durations[j][i] is not None]
    n_conf = args.conflicts + round(getattr(args, 'conflicts_per_job', 0.0) * n_jobs)
    made, tries = 0, 0
    while made < n_conf and n_jobs > 1 and tries < 50 * (n_conf + 1):
        tries += 1
        (a, i), (b, k) = rng.sample(pairs, 2)
        if a != b and i != k:                       # x_ai + x_bk <= 1
            side.append(SideConstraint(f'conflict_{made}', {(a, i): 1.0, (b, k): 1.0}, 1.0))
            made += 1

    zones: List[InterferenceZone] = []
    for z in range(args.zones):
        members = {}
        for j in range(n_jobs):
            if rng.random() < 0.3:
                users = tuple(i for i in range(n_robots)
                              if durations[j][i] is not None and rng.random() < 0.7)
                if users:
                    members[j] = (f'j{j}s3', users)
        if len(members) >= 2:
            zones.append(InterferenceZone(f'zone_{z}', members, [0.0, 15.0, 40.0]))
    return {'jobs': jobs, 'durations': durations, 'timing': timing, 'side': side,
            'zones': zones}


def run_core(n_robots: int, n_jobs: int, seed: int, args) -> List[Dict[str, Any]]:
    inst = make_core_instance(n_robots, n_jobs, random.Random(seed * 7919 + n_robots), args)
    jobs, durations, timing = inst['jobs'], inst['durations'], inst['timing']
    side, zones = inst['side'], inst['zones']
    base = {'level': 'core', 'n_robots': n_robots, 'n_jobs': n_jobs, 'seed': seed,
            'capacity_frac': args.capacity_frac,
            'n_resources': sum(sc.name.startswith('resource') for sc in side),
            'n_conflicts': sum(sc.name.startswith('conflict') for sc in side)}

    model = _build_model(jobs, n_robots, durations, timing, side, zones)
    size = {'n_vars': model.n_vars, 'n_rows': len(model.rows.lb), 'nnz': len(model.rows.vals)}

    old = getattr(args, 'milp_rows', {}).get((args.capacity_frac, n_robots, seed))
    if old is not None:
        if int(old['nnz']) != size['nnz'] or int(old['n_rows']) != size['n_rows']:
            raise RuntimeError(f'--reuse-milp: instance N={n_robots} seed={seed} differs '
                               'from the saved one')
        milp = dict(old, **base, **size)
        for k in ('total_s', 'schedule_lp_s', 'search_s'):
            milp[k] = float(milp[k])
        if milp['status'] == 'ok':
            milp.update(makespan=float(old['makespan']), sum_finish=float(old['sum_finish']))
        milp['time_limit_hit'] = milp['time_limit_hit'] == 'True'
        return [milp] + _run_auction(jobs, n_robots, durations, timing, side, zones,
                                     base, size, milp, args)

    t0 = time.perf_counter()
    exact = solve_xd_core(jobs, n_robots, durations, timing, (), side,
                          time_limit_s=args.time_limit, interference=zones)
    total = time.perf_counter() - t0
    lp_s = 0.0
    if exact.status == 'ok':
        t1 = time.perf_counter()
        evaluate_schedule(jobs, durations, timing, robot_of_job=exact.robot_of_job,
                          interference=zones)
        lp_s = time.perf_counter() - t1
    outcome = milp_outcome(exact.status, exact.optimal, exact.message)
    milp = dict(base, method='milp', status=exact.status, outcome=outcome, total_s=total,
                schedule_lp_s=lp_s, search_s=max(0.0, total - lp_s),
                time_limit_hit=outcome in ('plan_no_proof', 'no_plan_time_limit'),
                message=exact.message, **size)
    if exact.status == 'ok':
        milp.update(makespan=exact.makespan, sum_finish=exact.sum_finish)
    return [milp] + _run_auction(jobs, n_robots, durations, timing, side, zones,
                                 base, size, milp, args)


def _run_auction(jobs, n_robots, durations, timing, side, zones, base, size, milp, args):
    t0 = time.perf_counter()
    auc = auction_xd_core(jobs, n_robots, durations, timing, side, zones,
                          max_backtracks=args.backtracks)
    total = time.perf_counter() - t0
    st = auc.stats
    row = dict(base, method='auction', status=auc.status,
               outcome=auction_outcome(auc.status, st), total_s=total,
               search_s=st.get('search_s', ''), schedule_lp_s=st.get('schedule_lp_s', ''),
               time_limit_hit=False, rounds=st.get('rounds', ''), bids=st.get('bids', ''),
               lookahead_rejects=st.get('lookahead_rejects', ''),
               backtracks=st.get('backtracks', ''), message=auc.message, **size)
    if auc.status == 'ok':
        row.update(makespan=auc.makespan, sum_finish=auc.sum_finish)
    _set_gap(milp, row)
    return [row]


# --------------------------------------------------------------------------- mission instances
def _st(tid, skill, deps=(), **args):
    return {'id': tid, 'required_skills': [skill], 'args': args, 'dependencies': list(deps)}


def make_mission(n_robots: int, n_jobs: int, rng: random.Random, args):
    """Pick-and-place deliveries on a flat world; some objects go via a handoff hub."""
    world = WorldModel()
    hubs = [f'hub_{h}' for h in range(max(1, n_jobs // 6))]
    for h in hubs:
        world.positions[h] = (rng.uniform(0, 40), rng.uniform(0, 40))
        if args.zones:
            world.zone_members[h] = 'hub_zone'
    fleet = {}
    for i in range(n_robots):
        rid = f'r{i}'
        world.set_robot_position(rid, (rng.uniform(0, 40), rng.uniform(0, 40)))
        fleet[rid] = {'skills': MANIP,
                      'specs': {'payload_capacity_kg': 10.0,
                                'speed_m_s': round(rng.uniform(0.5, 1.5), 3)}}
    subtasks: List[Dict[str, Any]] = []
    jobs, k = 0, 0
    while jobs < n_jobs:
        obj, src, dst = f'obj_{k}', f'src_{k}', f'dst_{k}'
        world.positions[src] = world.positions[obj] = (rng.uniform(0, 40), rng.uniform(0, 40))
        world.positions[dst] = (rng.uniform(0, 40), rng.uniform(0, 40))
        world.weights[obj] = 1.0
        a = f'M{k}A'
        handoff = jobs + 2 <= n_jobs and rng.random() < args.handoff
        first_dst = rng.choice(hubs) if handoff else dst
        subtasks += [_st(f'{a}1', 'navigate_to', location=src),
                     _st(f'{a}2', 'pick', [f'{a}1'], object=obj),
                     _st(f'{a}3', 'navigate_to', [f'{a}2'], location=first_dst),
                     _st(f'{a}4', 'place', [f'{a}3'], object=obj, location=first_dst)]
        jobs += 1
        if handoff:
            b = f'M{k}B'
            subtasks += [_st(f'{b}1', 'navigate_to', location=first_dst),
                         _st(f'{b}2', 'pick', [f'{b}1', f'{a}4'], object=obj),
                         _st(f'{b}3', 'navigate_to', [f'{b}2'], location=dst),
                         _st(f'{b}4', 'place', [f'{b}3'], object=obj, location=dst)]
            jobs += 1
        k += 1
    spec: Dict[str, Any] = {}
    if args.zones:
        spec = {'interference_zones': [{'name': 'hubs', 'visits_zone': 'hub_zone',
                                        'delay_s': [0, 15, 40]}]}
    cfg = CostModelConfig(shared_resources=spec, milp_time_limit_s=args.time_limit)
    return subtasks, fleet, world, cfg


def run_mission(n_robots: int, n_jobs: int, seed: int, args) -> List[Dict[str, Any]]:
    subtasks, fleet, world, cfg = make_mission(
        n_robots, n_jobs, random.Random(seed * 7919 + n_robots), args)
    base = {'level': 'mission', 'n_robots': n_robots, 'n_jobs': n_jobs, 'seed': seed,
            'capacity_frac': '', 'n_resources': 0, 'n_conflicts': 0}
    rows = []
    for method, fn in (('milp', solve_xd_st_sr_ia), ('auction', solve_xd_st_sr_ia_auction)):
        t0 = time.perf_counter()
        out = fn(subtasks, fleet, world.copy(), cfg)
        total = time.perf_counter() - t0
        stats = out.extras.get('solver_stats', {})
        if method == 'milp':
            outcome = milp_outcome(out.status, out.extras.get('optimal', False), out.reason)
        else:
            outcome = auction_outcome(out.status, stats)
        row = dict(base, method=method, status=out.status, outcome=outcome, total_s=total,
                   search_s=stats.get('search_s', ''),
                   schedule_lp_s=stats.get('schedule_lp_s', ''),
                   time_limit_hit=outcome in ('plan_no_proof', 'no_plan_time_limit'),
                   rounds=stats.get('rounds', ''), bids=stats.get('bids', ''),
                   lookahead_rejects=stats.get('lookahead_rejects', ''),
                   backtracks=stats.get('backtracks', ''), message=out.reason)
        if out.status == 'ok':
            row.update(makespan=out.extras['makespan_s'],
                       sum_finish=out.extras['sum_job_finish_s'])
        rows.append(row)
    _set_gap(*rows)
    return rows


# --------------------------------------------------------------------------- report
def _set_gap(milp: Dict[str, Any], auction: Dict[str, Any]) -> None:
    if milp['status'] == 'ok' and auction['status'] == 'ok' and milp['makespan'] > 0:
        auction['gap_pct'] = 100.0 * (auction['makespan'] - milp['makespan']) / milp['makespan']


def _pct(values: List[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(math.ceil(q * len(s))) - 1)] if s else float('nan')


def summarize(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One record per (capacity_frac, N): outcome counts, run times and gaps."""
    out = []
    keys = sorted({(str(r['capacity_frac']), r['n_robots']) for r in rows})
    for cap, n in keys:
        at = [r for r in rows if str(r['capacity_frac']) == cap and r['n_robots'] == n]
        rec: Dict[str, Any] = {'capacity_frac': cap, 'n_robots': n, 'n_jobs': at[0]['n_jobs'],
                               'seeds': len({r['seed'] for r in at})}
        for m in ('milp', 'auction'):
            mr = [r for r in at if r['method'] == m]
            if not mr:
                continue
            times = [r['total_s'] for r in mr]
            for o in (MILP_OUTCOMES if m == 'milp' else AUCTION_OUTCOMES):
                rec[f'{m}_{o}'] = sum(r['outcome'] == o for r in mr)
            rec[f'{m}_with_plan'] = sum(r['status'] == 'ok' for r in mr)
            rec[f'{m}_median_s'] = statistics.median(times)
            rec[f'{m}_p90_s'] = _pct(times, 0.9)
        gaps = [r['gap_pct'] for r in at if r['method'] == 'auction'
                and r.get('gap_pct') not in (None, '')]
        rec['gap_mean_pct'] = statistics.mean(gaps) if gaps else float('nan')
        rec['gap_max_pct'] = max(gaps) if gaps else float('nan')
        bts = [r['backtracks'] for r in at if r['method'] == 'auction'
               and r.get('backtracks') not in (None, '')]
        rec['backtracks_max'] = max(bts) if bts else 0
        out.append(rec)
    return out


def print_summary(summary: List[Dict[str, Any]]) -> None:
    """Print the summary table (outcome counts are out of '#' instances)."""
    print('MILP outcomes:    opt = proved optimal, nop = plan without proof (time limit),')
    print('                  tl = no plan at time limit, inf = proved infeasible')
    print('Auction outcomes: plan, inf = proved infeasible, lim = backtrack limit')
    head = (f"{'cap':>5} {'N':>4} {'M':>4} {'#':>3} | {'opt':>3} {'nop':>3} {'tl':>3} "
            f"{'inf':>3} {'med s':>8} {'p90 s':>8} | {'plan':>4} {'inf':>3} {'lim':>3} "
            f"{'med s':>8} {'p90 s':>8} {'bt max':>6} | {'gap mean':>8} {'gap max':>7}")
    print(head)
    print('-' * len(head))
    for r in summary:
        line = (f"{r['capacity_frac']:>5} {r['n_robots']:>4} {r['n_jobs']:>4} {r['seeds']:>3} | "
                f"{r['milp_optimal']:>3} {r['milp_plan_no_proof']:>3} "
                f"{r['milp_no_plan_time_limit']:>3} {r['milp_proved_infeasible']:>3} "
                f"{r['milp_median_s']:>8.3f} {r['milp_p90_s']:>8.3f} | "
                f"{r['auction_plan']:>4} {r['auction_proved_infeasible']:>3} "
                f"{r['auction_backtrack_limit']:>3} {r['auction_median_s']:>8.3f} "
                f"{r['auction_p90_s']:>8.3f} {r['backtracks_max']:>6} | "
                f"{r['gap_mean_pct']:>8.2f} {r['gap_max_pct']:>7.2f}")
        print(line)


def describe_settings(a: argparse.Namespace, cap: Any, ns: List[int]) -> List[str]:
    """Plain-language lines that describe the instances and the methods of a figure."""
    def pct(x: float) -> str:
        return f'{100 * x:g} %'

    def count(k: int, word: str, plural: str = '') -> str:
        return f'{k} {word if k == 1 else (plural or word + "s")}'

    if a.level == 'mission':
        problem = [
            f'Problem: N robots and N jobs (each robot gets at most one job); '
            f'{a.seeds} random instances for each N. Jobs come from synthetic pick-and-place '
            f'missions; {pct(a.handoff)} of the deliveries go through a handoff point, '
            f'where a second robot takes the object.',
            f'Congestion zone: {"1 (the handoff points)" if a.zones else "none"}.',
        ]
    else:
        caps = [max(1, round(cap * n)) for n in ns]
        per_job = getattr(a, 'conflicts_per_job', 0.0)
        confs = [a.conflicts + round(per_job * n) for n in ns]
        if per_job:
            conflicts = (f'{per_job:g} per job' + (f' + {a.conflicts}' if a.conflicts else '')
                         + f' (= {count(confs[0], "rule")} at N = {ns[0]}, '
                         f'{count(confs[-1], "rule")} at N = {ns[-1]})')
        else:
            conflicts = count(a.conflicts, 'rule')
        problem = [
            f'Problem: N robots and N jobs (each robot gets at most one job); '
            f'{a.seeds} random instances for each N. Each job: go to an object, pick it '
            f'({PICK_S:g} s), carry it, place it ({PLACE_S:g} s). Random points in a '
            f'40 m x 40 m hall; robot speed 0.5-1.5 m/s; {pct(a.forbidden)} of the job-robot '
            f'pairs are not allowed (e.g. object too heavy).',
            f'Coupling between jobs: on average {a.edges_per_job:g} handoffs per job (a job '
            f'must wait until another job places its object); {pct(a.within)} of them also '
            f'have a 10-60 s wait limit; {count(a.same_time, "pair")} of jobs must place at '
            f'the same time.',
            f'Shared resources (e.g. a ramp): {a.resources}, each one usable by about '
            f'{pct(a.resource_use)} of the jobs (on half of their robots); capacity of each '
            f'= {pct(cap)} of the jobs, at least 1 (= {count(caps[0], "job")} at N = {ns[0]}, '
            f'{count(caps[-1], "job")} at N = {ns[-1]}).',
            f'Conflicts: {conflicts} of the type "job a on robot i and job b on '
            f'robot k cannot both occur". Congestion zones: {a.zones}, each one adds a delay '
            f'of 0 / 15 / 40 s when 1 / 2 / 3+ robots use it.',
        ]
    methods = [
        f'Methods: MILP = exact optimisation (HiGHS); it minimises the time until the last job '
        f'is done (makespan) and stops after {a.time_limit:g} s per solve (2 solves). '
        f'Auction = sequential auction (M+ with MacKenzie bundle bids), with a look-ahead '
        f'check and up to {a.backtracks} backtracks.',
    ]
    return problem + methods


def _num(rows: List[Dict[str, Any]], key: str) -> List[float]:
    return [float(r[key]) for r in rows if r.get(key) not in (None, '')]


def plot(rows: List[Dict[str, Any]], args: argparse.Namespace, path: str) -> None:
    """
    One academic-style figure per capacity value (time, plan quality, plans found).

    Every figure carries its own settings block, so it can be read without the CSV.
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib.lines import Line2D
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib is not installed; no plot written.')
        return
    import textwrap

    blue, orange = '#2370cd', '#f47230'          # validated categorical slots 1 and 2
    ink, grid = '#1a1a1a', '#dddddd'
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Nimbus Roman', 'STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'stix', 'font.size': 11, 'axes.titlesize': 12,
        'axes.labelsize': 11, 'xtick.labelsize': 10, 'ytick.labelsize': 10,
        'legend.fontsize': 10, 'axes.edgecolor': ink, 'axes.linewidth': 0.8,
        'xtick.direction': 'out', 'ytick.direction': 'out', 'text.color': ink,
        'axes.labelcolor': ink, 'xtick.color': ink, 'ytick.color': ink,
    })
    caps = sorted({r['capacity_frac'] for r in rows}, key=lambda c: (c == '', c))
    rng = random.Random(0)                       # fixed jitter for the instance dots
    for cap in caps:
        rc = [r for r in rows if r['capacity_frac'] == cap]
        ns = sorted({r['n_robots'] for r in rc})

        def pick(method, n, rc=rc):
            return [r for r in rc if r['method'] == method and r['n_robots'] == n]

        fig = plt.figure(figsize=(16, 9.8))
        gs = fig.add_gridspec(2, 3, height_ratios=[3.3, 1.65], hspace=0.30, wspace=0.26,
                              left=0.05, right=0.985, top=0.83, bottom=0.03)
        axes = [fig.add_subplot(gs[0, k]) for k in range(3)]
        title = 'Exact MILP vs auction for XD[ST-SR-IA] as the number of robots grows'
        if cap != '':
            title += f'  (resource capacity = {100 * cap:g} % of the jobs)'
        fig.text(0.05, 0.965, title, fontsize=15, weight='bold', va='top')
        handles = [Line2D([], [], color=blue, marker='o', lw=2, label='MILP (exact optimisation)'),
                   Line2D([], [], color=orange, marker='s', lw=2,
                          label='Auction (with look-ahead and backtracking)')]
        fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.045, 0.935),
                   ncol=len(handles), frameon=False)

        def style(ax, label, title, sub, logx=True):
            ax.set_title(f'{label}  {title}', loc='left', weight='bold', pad=22)
            ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=10, style='italic',
                    va='bottom')
            ax.set_xlabel('Number of robots N (= number of jobs)')
            ax.grid(True, axis='y', color=grid, linewidth=0.7)
            ax.set_axisbelow(True)
            for s in ('top', 'right'):
                ax.spines[s].set_visible(False)
            if logx:
                ax.set_xscale('log', base=2)
                ax.set_xticks(ns)
                ax.set_xticklabels([str(n) for n in ns])
                ax.minorticks_off()
                ax.set_xlim(ns[0] / 1.35, ns[-1] * 1.35)

        # (a) computation time: median line, band = middle 50 % of the instances
        ax = axes[0]
        for method, color, marker in (('milp', blue, 'o'), ('auction', orange, 's')):
            med, lo, hi = [], [], []
            for n in ns:
                t = _num(pick(method, n), 'total_s')
                med.append(statistics.median(t))
                lo.append(_pct(t, 0.25))
                hi.append(_pct(t, 0.75))
            ax.fill_between(ns, lo, hi, color=color, alpha=0.15, linewidth=0)
            ax.plot(ns, med, color=color, marker=marker, lw=2, ms=7)
        ax.axhline(args.time_limit, color=ink, lw=0.9, ls=(0, (5, 3)))
        ax.text(ns[0] / 1.3, args.time_limit * 1.15,
                f'MILP time limit ({args.time_limit:g} s per solve)', fontsize=9.5)
        ax.set_yscale('log')
        ax.set_ylabel('Time to compute a plan (s, log scale)')
        style(ax, '(a)', 'Computation time',
              'line = median, band = middle 50 % of instances; lower is better')

        # (b) plan quality: auction makespan above the MILP makespan
        ax = axes[1]
        means, mx = [], []
        for n in ns:
            gaps = _num(pick('auction', n), 'gap_pct')
            if gaps:
                xs = [n * 2 ** rng.uniform(-0.13, 0.13) for _ in gaps]
                ax.scatter(xs, gaps, s=16, color=orange, alpha=0.45, linewidths=0)
                means.append(statistics.mean(gaps))
                mx.append(n)
            else:
                ax.text(n, 0.5, 'no MILP plan\nto compare', transform=ax.get_xaxis_transform(),
                        ha='center', va='center', fontsize=9, style='italic')
        ax.plot(mx, means, color=orange, marker='s', lw=2, ms=7)
        ax.axhline(0, color=ink, lw=0.8)
        ax.set_ylabel('Auction makespan above MILP makespan (%)')
        style(ax, '(b)', 'Plan quality of the auction',
              'dots = single instances, line = mean; 0 % = as good as the MILP')
        no_proof = [n for n in ns
                    if any(r['outcome'] == 'plan_no_proof' for r in pick('milp', n))]

        # (c) instances with a plan: grouped bars on category positions
        ax = axes[2]
        groups = [('MILP: proved optimal', lambda r: r['outcome'] == 'optimal', 'milp',
                   {'facecolor': 'white', 'edgecolor': blue, 'hatch': '////'}),
                  ('MILP: any plan', lambda r: r['status'] == 'ok', 'milp',
                   {'facecolor': blue, 'edgecolor': 'white'}),
                  ('Auction', lambda r: r['status'] == 'ok', 'auction',
                   {'facecolor': orange, 'edgecolor': 'white'})]
        width = 0.8 / len(groups)
        for g, (_name, test, method, kw) in enumerate(groups):
            xs, ys = [], []
            for k, n in enumerate(ns):
                rs = pick(method, n)
                xs.append(k - 0.4 + width * (g + 0.5))
                ys.append(100.0 * sum(test(r) for r in rs) / max(1, len(rs)))
            ax.bar(xs, ys, width=width, linewidth=0.8, label=_name, **kw)
            for x, y in zip(xs, ys):
                if y == 0:
                    ax.text(x, 1.5, '0', ha='center', va='bottom', fontsize=8.5)
        ax.set_xticks(range(len(ns)))
        ax.set_xticklabels([str(n) for n in ns])
        ax.set_ylim(0, 132)
        ax.set_yticks(range(0, 101, 20))
        ax.set_ylabel('Instances with a valid plan (%)')
        ax.legend(loc='upper left', ncol=3, frameon=False, fontsize=9.5,
                  bbox_to_anchor=(0, 1.0), handlelength=1.6, columnspacing=1.2)
        style(ax, '(c)', 'Instances with a valid plan',
              'one bar per method for each N; higher is better', logx=False)

        # settings block
        box = fig.add_subplot(gs[1, :])
        box.axis('off')
        box.text(0, 1.0, 'Settings of this figure', weight='bold', fontsize=12, va='top')
        lines = describe_settings(args, cap if cap != '' else 0.0, ns)
        no_plan = [n for n in ns
                   if any(r['outcome'] == 'no_plan_time_limit' for r in pick('milp', n))]
        if no_plan:
            lines.append('Note: at N = ' + ', '.join(map(str, no_plan)) + ' the MILP found no '
                         'plan within its time limit in some instances; panel (a) then shows '
                         'the time until it stopped, so its real time is longer.')
        if no_proof:
            lines.append('Note: at N = ' + ', '.join(map(str, no_proof)) + ' the MILP stopped '
                         'at its time limit in some instances with a plan that is not proved '
                         'optimal; there, panel (b) compares with that best plan found.')
        text = '\n'.join(textwrap.fill(line, 190, subsequent_indent='    ') for line in lines)
        box.text(0, 0.80, text, fontsize=10.5, va='top', linespacing=1.45)

        out = path
        if len(caps) > 1:
            root, ext = os.path.splitext(path)
            out = f'{root}_cap{cap}{ext or ".png"}'
        fig.savefig(out, dpi=200)
        plt.close(fig)
        print(f'Plot written to {out}')


def read_rows(path: str) -> List[Dict[str, Any]]:
    """Read a benchmark CSV back with numeric fields as numbers (for --replot)."""
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in ('n_robots', 'n_jobs', 'seed'):
            r[k] = int(r[k])
        r['total_s'] = float(r['total_s'])
        r['capacity_frac'] = float(r['capacity_frac']) if r['capacity_frac'] else ''
        for k in ('gap_pct', 'backtracks'):
            r[k] = float(r[k]) if r[k] not in ('', None) else ''
    return rows


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--level', choices=('core', 'mission'), default='core')
    ap.add_argument('--sizes', type=int, nargs='+', default=[2, 4, 8, 16, 32, 64, 128])
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--ratio', type=float, default=1.0, help='jobs per robot (<= 1 for IA)')
    ap.add_argument('--edges-per-job', type=float, default=0.5,
                    help='expected cross edges (handoffs) per job (core)')
    ap.add_argument('--within', type=float, default=0.2,
                    help='fraction of cross edges that also get a within gap (core)')
    ap.add_argument('--same-time', type=int, default=1, help='same_time pairs (core)')
    ap.add_argument('--resources', type=int, default=1, help='resource side rows (core)')
    ap.add_argument('--resource-use', type=float, default=0.3,
                    help='probability that a job uses a resource (core)')
    ap.add_argument('--capacity-frac', type=float, nargs='+', default=[0.1],
                    help='resource capacity = max(1, round(frac x M)); several values = '
                         'tightness sweep (core)')
    ap.add_argument('--conflicts', type=int, default=0,
                    help='conflict rows x_ai + x_bk <= 1 (core)')
    ap.add_argument('--conflicts-per-job', type=float, default=0.0,
                    help='extra conflict rows per job, so the density stays the same as N '
                         'grows (core)')
    ap.add_argument('--zones', type=int, default=1, help='interference zones')
    ap.add_argument('--forbidden', type=float, default=0.1,
                    help='fraction of forbidden (job, robot) pairs (core)')
    ap.add_argument('--handoff', type=float, default=0.4,
                    help='probability that a delivery goes via a hub (mission)')
    ap.add_argument('--time-limit', type=float, default=10.0, help='MILP time limit per solve')
    ap.add_argument('--backtracks', type=int, default=1000,
                    help='auction backtrack limit (0 = look-ahead only)')
    ap.add_argument('--out', default='xd_bench.csv')
    ap.add_argument('--plot', default='')
    ap.add_argument('--replot', default='',
                    help='draw the plots from this CSV instead of running (settings come '
                         'from <CSV>.settings.json if it exists, else from these flags)')
    ap.add_argument('--reuse-milp', default='',
                    help='take the MILP rows from this CSV (same settings and seeds) and '
                         'run only the auction (core)')
    args = ap.parse_args(argv)
    if args.ratio > 1.0:
        ap.error('--ratio must be <= 1 (IA: at most one job per robot)')

    if args.replot:
        settings = args.replot + '.settings.json'
        if os.path.exists(settings):
            keep = {'plot': args.plot, 'replot': args.replot}
            vars(args).update(json.load(open(settings)), **keep)
        else:
            with open(settings, 'w') as f:
                json.dump({k: v for k, v in vars(args).items()
                           if k not in ('plot', 'replot', 'out')}, f, indent=1)
        rows = read_rows(args.replot)
        print_summary(summarize(rows))
        if args.plot:
            plot(rows, args, args.plot)
        return 0
    with open(args.out + '.settings.json', 'w') as f:
        json.dump({k: v for k, v in vars(args).items()
                   if k not in ('plot', 'replot', 'out', 'reuse_milp')}, f, indent=1)

    if args.reuse_milp:
        args.milp_rows = {(float(r['capacity_frac']), int(r['n_robots']), int(r['seed'])): r
                          for r in csv.DictReader(open(args.reuse_milp))
                          if r['method'] == 'milp'}
    run = run_core if args.level == 'core' else run_mission
    caps = args.capacity_frac if args.level == 'core' else ['']
    rows: List[Dict[str, Any]] = []
    with open(args.out, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction='ignore')
        writer.writeheader()
        for cap in caps:
            args.capacity_frac = cap
            for n in args.sizes:
                m = max(1, round(args.ratio * n))
                for seed in range(args.seeds):
                    for row in run(n, m, seed, args):
                        row['message'] = (row.get('message') or '')[:200]
                        writer.writerow(row)
                        rows.append(row)
                    f.flush()
                print(f'capacity {cap}: N={n} done', flush=True)
    print(f'CSV written to {args.out}\n')
    summary = summarize(rows)
    print_summary(summary)
    if args.plot:
        plot(rows, args, args.plot)
    return 0


if __name__ == '__main__':
    sys.exit(main())
