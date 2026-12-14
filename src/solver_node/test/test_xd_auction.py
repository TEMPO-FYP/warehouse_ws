"""Unit tests for the XD[ST-SR-IA] auction (M+ frontier auction, MacKenzie bundles)."""

import random

import pytest
from solver_node import xd_auction
from solver_node.lsap_solver import CostModelConfig
from solver_node.solver_node import build_registry
from solver_node.world_model import WorldModel
from solver_node.xd_auction import auction_xd_core, solve_xd_st_sr_ia_auction
from solver_node.xd_jobs import Job
from solver_node.xd_st_sr_ia import (
    InterferenceZone,
    SideConstraint,
    solve_xd_core,
    solve_xd_st_sr_ia,
    TimingConstraint,
)

MANIP = ['navigate_to', 'pick', 'place']


def _robot(skills=MANIP, payload=10.0, speed=1.0):
    return {'skills': skills, 'specs': {'payload_capacity_kg': payload, 'speed_m_s': speed}}


def _st(tid, skill, deps=(), **args):
    return {'id': tid, 'required_skills': [skill], 'args': args, 'dependencies': list(deps)}


def _delivery(prefix, shelf, obj, dest, place_deps=()):
    return [
        _st(f'{prefix}1', 'navigate_to', location=shelf),
        _st(f'{prefix}2', 'pick', [f'{prefix}1'], object=obj),
        _st(f'{prefix}3', 'navigate_to', [f'{prefix}2'], location=dest),
        _st(f'{prefix}4', 'place', [f'{prefix}3', *place_deps], object=obj, location=dest),
    ]


def _jobs(steps_per_job):
    return [Job(j, [{'id': f'j{j}s{k}'} for k in range(n)])
            for j, n in enumerate(steps_per_job)]


def _flat_world():
    w = WorldModel()
    w.positions.update({
        'shelf_n': (0.0, 10.0), 'box_n': (0.0, 10.0),
        'shelf_s': (0.0, -10.0), 'box_s': (0.0, -10.0),
        'heavy': (0.0, -10.0), 'station': (0.0, 0.0),
    })
    w.weights.update({'box_n': 2.0, 'box_s': 2.0, 'heavy': 50.0})
    w.set_robot_position('r1', (0.0, 8.0))
    w.set_robot_position('r2', (0.0, -8.0))
    return w


def _worked_example():
    # J0: block A to the belt. J1: block A from the belt (pick waits for J0's place).
    # J2: independent. Robots R1, R2, R3 = indices 0, 1, 2.
    jobs = _jobs([1, 2, 1])
    durations = [
        [[60.0], [90.0], [80.0]],
        [[20.0, 70.0], [30.0, 70.0], [10.0, 75.0]],
        [[70.0], [50.0], [100.0]],
    ]
    timing = [TimingConstraint('j0s0', 'j1s1')]
    return jobs, durations, timing


def _check_valid(sol, durations, side=()):
    robots = list(sol.robot_of_job.values())
    assert len(set(robots)) == len(robots)
    for j, i in sol.robot_of_job.items():
        assert durations[j][i] is not None
    for sc in side:
        assert sum(v for (j, i), v in sc.coeffs.items()
                   if sol.robot_of_job.get(j) == i) <= sc.bound + 1e-9


# --------------------------------------------------------------------------- core
def test_worked_example_is_myopic():
    jobs, durations, timing = _worked_example()
    sol = auction_xd_core(jobs, 3, durations, timing)
    assert sol.status == 'ok'
    assert sol.robot_of_job == {2: 1, 0: 0, 1: 2}        # J2 -> R2 in round 1
    assert sol.makespan == pytest.approx(135.0)
    assert sol.start['j1s1'] == pytest.approx(60.0)       # R3 waits at the belt
    assert sol.stats['rounds'] == 3
    assert not sol.optimal
    exact = solve_xd_core(jobs, 3, durations, timing)
    assert exact.makespan == pytest.approx(130.0)


def test_lowest_bid_wins_without_coupling():
    jobs = _jobs([1, 1])
    durations = [[[10.0], [30.0]],
                 [[50.0], [55.0]]]
    sol = auction_xd_core(jobs, 2, durations, [])
    # Greedy: job 0 -> robot 0 (10), then job 1 -> robot 1 (55); the MILP finds 50.
    assert sol.robot_of_job == {0: 0, 1: 1}
    assert sol.makespan == pytest.approx(55.0)


@pytest.mark.parametrize('seed', range(25))
def test_random_instances_are_valid_complete_and_never_beat_the_milp(seed):
    rng = random.Random(seed)
    n_robots = rng.randint(2, 6)
    n_jobs = rng.randint(1, n_robots)
    jobs = _jobs([2] * n_jobs)
    durations = [[None if rng.random() < 0.2 else
                  [float(rng.randint(1, 40)) for _ in range(2)]
                  for _ in range(n_robots)] for _ in range(n_jobs)]
    timing = [TimingConstraint(f'j{p}s1', f'j{q}s1')
              for p in range(n_jobs) for q in range(p + 1, n_jobs) if rng.random() < 0.3]
    side = []
    for k in range(rng.randint(0, 3)):
        side.append(SideConstraint(f'ramp{k}', {(j, i): 1.0 for j in range(n_jobs)
                                                for i in range(n_robots)
                                                if rng.random() < 0.5},
                                   float(rng.randint(0, 2))))
    for k in range(rng.randint(0, 4)):                     # conflict rows
        a, b = rng.sample(range(n_jobs), 2) if n_jobs > 1 else (0, 0)
        if a != b:
            side.append(SideConstraint('conflict', {(a, rng.randrange(n_robots)): 1.0,
                                                    (b, rng.randrange(n_robots)): 1.0}, 1.0))
    sol = auction_xd_core(jobs, n_robots, durations, timing, side)
    exact = solve_xd_core(jobs, n_robots, durations, timing, (), side)
    # Complete: a plan exactly when the MILP finds one.
    assert (sol.status == 'ok') == (exact.status == 'ok'), sol.message
    if sol.status == 'ok':
        _check_valid(sol, durations, side)
        assert sol.makespan >= exact.makespan - 1e-6
    else:
        assert sol.stats['outcome'] == 'proved_infeasible'


def test_same_time_bundle_starts_together():
    jobs = _jobs([2, 2])
    durations = [[[20.0, 25.0], [30.0, 25.0]],
                 [[10.0, 25.0], [12.0, 25.0]]]
    timing = [TimingConstraint('j0s1', 'j1s1', 'same_time')]
    sol = auction_xd_core(jobs, 2, durations, timing)
    assert sol.status == 'ok'
    assert sol.start['j0s1'] == pytest.approx(sol.start['j1s1'])
    # The bundle tries both robot pairs and keeps (0, 1): both start at 20, finish 45.
    assert sol.robot_of_job == {0: 0, 1: 1}
    assert sol.makespan == pytest.approx(45.0)


def test_within_bundle_delays_the_anchor():
    jobs = _jobs([2, 2])
    durations = [[[10.0, 10.0], [40.0, 10.0]],
                 [[60.0, 10.0], [12.0, 10.0]]]
    timing = [TimingConstraint('j0s1', 'j1s1', 'after'),
              TimingConstraint('j0s1', 'j1s1', 'within', 5.0)]
    sol = auction_xd_core(jobs, 2, durations, timing)
    assert sol.status == 'ok'
    assert sol.start['j1s1'] <= sol.finish['j0s1'] + 5.0 + 1e-6
    assert sol.start['j1s1'] >= sol.finish['j0s1'] - 1e-6


def test_within_that_cannot_hold_inside_a_job_is_infeasible():
    jobs = _jobs([3])
    durations = [[[5.0, 50.0, 5.0]]]
    timing = [TimingConstraint('j0s0', 'j0s2', 'within', 10.0)]
    sol = auction_xd_core(jobs, 1, durations, timing)
    assert sol.status == 'infeasible'
    assert 'timing' in sol.message


def test_resource_capacity_blocks_the_second_pair():
    jobs = _jobs([1, 1])
    durations = [[[10.0], [10.0], [30.0]],
                 [[10.0], [10.0], [40.0]]]
    # Only robots 0 and 1 use the ramp; capacity 1.
    ramp = SideConstraint('ramp', {(j, i): 1.0 for j in range(2) for i in range(2)}, 1.0)
    sol = auction_xd_core(jobs, 3, durations, [], [ramp])
    assert sol.status == 'ok'
    _check_valid(sol, durations, [ramp])
    assert sol.robot_of_job == {0: 0, 1: 2}


def test_conflict_row_is_respected():
    jobs = _jobs([1, 1])
    durations = [[[10.0], [20.0], [30.0]],
                 [[30.0], [10.0], [15.0]]]
    conflict = SideConstraint('no_r0_r1', {(0, 0): 1.0, (1, 1): 1.0}, 1.0)
    sol = auction_xd_core(jobs, 3, durations, [], [conflict])
    assert sol.status == 'ok'
    _check_valid(sol, durations, [conflict])
    assert sol.robot_of_job == {0: 0, 1: 2}


def test_no_plan_is_proved_before_the_first_award():
    jobs = _jobs([1, 1])
    durations = [[[10.0], None],
                 [[10.0], None]]                 # both jobs need robot 0
    sol = auction_xd_core(jobs, 2, durations, [])
    assert sol.status == 'infeasible'
    assert sol.stats['outcome'] == 'proved_infeasible'
    assert sol.stats['rounds'] == 0


def test_plain_auction_reports_the_job_with_no_bid():
    jobs = _jobs([1, 1])
    durations = [[[10.0], None],
                 [[10.0], None]]
    sol = auction_xd_core(jobs, 2, durations, [], lookahead=False, max_backtracks=0)
    assert sol.status == 'infeasible'
    assert '[1]' in sol.message and 'no free robot' in sol.message


def _ramp_trap():
    # Job 0: robot 0 (10 s, uses the ramp) or robot 1 (30 s, no ramp).
    # Job 1: only robot 2 (40 s, uses the ramp). Ramp capacity 1.
    jobs = _jobs([1, 1])
    durations = [[[10.0], [30.0], None],
                 [None, None, [40.0]]]
    ramp = SideConstraint('ramp', {(0, 0): 1.0, (1, 2): 1.0}, 1.0)
    return jobs, durations, [ramp]


def test_plain_auction_gets_stuck_in_the_ramp_trap():
    jobs, durations, side = _ramp_trap()
    sol = auction_xd_core(jobs, 3, durations, [], side, lookahead=False, max_backtracks=0)
    assert sol.status == 'infeasible'
    assert sol.stats['outcome'] == 'backtrack_limit'
    assert "side row 'ramp'" in sol.message


def test_lookahead_avoids_the_ramp_trap_without_backtracking():
    jobs, durations, side = _ramp_trap()
    sol = auction_xd_core(jobs, 3, durations, [], side, max_backtracks=0)
    assert sol.status == 'ok'
    assert sol.robot_of_job == {0: 1, 1: 2}
    assert sol.stats['lookahead_rejects'] == 1
    assert sol.makespan == pytest.approx(40.0)


def test_backtracking_handles_what_the_lookahead_misses():
    # Two rows (capacity 2 each). Job 0 on robot 3 uses both rows; then jobs 1 and 2
    # need robots 1 and 2, and either way one row is used twice: a dead end that each
    # row alone does not show. Job 0 on robot 0 (no rows) works.
    jobs = _jobs([1, 1, 1])
    durations = [[[20.0], None, None, [10.0]],
                 [None, [30.0], [30.0], None],
                 [None, [30.0], [30.0], None]]
    a = SideConstraint('A', {(0, 3): 1.0, (1, 1): 1.0, (2, 2): 1.0}, 2.0)
    b = SideConstraint('B', {(0, 3): 1.0, (1, 2): 1.0, (2, 1): 1.0}, 2.0)
    sol = auction_xd_core(jobs, 4, durations, [], [a, b])
    assert sol.status == 'ok'
    assert sol.robot_of_job[0] == 0
    assert sol.stats['backtracks'] == 1
    _check_valid(sol, durations, [a, b])
    stuck = auction_xd_core(jobs, 4, durations, [], [a, b], max_backtracks=0)
    assert stuck.status == 'infeasible'
    assert stuck.stats['outcome'] == 'backtrack_limit'


def test_interference_delay_is_in_the_schedule():
    jobs = _jobs([1, 1, 1])
    durations = [[[10.0], [10.0], [12.0]] for _ in range(3)]
    zone = InterferenceZone('station', {j: (f'j{j}s0', (0, 1)) for j in range(3)}, [0, 20, 50])
    sol = auction_xd_core(jobs, 3, durations, [], interference=[zone])
    assert sol.status == 'ok'
    # Robot 0 first (10), then robot 1 (10 + 20 delay > robot 2's 12), then robot 2.
    assert sol.robot_of_job == {0: 0, 1: 2, 2: 1}
    assert sol.makespan == pytest.approx(30.0)


def test_cyclic_bundle_waits_are_merged():
    # job0.s0 -> job1.s0 and job1.s1 -> job0.s1 would deadlock as two units.
    jobs = _jobs([2, 2])
    durations = [[[5.0, 5.0], [5.0, 5.0]] for _ in range(2)]
    timing = [TimingConstraint('j0s0', 'j1s0'), TimingConstraint('j1s1', 'j0s1')]
    sol = auction_xd_core(jobs, 2, durations, timing)
    assert sol.status == 'ok'
    assert sol.start['j1s0'] >= sol.finish['j0s0'] - 1e-9
    assert sol.start['j0s1'] >= sol.finish['j1s1'] - 1e-9


@pytest.mark.parametrize('seed', range(15))
def test_bid_cache_changes_nothing(seed, monkeypatch):
    rng = random.Random(100 + seed)
    n = rng.randint(3, 7)
    jobs = _jobs([2] * n)
    durations = [[[float(rng.randint(1, 40)) for _ in range(2)] for _ in range(n)]
                 for _ in range(n)]
    timing = [TimingConstraint(f'j{p}s1', f'j{q}s0')
              for p in range(n) for q in range(p + 1, n) if rng.random() < 0.3]
    zone = InterferenceZone('z', {j: (f'j{j}s1', tuple(range(n))) for j in range(n)
                                  if rng.random() < 0.5}, [0, 10, 30])
    cached = auction_xd_core(jobs, n, durations, timing, interference=[zone])
    monkeypatch.setattr(xd_auction._Auction, 'use_cache', False)
    fresh = auction_xd_core(jobs, n, durations, timing, interference=[zone])
    assert cached.robot_of_job == fresh.robot_of_job
    assert cached.makespan == pytest.approx(fresh.makespan)
    assert cached.stats['bids'] <= fresh.stats['bids']


@pytest.mark.parametrize('seed', range(20))
def test_lazy_bundle_bids_match_a_full_sort(seed, monkeypatch):
    rng = random.Random(500 + seed)
    n = rng.randint(4, 8)
    m = rng.randint(2, n)
    jobs = _jobs([2] * m)
    durations = [[None if rng.random() < 0.2 else
                  [float(rng.randint(1, 40)), float(rng.randint(1, 20))]
                  for _ in range(n)] for _ in range(m)]
    timing = [TimingConstraint('j0s1', 'j1s1', 'same_time')]
    if m > 3:
        timing += [TimingConstraint('j2s1', 'j3s0'),
                   TimingConstraint('j2s1', 'j3s0', 'within', float(rng.randint(0, 15)))]
    zone = InterferenceZone('z', {j: (f'j{j}s1', tuple(range(n))) for j in range(m)
                                  if rng.random() < 0.5}, [0, 10, 30])
    side = [SideConstraint('r', {(j, i): 1.0 for j in range(m) for i in range(n)
                                 if rng.random() < 0.4}, 1.0)]
    lazy = auction_xd_core(jobs, n, durations, timing, side, [zone])
    monkeypatch.setattr(xd_auction._Auction, 'lazy_bundles', False)
    full = auction_xd_core(jobs, n, durations, timing, side, [zone])
    assert lazy.status == full.status
    assert lazy.robot_of_job == full.robot_of_job
    if lazy.status == 'ok':
        assert lazy.makespan == pytest.approx(full.makespan)
        assert lazy.stats['bids'] <= full.stats['bids']


def test_large_bundle_needs_few_bids():
    # 2-job bundle with 600 robots: 359 400 tuples, more than the old limit of 200 000.
    n = 600
    rng = random.Random(1)
    jobs = _jobs([2, 2])
    durations = [[[float(rng.randint(1, 500)), 10.0] for _ in range(n)] for _ in range(2)]
    timing = [TimingConstraint('j0s1', 'j1s1', 'same_time')]
    sol = auction_xd_core(jobs, n, durations, timing)
    assert sol.status == 'ok'
    assert sol.start['j0s1'] == pytest.approx(sol.start['j1s1'])
    assert sol.stats['bids'] < 5000


@pytest.mark.parametrize('n', [600])
def test_large_handoff_bundle_needs_few_bids(n):
    # Job 1 picks what job 0 places, within 20 s: a handoff bundle with n robots.
    # The bound of job 1 must include the wait for job 0, else nearly all
    # n * (n - 1) robot pairs are examined.
    rng = random.Random(2)
    jobs = _jobs([2, 2])
    durations = [[[float(rng.randint(10, 400)), 25.0] for _ in range(n)],
                 [[float(rng.randint(10, 400)), 25.0] for _ in range(n)]]
    timing = [TimingConstraint('j0s1', 'j1s1'),
              TimingConstraint('j0s1', 'j1s1', 'within', 20.0)]
    sol = auction_xd_core(jobs, n, durations, timing)
    assert sol.status == 'ok'
    assert sol.start['j1s1'] >= sol.finish['j0s1'] - 1e-6
    assert sol.start['j1s1'] <= sol.finish['j0s1'] + 20.0 + 1e-6
    assert sol.stats['bids'] < 20000


@pytest.mark.parametrize('seed', range(20))
def test_lazy_handoff_bundles_match_a_full_sort(seed, monkeypatch):
    rng = random.Random(900 + seed)
    n = rng.randint(4, 8)
    m = rng.randint(3, n)
    jobs = _jobs([2] * m)
    durations = [[None if rng.random() < 0.2 else
                  [float(rng.randint(1, 60)), float(rng.randint(1, 20))]
                  for _ in range(n)] for _ in range(m)]
    timing = [TimingConstraint('j0s1', 'j1s0'),
              TimingConstraint('j0s1', 'j1s0', 'within', float(rng.randint(0, 10))),
              TimingConstraint('j1s1', 'j2s0'),
              TimingConstraint('j1s1', 'j2s0', 'within', float(rng.randint(0, 10)))]
    zone = InterferenceZone('z', {j: (f'j{j}s1', tuple(range(n))) for j in range(m)
                                  if rng.random() < 0.5}, [0, 10, 30])
    lazy = auction_xd_core(jobs, n, durations, timing, interference=[zone])
    monkeypatch.setattr(xd_auction._Auction, 'lazy_bundles', False)
    full = auction_xd_core(jobs, n, durations, timing, interference=[zone])
    assert lazy.status == full.status
    assert lazy.robot_of_job == full.robot_of_job
    if lazy.status == 'ok':
        assert lazy.makespan == pytest.approx(full.makespan)


def test_auction_is_deterministic():
    jobs, durations, timing = _worked_example()
    a = auction_xd_core(jobs, 3, durations, timing)
    b = auction_xd_core(jobs, 3, durations, timing)
    assert a.robot_of_job == b.robot_of_job and a.makespan == b.makespan


# --------------------------------------------------------------------------- wrapper
def test_wrapper_end_to_end_and_format_parity():
    subtasks = (_delivery('A', 'shelf_n', 'box_n', 'station')
                + _delivery('B', 'shelf_s', 'box_s', 'station', ['A4']))
    fleet = {'r1': _robot(), 'r2': _robot()}
    out = solve_xd_st_sr_ia_auction(subtasks, fleet, _flat_world())
    assert out.status == 'ok', out.reason
    assert out.solver_method == 'auction_mplus'
    robot = {st['id']: st['robot'] for st in out.subtasks}
    assert {robot[f'A{k}'] for k in range(1, 5)} == {'r1'}
    assert {robot[f'B{k}'] for k in range(1, 5)} == {'r2'}
    assert out.extras['makespan_s'] == pytest.approx(102.0)
    sched = {s['id']: s for s in out.extras['schedule']}
    assert sched['B4']['planned_start_s'] == pytest.approx(77.0)

    milp = solve_xd_st_sr_ia(subtasks, fleet, _flat_world())
    assert set(out.extras) - set(milp.extras) == {'solver_stats'}
    assert set(milp.extras) <= set(out.extras)
    assert [set(a) for a in out.assignment] == [set(a) for a in milp.assignment]
    assert out.cost_matrix_rows == milp.cost_matrix_rows


def test_wrapper_writes_in_job_order():
    subtasks = _delivery('A', 'shelf_n', 'box_n', 'station')
    subtasks[2]['dependencies'] = ['A1']
    subtasks[3]['dependencies'] = ['A2', 'A3']
    out = solve_xd_st_sr_ia_auction(subtasks, {'r1': _robot()}, _flat_world())
    deps = {st['id']: st['dependencies'] for st in out.subtasks}
    assert 'A2' in deps['A3']


def test_wrapper_early_exits_match_the_milp():
    subtasks = (_delivery('A', 'shelf_n', 'box_n', 'station')
                + _delivery('B', 'shelf_s', 'box_s', 'station', ['A4']))
    out = solve_xd_st_sr_ia_auction(subtasks, {'r1': _robot()}, _flat_world())
    assert out.status == 'infeasible' and 'reclassified' in out.reason
    heavy = _delivery('A', 'shelf_s', 'heavy', 'station')
    out = solve_xd_st_sr_ia_auction(heavy, {'r1': _robot(), 'r2': _robot()}, _flat_world())
    assert out.status == 'infeasible' and 'payload' in out.reason


def test_wrapper_reports_interference_like_the_milp():
    w = WorldModel()
    w.positions.update({'belt': (-4.0, 11.0), 'ped_1': (0.0, 0.0), 'b1': (0.0, 0.0),
                        'ped_2': (1.0, 0.0), 'b2': (1.0, 0.0)})
    w.zone_members.update({'belt': 'conveyor_station'})
    w.weights.update({'b1': 0.1, 'b2': 0.1})
    w.set_robot_position('r1', (0.0, -1.0))
    w.set_robot_position('r2', (1.0, -1.0))
    subtasks = _delivery('A', 'ped_1', 'b1', 'belt') + _delivery('B', 'ped_2', 'b2', 'belt')
    cfg = CostModelConfig(shared_resources={'interference_zones': [
        {'name': 'station', 'visits_zone': 'conveyor_station', 'delay_s': [0, 15]}]})
    out = solve_xd_st_sr_ia_auction(subtasks, {'r1': _robot(), 'r2': _robot()}, w, cfg)
    assert out.status == 'ok', out.reason
    assert out.extras['interference'] == [
        {'name': 'station', 'jobs_in_zone': 2, 'delay_per_job_s': 15.0}]


# --------------------------------------------------------------------------- routing
def test_registry_selects_the_xd_ia_method():
    assert build_registry('milp')['XD[ST-SR-IA]'] is solve_xd_st_sr_ia
    assert build_registry('auction')['XD[ST-SR-IA]'] is solve_xd_st_sr_ia_auction
    assert build_registry('auction')['ND[ST-SR-IA]'] is build_registry('milp')['ND[ST-SR-IA]']
    with pytest.raises(ValueError):
        build_registry('genetic')
