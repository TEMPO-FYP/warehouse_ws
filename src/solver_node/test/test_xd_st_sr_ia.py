"""Unit tests for the XD[ST-SR-IA] MILP allocator (precedence + ramp side rows)."""

import itertools
import json
import math
import os
import random

import pytest
from solver_node.lsap_solver import CostModelConfig
from solver_node.world_model import load_nav_layers, WorldModel
from solver_node.xd_jobs import Job
from solver_node.xd_st_sr_ia import (
    evaluate_schedule,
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


def _jobs(n_jobs, steps_per_job):
    return [Job(j, [{'id': f'j{j}s{k}'} for k in range(steps_per_job)]) for j in range(n_jobs)]


def _order(jobs):
    """Round-robin interleaving: a valid topological order when cross edges go forward."""
    longest = max(len(j.subtasks) for j in jobs)
    return [j.subtask_ids[k] for k in range(longest) for j in jobs if k < len(j.subtasks)]


def _brute_force(jobs, n_robots, durations, cross, order, side=()):
    best = None
    for robots in itertools.permutations(range(n_robots), len(jobs)):
        if any(durations[j.index][r] is None for j, r in zip(jobs, robots)):
            continue
        assign = {j.index: r for j, r in zip(jobs, robots)}
        if any(sum(v for (jj, ii), v in sc.coeffs.items() if assign.get(jj) == ii) > sc.bound
               for sc in side):
            continue
        sol = evaluate_schedule(jobs, durations, cross, order, assign)
        if sol.status != 'ok':
            continue
        key = (round(sol.makespan, 6), round(sol.sum_finish, 6))
        best = key if best is None or key < best else best
    return best


# --------------------------------------------------------------------------- core
def test_red_blue_toy_picks_the_precedence_aware_plan():
    # Arrive-ready-to-place times: A-red 20, A-blue 2, B-red 25, B-blue 24; place 25 s.
    # Blue may only be placed after red. Hungarian would pick A->blue (27 "cost", M = 75).
    jobs = _jobs(2, 2)                          # job 0 = red, job 1 = blue
    durations = [[[20, 25], [25, 25]],
                 [[2, 25], [24, 25]]]
    cross = [('j0s1', 'j1s1')]
    sol = solve_xd_core(jobs, 2, durations, cross, _order(jobs))
    assert sol.status == 'ok'
    assert sol.robot_of_job == {0: 0, 1: 1}
    assert sol.makespan == pytest.approx(70.0)
    assert sol.start['j1s1'] == pytest.approx(45.0)     # blue waits for red to finish
    assert sol.start['j1s0'] == pytest.approx(0.0)      # ...but its earlier steps do not
    assert sol.optimal


def test_without_cross_edges_it_is_a_bottleneck_assignment():
    jobs = _jobs(2, 1)
    durations = [[[10], [30]],
                 [[50], [55]]]
    sol = solve_xd_core(jobs, 2, durations, [], _order(jobs))
    # Sum-optimal would be A->0, B->1 (65); makespan-optimal is A->1, B->0 (M = 50).
    assert sol.robot_of_job == {0: 1, 1: 0}
    assert sol.makespan == pytest.approx(50.0)


def test_tie_on_makespan_is_broken_by_total_finish_time():
    jobs = _jobs(2, 1)
    durations = [[[70], None, None],            # job 0 must go to robot 0 (bottleneck)
                 [None, [10], [60]]]            # job 1: robot 1 or 2, both under 70
    sol = solve_xd_core(jobs, 3, durations, [], _order(jobs))
    assert sol.robot_of_job == {0: 0, 1: 1}
    assert sol.sum_finish == pytest.approx(80.0)


def test_forbidden_pairs_are_never_used():
    jobs = _jobs(2, 1)
    durations = [[None, [100]],
                 [[1], [1]]]
    sol = solve_xd_core(jobs, 2, durations, [], _order(jobs))
    assert sol.robot_of_job == {0: 1, 1: 0}


def test_side_constraint_overrides_the_fastest_plan():
    jobs = _jobs(2, 1)
    durations = [[[10], [40]],
                 [[40], [10]]]
    side = [SideConstraint('no_r0_on_job0', {(0, 0): 1.0}, 0.0)]
    sol = solve_xd_core(jobs, 2, durations, [], _order(jobs), side)
    assert sol.robot_of_job == {0: 1, 1: 0}
    assert sol.makespan == pytest.approx(40.0)


def test_infeasible_side_constraints_are_reported():
    jobs = _jobs(2, 1)
    durations = [[[1], [1]], [[1], [1]]]
    side = [SideConstraint('cap', {(j, i): 1.0 for j in range(2) for i in range(2)}, 1.0)]
    sol = solve_xd_core(jobs, 2, durations, [], _order(jobs), side)
    assert sol.status == 'infeasible'


@pytest.mark.parametrize('seed', range(30))
def test_matches_brute_force_on_random_instances(seed):
    rng = random.Random(seed)
    n_robots = rng.randint(1, 4)
    n_jobs = rng.randint(1, min(3, n_robots))
    steps = rng.randint(1, 3)
    jobs = _jobs(n_jobs, steps)
    durations = [[None if rng.random() < 0.15 else
                  [float(rng.randint(1, 40)) for _ in range(steps)]
                  for _ in range(n_robots)] for _ in range(n_jobs)]
    order = _order(jobs)
    rank = {t: k for k, t in enumerate(order)}
    cross = []
    for a in range(n_jobs):
        for b in range(n_jobs):
            if a != b and rng.random() < 0.4:
                p = jobs[a].subtask_ids[rng.randrange(steps)]
                q = jobs[b].subtask_ids[rng.randrange(steps)]
                if rank[p] < rank[q]:
                    cross.append((p, q))
                    if rng.random() < 0.3:
                        cross.append(TimingConstraint(p, q, 'within', float(rng.randint(0, 20))))
                elif rng.random() < 0.3:
                    cross.append(TimingConstraint(p, q, 'same_time'))
    side = []
    if rng.random() < 0.5:
        coeffs = {(j, i): 1.0 for j in range(n_jobs) for i in range(n_robots)
                  if rng.random() < 0.5}
        side = [SideConstraint('k', coeffs, float(rng.randint(0, n_jobs)))]

    expected = _brute_force(jobs, n_robots, durations, cross, order, side)
    sol = solve_xd_core(jobs, n_robots, durations, cross, order, side)
    if expected is None:
        assert sol.status == 'infeasible'
    else:
        assert sol.status == 'ok'
        assert sol.makespan == pytest.approx(expected[0], abs=1e-4)
        assert sol.sum_finish == pytest.approx(expected[1], abs=1e-4)


# --------------------------------------------------------------------------- wrapper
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


def test_exemplar_004_style_mission_end_to_end():
    subtasks = (_delivery('A', 'shelf_n', 'box_n', 'station')
                + _delivery('B', 'shelf_s', 'box_s', 'station', ['A4']))
    fleet = {'r1': _robot(), 'r2': _robot()}
    out = solve_xd_st_sr_ia(subtasks, fleet, _flat_world())
    assert out.status == 'ok', out.reason
    robot = {st['id']: st['robot'] for st in out.subtasks}
    assert {robot[f'A{k}'] for k in range(1, 5)} == {'r1'}
    assert {robot[f'B{k}'] for k in range(1, 5)} == {'r2'}
    # r1: 2+5 nav, 30 pick, 10+5 nav, 25 place = 77; r2 waits for A4 -> 77 + 25.
    assert out.extras['makespan_s'] == pytest.approx(102.0)
    assert out.total_cost == pytest.approx(102.0)
    assert out.extras['cross_edges'] == [['A4', 'B4']]
    sched = {s['id']: s for s in out.extras['schedule']}
    assert sched['B4']['planned_start_s'] == pytest.approx(77.0)
    assert sched['B1']['planned_start_s'] == pytest.approx(0.0)
    assert out.cost_matrix_rows == ['job_0(box_n)', 'job_1(box_s)']
    assert out.solver_method == 'milp_highs_makespan'


def test_in_job_order_is_written_into_dependencies():
    # A3 does not depend on A2 here (A4 needs both), but one robot runs A1..A4 in order.
    subtasks = _delivery('A', 'shelf_n', 'box_n', 'station')
    subtasks[2]['dependencies'] = ['A1']
    subtasks[3]['dependencies'] = ['A2', 'A3']
    out = solve_xd_st_sr_ia(subtasks, {'r1': _robot()}, _flat_world())
    deps = {st['id']: st['dependencies'] for st in out.subtasks}
    assert 'A2' in deps['A3']
    assert subtasks[2]['dependencies'] == ['A1']        # input left untouched


def test_more_jobs_than_robots_requests_reclassification():
    subtasks = (_delivery('A', 'shelf_n', 'box_n', 'station')
                + _delivery('B', 'shelf_s', 'box_s', 'station', ['A4']))
    out = solve_xd_st_sr_ia(subtasks, {'r1': _robot()}, _flat_world())
    assert out.status == 'infeasible'
    assert 'reclassified' in out.reason


def test_job_without_eligible_robot_is_named():
    subtasks = _delivery('A', 'shelf_s', 'heavy', 'station')
    out = solve_xd_st_sr_ia(subtasks, {'r1': _robot(), 'r2': _robot()}, _flat_world())
    assert out.status == 'infeasible'
    assert 'job_0(heavy)' in out.reason and 'payload' in out.reason


def test_malformed_carry_is_reported():
    subtasks = [_st('A1', 'place', object='ghost', location='station')]
    out = solve_xd_st_sr_ia(subtasks, {'r1': _robot()}, _flat_world())
    assert out.status == 'infeasible'
    assert "carrying 'ghost'" in out.reason


# --------------------------------------------------------------------------- ramp (Mazzola row)
def _ramp_world(layers, b1z1_on_mezzanine):
    w = WorldModel(layers)
    w.positions.update({
        'ped_a': (-24.0, 20.0), 'ped_b': (-16.5, 16.0),          # mezzanine pedestals
        'box_m': (-24.0, 20.0),
        'shelf_g': (-10.0, 5.0), 'box_g': (-10.0, 5.0),          # ground floor
        'shelf_g2': (-6.0, 5.0), 'box_g2': (-6.0, 5.0),
        'station_g': (-4.0, 0.0),
    })
    w.heights.update({'ped_a': 5.43, 'ped_b': 5.43, 'box_m': 5.81})
    w.weights.update({'box_m': 0.1, 'box_g': 0.1, 'box_g2': 0.1})
    w.set_robot_position('husky_ur5e_1', (-8.0, 3.0), 0.13)
    if b1z1_on_mezzanine:
        w.set_robot_position('b1z1_1', (-28.0, 26.0), 5.5)
    else:
        w.set_robot_position('b1z1_1', (-6.0, 3.0), 0.13)
    return w


@pytest.fixture
def layers():
    nav = load_nav_layers()
    if nav is None:
        pytest.skip('warehouse_sim navigation layers not installed')
    return nav


def _ramp_cfg(capacity):
    return CostModelConfig(shared_resources={'resources': [
        {'name': 'ramp', 'capacity': capacity,
         'used_when': {'route_between_levels': ['ground', 'mezzanine']}}]})


RAMP_FLEET = {'b1z1_1': _robot(speed=1.0), 'husky_ur5e_1': _robot(payload=5.0, speed=1.0)}


def test_two_ramp_jobs_exceed_capacity_one(layers):
    subtasks = (_delivery('A', 'shelf_g', 'box_g', 'ped_a')
                + _delivery('B', 'shelf_g2', 'box_g2', 'ped_b', ['A4']))
    world = _ramp_world(layers, b1z1_on_mezzanine=False)
    out = solve_xd_st_sr_ia(subtasks, RAMP_FLEET, world, _ramp_cfg(1))
    assert out.status == 'infeasible'
    assert "capacity of 'ramp' (1) exceeded" in out.reason
    assert 'must be reclassified' in out.reason
    relaxed = solve_xd_st_sr_ia(subtasks, RAMP_FLEET, world, _ramp_cfg(2))
    assert relaxed.status == 'ok', relaxed.reason
    assert relaxed.extras['side_constraints'] == []      # 2 jobs <= capacity 2: row skipped


def test_robot_already_on_mezzanine_takes_the_mezzanine_job(layers):
    subtasks = (_delivery('A', 'ped_a', 'box_m', 'ped_b')
                + _delivery('B', 'shelf_g', 'box_g', 'station_g', ['A4']))
    world = _ramp_world(layers, b1z1_on_mezzanine=True)
    out = solve_xd_st_sr_ia(subtasks, RAMP_FLEET, world, _ramp_cfg(1))
    assert out.status == 'ok', out.reason
    robot = {st['id']: st['robot'] for st in out.subtasks}
    assert robot['A1'] == 'b1z1_1'
    assert robot['B1'] == 'husky_ur5e_1'
    assert out.extras['side_constraints'] == [{'name': 'ramp', 'bound': 1.0}]
    assert robot['A1'] == 'b1z1_1'                       # avoids using the ramp at all
    assert math.isfinite(out.extras['makespan_s'])


# --------------------------------------------------------------------------- facts-driven costs
def _station_world():
    w = WorldModel()
    w.positions.update({
        'pedestal_3': (0.0, 0.0), 'block': (0.0, 0.0),
        'belt': (5.0, 0.5), 'tray': (5.5, 0.2), 'far_table': (20.0, 0.0),
        'shelf_A': (0.0, 4.0), 'a': (0.0, 4.0), 'shelf_B': (0.0, 6.0), 'b': (0.0, 6.0),
        'origin': (0.0, 0.0),
    })
    w.weights.update({'block': 1.0, 'a': 3.0, 'b': 3.0})
    w.set_robot_position('mobile_1', (0.0, -2.0))
    w.set_robot_position('arm_1', (5.0, 0.0))
    return w


STATION_FLEET = {
    'mobile_1': _robot(),
    'arm_1': _robot(skills=['pick', 'place'], payload=15.0, speed=0.0),
}


def test_arm_takes_the_handoff_segment_even_with_an_approach_navigate():
    subtasks = _delivery('A', 'pedestal_3', 'block', 'belt') + [
        _st('A5', 'navigate_to', location='belt'),
        _st('A6', 'pick', ['A5', 'A4'], object='block'),
        _st('A7', 'place', ['A6'], object='block', location='tray'),
    ]
    out = solve_xd_st_sr_ia(subtasks, STATION_FLEET, _station_world())
    assert out.status == 'ok', out.reason
    robot = {st['id']: st['robot'] for st in out.subtasks}
    assert robot['A1'] == 'mobile_1'
    assert robot['A5'] == robot['A6'] == robot['A7'] == 'arm_1'
    sched = {s['id']: s for s in out.extras['schedule']}
    assert sched['A5']['planned_finish_s'] == pytest.approx(sched['A5']['planned_start_s'])
    assert sched['A6']['planned_start_s'] >= sched['A4']['planned_finish_s'] - 1e-6


def test_arm_navigate_out_of_reach_stays_forbidden():
    from solver_node.lsap_solver import normalize_fleet, subtask_durations
    arm = normalize_fleet(STATION_FLEET)[1]
    steps = subtask_durations(
        [_st('N', 'navigate_to', location='far_table'), _st('P', 'pick', ['N'], object='block')],
        arm, _station_world(), CostModelConfig())
    assert not steps.feasible
    assert 'lacks skill' in steps.reason


def test_payload_is_summed_over_objects_carried_together():
    from solver_node.lsap_solver import normalize_fleet, subtask_durations
    trip = [
        _st('T1', 'navigate_to', location='shelf_A'),
        _st('T2', 'pick', ['T1'], object='a'),
        _st('T3', 'navigate_to', ['T2'], location='shelf_B'),
        _st('T4', 'pick', ['T3'], object='b'),
        _st('T5', 'navigate_to', ['T4'], location='origin'),
        _st('T6', 'place', ['T5'], object='a', location='origin'),
        _st('T7', 'place', ['T6'], object='b', location='origin'),
    ]
    world = _station_world()
    light = normalize_fleet({'r': _robot(payload=5.0)})[0]      # 3 + 3 kg > 5 kg
    strong = normalize_fleet({'r': _robot(payload=10.0)})[0]
    weak = subtask_durations(trip, light, world, CostModelConfig())
    assert not weak.feasible and 'carried together' in weak.reason
    assert subtask_durations(trip, strong, world, CostModelConfig()).feasible
    # Sequential carries of the same boxes fit the light robot.
    seq = [
        _st('S1', 'pick', object='a'),
        _st('S2', 'place', ['S1'], object='a', location='origin'),
        _st('S3', 'pick', ['S2'], object='b'),
        _st('S4', 'place', ['S3'], object='b', location='origin'),
    ]
    assert subtask_durations(seq, light, world, CostModelConfig()).feasible


# --------------------------------------------------------------------------- timing kinds
def test_same_time_starts_both_at_the_later_arrival():
    jobs = _jobs(2, 2)
    durations = [[[20, 25], [30, 25]],
                 [[10, 25], [12, 25]]]
    timing = [TimingConstraint('j0s1', 'j1s1', 'same_time')]
    sol = solve_xd_core(jobs, 2, durations, timing)
    assert sol.status == 'ok'
    assert sol.start['j0s1'] == pytest.approx(sol.start['j1s1'])
    # A->job0 (20), B->job1 (12): both start at 20, makespan 45.
    assert sol.robot_of_job == {0: 0, 1: 1}
    assert sol.makespan == pytest.approx(45.0)


def test_time_window_changes_the_assignment():
    # job1's place must start at most 5 s after job0's place finishes.
    jobs = _jobs(2, 2)
    durations = [[[10, 10], [40, 10]],
                 [[60, 10], [12, 10]]]
    after = TimingConstraint('j0s1', 'j1s1', 'after')
    sol = solve_xd_core(jobs, 2, durations, [after])
    assert sol.robot_of_job == {0: 0, 1: 1}            # natural plan: job1 waits for job0
    window = TimingConstraint('j0s1', 'j1s1', 'within', 5.0)
    sol = solve_xd_core(jobs, 2, durations, [after, window])
    assert sol.status == 'ok'
    assert sol.start['j1s1'] <= sol.finish['j0s1'] + 5.0 + 1e-6
    # job0's place is delayed so that job1's place can follow within 5 s.
    assert sol.start['j1s1'] >= sol.finish['j0s1'] - 1e-6


def test_same_time_inside_one_job_is_rejected():
    subtasks = _delivery('A', 'shelf_n', 'box_n', 'station')
    subtasks[3]['temporal_constraints'] = [{'type': 'same_time', 'with': 'A1'}]
    out = solve_xd_st_sr_ia(subtasks, {'r1': _robot()}, _flat_world())
    assert out.status == 'infeasible'
    assert 'one job' in out.reason


def test_temporal_constraints_reach_the_output():
    subtasks = (_delivery('A', 'shelf_n', 'box_n', 'station')
                + _delivery('B', 'shelf_s', 'box_s', 'station'))
    subtasks[7]['temporal_constraints'] = [{'type': 'same_time', 'with': 'A4'}]
    out = solve_xd_st_sr_ia(subtasks, {'r1': _robot(), 'r2': _robot()}, _flat_world())
    assert out.status == 'ok', out.reason
    assert {'p': 'A4', 'q': 'B4', 'kind': 'same_time'} in out.extras['timing_constraints']
    sched = {s['id']: s for s in out.extras['schedule']}
    assert sched['A4']['planned_start_s'] == pytest.approx(sched['B4']['planned_start_s'])


# ------------------------------------------------------------- interference / conflicts
def test_interference_delay_is_convex_piecewise():
    zone = InterferenceZone('z', {}, [0, 15, 40])
    assert [zone.delay(n) for n in range(0, 6)] == [0, 0, 15, 40, 65, 90]
    for n in range(1, 6):
        assert max(a * n + b for a, b in zone.pieces()) == pytest.approx(zone.delay(n))


def test_interference_changes_assignment_and_makespan():
    # 3 one-step jobs, 3 robots. Robot 2 is slow but its route avoids the zone.
    jobs = _jobs(3, 1)
    durations = [[[10], [10], [12]] for _ in range(3)]
    zone = InterferenceZone('station', {j: (f'j{j}s0', (0, 1)) for j in range(3)}, [0, 20, 50])
    plain = solve_xd_core(jobs, 3, durations, [])
    assert plain.makespan == pytest.approx(12.0)
    sol = solve_xd_core(jobs, 3, durations, [], interference=[zone])
    # Robots 0 and 1 in the zone: 2 jobs -> +20 s each; robot 2 avoids it.
    assert sol.status == 'ok'
    assert sorted(sol.robot_of_job.values()) == [0, 1, 2]
    assert sol.makespan == pytest.approx(30.0)
    in_zone = [j for j, i in sol.robot_of_job.items() if i in (0, 1)]
    for j in in_zone:
        assert sol.finish[f'j{j}s0'] == pytest.approx(30.0)


@pytest.mark.parametrize('seed', range(15))
def test_interference_matches_brute_force(seed):
    rng = random.Random(100 + seed)
    n_robots = rng.randint(2, 4)
    n_jobs = rng.randint(2, n_robots)
    jobs = _jobs(n_jobs, 2)
    durations = [[[float(rng.randint(1, 30)) for _ in range(2)] for _ in range(n_robots)]
                 for _ in range(n_jobs)]
    members = {j: (f'j{j}s{rng.randrange(2)}',
                   tuple(i for i in range(n_robots) if rng.random() < 0.7))
               for j in range(n_jobs)}
    zone = InterferenceZone('z', members, [0, rng.randint(1, 20), rng.randint(25, 60)])
    order = _order(jobs)
    best = None
    for robots in itertools.permutations(range(n_robots), n_jobs):
        assign = {j.index: r for j, r in zip(jobs, robots)}
        ev = evaluate_schedule(jobs, durations, [], order, assign, interference=[zone])
        key = (round(ev.makespan, 6), round(ev.sum_finish, 6))
        best = key if best is None or key < best else best
    sol = solve_xd_core(jobs, n_robots, durations, [], order, interference=[zone])
    assert sol.makespan == pytest.approx(best[0], abs=1e-4)
    assert sol.sum_finish == pytest.approx(best[1], abs=1e-4)


def _zone_world():
    w = WorldModel()
    w.positions.update({
        'belt': (-4.0, 11.0), 'ped_1': (0.0, 0.0), 'b1': (0.0, 0.0),
        'ped_2': (1.0, 0.0), 'b2': (1.0, 0.0), 'ped_3': (2.0, 0.0), 'b3': (2.0, 0.0),
        'dock': (6.0, 0.0),
    })
    w.zone_members.update({'belt': 'conveyor_station'})
    w.weights.update({'b1': 0.1, 'b2': 0.1, 'b3': 0.1})
    for k, x in enumerate((0.0, 1.0, 2.0)):
        w.set_robot_position(f'r{k + 1}', (x, -1.0))
    return w


def test_wrapper_reports_interference():
    subtasks = (_delivery('A', 'ped_1', 'b1', 'belt') + _delivery('B', 'ped_2', 'b2', 'belt'))
    fleet = {'r1': _robot(), 'r2': _robot()}
    cfg = CostModelConfig(shared_resources={'interference_zones': [
        {'name': 'station', 'visits_zone': 'conveyor_station', 'delay_s': [0, 15]}]})
    out = solve_xd_st_sr_ia(subtasks, fleet, _zone_world(), cfg)
    assert out.status == 'ok', out.reason
    assert out.extras['interference'] == [
        {'name': 'station', 'jobs_in_zone': 2, 'delay_per_job_s': 15.0}]
    base = solve_xd_st_sr_ia(subtasks, fleet, _zone_world(),
                             CostModelConfig(shared_resources={}))
    assert out.extras['makespan_s'] == pytest.approx(base.extras['makespan_s'] + 15.0)


def test_conflict_changes_the_assignment():
    # Two jobs at the station; two big robots must not both work there.
    subtasks = (_delivery('A', 'ped_1', 'b1', 'belt') + _delivery('B', 'ped_2', 'b2', 'belt'))
    fleet = {'r1': dict(_robot(), robot_type='big'), 'r2': dict(_robot(), robot_type='big'),
             'r3': dict(_robot(speed=0.5), robot_type='small')}
    cfg = CostModelConfig(shared_resources={'conflicts': [
        {'name': 'two_big', 'visits_zone': 'conveyor_station', 'robot_types': ['big']}]})
    out = solve_xd_st_sr_ia(subtasks, fleet, _zone_world(), cfg)
    assert out.status == 'ok', out.reason
    used = {st['robot'] for st in out.subtasks}
    assert 'r3' in used and len(used & {'r1', 'r2'}) == 1


def test_unavoidable_conflict_requests_reclassification():
    subtasks = (_delivery('A', 'ped_1', 'b1', 'belt') + _delivery('B', 'ped_2', 'b2', 'belt'))
    fleet = {'r1': dict(_robot(), robot_type='big'), 'r2': dict(_robot(), robot_type='big')}
    cfg = CostModelConfig(shared_resources={'conflicts': [
        {'name': 'two_big', 'visits_zone': 'conveyor_station', 'robot_types': ['big']}]})
    out = solve_xd_st_sr_ia(subtasks, fleet, _zone_world(), cfg)
    assert out.status == 'infeasible'
    assert "conflict 'two_big'" in out.reason and 'reclassified' in out.reason


def test_world_zone_lookup_uses_membership_then_bounds():
    w = WorldModel()
    w.zone_bounds = {'mezz': {'x_min': -10, 'x_max': 0, 'y_min': 0, 'y_max': 10, 'z_min': 4.0},
                     'ground': {'x_min': -10, 'x_max': 10, 'y_min': -10, 'y_max': 10}}
    w.positions.update({'up': (-5.0, 5.0), 'down': (-5.0, 5.0), 'fix': (100.0, 0.0)})
    w.heights.update({'up': 5.4, 'down': 0.1})
    w.zone_members['fix'] = 'ground'
    assert w.zone_of('up') == 'mezz'
    assert w.zone_of('down') == 'ground'
    assert w.zone_of('fix') == 'ground'
    assert w.zone_of('nowhere') is None


def test_handoff_exemplar_lets_second_robot_approach_early():
    # plan_016 shape: the second leg's trip to the table has no dependencies;
    # only its pick waits for the first place.
    path = os.path.join(os.path.dirname(__file__), '..', '..', 'llm_planner',
                        'knowledge_base', 'few_shot_examples.json')
    if not os.path.isfile(path):
        pytest.skip('knowledge base not available')
    with open(path) as f:
        plan = next(e for e in json.load(f)['examples'] if e['id'] == 'plan_016')
    subtasks = plan['output']['subtasks']
    out = solve_xd_st_sr_ia(subtasks, {'r1': _robot(), 'r2': _robot()}, WorldModel())
    assert out.status == 'ok', out.reason
    assert len({st['robot'] for st in out.subtasks}) == 2
    sched = {s['id']: s for s in out.extras['schedule']}
    assert sched['T5']['planned_start_s'] == pytest.approx(0.0)
    assert sched['T6']['planned_start_s'] >= sched['T4']['planned_finish_s'] - 1e-6


def test_zone_lookup_follows_an_object_moved_by_an_earlier_step():
    """A pick of an object handed over on the belt is a step in the belt's zone."""
    from solver_node.xd_builders import job_zone_steps
    world = _zone_world()                     # b1 starts on ped_1, outside the zone
    pick = {'id': 'P', 'required_skills': ['pick'], 'args': {'object': 'b1'},
            'dependencies': []}
    job = Job(index=0, subtasks=[pick])
    assert job_zone_steps(job, world, 'conveyor_station') == []
    moved = {'P': {'b1': 'belt'}}             # an earlier place put b1 on the belt
    assert job_zone_steps(job, world, 'conveyor_station', moved) == ['P']
