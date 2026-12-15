"""Tests for the XD[ST-SR-IA] solver with turn-taking shared resources."""

import itertools
import math
import random

import pytest
from solver_node.lsap_solver import CostModelConfig
from solver_node.solver_node import build_registry, XD_IA_METHODS
from solver_node.world_model import load_nav_layers, WorldModel
from solver_node.xd_jobs import Job
from solver_node.xd_st_sr_ia import (
    evaluate_schedule,
    solve_xd_core,
    solve_xd_st_sr_ia,
    TimingConstraint,
)
from solver_node.xd_turns import solve_turns_core, solve_xd_st_sr_ia_turns, TurnResource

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


def _overlap(a, b):
    return a[0] < b[1] - 1e-6 and b[0] < a[1] - 1e-6


def _use_windows(sol, res):
    out = []
    for j, (spans, robots) in res.users.items():
        if sol.robot_of_job[j] in robots:
            out += [(sol.start[f], sol.finish[l]) for f, l in spans]
    return out


# --------------------------------------------------------------------------- core
def test_two_robots_take_turns_at_a_capacity_one_resource():
    jobs = _jobs(2, 2)                          # step 0 (10 s) uses the resource, step 1 is 5 s
    durations = [[[10, 5], [10, 5]], [[10, 5], [10, 5]]]
    res = TurnResource('door', 1, {0: ([('j0s0', 'j0s0')], (0, 1)),
                                   1: ([('j1s0', 'j1s0')], (0, 1))})
    free = solve_turns_core(jobs, 2, durations, [])
    assert free.makespan == pytest.approx(15.0)
    sol = solve_turns_core(jobs, 2, durations, [], turn_resources=[res])
    assert sol.status == 'ok' and sorted(sol.robot_of_job.values()) == [0, 1]   # still IA
    assert sol.makespan == pytest.approx(25.0)                                  # one waits 10 s
    a, b = _use_windows(sol, res)
    assert not _overlap(a, b)


def test_capacity_two_lets_two_robots_in_at_once():
    jobs = _jobs(3, 2)
    durations = [[[10, 5]] * 3 for _ in range(3)]
    res = TurnResource('elevator', 2, {j: ([(f'j{j}s0', f'j{j}s0')], (0, 1, 2)) for j in range(3)})
    sol = solve_turns_core(jobs, 3, durations, [], turn_resources=[res])
    assert sol.status == 'ok'
    assert sol.makespan == pytest.approx(25.0)
    windows = _use_windows(sol, res)
    assert max(sum(_overlap(w, v) for v in windows if v is not w) for w in windows) <= 1


def test_a_robot_that_does_not_use_the_resource_does_not_wait():
    jobs = _jobs(2, 2)
    durations = [[[10, 5], [12, 5]], [[10, 5], [12, 5]]]
    # robot 1's route never uses the resource (e.g. it is already upstairs)
    res = TurnResource('ramp', 1, {0: ([('j0s0', 'j0s0')], (0,)), 1: ([('j1s0', 'j1s0')], (0,))})
    sol = solve_turns_core(jobs, 2, durations, [], turn_resources=[res])
    assert sol.makespan == pytest.approx(17.0)


def _brute_force_turns(jobs, n_robots, durations, cross, users):
    """Capacity 1, one use per job: try every assignment and every order of the uses."""
    best = None
    for robots in itertools.permutations(range(n_robots), len(jobs)):
        assign = {j.index: r for j, r in zip(jobs, robots)}
        using = [j for j in users if assign[j] in users[j][1]]
        for perm in itertools.permutations(using):
            extra = [TimingConstraint(users[a][0][0][1], users[b][0][0][0])
                     for a, b in zip(perm, perm[1:])]
            sol = evaluate_schedule(jobs, durations, list(cross) + extra, robot_of_job=assign)
            if sol.status == 'ok':
                best = sol.makespan if best is None else min(best, sol.makespan)
    return best


@pytest.mark.parametrize('seed', range(12))
def test_matches_brute_force_on_small_instances(seed):
    rng = random.Random(seed)
    n_jobs, n_robots = rng.choice([(2, 2), (3, 3), (3, 4)])
    jobs = _jobs(n_jobs, 3)
    durations = [[[float(rng.randint(1, 20)) for _ in range(3)] for _ in range(n_robots)]
                 for _ in range(n_jobs)]
    cross = [('j0s2', 'j1s0')] if rng.random() < 0.5 else []
    users = {}
    for j in range(n_jobs):
        k = rng.randint(0, 2)
        robots = tuple(i for i in range(n_robots) if rng.random() < 0.8) or (0,)
        users[j] = ([(f'j{j}s{k}', f'j{j}s{k}')], robots)
    res = TurnResource('r', 1, users)
    sol = solve_turns_core(jobs, n_robots, durations, cross, turn_resources=[res])
    assert sol.status == 'ok'
    assert sol.makespan == pytest.approx(_brute_force_turns(jobs, n_robots, durations, cross,
                                                            users))


@pytest.mark.parametrize('seed', range(8))
def test_without_resources_it_equals_the_existing_milp(seed):
    rng = random.Random(100 + seed)
    jobs = _jobs(3, 3)
    durations = [[[float(rng.randint(1, 30)) for _ in range(3)] for _ in range(4)]
                 for _ in range(3)]
    cross = [('j0s1', 'j2s2'), ('j1s2', 'j2s0')]
    old = solve_xd_core(jobs, 4, durations, cross)
    new = solve_turns_core(jobs, 4, durations, cross)
    assert new.makespan == pytest.approx(old.makespan)
    assert new.sum_finish == pytest.approx(old.sum_finish)


# --------------------------------------------------------------------------- ramp, end to end
def _ramp_world(layers, b1z1_on_mezzanine):
    w = WorldModel(layers)
    w.positions.update({
        'ped_a': (-24.0, 20.0), 'ped_b': (-16.5, 16.0),
        'box_m': (-24.0, 20.0),
        'shelf_g': (-10.0, 5.0), 'box_g': (-10.0, 5.0),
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


def test_two_ramp_jobs_take_turns_instead_of_being_infeasible(layers):
    subtasks = (_delivery('A', 'shelf_g', 'box_g', 'ped_a')
                + _delivery('B', 'shelf_g2', 'box_g2', 'ped_b'))
    world = _ramp_world(layers, b1z1_on_mezzanine=False)
    assert solve_xd_st_sr_ia(subtasks, RAMP_FLEET, world, _ramp_cfg(1)).status == 'infeasible'
    out = solve_xd_st_sr_ia_turns(subtasks, RAMP_FLEET, world, _ramp_cfg(1))
    assert out.status == 'ok', out.reason
    robots = {st['id']: st['robot'] for st in out.subtasks}
    assert robots['A1'] != robots['B1']                       # each job its own robot (IA)
    (turns,) = out.extras['resource_turns']
    first, second = turns['uses_in_order']
    assert second['start_s'] >= first['finish_s'] - 1e-6     # one robot at a time
    waiter = second['from_step']
    deps = {st['id']: st['dependencies'] for st in out.subtasks}
    assert first['to_step'] in deps[waiter]                   # the dispatcher enforces the turn
    free = solve_xd_st_sr_ia_turns(subtasks, RAMP_FLEET, world, _ramp_cfg(2))
    assert free.extras['resource_turns'] == []                # 2 jobs <= capacity 2
    assert free.extras['makespan_s'] <= out.extras['makespan_s'] + 1e-6


def test_turns_never_worse_than_the_count_model(layers):
    subtasks = (_delivery('A', 'ped_a', 'box_m', 'ped_b')
                + _delivery('B', 'shelf_g', 'box_g', 'station_g', ['A4']))
    world = _ramp_world(layers, b1z1_on_mezzanine=True)
    old = solve_xd_st_sr_ia(subtasks, RAMP_FLEET, world, _ramp_cfg(1))
    new = solve_xd_st_sr_ia_turns(subtasks, RAMP_FLEET, world, _ramp_cfg(1))
    assert old.status == 'ok' and new.status == 'ok', new.reason
    assert new.extras['makespan_s'] <= old.extras['makespan_s'] + 1e-6
    assert math.isfinite(new.extras['makespan_s'])


# --------------------------------------------------------------------------- routing
def test_turns_is_the_default_xd_ia_method():
    assert XD_IA_METHODS['milp_turns'] is solve_xd_st_sr_ia_turns
    assert build_registry()['XD[ST-SR-IA]'] is solve_xd_st_sr_ia_turns
    assert build_registry('milp')['XD[ST-SR-IA]'] is solve_xd_st_sr_ia
