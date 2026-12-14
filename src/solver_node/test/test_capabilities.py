"""Unit tests for capability matching (robot capability vector vs. what a job needs)."""

import json
import os

import pytest
from solver_node.capabilities import (
    load_environment_requirements,
    missing_capabilities,
    rule_applies,
    rules_of,
    skill_capabilities,
)
from solver_node.lsap_solver import (
    CostModelConfig,
    normalize_fleet,
    solve_nd_st_sr_ia,
    subtask_durations,
)
from solver_node.world_model import load_nav_layers, resolve_scene_graph_path, WorldModel
from solver_node.xd_auction import solve_xd_st_sr_ia_auction
from solver_node.xd_st_sr_ia import solve_xd_st_sr_ia

MANIP = ['navigate_to', 'pick', 'place']
RAMP_RULE = {'name': 'ramp', 'capability': 'ramp_traversal',
             'when': {'route_between_levels': ['ground', 'mezzanine']}}
RAMP_CFG = CostModelConfig(environment_requirements={'capability_requirements': [RAMP_RULE]})
CAN_RAMP = ['navigation', 'manipulation', 'ramp_traversal']
NO_RAMP = ['navigation', 'manipulation']


def _robot(caps, skills=MANIP, speed=1.0, payload=10.0):
    spec = {'skills': skills, 'specs': {'payload_capacity_kg': payload, 'speed_m_s': speed}}
    if caps is not None:
        spec['capabilities'] = caps
    return spec


def _st(tid, skill, deps=(), **args):
    return {'id': tid, 'required_skills': [skill], 'args': args, 'dependencies': list(deps)}


def _delivery(prefix, shelf, obj, dest):
    return [
        _st(f'{prefix}1', 'navigate_to', location=shelf),
        _st(f'{prefix}2', 'pick', [f'{prefix}1'], object=obj),
        _st(f'{prefix}3', 'navigate_to', [f'{prefix}2'], location=dest),
        _st(f'{prefix}4', 'place', [f'{prefix}3'], object=obj, location=dest),
    ]


def _spec(robot_id, info):
    return next(r for r in normalize_fleet({robot_id: info}))


@pytest.fixture
def layers():
    nav = load_nav_layers()
    if nav is None:
        pytest.skip('warehouse_sim navigation layers not installed')
    return nav


# --------------------------------------------------------------------------- rules
def test_route_between_levels_needs_both_levels():
    when = RAMP_RULE['when']
    assert rule_applies(when, {'ground', 'mezzanine'}, set())
    assert not rule_applies(when, {'ground'}, set())
    assert not rule_applies(when, {'mezzanine'}, set())


def test_visits_zone_and_unknown_matcher():
    assert rule_applies({'visits_zone': 'cold_room'}, set(), {'cold_room', 'south_floor'})
    assert not rule_applies({'visits_zone': 'cold_room'}, set(), {'south_floor'})
    assert not rule_applies({'carries_liquid': True}, {'ground', 'mezzanine'}, {'cold_room'})


def test_missing_capabilities_names_the_source():
    missing, why = missing_capabilities(
        NO_RAMP, ['navigate_to', 'pick'], {'ground', 'mezzanine'}, set(), [RAMP_RULE],
        {'navigate_to': ('navigation',), 'pick': ('manipulation',)})
    assert missing == ['ramp_traversal']
    assert "rule 'ramp'" in why
    missing, why = missing_capabilities(
        ['navigation'], ['pick'], set(), set(), [], {'pick': ('manipulation',)})
    assert missing == ['manipulation']
    assert "skill 'pick'" in why


def test_unknown_capabilities_are_not_checked():
    assert missing_capabilities(None, ['pick'], {'ground', 'mezzanine'}, set(), [RAMP_RULE],
                                {'pick': ('manipulation',)}) == ([], '')


def test_knowledge_base_files_load():
    rules = rules_of(load_environment_requirements())
    assert any(r['capability'] == 'ramp_traversal' for r in rules)
    caps = skill_capabilities()
    assert caps['navigate_to'] == ('navigation',)
    assert caps['pick'] == ('manipulation',)


def test_fleet_capabilities_are_read():
    assert _spec('r', _robot(NO_RAMP)).capabilities == NO_RAMP
    assert _spec('r', _robot(None)).capabilities is None


# --------------------------------------------------------------------------- subtask_durations
def _mezz_world(layers):
    w = WorldModel(layers)
    w.positions.update({'ped_m': (-24.0, 20.0), 'box_m': (-24.0, 20.0),
                        'shelf_g': (-10.0, 5.0), 'box_g': (-10.0, 5.0),
                        'station_g': (-4.0, 0.0)})
    w.heights.update({'ped_m': 5.43, 'box_m': 5.81})
    w.weights.update({'box_m': 0.1, 'box_g': 0.1})
    w.set_robot_position('ground_bot', (-8.0, 3.0), 0.13)
    w.set_robot_position('mezz_bot', (-28.0, 26.0), 5.5)
    return w


def test_route_to_mezzanine_needs_ramp_traversal(layers):
    world = _mezz_world(layers)
    job = _delivery('A', 'ped_m', 'box_m', 'station_g')
    steps = subtask_durations(job, _spec('ground_bot', _robot(NO_RAMP)), world, RAMP_CFG)
    assert not steps.feasible
    assert 'ramp_traversal' in steps.reason
    ok = subtask_durations(job, _spec('ground_bot', _robot(CAN_RAMP)), world, RAMP_CFG)
    assert ok.feasible and ok.changes_level


def test_ground_job_does_not_need_ramp_traversal(layers):
    world = _mezz_world(layers)
    job = _delivery('B', 'shelf_g', 'box_g', 'station_g')
    assert subtask_durations(job, _spec('ground_bot', _robot(NO_RAMP)), world, RAMP_CFG).feasible


def test_robot_on_mezzanine_needs_no_ramp_for_a_mezzanine_job(layers):
    world = _mezz_world(layers)
    world.positions['ped_m2'] = (-16.5, 16.0)
    world.heights['ped_m2'] = 5.43
    job = _delivery('A', 'ped_m', 'box_m', 'ped_m2')
    assert subtask_durations(job, _spec('mezz_bot', _robot(NO_RAMP)), world, RAMP_CFG).feasible
    steps = subtask_durations(job, _spec('ground_bot', _robot(NO_RAMP)), world, RAMP_CFG)
    assert not steps.feasible                      # from the ground it uses the ramp


def test_missing_capabilities_field_disables_the_check(layers):
    world = _mezz_world(layers)
    job = _delivery('A', 'ped_m', 'box_m', 'station_g')
    assert subtask_durations(job, _spec('ground_bot', _robot(None)), world, RAMP_CFG).feasible


def test_skill_capability_is_required():
    world = WorldModel()
    world.positions.update({'shelf': (1.0, 0.0), 'box': (1.0, 0.0)})
    world.set_robot_position('r', (0.0, 0.0))
    job = _delivery('A', 'shelf', 'box', 'shelf')
    steps = subtask_durations(job, _spec('r', _robot(['navigation'])), world, RAMP_CFG)
    assert not steps.feasible
    assert 'manipulation' in steps.reason


def test_stationary_arm_skipping_navigate_needs_no_navigation():
    world = WorldModel()
    world.positions.update({'belt': (0.5, 0.0), 'box': (0.5, 0.0), 'tray': (-0.5, 0.0)})
    world.set_robot_position('arm', (0.0, 0.0))
    job = [_st('N', 'navigate_to', location='belt'),
           _st('P', 'pick', ['N'], object='box'),
           _st('Q', 'place', ['P'], object='box', location='tray')]
    arm = _robot(['manipulation'], skills=['pick', 'place'], speed=0.0)
    steps = subtask_durations(job, _spec('arm', arm), world, RAMP_CFG)
    assert steps.feasible, steps.reason
    assert steps.durations[0] == 0.0


def test_visits_zone_rule():
    world = WorldModel()
    world.positions.update({'cold_shelf': (1.0, 0.0), 'box': (1.0, 0.0), 'dock': (2.0, 0.0)})
    world.zone_members.update({'cold_shelf': 'cold_room', 'box': 'cold_room'})
    world.set_robot_position('r', (0.0, 0.0))
    cfg = CostModelConfig(environment_requirements={'capability_requirements': [
        {'name': 'cold', 'capability': 'cold_rated', 'when': {'visits_zone': 'cold_room'}}]})
    job = _delivery('A', 'cold_shelf', 'box', 'dock')
    assert not subtask_durations(job, _spec('r', _robot(NO_RAMP)), world, cfg).feasible
    assert subtask_durations(job, _spec('r', _robot(NO_RAMP + ['cold_rated'])), world,
                             cfg).feasible


# --------------------------------------------------------------------------- scenario
def _registry():
    path = os.path.join(os.path.dirname(resolve_scene_graph_path() or ''), 'robot_registry.json')
    if not os.path.isfile(path):
        pytest.skip('robot_registry.json not found')
    with open(path, 'r', encoding='utf-8') as f:
        return {r['robot_type']: r for r in json.load(f)['robots']}


def _instance(reg, rtype, with_caps=True):
    r = reg[rtype]
    out = {'robot_type': rtype, 'skills': r['skill_ids'], 'specs': r['specs']}
    if with_caps:
        out['capabilities'] = r['capabilities']
    return out


@pytest.fixture
def warehouse(layers):
    path = resolve_scene_graph_path()
    if not path:
        pytest.skip('warehouse scene graph not found')
    world = WorldModel.from_scene_graph_file(path, layers)
    world.set_robot_position('husky_ur5e_1', (0.0, 16.0), 0.13)
    world.set_robot_position('husky_ur5e_flat_1', (-12.0, 2.0), 0.13)   # nearer the ramp
    return world


# Block 9 is on the mezzanine, block 3 on the ground floor; both go to the conveyor belt.
SCENARIO = (_delivery('A', 'test_pedestal_9', 'test_block_9', 'conveyor_belt')
            + _delivery('B', 'test_pedestal_3', 'test_block_3', 'conveyor_belt'))


def _scenario_fleet(with_caps):
    reg = _registry()
    return {'husky_ur5e_1': _instance(reg, 'husky_ur5e', with_caps),
            'husky_ur5e_flat_1': _instance(reg, 'husky_ur5e_flat', with_caps)}


def test_registry_flat_husky_cannot_use_the_ramp():
    reg = _registry()
    assert 'ramp_traversal' in reg['husky_ur5e']['capabilities']
    assert 'ramp_traversal' not in reg['husky_ur5e_flat']['capabilities']


def test_scenario_milp_gives_the_mezzanine_job_to_the_ramp_robot(warehouse):
    assert warehouse.level_of('test_pedestal_9') == 'mezzanine'
    # Without capabilities the MILP sends the flat Husky (nearer the ramp) upstairs.
    plain = solve_xd_st_sr_ia(SCENARIO, _scenario_fleet(False), warehouse, CostModelConfig())
    assert plain.status == 'ok', plain.reason
    assert {s['id']: s['robot'] for s in plain.subtasks}['A1'] == 'husky_ur5e_flat_1'

    out = solve_xd_st_sr_ia(SCENARIO, _scenario_fleet(True), warehouse, CostModelConfig())
    assert out.status == 'ok', out.reason
    robot = {s['id']: s['robot'] for s in out.subtasks}
    assert robot['A1'] == robot['A4'] == 'husky_ur5e_1'
    assert robot['B1'] == robot['B4'] == 'husky_ur5e_flat_1'
    flat = out.robots.index('husky_ur5e_flat_1')
    assert out.cost_matrix[0][flat] is None             # (pedestal 9 job, flat) forbidden


@pytest.mark.parametrize('solver', [solve_xd_st_sr_ia_auction, solve_nd_st_sr_ia])
def test_scenario_other_solvers_respect_capabilities(warehouse, solver):
    out = solver(SCENARIO, _scenario_fleet(True), warehouse, CostModelConfig())
    assert out.status == 'ok', out.reason
    robot = {s['id']: s['robot'] for s in out.subtasks}
    assert robot['A1'] == 'husky_ur5e_1'
    assert robot['B1'] == 'husky_ur5e_flat_1'


def test_scenario_infeasible_without_a_ramp_robot(warehouse):
    reg = _registry()
    fleet = {'husky_ur5e_flat_1': _instance(reg, 'husky_ur5e_flat'),
             'husky_ur5e_1': _instance(reg, 'husky_ur5e_flat')}
    out = solve_xd_st_sr_ia(SCENARIO, fleet, warehouse, CostModelConfig())
    assert out.status == 'infeasible'
    assert 'ramp_traversal' in out.reason
