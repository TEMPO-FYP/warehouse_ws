"""Unit tests for the ND[ST-SR-IA] Hungarian LSAP allocator."""

import math

import networkx as nx
import pytest
from solver_node.lsap_solver import (
    CostModelConfig,
    extract_task_chains,
    normalize_fleet,
    solve_nd_st_sr_ia,
    subtask_durations,
)
from solver_node.world_model import (
    resolve_scene_graph_path,
    WorldModel,
)


def _fleet_entry(rtype, skills, payload, speed):
    return {
        'robot_type': rtype,
        'skills': skills,
        'specs': {'payload_capacity_kg': payload, 'speed_m_s': speed},
    }


MANIP = ['navigate_to', 'pick', 'place']
FLEET = {
    'b1z1_1': _fleet_entry('b1z1', MANIP, 10.0, 1.0),
    'b2_cargo_1': _fleet_entry('b2_cargo', ['navigate_to'], 15.0, 0.35),
    'bcr_arm_1': _fleet_entry('bcr_arm', ['pick', 'place'], 15.0, 0.0),
    'husky_a200_1': _fleet_entry('husky_a200', ['navigate_to'], 20.0, 1.0),
    'husky_ur5e_1': _fleet_entry('husky_ur5e', MANIP, 5.0, 1.0),
}


def _delivery_chain(prefix, shelf, obj, dest):
    return [
        {'id': f'{prefix}1', 'required_skills': ['navigate_to'],
         'args': {'location': shelf}, 'dependencies': []},
        {'id': f'{prefix}2', 'required_skills': ['pick'],
         'args': {'object': obj}, 'dependencies': [f'{prefix}1']},
        {'id': f'{prefix}3', 'required_skills': ['navigate_to'],
         'args': {'location': dest}, 'dependencies': [f'{prefix}2']},
        {'id': f'{prefix}4', 'required_skills': ['place'],
         'args': {'object': obj, 'location': dest}, 'dependencies': [f'{prefix}3']},
    ]


def _toy_world():
    w = WorldModel()
    w.positions.update({
        'shelf_north': (0.0, 10.0),
        'shelf_south': (0.0, -10.0),
        'station': (0.0, 0.0),
        'box_north': (0.0, 10.0),
        'box_south': (0.0, -10.0),
        'heavy_box': (0.0, -10.0),
        'arm_table': (5.0, 0.5),
        'arm_box': (5.0, 0.5),
    })
    w.weights.update({'box_north': 2.0, 'box_south': 2.0, 'heavy_box': 8.0, 'arm_box': 3.0})
    w.set_robot_position('b1z1_1', (0.0, 12.0))
    w.set_robot_position('husky_ur5e_1', (0.0, -12.0))
    w.set_robot_position('bcr_arm_1', (5.0, 0.0))
    w.set_robot_position('b2_cargo_1', (0.0, 0.0))
    w.set_robot_position('husky_a200_1', (0.0, 0.0))
    return w


def test_chain_extraction_is_ordered_and_disjoint():
    subtasks = (
        _delivery_chain('A', 'shelf_north', 'box_north', 'station')
        + _delivery_chain('B', 'shelf_south', 'box_south', 'station')
    )
    chains = extract_task_chains(subtasks)
    assert [c.subtask_ids for c in chains] == [
        ['A1', 'A2', 'A3', 'A4'],
        ['B1', 'B2', 'B3', 'B4'],
    ]


def test_assigns_nearest_capable_robot():
    # Chain A is north (near b1z1), chain B south (near husky_ur5e). Listed so that
    # a naive round-robin would cross them.
    subtasks = (
        _delivery_chain('A', 'shelf_south', 'box_south', 'station')
        + _delivery_chain('B', 'shelf_north', 'box_north', 'station')
    )
    out = solve_nd_st_sr_ia(subtasks, FLEET, _toy_world())
    assert out.status == 'ok'
    assert out.solver_method == 'hungarian_lsap'
    robots = {t['id']: t['robot'] for t in out.subtasks}
    assert {robots[f'A{i}'] for i in range(1, 5)} == {'husky_ur5e_1'}
    assert {robots[f'B{i}'] for i in range(1, 5)} == {'b1z1_1'}
    # Nav-only and stationary robots cannot do pick/place chains.
    row = out.cost_matrix[0]
    cols = out.robots
    assert row[cols.index('b2_cargo_1')] is None
    assert row[cols.index('bcr_arm_1')] is None
    assert row[cols.index('husky_a200_1')] is None


def test_payload_constraint_overrides_distance():
    # heavy_box (8 kg) is right next to husky_ur5e (5 kg payload) but must go to b1z1.
    subtasks = (
        _delivery_chain('H', 'shelf_south', 'heavy_box', 'station')
        + _delivery_chain('L', 'shelf_north', 'box_north', 'station')
    )
    out = solve_nd_st_sr_ia(subtasks, FLEET, _toy_world())
    assert out.status == 'ok'
    robots = {t['id']: t['robot'] for t in out.subtasks}
    assert robots['H2'] == 'b1z1_1'
    assert robots['L2'] == 'husky_ur5e_1'


def test_stationary_arm_gets_in_reach_manipulation_chain():
    subtasks = [
        {'id': 'P1', 'required_skills': ['pick'], 'args': {'object': 'arm_box'},
         'dependencies': []},
        {'id': 'P2', 'required_skills': ['place'],
         'args': {'object': 'arm_box', 'location': 'arm_table'}, 'dependencies': ['P1']},
    ]
    out = solve_nd_st_sr_ia(subtasks, FLEET, _toy_world())
    assert out.status == 'ok'
    assert {t['robot'] for t in out.subtasks} == {'bcr_arm_1'}


def test_stationary_arm_out_of_reach_is_forbidden():
    subtasks = [
        {'id': 'P1', 'required_skills': ['pick'], 'args': {'object': 'box_north'},
         'dependencies': []},
    ]
    fleet = {'bcr_arm_1': FLEET['bcr_arm_1']}
    out = solve_nd_st_sr_ia(subtasks, fleet, _toy_world())
    assert out.status == 'infeasible'
    assert 'reach' in out.reason


def test_navigation_only_chain_can_use_cargo_robot():
    subtasks = [
        {'id': 'N1', 'required_skills': ['navigate_to'], 'args': {'location': 'station'},
         'dependencies': []},
    ]
    fleet = {k: FLEET[k] for k in ('b2_cargo_1', 'bcr_arm_1')}
    out = solve_nd_st_sr_ia(subtasks, fleet, _toy_world())
    assert out.status == 'ok'
    assert out.subtasks[0]['robot'] == 'b2_cargo_1'


def test_more_chains_than_robots_is_rejected():
    subtasks = (
        _delivery_chain('A', 'shelf_south', 'box_south', 'station')
        + _delivery_chain('B', 'shelf_north', 'box_north', 'station')
    )
    fleet = {'b1z1_1': FLEET['b1z1_1']}
    out = solve_nd_st_sr_ia(subtasks, fleet, _toy_world())
    assert out.status == 'infeasible'
    assert 'reclassified' in out.reason
    assert out.subtasks == []


def test_no_feasible_matching_is_rejected():
    # Two manipulation chains, but only one manipulation-capable robot.
    subtasks = (
        _delivery_chain('A', 'shelf_south', 'box_south', 'station')
        + _delivery_chain('B', 'shelf_north', 'box_north', 'station')
    )
    fleet = {k: FLEET[k] for k in ('b1z1_1', 'b2_cargo_1')}
    out = solve_nd_st_sr_ia(subtasks, fleet, _toy_world())
    assert out.status == 'infeasible'
    assert 'lacks skill' in out.reason


def test_inactive_robot_excluded():
    fleet = {
        'b1z1_1': dict(FLEET['b1z1_1'], status='offline'),
        'husky_ur5e_1': FLEET['husky_ur5e_1'],
    }
    subtasks = _delivery_chain('A', 'shelf_north', 'box_north', 'station')
    out = solve_nd_st_sr_ia(subtasks, fleet, _toy_world())
    assert out.status == 'ok'
    assert {t['robot'] for t in out.subtasks} == {'husky_ur5e_1'}


def test_cost_is_completion_time():
    cfg = CostModelConfig(pick_time_s=10.0, place_time_s=20.0, navigate_overhead_s=0.0)
    subtasks = _delivery_chain('A', 'shelf_north', 'box_north', 'station')
    fleet = {'b1z1_1': FLEET['b1z1_1']}
    out = solve_nd_st_sr_ia(subtasks, fleet, _toy_world(), cfg)
    # 2 m to shelf + 10 m to station at 1 m/s, + pick 10 + place 20.
    assert out.total_cost == pytest.approx(42.0)


def test_one_subtask_per_robot_per_wave():
    subtasks = (
        _delivery_chain('A', 'shelf_south', 'box_south', 'station')
        + _delivery_chain('B', 'shelf_north', 'box_north', 'station')
    )
    out = solve_nd_st_sr_ia(subtasks, FLEET, _toy_world())
    dag = nx.DiGraph()
    task_map = {t['id']: t for t in out.subtasks}
    dag.add_nodes_from(task_map)
    for t in out.subtasks:
        for dep in t['dependencies']:
            dag.add_edge(dep, t['id'])
    for wave in nx.topological_generations(dag):
        robots = [task_map[t]['robot'] for t in wave]
        assert len(robots) == len(set(robots))


def test_input_not_mutated():
    subtasks = _delivery_chain('A', 'shelf_north', 'box_north', 'station')
    solve_nd_st_sr_ia(subtasks, FLEET, _toy_world())
    assert all('robot' not in t for t in subtasks)


def test_unknown_fleet_specs_and_positions():
    subtasks = [
        {'id': 'T1', 'required_skills': ['navigate_to'], 'args': {'location': 'x'},
         'dependencies': []},
        {'id': 'T2', 'required_skills': ['navigate_to'], 'args': {'location': 'y'},
         'dependencies': []},
    ]
    out = solve_nd_st_sr_ia(subtasks, ['r1', 'r2'])
    assert out.status == 'ok'
    assert sorted(t['robot'] for t in out.subtasks) == ['r1', 'r2']


@pytest.mark.skipif(resolve_scene_graph_path() is None, reason='scene graph not available')
def test_real_scene_graph_mission():
    world = WorldModel.from_scene_graph_file(resolve_scene_graph_path())
    world.set_robot_position('b1z1_1', (0.0, 16.0))
    world.set_robot_position('husky_ur5e_1', (0.0, -3.0))
    assert world.position_of('conveyor_belt') is not None
    assert world.weight_of('test_block_4') == 0.08

    subtasks = (
        _delivery_chain('A', 'test_pedestal_4', 'test_block_4', 'conveyor_belt')
        + _delivery_chain('B', 'test_pedestal_8', 'test_block_8', 'conveyor_belt')
    )
    out = solve_nd_st_sr_ia(subtasks, FLEET, world)
    assert out.status == 'ok'
    robots = {t['id']: t['robot'] for t in out.subtasks}
    assert robots['A2'] == 'husky_ur5e_1'   # spawns at (0, -3), near pedestal 4
    assert robots['B2'] == 'b1z1_1'         # spawns at (0, 16), near pedestal 8
    assert math.isfinite(out.total_cost)


def _mezzanine_world(layers):
    """Two pedestals on the mezzanine; one robot below it, one on it."""
    w = WorldModel(layers)
    w.positions.update({'ped_a': (-24.0, 20.0), 'ped_b': (-16.5, 16.0), 'box': (-24.0, 20.0)})
    w.heights.update({'ped_a': 5.43, 'ped_b': 5.43, 'box': 5.81})
    w.weights['box'] = 0.1
    w.set_robot_position('husky_ur5e_1', (-24.0, 18.0), 0.13)   # ground, under the mezzanine
    w.set_robot_position('b1z1_1', (-28.0, 26.0), 5.5)          # on the mezzanine
    return w


def test_cross_level_travel_goes_via_the_ramp():
    from solver_node.world_model import load_nav_layers
    layers = load_nav_layers()
    if layers is None:
        pytest.skip('warehouse_sim navigation layers not installed')
    fleet = {r: FLEET[r] for r in ('b1z1_1', 'husky_ur5e_1')}
    subtasks = _delivery_chain('M', 'ped_a', 'box', 'ped_b')

    world = _mezzanine_world(layers)
    assert world.level_of('husky_ur5e_1') == 'ground'
    assert world.level_of('b1z1_1') == 'mezzanine'
    assert world.level_of('ped_a') == 'mezzanine'
    out = solve_nd_st_sr_ia(subtasks, fleet, world)
    assert out.status == 'ok'
    assert {t['robot'] for t in out.subtasks} == {'b1z1_1'}
    husky_cost = out.cost_matrix[0][out.robots.index('husky_ur5e_1')]
    ramp = layers.ramps[0]
    min_detour = math.dist((-24.0, 18.0), ramp.foot_point) + ramp.length_m
    assert husky_cost > min_detour  # speed 1 m/s: seconds >= metres

    # Without the layers model the 2 m straight line wins (legacy behaviour).
    flat = _mezzanine_world(None)
    out_flat = solve_nd_st_sr_ia(subtasks, fleet, flat)
    assert {t['robot'] for t in out_flat.subtasks} == {'husky_ur5e_1'}


def test_payload_fallback_sets_placed_objects_down():
    """Without skill facts, a place must free the payload its pick took up."""
    world = _toy_world()
    world.weights.update({'box_north': 4.0, 'box_south': 4.0})
    chain = (_delivery_chain('A', 'shelf_north', 'box_north', 'station')
             + _delivery_chain('B', 'shelf_south', 'box_south', 'station'))
    husky = next(r for r in normalize_fleet(FLEET) if r.robot_id == 'husky_ur5e_1')
    walk = subtask_durations(chain, husky, world, CostModelConfig(), skills={})
    assert walk.feasible, walk.reason        # 4 kg at a time on a 5 kg payload
