"""Tests for the allocation log: robot capabilities and reasons of forbidden pairs."""

from solver_node.allocation_report import fleet_capability_lines, forbidden_pair_lines
from solver_node.lsap_solver import CostModelConfig, solve_nd_st_sr_ia
from solver_node.world_model import WorldModel
from solver_node.xd_auction import solve_xd_st_sr_ia_auction
from solver_node.xd_st_sr_ia import solve_xd_st_sr_ia

ZONE_RULE = {'capability_requirements': [
    {'name': 'cold', 'capability': 'cold_rated', 'when': {'visits_zone': 'cold_room'}}]}
CFG = CostModelConfig(environment_requirements=ZONE_RULE)


def _robot(caps, rtype='husky'):
    return {'robot_type': rtype, 'skills': ['navigate_to', 'pick', 'place'],
            'specs': {'payload_capacity_kg': 5.0, 'speed_m_s': 1.0}, 'capabilities': caps}


FLEET = {'warm_1': _robot(['navigation', 'manipulation'], 'warm'),
         'cold_1': _robot(['navigation', 'manipulation', 'cold_rated'], 'cold')}


def _st(tid, skill, deps=(), **args):
    return {'id': tid, 'required_skills': [skill], 'args': args, 'dependencies': list(deps)}


def _delivery(prefix, shelf, obj, dest):
    return [_st(f'{prefix}1', 'navigate_to', location=shelf),
            _st(f'{prefix}2', 'pick', [f'{prefix}1'], object=obj),
            _st(f'{prefix}3', 'navigate_to', [f'{prefix}2'], location=dest),
            _st(f'{prefix}4', 'place', [f'{prefix}3'], object=obj, location=dest)]


def _world():
    w = WorldModel()
    w.positions.update({'cold_shelf': (5.0, 0.0), 'box_c': (5.0, 0.0),
                        'shelf': (-5.0, 0.0), 'box_w': (-5.0, 0.0), 'dock': (0.0, 4.0)})
    w.weights.update({'box_c': 0.1, 'box_w': 0.1})
    w.zone_members.update({'cold_shelf': 'cold_room', 'box_c': 'cold_room'})
    w.set_robot_position('warm_1', (4.0, 0.0))     # nearer to the cold shelf
    w.set_robot_position('cold_1', (-4.0, 0.0))
    return w


SUBTASKS = _delivery('A', 'cold_shelf', 'box_c', 'dock') + _delivery('B', 'shelf', 'box_w', 'dock')


def test_capability_lines_name_missing_rule_capabilities():
    lines = fleet_capability_lines(FLEET, ZONE_RULE)
    assert 'warm_1 (warm): navigation, manipulation (no cold_rated)' in lines
    assert 'cold_1 (cold): navigation, manipulation, cold_rated' in lines
    assert fleet_capability_lines({'r': {'skills': ['pick']}}, ZONE_RULE) == [
        'r: capabilities not given (no check)']


def test_forbidden_pairs_are_explained_for_every_solver():
    for solver in (solve_xd_st_sr_ia, solve_xd_st_sr_ia_auction, solve_nd_st_sr_ia):
        world = _world()
        out = solver(SUBTASKS, FLEET, world, CFG)
        assert out.status == 'ok', (solver.__name__, out.reason)
        lines = forbidden_pair_lines(out, SUBTASKS, FLEET, world, CFG)
        assert len(lines) == 1, (solver.__name__, lines)
        assert ' x warm_1: ' in lines[0]
        assert "lacks capability ['cold_rated']" in lines[0]


def test_no_forbidden_pairs_no_lines():
    world = _world()
    fleet = {k: dict(v, capabilities=None) for k, v in FLEET.items()}
    out = solve_xd_st_sr_ia(SUBTASKS, fleet, world, CFG)
    assert out.status == 'ok'
    assert forbidden_pair_lines(out, SUBTASKS, fleet, world, CFG) == []
