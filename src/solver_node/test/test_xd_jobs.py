"""Unit tests for the fact-based XD[ST-SR-IA] job splitter."""

import json
import os

import pytest
from solver_node.lsap_solver import extract_task_chains
from solver_node.skill_facts import parse_skill_table
from solver_node.world_model import WorldModel
from solver_node.xd_jobs import JobSplitError, split_jobs

KB_DIR = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', '..', 'llm_planner', 'knowledge_base'))


def _st(tid, skill, deps=(), **args):
    return {'id': tid, 'required_skills': [skill], 'args': args, 'dependencies': list(deps)}


def _delivery(prefix, shelf, obj, dest, place_deps=()):
    return [
        _st(f'{prefix}1', 'navigate_to', location=shelf),
        _st(f'{prefix}2', 'pick', [f'{prefix}1'], object=obj),
        _st(f'{prefix}3', 'navigate_to', [f'{prefix}2'], location=dest),
        _st(f'{prefix}4', 'place', [f'{prefix}3', *place_deps], object=obj, location=dest),
    ]


def test_exemplar_004_splits_at_the_cross_arrow():
    # tax_example_004: blue may only be placed after red (T8 depends on T7 and T4).
    subtasks = [
        _st('T1', 'navigate_to', location='shelf_A'),
        _st('T2', 'pick', ['T1'], object='red_box'),
        _st('T3', 'navigate_to', ['T2'], location='origin'),
        _st('T4', 'place', ['T3'], object='red_box', location='origin'),
        _st('T5', 'navigate_to', location='shelf_B'),
        _st('T6', 'pick', ['T5'], object='blue_box'),
        _st('T7', 'navigate_to', ['T6'], location='origin'),
        _st('T8', 'place', ['T7', 'T4'], object='blue_box', location='origin'),
    ]
    split = split_jobs(subtasks)
    assert [j.subtask_ids for j in split.jobs] == [
        ['T1', 'T2', 'T3', 'T4'],
        ['T5', 'T6', 'T7', 'T8'],
    ]
    assert [j.objects for j in split.jobs] == [['red_box'], ['blue_box']]
    assert split.cross_edges == [('T4', 'T8')]


def test_single_chain_is_one_job_without_cross_edges():
    split = split_jobs(_delivery('A', 'shelf', 'box', 'station'))
    assert len(split.jobs) == 1
    assert split.cross_edges == []


def test_independent_chains_have_no_cross_edges():
    split = split_jobs(_delivery('A', 's1', 'a', 'x') + _delivery('B', 's2', 'b', 'x'))
    assert len(split.jobs) == 2
    assert split.cross_edges == []


def test_trailing_navigation_joins_the_preceding_job():
    subtasks = _delivery('A', 'shelf', 'box', 'station') + [
        _st('A5', 'navigate_to', ['A4'], location='home'),
        _st('A6', 'navigate_to', ['A5'], location='dock'),
    ]
    split = split_jobs(subtasks)
    assert [j.subtask_ids for j in split.jobs] == [['A1', 'A2', 'A3', 'A4', 'A5', 'A6']]


def test_navigation_after_several_legs_rides_with_the_latest():
    """'Go to the dock after both placements' is not a robot slot of its own."""
    subtasks = (_delivery('A', 'shelf_a', 'box_a', 'station')
                + _delivery('B', 'shelf_b', 'box_b', 'station')
                + [_st('D1', 'navigate_to', ['A4', 'B4'], location='dock')])
    split = split_jobs(subtasks)
    assert [j.subtask_ids for j in split.jobs] == [['A1', 'A2', 'A3', 'A4'],
                                                   ['B1', 'B2', 'B3', 'B4', 'D1']]
    assert split.cross_edges == [('A4', 'D1')]


def test_navigation_before_several_legs_joins_the_first():
    subtasks = [_st('S1', 'navigate_to', location='staging')] + [
        dict(st, dependencies=st['dependencies'] or ['S1'])
        for st in (_delivery('A', 'shelf_a', 'box_a', 'station')
                   + _delivery('B', 'shelf_b', 'box_b', 'station'))]
    split = split_jobs(subtasks)
    assert len(split.jobs) == 2
    assert split.job_of['S1'] == split.job_of['A1']


def test_isolated_navigation_is_its_own_job():
    subtasks = _delivery('A', 'shelf', 'box', 'station') + [
        _st('N1', 'navigate_to', location='inspection_point'),
    ]
    split = split_jobs(subtasks)
    assert [j.subtask_ids for j in split.jobs] == [['A1', 'A2', 'A3', 'A4'], ['N1']]


def test_navigation_feeding_a_cross_dependency_stays_with_its_own_carry():
    # B starts only after A's box is placed: B1 depends on A4 -> one cross edge.
    subtasks = _delivery('A', 's1', 'a', 'x') + _delivery('B', 's2', 'b', 'y')
    subtasks[4]['dependencies'] = ['A4']
    split = split_jobs(subtasks)
    assert [j.subtask_ids for j in split.jobs] == [['A1', 'A2', 'A3', 'A4'],
                                                   ['B1', 'B2', 'B3', 'B4']]
    assert split.cross_edges == [('A4', 'B1')]


def test_job_order_follows_a_global_topological_order():
    split = split_jobs(_delivery('A', 's1', 'a', 'x') + _delivery('B', 's2', 'b', 'x', ['A4']))
    rank = {tid: k for k, tid in enumerate(split.order)}
    for job in split.jobs:
        ranks = [rank[t] for t in job.subtask_ids]
        assert ranks == sorted(ranks)
    for p, q in split.cross_edges:
        assert rank[p] < rank[q]


def test_handoff_splits_at_the_world_state_place():
    # Mobile robot puts the block on the belt; another robot (the arm) picks it up there.
    subtasks = _delivery('A', 'pedestal_3', 'block', 'conveyor_belt') + [
        _st('A5', 'pick', ['A4'], object='block'),
        _st('A6', 'place', ['A5'], object='block', location='tray'),
    ]
    split = split_jobs(subtasks)
    assert [j.subtask_ids for j in split.jobs] == [['A1', 'A2', 'A3', 'A4'], ['A5', 'A6']]
    assert split.cross_edges == [('A4', 'A5')]
    assert [j.objects for j in split.jobs] == [['block'], ['block']]


def test_handoff_with_its_own_approach_navigation():
    subtasks = _delivery('A', 'pedestal_3', 'block', 'conveyor_belt') + [
        _st('A5', 'navigate_to', location='conveyor_belt'),
        _st('A6', 'pick', ['A5', 'A4'], object='block'),
        _st('A7', 'place', ['A6'], object='block', location='tray'),
    ]
    split = split_jobs(subtasks)
    assert [j.subtask_ids for j in split.jobs] == [['A1', 'A2', 'A3', 'A4'], ['A5', 'A6', 'A7']]
    assert split.cross_edges == [('A4', 'A6')]


def test_two_objects_in_one_trip_are_one_job():
    # plan_003: one robot collects both boxes, then places both.
    subtasks = [
        _st('T1', 'navigate_to', location='shelf_A'),
        _st('T2', 'pick', ['T1'], object='a'),
        _st('T3', 'navigate_to', ['T2'], location='shelf_B'),
        _st('T4', 'pick', ['T3'], object='b'),
        _st('T5', 'navigate_to', ['T4'], location='origin'),
        _st('T6', 'place', ['T5'], object='a', location='origin'),
        _st('T7', 'place', ['T6'], object='b', location='origin'),
    ]
    split = split_jobs(subtasks)
    assert len(split.jobs) == 1
    assert split.jobs[0].objects == ['a', 'b']


def test_shared_navigation_means_one_trip():
    subtasks = [
        _st('T1', 'navigate_to', location='shelf'),
        _st('T2', 'pick', ['T1'], object='a'),
        _st('T3', 'pick', ['T1'], object='b'),
        _st('T4', 'navigate_to', ['T2', 'T3'], location='origin'),
        _st('T5', 'place', ['T4'], object='a', location='origin'),
        _st('T6', 'place', ['T4'], object='b', location='origin'),
    ]
    assert len(split_jobs(subtasks).jobs) == 1


def test_far_navigation_does_not_bind_a_pick_elsewhere():
    world = WorldModel()
    world.positions.update({'shelf': (0.0, 0.0), 'box': (0.0, 0.0), 'far': (30.0, 0.0)})
    subtasks = [
        _st('T1', 'navigate_to', location='far'),
        _st('T2', 'navigate_to', ['T1'], location='shelf'),
        _st('T3', 'pick', ['T2'], object='box'),
    ]
    split = split_jobs(subtasks, world=world)
    # T2 brings the robot to the box; T1 (far away) is attached only by the fallback rule.
    assert split.job_of['T2'] == split.job_of['T3']


def test_new_skill_needs_only_facts():
    skills = parse_skill_table({'skills': [
        {'skill_id': 'navigate_to', 'inputs': ['location'], 'facts': {
            'adds': [{'name': 'at', 'args': ['location'], 'scope': 'robot'}],
            'removes': [{'name': 'at', 'args': ['*'], 'scope': 'robot'}]}},
        {'skill_id': 'open_door', 'inputs': ['door'], 'facts': {
            'requires': [{'name': 'at', 'args': ['door'], 'scope': 'robot'}],
            'adds': [{'name': 'door_open', 'args': ['door'], 'scope': 'world'}]}},
    ]})
    subtasks = [
        _st('D1', 'navigate_to', location='door_1'),
        _st('D2', 'open_door', ['D1'], door='door_1'),
        _st('D3', 'navigate_to', ['D2'], location='room_b'),
    ]
    split = split_jobs(subtasks, skills=skills)
    assert split.job_of['D1'] == split.job_of['D2']        # robot state: same robot
    assert split.job_of['D3'] == split.job_of['D2']        # lone trailing navigate (fallback)


def test_skill_without_facts_is_rejected():
    skills = parse_skill_table({'skills': [{'skill_id': 'weld', 'inputs': ['object']}]})
    with pytest.raises(JobSplitError, match='has no facts'):
        split_jobs([_st('W1', 'weld', object='frame')], skills=skills)


def test_place_without_pick_is_rejected():
    subtasks = [
        _st('A1', 'navigate_to', location='x'),
        _st('A2', 'place', ['A1'], object='ghost', location='x'),
    ]
    with pytest.raises(JobSplitError, match="carrying 'ghost'"):
        split_jobs(subtasks)


def test_place_not_after_its_pick_is_rejected():
    subtasks = [
        _st('A1', 'pick', object='box'),
        _st('A2', 'place', object='box', location='x'),
    ]
    with pytest.raises(JobSplitError, match="carrying 'box'"):
        split_jobs(subtasks)


def _kb_examples(name, key):
    path = os.path.join(KB_DIR, name)
    if not os.path.isfile(path):
        pytest.skip('knowledge base not available')
    with open(path) as f:
        examples = json.load(f)['examples']
    return {e['id']: (e.get(key) or {}).get('subtasks') or [] for e in examples}


@pytest.mark.parametrize('name,key', [('few_shot_examples.json', 'output'),
                                      ('few_shot_examples_taxonomy.json', 'input')])
def test_knowledge_base_examples_split_as_expected(name, key):
    cross_expected = {
        'plan_004': [('T4', 'T8')], 'tax_example_004': [('T4', 'T8')],
        'plan_005': [('T4', 'T12'), ('T8', 'T12')],
        'tax_example_005': [('T4', 'T12'), ('T8', 'T12')],
        'plan_007': [('T4', 'T5')], 'tax_example_007': [('T4', 'T5')],
        'plan_015': [('T4', 'T8')],
        'plan_016': [('T4', 'T6')], 'plan_017': [('T4', 'T6')],   # handoffs (option 2)
        'tax_example_008': [('T4', 'T6')], 'tax_example_009': [('T4', 'T6')],
        'tax_example_010': [('T4', 'T5')], 'tax_example_011': [('T4', 'T5')],
    }
    for ex_id, subtasks in _kb_examples(name, key).items():
        if not subtasks:
            continue
        split = split_jobs(subtasks)
        assert split.cross_edges == cross_expected.get(ex_id, []), ex_id
        if not split.cross_edges:   # no cross-object ordering: same as the ND chains
            assert [j.subtask_ids for j in split.jobs] == \
                [c.subtask_ids for c in extract_task_chains(subtasks)], ex_id
        for job in split.jobs:     # every carried object is picked and placed in one job
            assert job.objects, ex_id


def test_cycle_is_rejected():
    subtasks = [
        _st('A1', 'navigate_to', ['A2'], location='x'),
        _st('A2', 'navigate_to', ['A1'], location='y'),
    ]
    with pytest.raises(JobSplitError, match='cycle'):
        split_jobs(subtasks)
