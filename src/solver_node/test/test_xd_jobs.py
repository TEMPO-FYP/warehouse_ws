"""Unit tests for the XD[ST-SR-IA] job splitter."""

import pytest
from solver_node.xd_jobs import JobSplitError, split_jobs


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


def test_object_picked_twice_is_rejected():
    subtasks = _delivery('A', 's1', 'box', 'x') + _delivery('B', 'x', 'box', 'y', ['A4'])
    with pytest.raises(JobSplitError, match='picked more than once'):
        split_jobs(subtasks)


def test_place_without_pick_is_rejected():
    subtasks = [
        _st('A1', 'navigate_to', location='x'),
        _st('A2', 'place', ['A1'], object='ghost', location='x'),
    ]
    with pytest.raises(JobSplitError, match='never picked'):
        split_jobs(subtasks)


def test_place_not_after_its_pick_is_rejected():
    subtasks = [
        _st('A1', 'pick', object='box'),
        _st('A2', 'place', object='box', location='x'),
    ]
    with pytest.raises(JobSplitError, match='does not depend on its pick'):
        split_jobs(subtasks)


def test_cycle_is_rejected():
    subtasks = [
        _st('A1', 'navigate_to', ['A2'], location='x'),
        _st('A2', 'navigate_to', ['A1'], location='y'),
    ]
    with pytest.raises(JobSplitError, match='cycle'):
        split_jobs(subtasks)
