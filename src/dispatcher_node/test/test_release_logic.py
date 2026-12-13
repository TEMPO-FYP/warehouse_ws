"""Tests for the event-driven release rule of the dispatcher."""

import random

from dispatcher_node.release_logic import (
    build_dag,
    late_within,
    ready_subtasks,
    same_time_groups,
    stalled,
)
import pytest


def _task(tid, deps=(), robot='', **extra):
    return dict({'id': tid, 'dependencies': list(deps), 'robot': robot}, **extra)


def _exemplar_004():
    # Robot r1 carries box A to the belt; robot r2 picks it off the belt (T8 needs T4).
    # r3 does an unrelated delivery T5-T7.
    return [
        _task('T1', [], 'r1'), _task('T2', ['T1'], 'r1'),
        _task('T3', ['T2'], 'r1'), _task('T4', ['T3'], 'r1'),
        _task('T5', [], 'r3'), _task('T6', ['T5'], 'r3'), _task('T7', ['T6'], 'r3'),
        _task('T8', ['T4', 'T7'], 'r2'),
    ]


def _run(subtasks, rng):
    """Simulate the dispatcher with completions in random order; return release log."""
    dag = build_dag(subtasks)
    groups = same_time_groups(subtasks)
    robot = {t['id']: t['robot'] for t in subtasks}
    completed, released, in_flight = set(), set(), set()
    rounds = []
    while len(completed) < len(subtasks):
        busy = {robot[t] for t in in_flight if robot[t]}
        ready = ready_subtasks(dag, completed, released, busy, groups)
        assert not stalled(dag, completed, released, busy, ready)
        for t in ready:
            # rule 1: every dependency complete before release
            assert all(p in completed for p in dag.predecessors(t)), t
        new_robots = [robot[t] for t in ready if robot[t]]
        assert len(new_robots) == len(set(new_robots))
        assert not set(new_robots) & busy          # rule 2: one subtask per robot
        released.update(ready)
        in_flight.update(ready)
        if ready:
            rounds.append(list(ready))
        done = rng.choice(sorted(in_flight))
        in_flight.discard(done)
        completed.add(done)
    return rounds


def test_exemplar_004_releases_independent_work_at_once():
    rounds = _run(_exemplar_004(), random.Random(0))
    assert sorted(rounds[0]) == ['T1', 'T5']
    flat = [t for r in rounds for t in r]
    assert flat.index('T8') > flat.index('T4') and flat.index('T8') > flat.index('T7')


def test_successor_released_without_waiting_for_unrelated_work():
    subtasks = _exemplar_004()
    dag = build_dag(subtasks)
    # r3 finished its whole chain while r1 is still on T2: nothing else waits on a wave.
    ready = ready_subtasks(dag, {'T1', 'T5', 'T6', 'T7'}, {'T1', 'T2', 'T5', 'T6', 'T7'},
                           {'r1'})
    assert ready == []          # T8 still needs T4
    ready = ready_subtasks(dag, {'T1', 'T2'}, {'T1', 'T2', 'T5'}, {'r3'})
    assert ready == ['T3']      # released the moment T2 completes


@pytest.mark.parametrize('seed', range(40))
def test_random_dags_never_release_early(seed):
    rng = random.Random(seed)
    n = rng.randint(3, 14)
    robots = [f'r{k}' for k in range(rng.randint(1, 4))] + ['']
    subtasks = []
    for k in range(n):
        deps = [f'S{j}' for j in range(k) if rng.random() < 0.3]
        subtasks.append(_task(f'S{k}', deps, rng.choice(robots)))
    _run(subtasks, rng)


def test_same_time_pair_is_released_together():
    subtasks = [
        _task('A1', [], 'r1'), _task('A2', ['A1'], 'r1'),
        _task('B1', [], 'r2'), _task('B2', ['B1'], 'r2',
                                     temporal_constraints=[{'type': 'same_time', 'with': 'A2'}]),
    ]
    groups = same_time_groups(subtasks)
    assert groups['A2'] == groups['B2'] == frozenset({'A2', 'B2'})
    dag = build_dag(subtasks)
    # A1 done, B1 still running: A2 must wait for B2.
    assert ready_subtasks(dag, {'A1'}, {'A1', 'B1'}, {'r2'}, groups) == []
    assert ready_subtasks(dag, {'A1', 'B1'}, {'A1', 'B1'}, set(), groups) == ['A2', 'B2']
    for seed in range(10):
        for rnd in _run(subtasks, random.Random(seed)):
            assert ('A2' in rnd) == ('B2' in rnd)


def test_same_time_on_one_robot_stalls_and_is_detected():
    subtasks = [_task('A1', [], 'r1'),
                _task('A2', [], 'r1', temporal_constraints=[{'type': 'same_time', 'with': 'A1'}])]
    dag = build_dag(subtasks)
    groups = same_time_groups(subtasks)
    ready = ready_subtasks(dag, set(), set(), set(), groups)
    assert ready == []
    assert stalled(dag, set(), set(), set(), ready)


def test_within_is_reported_when_late():
    task = _task('B2', ['A2'], 'r2',
                 temporal_constraints=[{'type': 'within', 'after': 'A2', 'max_gap_s': 30}])
    assert late_within(task, {'A2': 100.0}, 125.0) == []
    msgs = late_within(task, {'A2': 100.0}, 140.0)
    assert len(msgs) == 1 and 'B2' in msgs[0] and 'limit 30.0' in msgs[0]


def test_unassigned_subtasks_are_not_robot_limited():
    subtasks = [_task('X1'), _task('X2'), _task('X3', ['X1'])]
    assert ready_subtasks(build_dag(subtasks), set(), set(), set()) == ['X1', 'X2']
