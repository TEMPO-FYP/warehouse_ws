"""Tests for the optional temporal_constraints field of Stage 1 plans."""

from llm_planner.dag_builder import build_dag, validate_temporal_constraints


def _plan(**extra_by_id):
    subtasks = [
        {'id': 'T1', 'dependencies': []},
        {'id': 'T2', 'dependencies': ['T1']},
        {'id': 'T3', 'dependencies': []},
        {'id': 'T4', 'dependencies': ['T3']},
    ]
    for st in subtasks:
        st.update(extra_by_id.get(st['id'], {}))
    return {'subtasks': subtasks}


def _errors(plan):
    return validate_temporal_constraints(plan, build_dag(plan))


def test_no_constraints_is_valid():
    assert _errors(_plan()) == []


def test_same_time_between_independent_chains_is_valid():
    plan = _plan(T4={'temporal_constraints': [{'type': 'same_time', 'with': 'T2'}]})
    assert _errors(plan) == []


def test_same_time_between_dependent_steps_is_rejected():
    plan = _plan(T2={'temporal_constraints': [{'type': 'same_time', 'with': 'T1'}]})
    assert any('depends on the other' in e for e in _errors(plan))


def test_within_needs_the_dependency_and_a_gap():
    ok = _plan(T4={'dependencies': ['T3', 'T2'],
                   'temporal_constraints': [{'type': 'within', 'after': 'T2', 'max_gap_s': 30}]})
    assert _errors(ok) == []
    no_dep = _plan(T4={'temporal_constraints': [{'type': 'within', 'after': 'T2',
                                                 'max_gap_s': 30}]})
    assert any('must also be in its dependencies' in e for e in _errors(no_dep))
    bad_gap = _plan(T4={'dependencies': ['T3', 'T2'],
                        'temporal_constraints': [{'type': 'within', 'after': 'T2',
                                                  'max_gap_s': -1}]})
    assert any('max_gap_s' in e for e in _errors(bad_gap))


def test_unknown_type_and_dangling_reference_are_rejected():
    plan = _plan(T4={'temporal_constraints': [{'type': 'before', 'with': 'T2'},
                                              {'type': 'same_time', 'with': 'T9'}]})
    errors = _errors(plan)
    assert any('type must be one of' in e for e in errors)
    assert any("'T9'" in e for e in errors)


def test_non_string_reference_is_an_error_not_a_crash():
    """A list or object instead of a subtask id must give feedback, not a TypeError."""
    plan = _plan(T4={'temporal_constraints': [{'type': 'same_time', 'with': ['T2']},
                                              {'type': 'same_time', 'with': {'id': 'T2'}}]})
    errors = _errors(plan)
    assert len(errors) == 2
    assert all('not another subtask in this plan' in e for e in errors)
