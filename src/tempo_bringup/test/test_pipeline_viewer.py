"""Tests for scripts/pipeline_viewer.py (state, layout, replay and drawing; no ROS)."""

import importlib.util
import json
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
_spec = importlib.util.spec_from_file_location(
    'pipeline_viewer', os.path.join(HERE, '..', 'scripts', 'pipeline_viewer.py'))
pv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pv)


def load(name):
    with open(os.path.join(DATA, name), 'r', encoding='utf-8') as f:
        return json.load(f)


@pytest.fixture(params=['nd', 'xd'])
def mission(request):
    return load(f'{request.param}_plan.json'), load(f'{request.param}_assigned.json')


def test_plan_sets_pending_and_resets_on_new_plan(mission):
    plan, assigned = mission
    state = pv.PipelineState()
    assert state.on_plan(plan)
    assert set(state.status.values()) == {pv.PENDING}
    assert state.on_assigned(assigned)
    state.on_subtask({'plan_id': state.plan_id, 'task_id': 'T1'}, now=0.0)
    other = json.loads(json.dumps(plan))
    other['plan']['plan_id'] = 'another'
    assert state.on_plan(other)
    assert state.plan_id == 'another' and state.assigned is None
    assert state.exec_started is None and set(state.status.values()) == {pv.PENDING}


def test_non_ok_plan_is_ignored(mission):
    plan, _ = mission
    state = pv.PipelineState()
    assert not state.on_plan(dict(plan, status='clarification_needed'))
    assert state.plan is None


def test_assigned_for_other_plan_is_ignored(mission):
    plan, assigned = mission
    state = pv.PipelineState()
    state.on_plan(plan)
    assert not state.on_assigned(dict(assigned, plan_id='x', id='x'))
    assert state.assigned is None


def test_status_follows_dispatcher_rules(mission):
    plan, assigned = mission
    state = pv.PipelineState()
    state.on_plan(plan)
    state.on_assigned(assigned)
    pid = state.plan_id
    assert state.on_subtask({'plan_id': pid, 'task_id': 'T1'}, now=1.0)
    assert state.status['T1'] == pv.RUNNING
    assert state.on_feedback({'plan_id': pid, 'task_id': 'T1', 'status': 'in_progress',
                              'stage': 'navigating'}, now=2.0)
    assert state.status['T1'] == pv.RUNNING
    state.on_feedback({'plan_id': pid, 'task_id': 'T1', 'status': 'success',
                       'stage': 'complete'}, now=3.0)
    assert state.status['T1'] == pv.DONE
    assert not state.on_feedback({'plan_id': 'other', 'task_id': 'T2', 'status': 'failed'})
    assert not state.on_feedback({'plan_id': pid, 'task_id': 'T99', 'status': 'failed'})
    state.on_feedback({'plan_id': pid, 'task_id': 'T2', 'status': 'rejected',
                       'stage': 'unsupported_skill'}, now=4.0)
    assert state.status['T2'] == pv.FAILED
    assert state.phase()[0] == 'FAILED at T2'


def test_phase_sequence(mission):
    plan, assigned = mission
    events = pv.replay_events(plan, assigned)
    assert pv.state_at(events, 'plan').phase()[0].startswith('Plan classified')
    assert pv.state_at(events, 'assigned').phase()[0].startswith('Allocated')
    assert pv.state_at(events, 'exec', at=0.0).phase()[0].startswith('Executing')
    final = pv.state_at(events)
    assert final.all_done and final.phase()[0].startswith('Mission complete')


def test_synthetic_events_respect_dependencies_and_robots(mission):
    _, assigned = mission
    events = pv.synthetic_events(assigned)
    start = {p['task_id']: t for t, topic, p in events if topic == pv.SUBTASK_TOPIC}
    finish = {p['task_id']: t for t, topic, p in events if topic == pv.FEEDBACK_TOPIC}
    subtasks = assigned['output']['subtasks']
    assert set(start) == {t['id'] for t in subtasks}
    for t in subtasks:
        for d in t.get('dependencies') or []:
            assert start[t['id']] >= finish[d]
    by_robot = {}
    for t in subtasks:
        by_robot.setdefault(t['robot'], []).append((start[t['id']], finish[t['id']]))
    for spans in by_robot.values():
        spans.sort()
        for (_, f1), (s2, _) in zip(spans, spans[1:]):
            assert s2 >= f1


def test_xd_replay_keeps_the_handoff_order():
    assigned = load('xd_assigned.json')
    events = pv.synthetic_events(assigned)
    start = {p['task_id']: t for t, topic, p in events if topic == pv.SUBTASK_TOPIC}
    finish = {p['task_id']: t for t, topic, p in events if topic == pv.FEEDBACK_TOPIC}
    assert start['T6'] >= finish['T4']          # pick at the belt after the place on it


def test_layout_top_to_bottom_by_layer():
    plan = load('xd_plan.json')
    pos = pv.dag_layout(plan['plan']['subtasks'])
    assert pos['T1'][1] == 0.0 and pos['T2'][1] == -1.0
    # The late approach T5 sits beside T4, one row above T6 (no long arrow).
    assert pos['T5'][1] == pos['T4'][1] == pos['T6'][1] + 1.0
    assert pos['T4'][0] < pos['T5'][0]
    nd = pv.dag_layout(load('nd_plan.json')['plan']['subtasks'])
    assert nd['T1'][0] == nd['T4'][0] and nd['T5'][0] == nd['T8'][0]   # chains in columns
    assert nd['T1'][0] != nd['T5'][0]


@pytest.mark.parametrize('name', ['nd_plan.json', 'xd_plan.json'])
def test_no_sample_edge_crosses_a_box(name):
    subtasks = load(name)['plan']['subtasks']
    pos = pv.dag_layout(subtasks)
    g = pv.build_dag(subtasks)
    assert [e for e in g.edges if pv.edge_hits_box(pos, *e)] == []


def test_edge_that_skips_a_node_is_detected():
    subtasks = [{'id': 'A', 'dependencies': []}, {'id': 'B', 'dependencies': ['A']},
                {'id': 'C', 'dependencies': ['A', 'B']}]
    pos = pv.dag_layout(subtasks)
    assert pv.edge_hits_box(pos, 'A', 'C')          # straight A -> C runs through B
    assert not pv.edge_hits_box(pos, 'A', 'B')


def test_labels_and_colors():
    st = {'id': 'T4', 'required_skills': ['place'],
          'args': {'object': 'test_block_9', 'location': 'conveyor_belt'}}
    assert pv.node_label(st) == 'T4\nplace\nblock 9 > belt'
    assert pv.short_name('test_pedestal_10') == 'pedestal 10'
    a = pv.robot_colors(['husky_ur5e_flat_1', 'husky_ur5e_1'])
    b = pv.robot_colors(['husky_ur5e_1', 'husky_ur5e_flat_1', ''])
    assert a == b and len(set(a.values())) == 2


def test_sample_allocations_match_the_demo_claims():
    nd = load('nd_assigned.json')['output']
    robot_of = {a['subtask_ids'][0]: a['robot'] for a in nd['assignment']}
    assert robot_of == {'T1': 'husky_ur5e_flat_1', 'T5': 'husky_ur5e_1'}
    assert nd['cost_matrix']['values'][1][1] is None         # flat Husky: no ramp
    xd = load('xd_assigned.json')['output']
    robot_of = {a['subtask_ids'][0]: a['robot'] for a in xd['assignment']}
    assert robot_of == {'T1': 'husky_ur5e_1', 'T5': 'husky_ur5e_flat_1'}
    assert xd['cross_edges'] == [['T4', 'T6']]


@pytest.mark.parametrize('upto', ['plan', 'assigned', 'exec'])
def test_draw_every_stage(mission, upto, tmp_path):
    matplotlib = pytest.importorskip('matplotlib')
    matplotlib.use('Agg')
    from matplotlib.figure import Figure
    plan, assigned = mission
    state = pv.state_at(pv.replay_events(plan, assigned), upto, at=30.0)
    fig = Figure(figsize=(19.2, 10.8), dpi=50)
    pv.draw(fig, state, now=10.0)
    fig.savefig(tmp_path / 'out.png')
    assert (tmp_path / 'out.png').stat().st_size > 0


def test_draw_empty_and_infeasible(tmp_path):
    matplotlib = pytest.importorskip('matplotlib')
    matplotlib.use('Agg')
    from matplotlib.figure import Figure
    fig = Figure(figsize=(19.2, 10.8), dpi=50)
    pv.draw(fig, pv.PipelineState())
    state = pv.PipelineState()
    state.on_plan(load('xd_plan.json'))
    state.on_assigned({'plan_id': state.plan_id, 'itax_subclass': 'XD[ST-SR-IA]',
                       'output': {'status': 'infeasible', 'solver_method': 'milp',
                                  'reason': '3 jobs > 2 robots', 'subtasks': []}})
    assert state.phase()[0] == 'Allocation infeasible'
    pv.draw(fig, state)
    fig.savefig(tmp_path / 'inf.png')
