"""Drive DispatcherNode through its handlers (no executor, no other nodes)."""

import json

from dispatcher_node.dispatcher_node import DispatcherNode
import pytest
import rclpy


@pytest.fixture
def node():
    rclpy.init()
    n = DispatcherNode()
    sent = []
    n._subtask_pub.publish = lambda msg: sent.append(json.loads(msg.data)['task_id'])
    n.sent = sent
    yield n
    n.destroy_node()
    rclpy.shutdown()


PLAN = [
    {'id': 'T1', 'dependencies': [], 'robot': 'r1'},
    {'id': 'T2', 'dependencies': ['T1'], 'robot': 'r1'},
    {'id': 'T3', 'dependencies': [], 'robot': 'r2'},
    {'id': 'T4', 'dependencies': ['T2', 'T3'], 'robot': 'r2'},
]


def _complete(node, tid):
    node._handle_feedback(json.dumps({'plan_id': 'p', 'task_id': tid, 'stage': 'complete'}))


def test_event_driven_order(node):
    node._start_plan('p', PLAN)
    assert node.sent == ['T1', 'T3']
    _complete(node, 'T1')
    assert node.sent == ['T1', 'T3', 'T2']          # T2 goes without waiting for T3
    _complete(node, 'T2')
    assert node.sent[-1] == 'T2'                    # T4 still needs T3
    _complete(node, 'T2')                           # duplicate: ignored
    _complete(node, 'T4')                           # never released: ignored
    _complete(node, 'T3')
    assert node.sent == ['T1', 'T3', 'T2', 'T4']
    _complete(node, 'T4')
    assert node._task_map == {}                     # plan finished and cleared


def test_failure_aborts(node):
    node._start_plan('p', PLAN)
    node._handle_feedback(json.dumps({'plan_id': 'p', 'task_id': 'T1', 'status': 'failed'}))
    assert node._task_map == {}
    assert node.sent == ['T1', 'T3']


def test_other_plan_feedback_ignored(node):
    node._start_plan('p', PLAN)
    node._handle_feedback(json.dumps({'plan_id': 'q', 'task_id': 'T1', 'stage': 'complete'}))
    assert node.sent == ['T1', 'T3']


def test_last_subtask_of_each_robot_is_flagged(node):
    """Each robot's final subtask carries last_for_robot=True."""
    payloads = []
    node._subtask_pub.publish = lambda msg: payloads.append(json.loads(msg.data))
    node._start_plan('p', PLAN)
    _complete(node, 'T1')
    _complete(node, 'T3')
    _complete(node, 'T2')
    last = {p['task_id']: p['last_for_robot'] for p in payloads}
    assert last == {'T1': False, 'T3': False, 'T2': True, 'T4': True}
