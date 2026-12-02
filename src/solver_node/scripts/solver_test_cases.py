#!/usr/bin/env python3
"""
Standalone test driver for solver_node (no simulation, no LLM).

Publishes hand-written '/mission/plan' envelopes covering every solver branch and
checks the reply on '/mission/assigned_plan'.

Usage (solver_node running in another terminal: `ros2 run solver_node solver_node`):
    python3 src/solver_node/scripts/solver_test_cases.py            # all cases
    python3 src/solver_node/scripts/solver_test_cases.py A C        # selected cases

Robot positions come from solver_node's default start poses (bringup spawn points),
because no simulation is running; locations come from the real scene graph.
"""

import json
import sys
import time
from typing import Any, Dict, List, Optional

MANIP = ['navigate_to', 'pick', 'place']


def _robot(rtype: str, skills: List[str], payload: float, speed: float,
           status: str = 'active') -> Dict[str, Any]:
    caps = (['navigation'] if 'navigate_to' in skills else []) + (
        ['manipulation'] if 'pick' in skills else [])
    return {
        'robot_type': rtype,
        'capabilities': caps,
        'skills': skills,
        'specs': {'payload_capacity_kg': payload, 'speed_m_s': speed},
        'status': status,
    }


FULL_FLEET = {
    'b1z1_1': _robot('b1z1', MANIP, 10.0, 1.0),
    'b2_cargo_1': _robot('b2_cargo', ['navigate_to'], 15.0, 0.35),
    'bcr_arm_1': _robot('bcr_arm', ['pick', 'place'], 15.0, 0.0),
    'husky_a200_1': _robot('husky_a200', ['navigate_to'], 20.0, 1.0),
    'husky_ur5e_1': _robot('husky_ur5e', MANIP, 5.0, 1.0),
}


def _fleet(*ids: str) -> Dict[str, Any]:
    return {rid: FULL_FLEET[rid] for rid in ids}


def _delivery(prefix: str, pedestal: str, obj: str, dest: str) -> List[Dict[str, Any]]:
    """navigate_to(pedestal) -> pick(obj) -> navigate_to(dest) -> place(obj, dest)."""
    return [
        {'id': f'{prefix}1', 'description': f'Navigate to {pedestal}.',
         'required_skills': ['navigate_to'], 'args': {'location': pedestal},
         'dependencies': []},
        {'id': f'{prefix}2', 'description': f'Pick {obj}.',
         'required_skills': ['pick'], 'args': {'object': obj},
         'dependencies': [f'{prefix}1']},
        {'id': f'{prefix}3', 'description': f'Navigate to {dest}.',
         'required_skills': ['navigate_to'], 'args': {'location': dest},
         'dependencies': [f'{prefix}2']},
        {'id': f'{prefix}4', 'description': f'Place {obj} on {dest}.',
         'required_skills': ['place'], 'args': {'object': obj, 'location': dest},
         'dependencies': [f'{prefix}3']},
    ]


def _envelope(plan_id: str, subtasks: List[Dict[str, Any]], fleet: Dict[str, Any],
              subclass: str = 'ND[ST-SR-IA]', objects: Optional[Dict[str, Any]] = None,
              status: str = 'ok') -> Dict[str, Any]:
    return {
        'status': status,
        'itax_subclass': subclass,
        'fleet': fleet,
        'objects': objects or {},
        'plan': {'plan_id': plan_id, 'status': status, 'subtasks': subtasks},
    }


def build_cases() -> List[Dict[str, Any]]:
    """Return the test cases: id, title, message (str) and expectation."""
    cases: List[Dict[str, Any]] = []

    def add(cid: str, title: str, payload: Any, expect: Dict[str, Any]) -> None:
        raw = payload if isinstance(payload, str) else json.dumps(payload)
        cases.append({'id': cid, 'title': title, 'raw': raw, 'expect': expect})

    add('A', 'Two parallel deliveries -> Hungarian picks the closer robot for each',
        _envelope('case_A',
                  _delivery('A', 'test_pedestal_8', 'test_block_8', 'conveyor_belt')
                  + _delivery('B', 'test_pedestal_4', 'test_block_4', 'conveyor_belt'),
                  FULL_FLEET),
        {'status': 'ok', 'method': 'hungarian_lsap',
         'robots': {'A1': 'b1z1_1', 'A4': 'b1z1_1', 'B1': 'husky_ur5e_1', 'B4': 'husky_ur5e_1'}})

    add('B', 'Payload: 8 kg box is too heavy for husky_ur5e (5 kg) -> b1z1 despite distance',
        _envelope('case_B', _delivery('A', 'test_pedestal_4', 'test_block_4', 'conveyor_belt'),
                  FULL_FLEET,
                  objects={'test_block_4': {'weight_kg': 8.0,
                                            'pose': {'x': -2.34, 'y': 0.77, 'z': 0.73}}}),
        {'status': 'ok', 'method': 'hungarian_lsap', 'robots': {'A2': 'b1z1_1'}})

    add('C', 'Stationary arm: pick/place within reach of bcr_arm -> bcr_arm (no travel)',
        _envelope('case_C', [
            {'id': 'P1', 'description': 'Pick arm_test_box.', 'required_skills': ['pick'],
             'args': {'object': 'arm_test_box'}, 'dependencies': []},
            {'id': 'P2', 'description': 'Place arm_test_box on arm_table.',
             'required_skills': ['place'],
             'args': {'object': 'arm_test_box', 'location': 'arm_table'},
             'dependencies': ['P1']},
        ], FULL_FLEET, objects={
            'arm_test_box': {'weight_kg': 1.0, 'pose': {'x': 2.30, 'y': 13.08, 'z': 0.9}},
            'arm_table': {'weight_kg': None, 'pose': {'x': 1.75, 'y': 13.70, 'z': 0.9}},
        }),
        {'status': 'ok', 'method': 'hungarian_lsap', 'robots': {'P1': 'bcr_arm_1'}})

    add('D', 'Skills: pick chain -> b1z1, navigation-only chain -> husky_a200 (nav-only)',
        _envelope('case_D',
                  _delivery('A', 'test_pedestal_7', 'test_block_7', 'conveyor_belt')
                  + [{'id': 'N1', 'description': 'Navigate to test_pedestal_5.',
                      'required_skills': ['navigate_to'],
                      'args': {'location': 'test_pedestal_5'}, 'dependencies': []}],
                  _fleet('b1z1_1', 'husky_a200_1')),
        {'status': 'ok', 'method': 'hungarian_lsap',
         'robots': {'A1': 'b1z1_1', 'N1': 'husky_a200_1'}})

    add('E', 'Inactive robot: husky_ur5e offline -> b1z1 takes the job',
        _envelope('case_E', _delivery('A', 'test_pedestal_4', 'test_block_4', 'conveyor_belt'),
                  {'b1z1_1': FULL_FLEET['b1z1_1'],
                   'husky_ur5e_1': dict(FULL_FLEET['husky_ur5e_1'], status='offline')}),
        {'status': 'ok', 'method': 'hungarian_lsap', 'robots': {'A1': 'b1z1_1'}})

    add('F', 'IA violated: 3 independent chains, 2 robots -> infeasible (reclassify)',
        _envelope('case_F',
                  _delivery('A', 'test_pedestal_1', 'test_block_1', 'conveyor_belt')
                  + _delivery('B', 'test_pedestal_4', 'test_block_4', 'conveyor_belt')
                  + _delivery('C', 'test_pedestal_6', 'test_block_6', 'conveyor_belt'),
                  _fleet('b1z1_1', 'husky_ur5e_1')),
        {'status': 'infeasible', 'method': 'hungarian_lsap', 'reason': 'reclassified'})

    add('G', 'No feasible matching: pick chain but only navigation robots -> infeasible',
        _envelope('case_G', _delivery('A', 'test_pedestal_4', 'test_block_4', 'conveyor_belt'),
                  _fleet('b2_cargo_1', 'husky_a200_1')),
        {'status': 'infeasible', 'method': 'hungarian_lsap', 'reason': 'lacks skill'})

    add('H', 'Unrouted subclass ID[ST-SR-TA] -> naive_chain_allocation fallback',
        _envelope('case_H', _delivery('A', 'test_pedestal_4', 'test_block_4', 'conveyor_belt'),
                  _fleet('b1z1_1', 'husky_ur5e_1'), subclass='ID[ST-SR-TA]'),
        {'status': 'ok', 'method': 'naive_chain_allocation', 'robots': {'A1': 'b1z1_1'}})

    add('I', "Planner status 'clarification_needed' -> ignored (no reply)",
        _envelope('case_I', [], FULL_FLEET, status='clarification_needed'),
        {'no_reply': True})

    add('J', 'Malformed JSON -> error logged by solver (no reply)',
        '{"status": "ok", "plan": ', {'no_reply': True})
    return cases


def check(case: Dict[str, Any], reply: Optional[Dict[str, Any]]) -> List[str]:
    """Return a list of failure messages (empty = PASS)."""
    exp = case['expect']
    if exp.get('no_reply'):
        return [] if reply is None else ['expected no reply, but solver published one']
    if reply is None:
        return ['no reply from solver within timeout']
    out = reply.get('output', {})
    errors = []
    if out.get('status') != exp['status']:
        errors.append(f"status {out.get('status')!r} != {exp['status']!r}")
    if out.get('solver_method') != exp['method']:
        errors.append(f"solver_method {out.get('solver_method')!r} != {exp['method']!r}")
    got = {t['id']: t.get('robot') for t in out.get('subtasks', [])}
    for tid, robot in exp.get('robots', {}).items():
        if got.get(tid) != robot:
            errors.append(f'{tid} -> {got.get(tid)!r}, expected {robot!r}')
    if 'reason' in exp and exp['reason'] not in out.get('reason', ''):
        errors.append(f"reason does not mention {exp['reason']!r}: {out.get('reason')!r}")
    return errors


def describe(reply: Optional[Dict[str, Any]]) -> str:
    """Return a short human-readable summary of a solver reply."""
    if reply is None:
        return '    (no reply)'
    out = reply.get('output', {})
    lines = [f"    status={out.get('status')} method={out.get('solver_method')}"]
    cm = out.get('cost_matrix')
    if cm:
        lines.append('    cost matrix (s): ' + ' | '.join(cm['cols']))
        for row, vals in zip(cm['rows'], cm['values']):
            cells = ', '.join('inf' if v is None else f'{v:.1f}' for v in vals)
            lines.append(f'      {row}: [{cells}]')
    for a in out.get('assignment', []):
        lines.append(f"    {a['subtask_ids']} -> {a['robot']} ({a['estimated_cost_s']:.1f} s)")
    if out.get('reason'):
        lines.append(f"    reason: {out['reason']}")
    if not out.get('assignment') and out.get('subtasks'):
        chains = {}
        for t in out['subtasks']:
            chains.setdefault(t.get('robot'), []).append(t['id'])
        lines.append(f'    allocation: {chains}')
    return '\n'.join(lines)


def main(argv: List[str]) -> int:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String

    selected = {a.upper() for a in argv}
    cases = [c for c in build_cases() if not selected or c['id'] in selected]

    rclpy.init()
    node = Node('solver_test_driver')
    replies: Dict[str, Dict[str, Any]] = {}

    def on_reply(msg: String) -> None:
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        replies[str(data.get('plan_id') or data.get('id'))] = data

    pub = node.create_publisher(String, '/mission/plan', 10)
    node.create_subscription(String, '/mission/assigned_plan', on_reply, 10)

    print('Waiting for solver_node to subscribe to /mission/plan ...')
    deadline = time.monotonic() + 30.0
    while pub.get_subscription_count() == 0 and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.2)
    if pub.get_subscription_count() == 0:
        print('ERROR: solver_node not found. Start it first: ros2 run solver_node solver_node')
        node.destroy_node()
        rclpy.shutdown()
        return 2
    for _ in range(10):  # let the reply subscription match too
        rclpy.spin_once(node, timeout_sec=0.1)

    failures = 0
    for case in cases:
        pub.publish(String(data=case['raw']))
        wait = 2.0 if case['expect'].get('no_reply') else 5.0
        key = f"case_{case['id']}"
        end = time.monotonic() + wait
        while key not in replies and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.1)
        reply = replies.get(key)
        errors = check(case, reply)
        failures += bool(errors)
        print(f"\n[{'PASS' if not errors else 'FAIL'}] Case {case['id']}: {case['title']}")
        print(describe(reply))
        for err in errors:
            print(f'    !! {err}')

    print(f'\n{len(cases) - failures}/{len(cases)} cases passed.')
    node.destroy_node()
    rclpy.shutdown()
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
