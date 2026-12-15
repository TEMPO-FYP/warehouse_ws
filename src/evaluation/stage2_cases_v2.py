"""
Stage 2 constraint cases, round 2 (held out from the deadline/priority fix).

Written on 2026-12-16 BEFORE the Stage 2 prompt fix was applied and before any system
was run on them. Labels are not changed after results are seen.

They test one question: does the system decide coupling from what a constraint refers
to, rather than from its name? Every case uses a constraint type that is NOT in the
few-shot examples or in the round-1 cases, and most use new field names (target,
partners, other, since, group) so that a fix keyed on 'with' / 'after' is not enough.

Principle used for the labels (Korsah et al. 2013):
  * a constraint on one task, one robot, or one robot-task pair does not couple robots
    (ND stays ND under IA);
  * a constraint between two tasks in the SAME leg does not couple robots;
  * a constraint that ties tasks of two different legs couples their robots' schedules
    (XD), whether it names the other task by id or by a shared group label;
  * under TA, a constraint that makes the order inside one robot's schedule matter is an
    in-schedule dependency (ID).
"""

from typing import Any, Dict, List

from stage2_cases import case, leg, objs, robots


def with_tc(subtasks, sid, tc):
    for t in subtasks:
        if t['id'] == sid:
            t.setdefault('temporal_constraints', []).append(tc)
            return subtasks
    raise KeyError(sid)


def legs(tags, dst='origin'):
    st = []
    for t in tags:
        st += leg(t, f'box_{t}', f'shelf_{t}', dst)
    return st, objs(**{f'box_{t}': 1.0 for t in tags})


def build_v2() -> List[Dict[str, Any]]:
    C = []
    F = 'constraint2'

    st, ob = legs('ABC')
    with_tc(st, 'B1', {'type': 'earliest_start', 'not_before_s': 120})
    C.append(case('n01', F, 'ND[ST-SR-IA]',
                  'Release time on one task: involves one task only.',
                  st, robots('mobile_robot', 3), ob))

    st, ob = legs('ABC')
    with_tc(st, 'C4', {'type': 'finish_before', 'target': 'A4'})
    C.append(case('n02', F, 'XD[ST-SR-IA]',
                  'Leg C must finish before leg A finishes; two legs, two robots (field "target").',
                  st, robots('mobile_robot', 3), ob))

    st, ob = legs('ABC')
    with_tc(st, 'A4', {'type': 'within', 'after': 'A2', 'max_gap_s': 60})
    C.append(case('n03', F, 'ND[ST-SR-IA]',
                  'Known "within" type, but both tasks are in leg A: one robot, no coupling.',
                  st, robots('mobile_robot', 3), ob))

    st, ob = legs('AB')
    with_tc(st, 'B4', {'type': 'complete_by', 'time_s': 400})
    C.append(case('n04', F, 'ID[ST-SR-TA]',
                  'One robot does both legs (TA); a time limit on leg B makes the order in that '
                  'robot\'s schedule matter (time windows in routing are ID in Korsah).',
                  st, robots('mobile_robot', 1), ob))

    st, ob = legs('AB', dst='dock')
    with_tc(st, 'A4', {'type': 'exclusive', 'group': 'dock_door'})
    with_tc(st, 'B4', {'type': 'exclusive', 'group': 'dock_door'})
    C.append(case('n05', F, 'XD[ST-SR-IA]',
                  'Two legs on two robots share an exclusion group (no task id named): they '
                  'cannot use the dock door at once, so the schedules are coupled.',
                  st, robots('mobile_robot', 2), ob))

    st, ob = legs('ABC')
    with_tc(st, 'B3', {'type': 'avoid_zone', 'zone': 'aisle_3'})
    C.append(case('n06', F, 'ND[ST-SR-IA]',
                  'A route restriction on one task names a zone, not a task: one robot-task pair.',
                  st, robots('mobile_robot', 3), ob))

    st, ob = legs('ABC')
    with_tc(st, 'A1', {'type': 'start_together', 'partners': ['B1', 'C1']})
    C.append(case('n07', F, 'XD[ST-SR-IA]',
                  'Three legs must start together (list field "partners"): synchronisation.',
                  st, robots('mobile_robot', 3), ob))

    st, ob = legs('ABCD')
    with_tc(st, 'A2', {'type': 'min_battery', 'pct': 40})
    with_tc(st, 'C2', {'type': 'handle_with_care', 'max_accel_m_s2': 0.5})
    C.append(case('n08', F, 'ND[ST-SR-IA]',
                  'Two single-task requirements on different legs; neither refers to another task.',
                  st, robots('mobile_robot', 4), ob))

    st, ob = legs('ABC')
    with_tc(st, 'C4', {'type': 'no_concurrent', 'other': 'A4'})
    C.append(case('n09', F, 'XD[ST-SR-TA]',
                  '3 legs, 2 robots (TA); legs C and A must not run their place at the same time '
                  'and can be on different robots (field "other").',
                  st, robots('mobile_robot', 2), ob))

    st, ob = legs('AB')
    with_tc(st, 'B2', {'type': 'max_wait', 'since': 'A4', 'limit_s': 30})
    C.append(case('n10', F, 'XD[ST-SR-IA]',
                  'Pick of B within 30 s of the place of A, on another robot (field "since").',
                  st, robots('mobile_robot', 2), ob))

    st, ob = legs('AB')
    with_tc(st, 'B4', {'type': 'require_photo', 'camera': 'wrist'})
    C.append(case('n11', F, 'ND[ST-SR-IA]',
                  'An extra requirement on one task; no other task involved.',
                  st, robots('mobile_robot', 2), ob))

    st, ob = legs('AB')
    with_tc(st, 'B1', {'type': 'same_vehicle', 'as': 'A4'})
    C.append(case('n12', F, 'ID[ST-SR-TA]',
                  'Both legs must be done by one robot: one schedule holds both legs '
                  '(same judgment as round-1 k04).',
                  st, robots('mobile_robot', 2), ob, boundary=True))
    return C
