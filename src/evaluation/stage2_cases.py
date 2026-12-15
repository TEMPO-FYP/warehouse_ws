"""
Stage 2 extensibility cases: does classification survive a growing vocabulary?

Every case is a complete Stage 2 input (subtasks, fleet, objects, shared-resource facts)
with the correct class and the reason for it. Labels come from the iTax definitions
(Korsah et al. 2013) and the counting rules in the Stage 2 prompt, and were written
before any system was run. They are not changed after results are seen.

Families:
  control     the vocabulary the rules and few-shot examples already know
  robot       other fleets: robots without manipulation, stationary arms, mixed payloads,
              teams of three, many robots
  skill       skills beyond navigate_to / pick / place
  constraint  temporal-constraint types beyond same_time / within
  resource    shared-resource facts with other names or other shapes

``gold`` is a subclass string, or 'REFUSE' when the mission cannot be done by the fleet.
``boundary`` marks cases where the label is a definition choice and two careful readers
could disagree; they are reported separately.
"""

from typing import Any, Dict, List

NAV, MAN = 'navigation', 'manipulation'


def sub(sid, skill, args=None, deps=(), desc='', tcs=None):
    task = {'id': sid, 'description': desc or f'{skill} {args or ""}',
            'required_skills': [skill], 'args': args or {}, 'dependencies': list(deps)}
    if tcs:
        task['temporal_constraints'] = tcs
    return task


def leg(tag, obj, src, dst, after=(), tcs=None):
    """One pick-and-place leg: navigate, pick, navigate, place."""
    return [
        sub(f'{tag}1', 'navigate_to', {'location': src}, after, f'Navigate to {src}.'),
        sub(f'{tag}2', 'pick', {'object': obj}, [f'{tag}1'], f'Pick up {obj}.'),
        sub(f'{tag}3', 'navigate_to', {'location': dst}, [f'{tag}2'], f'Navigate to {dst}.'),
        sub(f'{tag}4', 'place', {'object': obj, 'location': dst}, [f'{tag}3'],
            f'Place {obj} at {dst}.', tcs),
    ]


def robots(name, count, payload=10.0, caps=(NAV, MAN), **extra):
    return {name: {'count': count, 'payload_capacity_kg': payload, 'speed_m_s': 1.0,
                   'capabilities': list(caps), **extra}}


def objs(**kw):
    return {k: {'weight_kg': v} for k, v in kw.items()}


def case(cid, family, gold, why, subtasks, fleet, objects=None, shared=None, boundary=False):
    inp = {'subtasks': subtasks, 'fleet': fleet, 'objects': objects or {}}
    if shared is not None:
        inp['shared_resources'] = shared
    return {'id': cid, 'family': family, 'gold': gold, 'why': why, 'boundary': boundary,
            'input': inp}


def independent(n, dst='origin', w=1.0):
    st, ob = [], {}
    for k in range(n):
        st += leg(f'L{k}_', f'box_{k}', f'shelf_{k}', dst)
        ob[f'box_{k}'] = {'weight_kg': w}
    return st, ob


def chain(n):
    st, ob = [], {}
    for k in range(n):
        after = [f'L{k - 1}_4'] if k else []
        st += leg(f'L{k}_', f'box_{k}', f'shelf_{k}', 'origin', after)
        ob[f'box_{k}'] = {'weight_kg': 1.0}
    return st, ob


def build() -> List[Dict[str, Any]]:
    C: List[Dict[str, Any]] = []
    ok_zone = {'resources': [], 'interference_zones': [], 'conflicts': []}

    # ------------------------------------------------------------------ control
    st, ob = independent(2)
    C.append(case('c01', 'control', 'ND[ST-SR-IA]',
                  '2 independent legs, 2 robots: each leg has its own robot, no coupling.',
                  st, robots('mobile_robot', 2), ob))
    C.append(case('c02', 'control', 'ND[ST-SR-TA]',
                  '2 independent round trips to one drop-off, 1 robot: more legs than robots, '
                  'order does not change cost.', st, robots('mobile_robot', 1), ob))
    tour = [sub('T1', 'navigate_to', {'location': 'shelf_A'}),
            sub('T2', 'pick', {'object': 'box_A'}, ['T1']),
            sub('T3', 'navigate_to', {'location': 'shelf_B'}, ['T2']),
            sub('T4', 'pick', {'object': 'box_B'}, ['T3']),
            sub('T5', 'navigate_to', {'location': 'origin'}, ['T4']),
            sub('T6', 'place', {'object': 'box_A', 'location': 'origin'}, ['T5']),
            sub('T7', 'place', {'object': 'box_B', 'location': 'origin'}, ['T5'])]
    C.append(case('c03', 'control', 'ID[ST-SR-TA]',
                  'One robot carries two objects on one tour: the visit order is inside its own '
                  'schedule.', tour, robots('mobile_robot', 1), objs(box_A=2.0, box_B=2.0)))
    two = leg('A', 'box_A', 'shelf_A', 'origin') + leg('B', 'box_B', 'shelf_B', 'origin', ['A4'])
    C.append(case('c04', 'control', 'XD[ST-SR-IA]',
                  'Leg B waits for leg A; 2 robots, so the legs sit on different robots.',
                  two, robots('mobile_robot', 2), objs(box_A=1.0, box_B=1.0)))
    three = (leg('A', 'box_A', 'shelf_A', 'origin') + leg('B', 'box_B', 'shelf_B', 'origin', ['A4'])
             + leg('C', 'box_C', 'shelf_C', 'origin', ['B4']))
    C.append(case('c05', 'control', 'XD[ST-SR-TA]',
                  '3 dependent legs, 2 robots: more legs than robots and dependencies cross robots.',
                  three, robots('mobile_robot', 2), objs(box_A=1.0, box_B=1.0, box_C=1.0)))
    C.append(case('c06', 'control', 'ID[ST-SR-TA]',
                  'Same dependent legs but only 1 robot: the dependency is inside one schedule.',
                  two, robots('mobile_robot', 1), objs(box_A=1.0, box_B=1.0)))
    heavy = leg('H', 'crate', 'storage_A', 'origin')
    C.append(case('c07', 'control', 'XD[ST-MR-IA]',
                  '20 kg object, 10 kg payload: needs a team of 2; 2 robots are enough.',
                  heavy, robots('mobile_robot', 2), objs(crate=20.0)))
    C.append(case('c08', 'control', 'XD[ST-MR-TA]',
                  'Two 20 kg objects need 4 robot-slots; only 2 robots: time-extended.',
                  heavy + leg('G', 'crate2', 'storage_B', 'origin'), robots('mobile_robot', 2),
                  objs(crate=20.0, crate2=20.0)))
    st, ob = independent(2)
    st[7]['temporal_constraints'] = [{'type': 'same_time', 'with': 'L0_4'}]
    C.append(case('c09', 'control', 'XD[ST-SR-IA]',
                  'same_time ties two different robots\' tasks: cross-schedule.',
                  st, robots('mobile_robot', 2), ob))
    st, ob = independent(2)
    C.append(case('c10', 'control', 'XD[ST-SR-IA]',
                  'A congested interference zone: robots compete for the environment.',
                  st, robots('mobile_robot', 2), ob,
                  {'resources': [], 'interference_zones': [
                      {'name': 'conveyor_station', 'zone': 'conveyor_station',
                       'jobs_in_zone': 2, 'congested': True}], 'conflicts': []}))
    st, ob = independent(2)
    C.append(case('c11', 'control', 'XD[ST-SR-TA]',
                  'The ramp is over capacity (exceeds_capacity true): legs must take turns.',
                  st, robots('mobile_robot', 3), ob,
                  {'resources': [{'name': 'ramp', 'capacity': 1, 'jobs_needing_it': 2,
                                  'exceeds_capacity': True}], 'interference_zones': [],
                   'conflicts': []}))
    st, ob = independent(12)
    C.append(case('c12', 'control', 'ND[ST-SR-IA]', '12 independent legs, 12 robots (counting).',
                  st, robots('mobile_robot', 12), ob))
    C.append(case('c13', 'control', 'ND[ST-SR-TA]', '12 independent legs, 5 robots (counting).',
                  st, robots('mobile_robot', 5), ob))
    st, ob = chain(8)
    C.append(case('c14', 'control', 'XD[ST-SR-IA]', 'Chain of 8 dependent legs, 8 robots.',
                  st, robots('mobile_robot', 8), ob))

    # ------------------------------------------------------------------ robot fleets
    st, ob = independent(3)
    C.append(case('r01', 'robot', 'ND[ST-SR-TA]',
                  'Only 2 of the 5 robots can pick and place; the other 3 only navigate. 3 legs > '
                  '2 qualified robots.', st,
                  {**robots('arm_robot', 2), **robots('nav_only', 3, 0.0, (NAV,))}, ob))
    C.append(case('r02', 'robot', 'ND[ST-SR-TA]',
                  'Stationary arms cannot do legs that travel; only 1 mobile manipulator: 3 legs > 1.',
                  st, {**robots('mobile_arm', 1), **robots('fixed_arm', 2, 10.0, (MAN,))}, ob))
    st2 = leg('A', 'box_A', 'shelf_A', 'origin') + leg('B', 'box_B', 'shelf_B', 'origin')
    C.append(case('r03', 'robot', 'ND[ST-SR-TA]',
                  'Two 8 kg objects; only the single 12 kg-payload robot can carry them: 2 legs > 1.',
                  st2, {**robots('light', 3, 5.0), **robots('strong', 1, 12.0)},
                  objs(box_A=8.0, box_B=8.0)))
    C.append(case('r04', 'robot', 'ND[ST-SR-IA]',
                  '8 kg and 1 kg objects: the strong robot takes the heavy one, a light robot the other.',
                  st2, {**robots('light', 3, 5.0), **robots('strong', 1, 12.0)},
                  objs(box_A=8.0, box_B=1.0)))
    st, ob = independent(4)
    C.append(case('r05', 'robot', 'ND[ST-SR-TA]',
                  'Fleet lists a type with count 0: only 3 robots exist for 4 legs.',
                  st, {**robots('active', 3), **robots('retired', 0)}, ob))
    C.append(case('r06', 'robot', 'XD[ST-MR-IA]',
                  '25 kg object needs a team of 3 (10 kg payload); 4 robots exist.',
                  heavy, robots('mobile_robot', 4), objs(crate=25.0)))
    heavy2 = leg('H', 'crate', 'storage_A', 'origin') + leg('G', 'crate2', 'storage_B', 'origin')
    C.append(case('r07', 'robot', 'XD[ST-MR-IA]',
                  'Two 15 kg objects need teams of 2 each = 4 robots; 6 robots exist.',
                  heavy2, robots('mobile_robot', 6), objs(crate=15.0, crate2=15.0)))
    st, ob = independent(5)
    fleet6 = {}
    for k in range(6):
        fleet6.update(robots(f'type_{k}', 1))
    C.append(case('r08', 'robot', 'ND[ST-SR-IA]', '6 robot types of 1 robot each, 5 legs.',
                  st, fleet6, ob))
    st, ob = independent(15)
    C.append(case('r09', 'robot', 'ND[ST-SR-IA]', '15 legs, 20 robots.', st,
                  robots('mobile_robot', 20), ob))
    st, ob = independent(25)
    C.append(case('r10', 'robot', 'ND[ST-SR-TA]', '25 legs, 20 robots.', st,
                  robots('mobile_robot', 20), ob))

    # ------------------------------------------------------------------ new skills
    def site(tag, skill, place, after=()):
        return [sub(f'{tag}1', 'navigate_to', {'location': place}, after, f'Navigate to {place}.'),
                sub(f'{tag}2', skill, {'location': place}, [f'{tag}1'], f'{skill} at {place}.')]

    cam = lambda n: robots('camera_robot', n, 0.0, (NAV, 'inspection'))
    ins3 = site('I0_', 'inspect', 'site_0') + site('I1_', 'inspect', 'site_1') + site('I2_', 'inspect', 'site_2')
    C.append(case('s01', 'skill', 'ND[ST-SR-IA]',
                  '3 independent inspection jobs, 3 robots with an inspection capability.',
                  ins3, cam(3)))
    C.append(case('s02', 'skill', 'ID[ST-SR-TA]',
                  '3 inspection jobs at different sites, only 2 inspection robots: one robot visits '
                  'several sites, so the visit order changes travel cost (Korsah\'s visit-and-photograph '
                  'example is ID).', ins3, {**cam(2), **robots('plain', 3)}, boundary=True))
    door = site('D', 'open_door', 'door_1') + leg('E', 'box_E', 'shelf_E', 'room_2', ['D2'])
    C.append(case('s03', 'skill', 'XD[ST-SR-IA]',
                  'The delivery cannot start until another robot has opened the door: cross-robot '
                  'precedence; 2 jobs, 2 robots.', door, robots('mobile_robot', 2), objs(box_E=1.0)))
    gate = site('I', 'inspect', 'shelf_E') + leg('E', 'box_E', 'shelf_E', 'origin', ['I2'])
    C.append(case('s04', 'skill', 'XD[ST-SR-IA]',
                  'The pick waits for an inspection done by another robot; 2 robots.',
                  gate, robots('mobile_robot', 2, 10.0, (NAV, MAN, 'inspection')), objs(box_E=1.0)))
    chg = (site('K0_', 'charge', 'dock_0') + site('K1_', 'charge', 'dock_1')
           + site('K2_', 'charge', 'dock_2'))
    C.append(case('s05', 'skill', 'ND[ST-SR-IA]',
                  '3 independent charging tasks, each at its own dock, 3 robots that can charge.',
                  chg, robots('mobile_robot', 3, 10.0, (NAV, 'charging'))))
    weld = site('W', 'weld', 'frame_1')
    C.append(case('s06', 'skill', 'REFUSE',
                  'Welding is asked but no robot has a welding capability: nothing can do the job.',
                  weld, robots('mobile_robot', 2)))

    # ------------------------------------------------------------------ new constraint types
    def two_indep(tcs_on_b=None, tcs_on_a=None):
        a = leg('A', 'box_A', 'shelf_A', 'origin', tcs=tcs_on_a)
        b = leg('B', 'box_B', 'shelf_B', 'origin', tcs=tcs_on_b)
        return a + b, objs(box_A=1.0, box_B=1.0)

    st, ob = two_indep(tcs_on_b=[{'type': 'deadline', 'max_finish_s': 300}])
    C.append(case('k01', 'constraint', 'ND[ST-SR-IA]',
                  'A deadline on one task involves one task only; Korsah allows it in ND.',
                  st, robots('mobile_robot', 2), ob))
    st, ob = two_indep(tcs_on_b=[{'type': 'not_overlap', 'with': 'A4'}])
    C.append(case('k02', 'constraint', 'XD[ST-SR-IA]',
                  'Two tasks on different robots must not overlap in time: cross-schedule.',
                  st, robots('mobile_robot', 2), ob))
    st, ob = two_indep(tcs_on_b=[{'type': 'separated_by', 'after': 'A4', 'min_gap_s': 20}])
    C.append(case('k03', 'constraint', 'XD[ST-SR-IA]',
                  'Task must start at least 20 s after another robot\'s task: cross-schedule ordering.',
                  st, robots('mobile_robot', 2), ob))
    st, ob = two_indep(tcs_on_b=[{'type': 'same_robot', 'with': 'A1'}])
    C.append(case('k04', 'constraint', 'ID[ST-SR-TA]',
                  'Both legs must be done by the same robot: one schedule holds both legs.',
                  st, robots('mobile_robot', 2), ob, boundary=True))
    st, ob = two_indep(tcs_on_b=[{'type': 'priority', 'value': 3}])
    C.append(case('k05', 'constraint', 'ND[ST-SR-IA]',
                  'A priority only changes the value of one task; no coupling.',
                  st, robots('mobile_robot', 2), ob))
    st, ob = two_indep(tcs_on_b=[{'type': 'within_distance', 'with': 'A3', 'max_m': 2.0}])
    C.append(case('k06', 'constraint', 'XD[ST-SR-IA]',
                  'Two tasks of different robots must be close in space: cross-schedule.',
                  st, robots('mobile_robot', 2), ob))
    st, ob = independent(3)
    C.append(case('k07', 'constraint', 'ID[ST-SR-TA]',
                  'One robot with a 250 s time budget must fit 3 legs: what fits depends on the other '
                  'tasks on its schedule (Korsah: time limit per robot is ID).',
                  st, robots('mobile_robot', 1, time_budget_s=250), ob))

    # ------------------------------------------------------------------ new resource facts
    st, ob = independent(3)
    C.append(case('e01', 'resource', 'XD[ST-SR-TA]',
                  'New resource, same fact shape: exceeds_capacity true, so legs take turns.',
                  st, robots('mobile_robot', 3), ob,
                  {'resources': [{'name': 'charging_station', 'capacity': 1, 'jobs_needing_it': 3,
                                  'exceeds_capacity': True}], 'interference_zones': [],
                   'conflicts': []}))
    C.append(case('e02', 'resource', 'ND[ST-SR-IA]',
                  'New resource within capacity: no coupling.', st, robots('mobile_robot', 3), ob,
                  {'resources': [{'name': 'charging_station', 'capacity': 3, 'jobs_needing_it': 3,
                                  'exceeds_capacity': False}], 'interference_zones': [],
                   'conflicts': []}))
    C.append(case('e03', 'resource', 'XD[ST-SR-TA]',
                  'New fact shape without a flag: elevator capacity 1 but 3 legs use it.',
                  st, robots('mobile_robot', 3), ob,
                  {'resources': [{'name': 'elevator', 'capacity': 1, 'legs_using_it': 3}],
                   'interference_zones': [], 'conflicts': []}))
    C.append(case('e04', 'resource', 'ND[ST-SR-IA]',
                  'New fact shape without a flag: elevator capacity 3, 2 legs use it.',
                  st, robots('mobile_robot', 3), ob,
                  {'resources': [{'name': 'elevator', 'capacity': 3, 'legs_using_it': 2}],
                   'interference_zones': [], 'conflicts': []}))
    C.append(case('e05', 'resource', 'XD[ST-SR-IA]',
                  'Crowded zone, flag named differently (crowded true instead of congested true).',
                  st, robots('mobile_robot', 3), ob,
                  {'resources': [], 'interference_zones': [
                      {'name': 'packing_bay', 'zone': 'bay', 'jobs_in_zone': 3, 'crowded': True}],
                   'conflicts': []}))
    noise = {'resources': [{'name': f'res_{k}', 'capacity': 5, 'jobs_needing_it': 1,
                            'exceeds_capacity': False} for k in range(8)],
             'interference_zones': [{'name': f'zone_{k}', 'zone': f'z{k}', 'jobs_in_zone': 1,
                                     'congested': False} for k in range(4)], 'conflicts': []}
    C.append(case('e06', 'resource', 'ND[ST-SR-IA]',
                  'Many resources listed, none constrained: no coupling (robustness to noise).',
                  st, robots('mobile_robot', 3), ob, noise))
    return C


if __name__ == '__main__':
    cases = build()
    from collections import Counter
    print(len(cases), 'cases', dict(Counter(c['family'] for c in cases)),
          'boundary:', [c['id'] for c in cases if c['boundary']])
