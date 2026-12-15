"""
Label decisions made by the project team after review of the Stage 2 test cases.

The case files keep the labels as first written; this file records every later change
and who made it. ``report`` in stage2_extensibility.py applies it when scoring.

  gold     replaces the correct class ('A|B' = both classes are accepted)
  invalid  the case is removed from all tables (the input should never reach Stage 2)
"""

DECISIONS = {
    'n05': {'gold': 'XD[ST-SR-IA]', 'by': 'user, 2026-12-16',
            'why': 'Robots taking turns at a one-at-a-time door: each leg still has its own '
                   'robot (IA); they coordinate in time (XD). Label confirmed.'},
    'n11': {'invalid': True, 'by': 'user, 2026-12-16',
            'why': 'A photo with a wrist camera is asked but no robot has a camera: the mission '
                   'is infeasible, and Stage 1 stops it (status "infeasible"); it never reaches '
                   'Stage 2.'},
    's06': {'invalid': True, 'by': 'user, 2026-12-16',
            'why': 'Welding with no welder: Stage 1 returns "infeasible" (its own few-shot '
                   'example plan_009 is this mission), so Stage 2 never sees it.'},
    'n12': {'invalid': True, 'by': 'user, 2026-12-16',
            'why': '"Same robot must carry both boxes" is an allocation decision; users state '
                   'what must happen, the solver decides who does it.'},
    'k04': {'invalid': True, 'by': 'user, 2026-12-16',
            'why': 'Same as n12 ("same_robot" constraint).'},
    's03': {'gold': 'XD[ST-MR-IA]', 'by': 'user, 2026-12-16',
            'why': 'Opening the door is not a job of its own; it is part of the delivery, so two '
                   'robots collaborate on one task (MR), which also makes it XD. (Assumes the '
                   'door must be held while the other robot passes.)'},
    'e03': {'gold': 'XD[ST-SR-IA]', 'by': 'user, 2026-12-16',
            'why': 'Each robot does one job and waits at the elevator for another robot: taking '
                   'turns is a cross-robot dependency (XD), not TA.'},
    'c11': {'gold': 'XD[ST-SR-IA]', 'by': 'user rule, 2026-12-16',
            'why': 'Same rule as e03 ("taking turns is not TA"): 2 legs, 3 robots, ramp capacity 1.'},
    'e01': {'gold': 'XD[ST-SR-IA]', 'by': 'user rule, 2026-12-16',
            'why': 'Same rule as e03: 3 legs, 3 robots, charging station capacity 1.'},
    'r03': {'gold': 'ND[ST-SR-TA]', 'by': 'user, 2026-12-16',
            'why': 'ID needs the cost of a later job to depend on an earlier one. The strong '
                   'robot makes two round trips, both from the origin, so the second trip does '
                   'not depend on the first. Label confirmed.'},
    'c02': {'gold': 'ND[ST-SR-TA]', 'by': 'user rule, 2026-12-16',
            'why': 'Same rule as r03: one robot, two round trips from the origin. Label confirmed.'},
    'k07': {'gold': 'ND[ST-SR-TA]', 'by': 'user, 2026-12-16',
            'why': 'One robot brings each box one at a time to the start area; the order does '
                   'not matter, so no in-schedule dependency.'},
    'n04': {'gold': 'ND[ST-SR-TA]|ID[ST-SR-TA]', 'by': 'user, 2026-12-16',
            'why': 'Debatable: whether the deadline forces an order depends on how long box B '
                   'takes, which the input does not give. Both labels are accepted.'},
    'c05': {'gold': 'XD[ST-SR-TA]', 'by': 'user, 2026-12-16',
            'why': 'Label confirmed. ID would mean one robot does every box; the allocation '
                   'uses all robots (unless there are fewer tasks than robots), so the chain '
                   'links two robots.'},
}


def apply(rows):
    """Return result rows with decisions applied (invalid cases dropped, gold replaced)."""
    out = []
    for r in rows:
        d = DECISIONS.get(r['case'], {})
        if d.get('invalid'):
            continue
        if 'gold' in d:
            r = dict(r, gold=d['gold'], boundary='False')
        out.append(r)
    return out
