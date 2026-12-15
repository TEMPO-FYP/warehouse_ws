"""
Rule-based iTax classifier: a prototype to test whether Stage 2 can be done without an LLM.

It applies the same rules the Stage 2 prompt gives the LLM, as code, using the helper
functions the planner's validator already has (legs, jobs, robot matching, cross-leg
dependencies, resource coupling). It uses no LLM and changes no planner code.

It may refuse to answer (``subclass`` is None and ``abstain`` says why) when the input is
outside the closed vocabulary the rules were written for.
"""

import math
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'llm_planner'))

from llm_planner.resource_facts import resource_coupling  # noqa: E402
from llm_planner.taxonomy_validator import (  # noqa: E402
    assign_jobs,
    assign_legs,
    cross_job_temporal_constraints,
    cross_leg_dependencies,
    match_jobs_to_robots,
    qualified_robot_count,
)

KNOWN_SKILLS = {'navigate_to', 'pick', 'place'}
KNOWN_TEMPORAL = {'same_time', 'within'}


@dataclass
class RuleResult:
    subclass: Optional[str]
    axes: Dict[str, str] = field(default_factory=dict)
    reasons: List[str] = field(default_factory=list)
    abstain: Optional[str] = None


def _max_payload(fleet: Dict[str, Any]) -> float:
    best = 0.0
    for spec in (fleet or {}).values():
        if not isinstance(spec, dict) or int(spec.get('count', 0) or 0) <= 0:
            continue
        caps = spec.get('capabilities')
        if caps is not None and 'manipulation' not in caps:
            continue
        payload = spec.get('payload_capacity_kg')
        if payload is None:
            payload = (spec.get('specs') or {}).get('payload_capacity_kg')
        if isinstance(payload, (int, float)):
            best = max(best, float(payload))
    return best


def _picked_weights(subtasks, objects) -> Dict[str, float]:
    out = {}
    for t in subtasks:
        if (t.get('required_skills') or [''])[0] == 'pick':
            name = (t.get('args') or {}).get('object')
            meta = (objects or {}).get(name) or {}
            if isinstance(meta.get('weight_kg'), (int, float)):
                out[name] = float(meta['weight_kg'])
    return out


def _place_locations(subtasks) -> set:
    return {(t.get('args') or {}).get('location') for t in subtasks
            if (t.get('required_skills') or [''])[0] == 'place'}


def classify(subtasks: List[Dict[str, Any]], fleet: Dict[str, Any],
             objects: Optional[Dict[str, Any]] = None,
             shared_resources: Optional[Dict[str, Any]] = None,
             subtask_places: Optional[Dict[str, Dict[str, Any]]] = None) -> RuleResult:
    # ---- refuse when the input is outside what the rules know
    for t in subtasks:
        for skill in t.get('required_skills') or []:
            if skill not in KNOWN_SKILLS:
                return RuleResult(None, abstain=f'unknown skill {skill!r}')
        for tc in t.get('temporal_constraints') or []:
            if tc.get('type') not in KNOWN_TEMPORAL:
                return RuleResult(None, abstain=f'unknown temporal constraint {tc.get("type")!r}')
    if not fleet or not any(int((s or {}).get('count', 0) or 0) > 0 for s in fleet.values()):
        return RuleResult(None, abstain='no robots in the fleet')

    why: List[str] = []
    # ---- axis 1: robots are single-task in TEMPO's formulation
    robot_model = 'ST'

    # ---- axis 2: one robot or a team?
    payload = _max_payload(fleet)
    weights = _picked_weights(subtasks, objects)
    unknown = [t for t in weights if t not in (objects or {})]
    heavy = {n: w for n, w in weights.items() if payload and w > payload}
    task_model = 'MR' if heavy else 'SR'
    why.append(f'heaviest single-robot payload {payload} kg; objects above it: {heavy or "none"}')
    if heavy and payload and any(math.ceil(w / payload) > qualified_robot_count(fleet)
                                 for w in heavy.values()):
        return RuleResult(None, abstain='an object needs more robots than the fleet has')

    # ---- axis 3: IA or TA, by counting
    over = any(r.get('exceeds_capacity') for r in (shared_resources or {}).get('resources', []))
    qualified = qualified_robot_count(fleet)
    legs = assign_legs(subtasks)
    if task_model == 'SR':
        fit = match_jobs_to_robots(subtasks, fleet, objects, subtask_places)
        need, have = fit['jobs'], fit['matched']
        all_fit = bool(need) and have == need
        time_horizon = 'IA' if all_fit and not over else 'TA'
        why.append(f'{need} jobs, {have} can each get their own robot, resource over capacity: {over}')
    else:
        leg_weight: Dict[Any, float] = {}
        obj_leg: Dict[str, Any] = {}
        for t in subtasks:
            if t['id'] in legs and (t.get('required_skills') or [''])[0] == 'pick':
                obj_leg[(t.get('args') or {}).get('object')] = legs[t['id']]
        for name, leg in obj_leg.items():
            leg_weight[leg] = max(leg_weight.get(leg, 0), weights.get(name, 0))
        jobs = assign_jobs(subtasks)
        n_legs = len(set(legs.values()))
        extra = len({j for j in jobs.values() if isinstance(j, str)})
        need = extra + sum(max(1, math.ceil(w / payload)) if w > payload else 1
                           for w in leg_weight.values())
        time_horizon = 'IA' if need <= qualified and not over else 'TA'
        why.append(f'{n_legs} legs need {need} robots, {qualified} qualified, over capacity: {over}')

    # ---- axis 4: dependency
    cross = cross_leg_dependencies(subtasks)
    timed = cross_job_temporal_constraints(subtasks)
    env = resource_coupling(shared_resources or {})
    coupled = bool(cross or timed or env)
    why.append(f'cross-leg deps {len(cross)}, cross-job timing {len(timed)}, environment coupling {env}')
    if task_model == 'MR':
        dependency = 'XD'
    elif time_horizon == 'IA':
        dependency = 'XD' if coupled else 'ND'
    elif coupled:
        dependency = 'XD' if qualified >= 2 else 'ID'
    else:
        # time-extended, no coupling: order matters (ID) unless every leg ends at the same
        # place, so each leg starts from the same position (an origin round trip)
        dependency = 'ND' if len(_place_locations(subtasks)) <= 1 else 'ID'
        why.append(f'distinct drop-off locations: {sorted(map(str, _place_locations(subtasks)))}')

    axes = {'robot_model': robot_model, 'task_model': task_model,
            'time_horizon': time_horizon, 'dependency': dependency}
    return RuleResult(f'{dependency}[{robot_model}-{task_model}-{time_horizon}]', axes, why)
