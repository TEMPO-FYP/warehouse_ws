"""
Row builders for environment-level XD coupling (``shared_resources.json``).

Each builder turns explicit data into rows of the generic XD[ST-SR-IA] model;
the solver core never knows what a "ramp" or a "station" is:

* **Resources** (Mazzola & Neebe side rows): ``sum_ij r_ij x_ij <= capacity``
  with ``r_ij = 1`` if robot i's route for job j uses the resource. Usage
  rules: ``route_between_levels`` (the route changes floor) and
  ``visits_zone`` (a step targets an entity in the zone).
* **Conflicts** (Montemanni & Smith pairwise rows): ``x_ij + x_kl <= 1`` when
  robots i and k (of the listed types) would both work in the zone.
* **Interference zones** (Nam & Shell convex penalty, as a delay): every job
  in the zone is delayed by ``delay_s[n-1]`` when n jobs use it.

A builder adds rows only when its data is present, and skips a resource row
that can never bind.
"""

import functools
import json
import os
from typing import Any, Dict, List, Optional, Sequence

from solver_node.lsap_solver import RobotSpec, StepDurations
from solver_node.world_model import _share_path, WorldModel
from solver_node.xd_jobs import Job
from solver_node.xd_st_sr_ia import InterferenceZone, SideConstraint

_SRC_FALLBACK_RESOURCES = os.path.normpath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        '..', '..', 'llm_planner', 'knowledge_base', 'shared_resources.json',
    )
)


def resolve_shared_resources_path(explicit: str = '') -> Optional[str]:
    """Locate shared_resources.json (explicit path, ament share, then source tree)."""
    candidates = [
        explicit,
        _share_path('llm_planner', 'knowledge_base', 'shared_resources.json'),
        _SRC_FALLBACK_RESOURCES,
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


@functools.lru_cache(maxsize=4)
def _load_cached(path: str) -> Dict[str, Any]:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_shared_resources(path: str = '') -> Dict[str, Any]:
    """Load shared_resources.json, or an empty spec if it is not found."""
    resolved = resolve_shared_resources_path(path)
    return dict(_load_cached(resolved)) if resolved else {}


ObjectLocations = Dict[str, Dict[str, str]]


def _target(subtask: Dict[str, Any],
            object_locations: Optional[ObjectLocations] = None) -> Optional[str]:
    """
    Entity a step works at; a pick resolves to where an earlier step put the object.

    ``object_locations`` is ``JobSplit.object_locations`` (step -> {object: location}).
    """
    args = subtask.get('args', {}) or {}
    target = args.get('location') or args.get('object')
    if target and not args.get('location'):
        target = (object_locations or {}).get(subtask.get('id'), {}).get(target, target)
    return target


def job_zone_steps(job: Job, world: WorldModel, zone: str,
                   object_locations: Optional[ObjectLocations] = None) -> List[str]:
    """Ids of the job's steps whose target lies in ``zone``."""
    return [st['id'] for st in job.subtasks
            if world.zone_of(_target(st, object_locations)) == zone]


def _uses(rule: Dict[str, Any], job: Job, steps: StepDurations, world: WorldModel,
          object_locations: Optional[ObjectLocations] = None) -> bool:
    if 'route_between_levels' in rule:
        return steps.changes_level
    if 'visits_zone' in rule:
        return bool(job_zone_steps(job, world, rule['visits_zone'], object_locations))
    return False


def build_resource_rows(
    jobs: Sequence[Job],
    walks: List[List[StepDurations]],
    world: WorldModel,
    spec: Dict[str, Any],
    object_locations: Optional[ObjectLocations] = None,
) -> List[SideConstraint]:
    """Mazzola side rows for every declared resource that some jobs must share."""
    rows: List[SideConstraint] = []
    for res in spec.get('resources', []) or []:
        capacity = int(res.get('capacity', 0) or 0)
        rule = res.get('used_when', {}) or {}
        if capacity <= 0 or not rule:
            continue
        coeffs = {(j.index, i): 1.0
                  for j in jobs for i, steps in enumerate(walks[j.index])
                  if steps.feasible and _uses(rule, j, steps, world, object_locations)}
        jobs_that_can_use = {j for j, _ in coeffs}
        if len(jobs_that_can_use) <= capacity:
            continue                     # the row can never bind
        rows.append(SideConstraint(name=str(res.get('name', 'resource')),
                                   coeffs=coeffs, bound=float(capacity)))
    return rows


def build_conflict_rows(
    jobs: Sequence[Job],
    robots: Sequence[RobotSpec],
    walks: List[List[StepDurations]],
    world: WorldModel,
    spec: Dict[str, Any],
    object_locations: Optional[ObjectLocations] = None,
) -> List[SideConstraint]:
    """Pairwise rows x_ij + x_kl <= 1 for robots that must not share a zone."""
    rows: List[SideConstraint] = []
    for conflict in spec.get('conflicts', []) or []:
        zone = conflict.get('visits_zone')
        types = set(conflict.get('robot_types', []) or [])
        if not zone or not types:
            continue
        in_zone = [j for j in jobs if job_zone_steps(j, world, zone, object_locations)]
        typed = [i for i, r in enumerate(robots) if r.robot_type in types]
        name = str(conflict.get('name', f'conflict_{zone}'))
        for a, ja in enumerate(in_zone):
            for jb in in_zone[a + 1:]:
                for i in typed:
                    for k in typed:
                        if i == k:
                            continue
                        if not (walks[ja.index][i].feasible and walks[jb.index][k].feasible):
                            continue
                        rows.append(SideConstraint(
                            name=name,
                            coeffs={(ja.index, i): 1.0, (jb.index, k): 1.0},
                            bound=1.0,
                        ))
    return rows


def build_interference_zones(
    jobs: Sequence[Job],
    walks: List[List[StepDurations]],
    world: WorldModel,
    spec: Dict[str, Any],
    object_locations: Optional[ObjectLocations] = None,
) -> List[InterferenceZone]:
    """Interference zones that at least two jobs visit."""
    zones: List[InterferenceZone] = []
    for z in spec.get('interference_zones', []) or []:
        zone = z.get('visits_zone')
        delays = [float(v) for v in (z.get('delay_s') or [])]
        if not zone or not delays or max(delays) <= 0.0:
            continue
        members = {}
        for job in jobs:
            steps = job_zone_steps(job, world, zone, object_locations)
            robots = tuple(i for i, w in enumerate(walks[job.index]) if w.feasible)
            if steps and robots:
                members[job.index] = (steps[0], robots)
        if len(members) >= 2:
            zones.append(InterferenceZone(name=str(z.get('name', zone)),
                                          jobs=members, delay_s=delays))
    return zones
