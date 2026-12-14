"""
Capability matching between a robot and the steps it is asked to do.

Each robot type has a capability vector (``capabilities`` in
``robot_registry.json``). What one robot needs for one job comes from two
sources:

* the ``required_capabilities`` of each skill the robot performs
  (``master_skills.json``), and
* the ``capability_requirements`` rules of the environment
  (``environment_requirements.json``). A rule applies when the route of this
  robot for this job matches its ``when`` condition, e.g. the route goes
  between the ground floor and the mezzanine, so the robot needs
  ``ramp_traversal``.

The needs therefore belong to a (job, robot) pair, not to a job: a robot that
starts on the mezzanine does not use the ramp for a mezzanine-only job.
A robot can do the job only if its capabilities contain every need. The solver
code knows the matchers only (``route_between_levels``, ``visits_zone``), never
what a ramp is: a new rule is data, not code.
"""

import functools
import json
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from solver_node.skill_facts import resolve_skills_path
from solver_node.world_model import _share_path

_FILE = 'environment_requirements.json'
_SRC_FALLBACK = os.path.normpath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        '..', '..', 'llm_planner', 'knowledge_base', _FILE,
    )
)


def resolve_environment_requirements_path(explicit: str = '') -> Optional[str]:
    """Locate environment_requirements.json (explicit path, ament share, then source tree)."""
    candidates = [explicit, _share_path('llm_planner', 'knowledge_base', _FILE), _SRC_FALLBACK]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


@functools.lru_cache(maxsize=4)
def _load_json(path: str) -> Dict[str, Any]:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_environment_requirements(path: str = '') -> Dict[str, Any]:
    """Load environment_requirements.json, or an empty spec if it is not found."""
    resolved = resolve_environment_requirements_path(path)
    return dict(_load_json(resolved)) if resolved else {}


@functools.lru_cache(maxsize=4)
def _skill_capabilities_cached(path: str) -> Dict[str, Tuple[str, ...]]:
    data = _load_json(path)
    return {
        str(s.get('skill_id')): tuple(s.get('required_capabilities', []) or [])
        for s in data.get('skills', []) or [] if isinstance(s, dict) and s.get('skill_id')
    }


def skill_capabilities(path: str = '') -> Dict[str, Tuple[str, ...]]:
    """Map each skill id to its ``required_capabilities`` (empty if the file is not found)."""
    resolved = resolve_skills_path(path)
    return dict(_skill_capabilities_cached(resolved)) if resolved else {}


def rules_of(spec: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return the well-formed ``capability_requirements`` rules of a spec."""
    return [r for r in (spec or {}).get('capability_requirements', []) or []
            if isinstance(r, dict) and r.get('capability') and isinstance(r.get('when'), dict)]


def rule_applies(when: Dict[str, Any], levels: Iterable[str], zones: Iterable[str]) -> bool:
    """
    Check a rule's ``when`` against the levels and zones a route visits.

    * ``route_between_levels: [a, b]``: the route visits both ``a`` and ``b``.
    * ``visits_zone: z``: a step's target lies in zone ``z``.

    An unknown matcher never applies.
    """
    levels, zones = set(levels), set(zones)
    if 'route_between_levels' in when:
        wanted = set(when.get('route_between_levels') or [])
        return len(wanted) >= 2 and wanted <= levels
    if 'visits_zone' in when:
        return when.get('visits_zone') in zones
    return False


def missing_capabilities(
    robot_capabilities: Optional[Sequence[str]],
    step_skills: Iterable[str],
    levels: Iterable[str],
    zones: Iterable[str],
    rules: Sequence[Dict[str, Any]],
    skill_caps: Dict[str, Tuple[str, ...]],
) -> Tuple[List[str], str]:
    """
    Return ``(missing, why)``: the needed capabilities the robot does not have.

    ``robot_capabilities=None`` means unknown: nothing is missing (no check).
    ``why`` names the source of each missing capability (a skill or a rule).
    """
    if robot_capabilities is None:
        return [], ''
    has = set(robot_capabilities)
    sources: Dict[str, str] = {}
    for skill in step_skills:
        for cap in skill_caps.get(skill, ()):
            sources.setdefault(cap, f"skill '{skill}'")
    levels, zones = list(levels), list(zones)
    for rule in rules:
        if rule_applies(rule['when'], levels, zones):
            sources.setdefault(str(rule['capability']),
                               f"rule '{rule.get('name', rule['capability'])}': {rule['when']}")
    missing = sorted(c for c in sources if c not in has)
    return missing, '; '.join(f'{c} for {sources[c]}' for c in missing)
