"""
Capability facts: the zone and floor of each subtask.

Used by the capability check of the Stage 2 IA/TA count
(``taxonomy_validator.match_jobs_to_robots``).

A robot can take a job only if its ``capabilities`` (robot_registry.json)
contain what the job needs: the skills' capabilities (manipulation,
navigation) and every rule of ``environment_requirements.json`` that the job
matches (e.g. ``ramp_traversal`` when the job goes between the ground floor
and the mezzanine). solver_node applies the same rules to the exact route of
each robot. The planner does not know the robot positions, so here a rule
applies only when the job's own stops match it: a lower bound of the solver's
needs, the same convention as ``resource_facts.py``.
"""

import json
import os
from typing import Any, Dict, List, Optional

from llm_planner.config import get_knowledge_base_dir
from llm_planner.resource_facts import build_zone_index, zone_floors


def get_environment_requirements_file() -> str:
    return os.path.join(get_knowledge_base_dir(), "environment_requirements.json")


def load_environment_requirements(path: Optional[str] = None) -> Dict[str, Any]:
    """Load environment_requirements.json (empty spec if it does not exist)."""
    path = path or get_environment_requirements_file()
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def requirement_rules(spec: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return the well-formed ``capability_requirements`` rules of a spec."""
    return [r for r in (spec or {}).get("capability_requirements", []) or []
            if isinstance(r, dict) and r.get("capability") and isinstance(r.get("when"), dict)]


def rule_applies(when: Dict[str, Any], levels: set, zones: set) -> bool:
    """Check a rule's ``when`` (the matchers of solver_node.capabilities; unknown: no)."""
    if "route_between_levels" in when:
        wanted = set(when.get("route_between_levels") or [])
        return len(wanted) >= 2 and wanted <= set(levels)
    if "visits_zone" in when:
        return when.get("visits_zone") in set(zones)
    return False


def subtask_places(
    subtasks: List[Dict[str, Any]],
    scene_graph: Dict[str, Any],
    objects_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, Optional[str]]]:
    """
    Return ``{subtask id: {"zone": zone, "floor": floor}}`` for every subtask with a known place.

    ``navigate_to`` / ``place``: the zone of the ``location`` argument. ``pick``:
    where the object is at that point, i.e. the location of an earlier ``place``
    of it in the list (a handoff), else its Stage 0 zone / parent location.
    """
    zone_of = build_zone_index(scene_graph)
    floor_of = zone_floors(scene_graph)
    metadata = objects_metadata or {}
    last_place: Dict[str, str] = {}
    places: Dict[str, Dict[str, Optional[str]]] = {}
    for st in subtasks:
        if not isinstance(st, dict) or not st.get("id"):
            continue
        args = st.get("args", {}) or {}
        skill = (st.get("required_skills") or [""])[0]
        zone = None
        if skill == "pick" and args.get("object"):
            obj = args["object"]
            if obj in last_place:
                zone = zone_of.get(last_place[obj])
            else:
                meta = metadata.get(obj, {}) or {}
                zone = (meta.get("zone_id") or zone_of.get(meta.get("parent_location"))
                        or zone_of.get(obj))
        elif args.get("location"):
            zone = zone_of.get(args["location"])
            if skill == "place" and args.get("object"):
                last_place[args["object"]] = args["location"]
        if zone:
            places[st["id"]] = {"zone": zone, "floor": floor_of.get(zone, "ground")}
    return places
