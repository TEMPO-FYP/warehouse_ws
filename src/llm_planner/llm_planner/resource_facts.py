"""
resource_facts.py

Computes shared-resource facts for Stage 2 (taxonomy classification).

Some cross-schedule (XD) coupling comes from the environment, not from the
instruction: a single-lane ramp between floors, a congested station, two
robot types that must not share a zone. The LLM cannot see this in the DAG,
so the planner counts it in code and gives Stage 2 plain facts, for example

    {"resources": [{"name": "ramp", "capacity": 1, "jobs_needing_it": 2,
                    "exceeds_capacity": true}], ...}

The same file (knowledge_base/shared_resources.json) is read by solver_node,
so the label and the solver's rows come from the same data.

A "job" here is approximated per leg of a carried object: where it is picked
up and where it is put down; an object placed and picked up again (handoff)
starts a new leg (robot positions are not known to the planner, so these
counts are lower bounds of what the solver computes exactly).
"""

import json
import os
from typing import Any, Dict, List, Optional

from llm_planner.config import get_knowledge_base_dir


def get_shared_resources_file() -> str:
    return os.path.join(get_knowledge_base_dir(), "shared_resources.json")


def load_shared_resources(path: Optional[str] = None) -> Dict[str, Any]:
    """Loads shared_resources.json (empty spec if it does not exist)."""
    path = path or get_shared_resources_file()
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_zone_index(scene_graph: Dict[str, Any]) -> Dict[str, str]:
    """Maps every zone, aisle, fixture and object id in the scene graph to its zone id."""
    warehouse = scene_graph.get("warehouse", scene_graph)
    index: Dict[str, str] = {}

    def add(entity: Any, zone_id: str) -> None:
        if not isinstance(entity, dict):
            return
        if entity.get("id"):
            index.setdefault(entity["id"], zone_id)
        for child in entity.get("children", []) or []:
            add(child, zone_id)

    def fixtures(raw: Any) -> List[Any]:
        if isinstance(raw, dict):
            return list(raw.values())
        return list(raw or [])

    for zone_id, zone in (warehouse.get("zones", {}) or {}).items():
        index[zone_id] = zone_id
        for fixture in fixtures(zone.get("fixtures")):
            add(fixture, zone_id)
        for obj in zone.get("free_objects", []) or []:
            add(obj, zone_id)
        for aisle_id, aisle in (zone.get("aisles", {}) or {}).items():
            index[aisle_id] = zone_id
            for fixture in fixtures(aisle.get("fixtures")):
                add(fixture, zone_id)
    return index


def zone_floors(scene_graph: Dict[str, Any]) -> Dict[str, str]:
    """Maps zone id -> floor_level ("ground" when the zone does not say)."""
    warehouse = scene_graph.get("warehouse", scene_graph)
    return {
        zone_id: zone.get("floor_level", "ground")
        for zone_id, zone in (warehouse.get("zones", {}) or {}).items()
    }


def _carries(
    subtasks: List[Dict[str, Any]],
    zone_of: Dict[str, str],
    objects_metadata: Dict[str, Any],
) -> List[Dict[str, Optional[str]]]:
    """
    One entry per leg (job): a carried object's source zone and destination zone.

    A ``place`` with a location ends the object's current leg. A later ``pick``
    of the same object starts a new leg from where it was placed (for example a
    handoff via the conveyor belt), so every stop of the object is counted.
    """
    legs: List[Dict[str, Optional[str]]] = []
    current: Dict[str, Dict[str, Optional[str]]] = {}
    last_zone: Dict[str, Optional[str]] = {}
    for st in subtasks:
        args = st.get("args", {}) or {}
        obj = args.get("object")
        if not obj:
            continue
        skills = st.get("required_skills", []) or []
        entry = current.get(obj)
        if entry is None or ("pick" in skills and entry["destination"] is not None):
            if obj in last_zone:
                source = last_zone[obj]
            else:
                meta = objects_metadata.get(obj, {}) or {}
                source = meta.get("zone_id") or zone_of.get(meta.get("parent_location")) \
                    or zone_of.get(obj)
            entry = {"object": obj, "source": source, "destination": None}
            current[obj] = entry
            legs.append(entry)
        if args.get("location") and "pick" not in skills:
            entry["destination"] = zone_of.get(args["location"])
            last_zone[obj] = entry["destination"]
    return legs


def compute_resource_facts(
    subtasks: List[Dict[str, Any]],
    scene_graph: Dict[str, Any],
    shared_resources: Optional[Dict[str, Any]] = None,
    objects_metadata: Optional[Dict[str, Any]] = None,
    robot_count: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Counts, for every declared shared resource, conflict and interference zone,
    how many legs (jobs) of this mission need it. A leg ends at each place of an
    object, so a handoff counts as two jobs, as in the solver's job split.
    The flags compare at most ``robot_count`` jobs (the robots able to carry):
    one robot cannot contend with itself, so with a single robot nothing is
    congested or over capacity even if its legs visit the zone twice.
    """
    spec = shared_resources if shared_resources is not None else load_shared_resources()
    zone_of = build_zone_index(scene_graph)
    floor_of_zone = zone_floors(scene_graph)
    carries = _carries(subtasks, zone_of, objects_metadata or {})

    def in_zone(zone: str) -> int:
        return sum(1 for c in carries if zone in (c["source"], c["destination"]))

    def contending(n: int) -> int:
        return n if robot_count is None else min(n, robot_count)

    def crossing(levels: List[str]) -> int:
        count = 0
        for c in carries:
            a = floor_of_zone.get(c["source"] or "")
            b = floor_of_zone.get(c["destination"] or "")
            if a and b and a != b and a in levels and b in levels:
                count += 1
        return count

    facts: Dict[str, Any] = {"resources": [], "interference_zones": [], "conflicts": []}
    for res in spec.get("resources", []) or []:
        rule = res.get("used_when", {}) or {}
        if "route_between_levels" in rule:
            needing = crossing(list(rule["route_between_levels"]))
        elif "visits_zone" in rule:
            needing = in_zone(rule["visits_zone"])
        else:
            continue
        capacity = int(res.get("capacity", 0) or 0)
        facts["resources"].append({
            "name": res.get("name"),
            "capacity": capacity,
            "jobs_needing_it": needing,
            "exceeds_capacity": capacity > 0 and contending(needing) > capacity,
        })
    for zone in spec.get("interference_zones", []) or []:
        n = in_zone(zone.get("visits_zone", ""))
        facts["interference_zones"].append({
            "name": zone.get("name"),
            "zone": zone.get("visits_zone"),
            "jobs_in_zone": n,
            "congested": contending(n) >= 2,
        })
    for conflict in spec.get("conflicts", []) or []:
        facts["conflicts"].append({
            "name": conflict.get("name"),
            "zone": conflict.get("visits_zone"),
            "robot_types": list(conflict.get("robot_types", []) or []),
            "jobs_in_zone": in_zone(conflict.get("visits_zone", "")),
        })
    return facts


def resource_coupling(facts: Dict[str, Any]) -> bool:
    """True if the facts show environment-level cross-schedule coupling."""
    return any(r.get("exceeds_capacity") for r in facts.get("resources", [])) or any(
        z.get("congested") for z in facts.get("interference_zones", [])
    )
