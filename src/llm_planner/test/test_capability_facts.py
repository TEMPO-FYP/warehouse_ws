"""Tests for the capability check of the Stage 2 IA/TA count (capability_facts + validator)."""

from llm_planner.capability_facts import (
    load_environment_requirements,
    requirement_rules,
    rule_applies,
    subtask_places,
)
from llm_planner.scene_graph_grounder import load_scene_graph
from llm_planner.taxonomy_validator import match_jobs_to_robots, validate_against_plan


def _leg(first_id, obj, src, dst):
    ids = [f"T{first_id + i}" for i in range(4)]
    return [
        {"id": ids[0], "required_skills": ["navigate_to"], "args": {"location": src},
         "dependencies": []},
        {"id": ids[1], "required_skills": ["pick"], "args": {"object": obj},
         "dependencies": [ids[0]]},
        {"id": ids[2], "required_skills": ["navigate_to"], "args": {"location": dst},
         "dependencies": [ids[1]]},
        {"id": ids[3], "required_skills": ["place"], "args": {"object": obj, "location": dst},
         "dependencies": [ids[2]]},
    ]


# Block 9 is on the mezzanine, block 3 on the ground floor; both go to the belt.
ONE_UPSTAIRS = (_leg(1, "test_block_9", "test_pedestal_9", "conveyor_belt")
                + _leg(5, "test_block_3", "test_pedestal_3", "conveyor_belt"))
# Blocks 9 and 10 are both on the mezzanine.
TWO_UPSTAIRS = (_leg(1, "test_block_9", "test_pedestal_9", "conveyor_belt")
                + _leg(5, "test_block_10", "test_pedestal_10", "conveyor_belt"))
METADATA = {f"test_block_{n}": {"parent_location": f"test_pedestal_{n}"} for n in (3, 9, 10)}


def _fleet(with_ramp_robot=True):
    husky = {"count": 1, "payload_capacity_kg": 5.0, "speed_m_s": 1.0}
    fleet = {"husky_ur5e_flat": dict(husky, capabilities=["navigation", "manipulation"])}
    if with_ramp_robot:
        fleet["husky_ur5e"] = dict(husky, capabilities=["navigation", "manipulation",
                                                        "ramp_traversal"])
    else:
        fleet["husky_ur5e_flat"]["count"] = 2
    return fleet


def _output(th, dep="XD"):
    return {"output_classification": {"axes": {"robot_model": "ST", "task_model": "SR",
                                               "time_horizon": th, "dependency": dep},
                                      "subclass": f"{dep}[ST-SR-{th}]"}}


def _places(subtasks):
    return subtask_places(subtasks, load_scene_graph(), METADATA)


def test_requirements_file_has_the_ramp_rule():
    rules = requirement_rules(load_environment_requirements())
    assert any(r["capability"] == "ramp_traversal" for r in rules)


def test_rule_matchers():
    assert rule_applies({"route_between_levels": ["ground", "mezzanine"]},
                        {"ground", "mezzanine"}, set())
    assert not rule_applies({"route_between_levels": ["ground", "mezzanine"]}, {"ground"}, set())
    assert rule_applies({"visits_zone": "z"}, set(), {"z"})
    assert not rule_applies({"other": 1}, {"ground", "mezzanine"}, {"z"})


def test_subtask_places_floors():
    places = _places(ONE_UPSTAIRS)
    assert places["T1"]["floor"] == "mezzanine"          # navigate to pedestal 9
    assert places["T2"]["floor"] == "mezzanine"          # pick block 9 there
    assert places["T3"] == {"zone": "conveyor_station", "floor": "ground"}
    assert places["T6"]["floor"] == "ground"             # pick block 3


def test_pick_after_a_handoff_is_where_the_object_was_placed():
    subtasks = (_leg(1, "test_block_9", "test_pedestal_9", "conveyor_belt")
                + _leg(5, "test_block_9", "conveyor_belt", "test_pedestal_3"))
    places = _places(subtasks)
    assert places["T2"]["floor"] == "mezzanine"
    assert places["T6"]["zone"] == "conveyor_station"    # picked from the belt


def test_one_upstairs_leg_still_gets_its_own_robot():
    fit = match_jobs_to_robots(ONE_UPSTAIRS, _fleet(), subtask_places=_places(ONE_UPSTAIRS))
    assert fit["jobs"] == 2 and fit["matched"] == 2
    assert validate_against_plan(_output("IA"), ONE_UPSTAIRS, _fleet(),
                                 subtask_places=_places(ONE_UPSTAIRS)) == []


def test_two_upstairs_legs_with_one_ramp_robot_are_time_extended():
    places = _places(TWO_UPSTAIRS)
    fit = match_jobs_to_robots(TWO_UPSTAIRS, _fleet(), subtask_places=places)
    assert fit["jobs"] == 2 and fit["matched"] == 1
    errs = validate_against_plan(_output("IA"), TWO_UPSTAIRS, _fleet(), subtask_places=places)
    assert errs and "ramp_traversal" in errs[0] and "-> TA" in errs[0]
    assert validate_against_plan(_output("TA"), TWO_UPSTAIRS, _fleet(),
                                 subtask_places=places) == []


def test_no_ramp_robot_leaves_the_upstairs_leg_unfit():
    fit = match_jobs_to_robots(ONE_UPSTAIRS, _fleet(with_ramp_robot=False),
                               subtask_places=_places(ONE_UPSTAIRS))
    assert fit["matched"] == 1
    assert len(fit["unfit"]) == 1


def test_without_places_no_rule_applies():
    fit = match_jobs_to_robots(TWO_UPSTAIRS, _fleet())
    assert fit["matched"] == 2
