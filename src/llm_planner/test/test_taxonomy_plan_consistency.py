"""Tests for checking a taxonomy classification against the subtask DAG it classifies."""

import json
from unittest.mock import MagicMock, patch

from llm_planner.taxonomy_classifier import TaxonomyClassifier
from llm_planner.taxonomy_prompt_builder import load_taxonomy_exemplars
from llm_planner.taxonomy_validator import (
    assign_jobs,
    assign_legs,
    cross_leg_dependencies,
    match_jobs_to_robots,
    validate_against_plan,
)


def _leg(first_id, obj, src, dst, dep=None):
    """Build a navigate-pick-navigate-place leg; `dep` gates its first subtask."""
    n = first_id
    ids = [f"T{n + i}" for i in range(4)]
    return [
        {"id": ids[0], "required_skills": ["navigate_to"], "args": {"location": src},
         "dependencies": [dep] if dep else []},
        {"id": ids[1], "required_skills": ["pick"], "args": {"object": obj},
         "dependencies": [ids[0]]},
        {"id": ids[2], "required_skills": ["navigate_to"], "args": {"location": dst},
         "dependencies": [ids[1]]},
        {"id": ids[3], "required_skills": ["place"], "args": {"object": obj, "location": dst},
         "dependencies": [ids[2]]},
    ]


# "Move the block on pedestal 3 onto the belt. After that, take the block from
# pedestal 6 and put it on pedestal 3." as the planner decomposed it.
CLEAR_THEN_FILL = (
    _leg(1, "test_block_3", "test_pedestal_3", "conveyor_belt")
    + _leg(5, "test_block_6", "test_pedestal_6", "test_pedestal_3", dep="T4")
)
TWO_INDEPENDENT = (
    _leg(1, "test_block_4", "test_pedestal_4", "conveyor_belt")
    + _leg(5, "test_block_6", "test_pedestal_6", "conveyor_belt")
)


def _output(th, dep):
    return {"output_classification": {"axes": {"robot_model": "ST", "task_model": "SR",
                                               "time_horizon": th, "dependency": dep},
                                      "subclass": f"{dep}[ST-SR-{th}]"}}


def test_legs_split_by_pick_and_place_even_when_chained_end_to_end():
    legs = assign_legs(CLEAR_THEN_FILL)
    assert {legs[t] for t in ("T1", "T2", "T3", "T4")} == {0}
    assert {legs[t] for t in ("T5", "T6", "T7", "T8")} == {1}
    assert cross_leg_dependencies(CLEAR_THEN_FILL) == [("T5", "T4")]
    assert cross_leg_dependencies(TWO_INDEPENDENT) == []


def test_nd_is_rejected_when_legs_are_linked_but_allowed_when_they_are_not():
    errs = validate_against_plan(_output("IA", "ND"), CLEAR_THEN_FILL)
    assert len(errs) == 1 and "T5 depends on T4" in errs[0]
    assert validate_against_plan(_output("IA", "ND"), TWO_INDEPENDENT) == []
    assert validate_against_plan(_output("IA", "XD"), CLEAR_THEN_FILL) == []
    assert validate_against_plan(_output("TA", "ID"), CLEAR_THEN_FILL) == []


def test_ia_with_id_is_rejected():
    errs = validate_against_plan(_output("IA", "ID"), CLEAR_THEN_FILL)
    assert len(errs) == 1 and "'IA' with 'ID'" in errs[0]


def test_every_exemplar_is_consistent_with_its_own_plan():
    for ex in load_taxonomy_exemplars():
        out = {"output_classification": ex["output_classification"]}
        errs = validate_against_plan(out, ex["input"]["subtasks"], ex["input"]["fleet"],
                                     ex["input"].get("shared_resources"),
                                     ex["input"].get("objects"))
        assert errs == [], (ex["id"], errs)


@patch("llm_planner.taxonomy_classifier.call_llm_chat")
def test_classifier_retries_when_nd_contradicts_the_plan(mock_call_llm):
    cot = {f"step_{i}_{k}": "reasoning text" for i, k in
           enumerate(["robot_model", "task_model", "time_horizon", "dependency"], 1)}
    wrong = dict(_output("IA", "ND"), chain_of_thought=cot)
    right = dict(_output("IA", "XD"), chain_of_thought=cot)
    mock_call_llm.side_effect = [json.dumps(wrong), json.dumps(right)]
    classifier = TaxonomyClassifier(axes_data={"axes": {}, "subclasses": {}}, exemplars=[],
                                    client=MagicMock(), max_retries=3)
    result = classifier.classify(subtasks=CLEAR_THEN_FILL,
                                 fleet={"husky_ur5e": {"count": 2}},
                                 objects={"test_block_3": {"weight_kg": 0.08}})
    assert result.subclass == "XD[ST-SR-IA]"
    assert result.attempts == 2
    feedback = mock_call_llm.call_args_list[1][0][1][-1]["content"]
    assert "T5 depends on T4" in feedback


def test_time_horizon_must_follow_the_leg_count():
    two = {"husky_ur5e": {"count": 2, "capabilities": ["navigation", "manipulation"]}}
    one = {"husky_ur5e": {"count": 1, "capabilities": ["navigation", "manipulation"]},
           "husky_a200": {"count": 3, "capabilities": ["navigation"]}}
    # The ID run seen in the node: step 3 counted 2 <= 2 -> IA, but the axes said TA.
    # It also said ID although 2 robots can do the dependent legs (step 3e -> XD).
    errs = validate_against_plan(_output("TA", "ID"), CLEAR_THEN_FILL, two)
    assert len(errs) == 2 and "2 <= 2 -> IA" in errs[0] and "step 3e" in errs[1]
    assert validate_against_plan(_output("IA", "XD"), CLEAR_THEN_FILL, two) == []
    # One manipulator (navigation-only robots do not count): 2 legs > 1 -> TA.
    assert validate_against_plan(_output("TA", "ID"), CLEAR_THEN_FILL, one) == []
    errs = validate_against_plan(_output("IA", "XD"), CLEAR_THEN_FILL, one)
    assert len(errs) == 1 and "2 > 1 -> TA" in errs[0]


def test_over_capacity_shared_resource_is_xd_not_ta():
    """Two mezzanine legs, 2 robots, a capacity-1 ramp: the robots take turns -> XD, still IA."""
    two = {"husky_ur5e": {"count": 2, "capabilities": ["navigation", "manipulation"]}}
    ramp = {"resources": [{"name": "ramp", "capacity": 1, "jobs_needing_it": 2,
                           "exceeds_capacity": True}]}
    assert validate_against_plan(_output("IA", "XD"), TWO_INDEPENDENT, two, ramp) == []
    errs = validate_against_plan(_output("TA", "XD"), TWO_INDEPENDENT, two, ramp)
    assert len(errs) == 1 and "2 <= 2 -> IA" in errs[0]
    errs = validate_against_plan(_output("IA", "ND"), TWO_INDEPENDENT, two, ramp)
    assert len(errs) == 1 and "exceeds_capacity" in errs[0]


TWO_HUSKIES = {"husky_ur5e": {"count": 2, "capabilities": ["navigation", "manipulation"]}}
DOCK_AFTER_BOTH = TWO_INDEPENDENT + [
    {"id": "T9", "required_skills": ["navigate_to"], "args": {"location": "dock"},
     "dependencies": ["T4", "T8"]}]
INSPECT_TOO = TWO_INDEPENDENT + [
    {"id": "T9", "required_skills": ["navigate_to"], "args": {"location": "inspection"},
     "dependencies": []}]


def test_navigate_after_both_legs_rides_with_a_leg():
    """Same split as the XD solver: the dock trip is not a third robot slot."""
    jobs = assign_jobs(DOCK_AFTER_BOTH)
    assert len(set(jobs.values())) == 2 and jobs["T9"] == jobs["T8"]
    assert validate_against_plan(_output("IA", "XD"), DOCK_AFTER_BOTH, TWO_HUSKIES) == []


def test_navigate_linked_to_no_leg_needs_its_own_robot():
    jobs = assign_jobs(INSPECT_TOO)
    assert len(set(jobs.values())) == 3 and jobs["T9"] == "extra0"
    errs = validate_against_plan(_output("IA", "ND"), INSPECT_TOO, TWO_HUSKIES)
    assert len(errs) == 1 and "3 > 2 -> TA" in errs[0]


HUSKY = {"capabilities": ["navigation", "manipulation"], "payload_capacity_kg": 5.0}
B1Z1 = {"capabilities": ["navigation", "manipulation"], "payload_capacity_kg": 10.0}
ARM = {"capabilities": ["manipulation"], "payload_capacity_kg": 15.0}
CARGO = {"capabilities": ["navigation"], "payload_capacity_kg": 20.0}


def test_a_robot_too_weak_for_the_object_does_not_count():
    """7 kg blocks: only the B1Z1 can lift them, so 2 legs need 2 turns -> TA."""
    fleet = {"husky_ur5e": dict(HUSKY, count=1), "b1z1": dict(B1Z1, count=1)}
    heavy = {"test_block_4": {"weight_kg": 7.0}, "test_block_6": {"weight_kg": 7.0}}
    fit = match_jobs_to_robots(TWO_INDEPENDENT, fleet, heavy)
    assert fit["jobs"] == 2 and fit["matched"] == 1
    errs = validate_against_plan(_output("IA", "ND"), TWO_INDEPENDENT, fleet, None, heavy)
    assert len(errs) == 1 and "2 > 1 -> TA" in errs[0]
    # One light, one heavy block: each robot takes one -> IA.
    mixed = dict(heavy, test_block_4={"weight_kg": 1.0})
    assert validate_against_plan(_output("IA", "ND"), TWO_INDEPENDENT, fleet, None,
                                 mixed) == []
    # Weights unknown: payload is not checked.
    assert validate_against_plan(_output("IA", "ND"), TWO_INDEPENDENT, fleet) == []


def test_a_stationary_arm_does_not_count_for_legs_that_travel():
    fleet = {"husky_ur5e": dict(HUSKY, count=1), "bcr_arm": dict(ARM, count=1)}
    assert match_jobs_to_robots(TWO_INDEPENDENT, fleet)["matched"] == 1
    errs = validate_against_plan(_output("IA", "ND"), TWO_INDEPENDENT, fleet)
    assert len(errs) == 1 and "2 > 1 -> TA" in errs[0]


def test_a_navigation_only_task_can_go_to_a_navigation_only_robot():
    fleet = {"husky_ur5e": dict(HUSKY, count=2), "husky_a200": dict(CARGO, count=1)}
    fit = match_jobs_to_robots(INSPECT_TOO, fleet)
    assert fit == {"jobs": 3, "matched": 3, "robots": 3, "unfit": []}
    assert validate_against_plan(_output("IA", "ND"), INSPECT_TOO, fleet) == []


def test_nd_is_rejected_when_timing_or_a_shared_resource_couples_the_legs():
    """plan_014 style: no dependency between the legs, but they must start together."""
    timed = [dict(t) for t in TWO_INDEPENDENT]
    timed[7] = dict(timed[7], temporal_constraints=[{"type": "same_time", "with": "T4"}])
    errs = validate_against_plan(_output("IA", "ND"), timed, TWO_HUSKIES)
    assert len(errs) == 1 and "T8 with T4" in errs[0]
    assert validate_against_plan(_output("IA", "XD"), timed, TWO_HUSKIES) == []

    busy = {"resources": [], "interference_zones": [
        {"name": "conveyor_station", "jobs_in_zone": 2, "congested": True}]}
    errs = validate_against_plan(_output("IA", "ND"), TWO_INDEPENDENT, TWO_HUSKIES, busy)
    assert len(errs) == 1 and "congested" in errs[0]
    assert validate_against_plan(_output("IA", "XD"), TWO_INDEPENDENT, TWO_HUSKIES,
                                 busy) == []
    busy["interference_zones"][0]["congested"] = False
    assert validate_against_plan(_output("IA", "ND"), TWO_INDEPENDENT, TWO_HUSKIES,
                                 busy) == []


def test_ta_chain_over_two_robots_is_xd_not_id():
    """3 chained legs, 2 robots: legs are spread over both robots, so the chain is XD."""
    chain = (_leg(1, "b1", "test_pedestal_1", "conveyor_belt")
             + _leg(5, "b2", "test_pedestal_2", "conveyor_belt", dep="T4")
             + _leg(9, "b3", "test_pedestal_3", "conveyor_belt", dep="T8"))
    two = {"husky_ur5e": {"count": 2, "capabilities": ["navigation", "manipulation"]}}
    one = {"husky_ur5e": {"count": 1, "capabilities": ["navigation", "manipulation"]}}
    errs = validate_against_plan(_output("TA", "ID"), chain, two)
    assert len(errs) == 1 and "step 3e" in errs[0]
    assert validate_against_plan(_output("TA", "XD"), chain, two) == []
    assert validate_against_plan(_output("TA", "ID"), chain, one) == []
