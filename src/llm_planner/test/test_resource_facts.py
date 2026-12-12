"""Tests for shared-resource facts given to Stage 2."""

import json

from llm_planner.resource_facts import (
    build_zone_index,
    compute_resource_facts,
    load_shared_resources,
    resource_coupling,
)
from llm_planner.scene_graph_grounder import load_scene_graph
from llm_planner.taxonomy_prompt_builder import build_taxonomy_prompt, TAXONOMY_SYSTEM_PROMPT


def _delivery(prefix, source, obj, dest):
    return [
        {'id': f'{prefix}1', 'required_skills': ['navigate_to'], 'args': {'location': source},
         'dependencies': []},
        {'id': f'{prefix}2', 'required_skills': ['pick'], 'args': {'object': obj},
         'dependencies': [f'{prefix}1']},
        {'id': f'{prefix}3', 'required_skills': ['navigate_to'], 'args': {'location': dest},
         'dependencies': [f'{prefix}2']},
        {'id': f'{prefix}4', 'required_skills': ['place'], 'args': {'object': obj, 'location': dest},
         'dependencies': [f'{prefix}3']},
    ]


SCENE = {'warehouse': {'zones': {
    'mezz': {'floor_level': 'mezzanine', 'fixtures': [{'id': 'ped_up'}]},
    'floor': {'floor_level': 'ground', 'fixtures': [
        {'id': 'ped_a', 'children': [{'id': 'box_a'}]},
        {'id': 'ped_b', 'children': [{'id': 'box_b'}]}]},
    'station': {'floor_level': 'ground', 'fixtures': [{'id': 'belt'}]},
}}}
SPEC = {
    'resources': [{'name': 'ramp', 'capacity': 1,
                   'used_when': {'route_between_levels': ['ground', 'mezzanine']}}],
    'interference_zones': [{'name': 'station', 'visits_zone': 'station', 'delay_s': [0, 10]}],
}


def test_zone_index_covers_nested_entities():
    index = build_zone_index(SCENE)
    assert index['box_a'] == 'floor' and index['belt'] == 'station' and index['mezz'] == 'mezz'


def test_two_floor_crossings_exceed_ramp_capacity():
    subtasks = _delivery('A', 'ped_a', 'box_a', 'ped_up') + _delivery('B', 'ped_b', 'box_b',
                                                                     'ped_up')
    facts = compute_resource_facts(subtasks, SCENE, SPEC)
    assert facts['resources'] == [{'name': 'ramp', 'capacity': 1, 'jobs_needing_it': 2,
                                   'exceeds_capacity': True}]
    assert resource_coupling(facts)


def test_one_crossing_and_station_congestion():
    subtasks = _delivery('A', 'ped_a', 'box_a', 'ped_up') + _delivery('B', 'ped_b', 'box_b',
                                                                     'belt')
    facts = compute_resource_facts(subtasks, SCENE, SPEC)
    assert facts['resources'][0]['exceeds_capacity'] is False
    assert facts['interference_zones'][0]['jobs_in_zone'] == 1
    assert not resource_coupling(facts)
    two = _delivery('A', 'ped_a', 'box_a', 'belt') + _delivery('B', 'ped_b', 'box_b', 'belt')
    facts = compute_resource_facts(two, SCENE, SPEC)
    assert facts['interference_zones'][0]['congested'] is True
    assert resource_coupling(facts)



def test_handoff_counts_each_leg_at_the_station():
    # box_a: ped_a -> belt (leg 1), then picked up again: belt -> ped_b (leg 2).
    subtasks = _delivery('A', 'ped_a', 'box_a', 'belt') + _delivery('B', 'belt', 'box_a', 'ped_b')
    facts = compute_resource_facts(subtasks, SCENE, SPEC)
    assert facts['interference_zones'][0]['jobs_in_zone'] == 2
    assert facts['interference_zones'][0]['congested'] is True



def test_single_robot_handoff_is_not_congested():
    subtasks = _delivery('A', 'ped_a', 'box_a', 'belt') + _delivery('B', 'belt', 'box_a', 'ped_b')
    facts = compute_resource_facts(subtasks, SCENE, SPEC, robot_count=1)
    assert facts['interference_zones'][0]['jobs_in_zone'] == 2
    assert facts['interference_zones'][0]['congested'] is False

def test_ramp_round_trip_needs_the_ramp_twice():
    # box_a goes up to the mezzanine and back down: two crossings of the ramp.
    subtasks = _delivery('A', 'ped_a', 'box_a', 'ped_up') + _delivery('B', 'ped_up', 'box_a',
                                                                     'ped_a')
    facts = compute_resource_facts(subtasks, SCENE, SPEC)
    assert facts['resources'][0]['jobs_needing_it'] == 2
    assert facts['resources'][0]['exceeds_capacity'] is True
    one = compute_resource_facts(subtasks, SCENE, SPEC, robot_count=1)
    assert one['resources'][0]['exceeds_capacity'] is False

def test_objects_metadata_zone_overrides_scene_lookup():
    subtasks = _delivery('A', 'ped_a', 'box_x', 'ped_up')
    facts = compute_resource_facts(subtasks, SCENE, SPEC,
                                   objects_metadata={'box_x': {'zone_id': 'floor'}})
    assert facts['resources'][0]['jobs_needing_it'] == 1


def test_shipped_spec_on_real_scene_graph():
    spec = load_shared_resources()
    assert [r['name'] for r in spec['resources']] == ['ramp']
    scene = load_scene_graph()
    subtasks = (_delivery('A', 'test_pedestal_1', 'test_block_1', 'test_pedestal_9')
                + _delivery('B', 'test_pedestal_3', 'test_block_3', 'test_pedestal_10'))
    facts = compute_resource_facts(subtasks, scene, spec)
    assert facts['resources'][0]['jobs_needing_it'] == 2
    assert facts['resources'][0]['exceeds_capacity'] is True


def test_prompt_includes_facts_only_when_given():
    subtasks = _delivery('A', 'ped_a', 'box_a', 'ped_up')
    facts = compute_resource_facts(subtasks, SCENE, SPEC)
    with_facts = build_taxonomy_prompt(subtasks, {}, {}, shared_resources=facts)
    assert '"shared_resources"' in with_facts
    assert json.dumps(facts['resources'][0]['name']) in with_facts
    without = build_taxonomy_prompt(subtasks, {}, {})
    # Exemplars may carry facts too; only the candidate adds one more occurrence.
    assert with_facts.count('"shared_resources"') == without.count('"shared_resources"') + 1
    assert 'exceeds_capacity = true' in TAXONOMY_SYSTEM_PROMPT    # step-4 rule
