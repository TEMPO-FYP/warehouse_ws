"""Unit tests for the skill facts loader."""

import pytest
from solver_node.skill_facts import (
    load_skill_table,
    parse_skill_table,
    payload_changes,
    SkillFactsError,
    step_facts,
)


def test_master_skills_have_facts():
    table = load_skill_table()
    assert {'navigate_to', 'pick', 'place'} <= set(table)
    for skill in table.values():
        assert skill.requires or skill.adds or skill.removes


def test_place_facts_are_instantiated_from_args():
    table = load_skill_table()
    facts = step_facts({'id': 'T4', 'required_skills': ['place'],
                        'args': {'object': 'red_box', 'location': 'origin'}}, table)
    names = {(f.name, f.args, f.scope) for f in facts.requires}
    assert ('holding', ('red_box',), 'robot') in names
    assert ('at', ('origin',), 'robot') in names
    assert [(f.name, f.args) for f in facts.adds] == [('object_at', ('red_box', 'origin'))]
    assert payload_changes(facts) == ([], ['red_box'])


def test_wildcard_matching():
    table = load_skill_table()
    nav = step_facts({'required_skills': ['navigate_to'], 'args': {'location': 'b'}}, table)
    at_a = step_facts({'required_skills': ['navigate_to'],
                       'args': {'location': 'a'}}, table).adds[0]
    assert nav.removes[0].matches(at_a)          # at(*) removes at(a)
    assert not nav.adds[0].matches(at_a)         # at(b) is not at(a)


def test_default_facts_do_not_bind():
    table = load_skill_table()
    nav = step_facts({'required_skills': ['navigate_to'], 'args': {'location': 'x'}}, table)
    assert all(not f.binding for f in nav.requires)
    assert all(f.binding for f in nav.adds)


@pytest.mark.parametrize('bad', [
    {'name': 'x', 'scope': 'robbot'},
    {'scope': 'robot'},
    {'name': 'x', 'scope': 'robot', 'args': ['not_an_input']},
])
def test_invalid_facts_are_rejected(bad):
    with pytest.raises(SkillFactsError):
        parse_skill_table({'skills': [{'skill_id': 's', 'inputs': ['object'],
                                       'facts': {'adds': [bad]}}]})


def test_unknown_skill_has_no_facts():
    assert step_facts({'required_skills': ['weld'], 'args': {}}, load_skill_table()).adds == ()
