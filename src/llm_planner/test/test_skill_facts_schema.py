"""Schema checks for the machine-readable skill facts in master_skills.json."""

import json
import os

KB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'knowledge_base')


def _skills():
    with open(os.path.join(KB, 'master_skills.json'), encoding='utf-8') as f:
        return json.load(f)['skills']


def test_every_skill_has_valid_facts():
    for skill in _skills():
        facts = skill.get('facts')
        assert isinstance(facts, dict), f"{skill['skill_id']} has no facts block"
        assert set(facts) <= {'requires', 'adds', 'removes'}
        assert any(facts.get(k) for k in ('requires', 'adds', 'removes'))
        for key in ('requires', 'adds', 'removes'):
            for fact in facts.get(key, []):
                assert fact.get('name'), skill['skill_id']
                assert fact.get('scope') in ('robot', 'world'), skill['skill_id']
                for arg in fact.get('args', []):
                    assert arg == '*' or arg in skill['inputs'], (skill['skill_id'], arg)


def test_text_preconditions_and_effects_are_kept():
    for skill in _skills():
        assert isinstance(skill['preconditions'], list)
        assert isinstance(skill['effects'], list)
        assert all(isinstance(x, str) for x in skill['preconditions'] + skill['effects'])


def test_exactly_one_payload_fact_name():
    names = {f['name'] for s in _skills() for k in ('requires', 'adds', 'removes')
             for f in s['facts'].get(k, []) if f.get('payload')}
    assert names == {'holding'}
