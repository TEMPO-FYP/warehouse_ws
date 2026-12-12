"""
Machine-readable skill facts (preconditions / effects) from ``master_skills.json``.

Each skill declares the facts it ``requires``, ``adds`` and ``removes``. A fact
has a ``scope``:

* ``robot`` - state carried by the robot ("robot is at L", "robot is holding X").
  If one step adds such a fact and a later step requires it, both steps must
  run on the same robot.
* ``world`` - state left in the environment ("X is at L"). Any robot can use it.

``default: true`` marks robot facts every free robot already has ("robot is
idle"); they never bind steps together. ``payload: true`` marks the fact that
means the robot is carrying the object (used for the summed payload check).

Fact ``args`` name the skill's ``inputs``; ``*`` matches any value. For a
concrete subtask the args are replaced by the subtask's argument values.
"""

from dataclasses import dataclass
import functools
import json
import os
from typing import Any, Dict, List, Optional, Tuple

from solver_node.world_model import _share_path

WILDCARD = '*'
SCOPES = ('robot', 'world')

_SRC_FALLBACK_SKILLS = os.path.normpath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        '..', '..', 'llm_planner', 'knowledge_base', 'master_skills.json',
    )
)


class SkillFactsError(ValueError):
    """The skill file is missing or has an invalid ``facts`` block."""


@dataclass(frozen=True)
class FactTemplate:
    """A fact as declared in the skill file (args are skill input names)."""

    name: str
    args: Tuple[str, ...]
    scope: str
    default: bool = False
    payload: bool = False


@dataclass(frozen=True)
class Fact:
    """A fact instantiated for one subtask (args are concrete values or ``*``)."""

    name: str
    args: Tuple[str, ...]
    scope: str
    default: bool = False
    payload: bool = False

    @property
    def binding(self) -> bool:
        """Robot-scope, non-default facts bind the steps that add and require them."""
        return self.scope == 'robot' and not self.default

    def matches(self, other: 'Fact') -> bool:
        """Return True for the same name and pairwise-equal args (``*`` matches anything)."""
        if self.name != other.name or len(self.args) != len(other.args):
            return False
        return all(a == b or WILDCARD in (a, b) for a, b in zip(self.args, other.args))


@dataclass(frozen=True)
class SkillFacts:
    """The requires / adds / removes templates of one skill."""

    skill_id: str
    inputs: Tuple[str, ...]
    requires: Tuple[FactTemplate, ...] = ()
    adds: Tuple[FactTemplate, ...] = ()
    removes: Tuple[FactTemplate, ...] = ()


@dataclass(frozen=True)
class StepFacts:
    """The instantiated facts of one subtask."""

    requires: Tuple[Fact, ...] = ()
    adds: Tuple[Fact, ...] = ()
    removes: Tuple[Fact, ...] = ()


SkillTable = Dict[str, SkillFacts]


def resolve_skills_path(explicit: str = '') -> Optional[str]:
    """Locate master_skills.json (explicit path, ament share, then source tree)."""
    candidates = [
        explicit,
        _share_path('llm_planner', 'knowledge_base', 'master_skills.json'),
        _SRC_FALLBACK_SKILLS,
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


def _parse_template(raw: Any, skill_id: str, inputs: Tuple[str, ...]) -> FactTemplate:
    if not isinstance(raw, dict) or not raw.get('name'):
        raise SkillFactsError(f"{skill_id}: every fact needs a 'name' ({raw!r}).")
    scope = raw.get('scope')
    if scope not in SCOPES:
        raise SkillFactsError(f"{skill_id}: fact '{raw['name']}' has scope {scope!r}; "
                              f'expected one of {SCOPES}.')
    args = tuple(str(a) for a in raw.get('args', []) or [])
    unknown = [a for a in args if a != WILDCARD and a not in inputs]
    if unknown:
        raise SkillFactsError(f"{skill_id}: fact '{raw['name']}' uses args {unknown} "
                              f'that are not skill inputs {list(inputs)}.')
    return FactTemplate(
        name=str(raw['name']),
        args=args,
        scope=scope,
        default=bool(raw.get('default', False)),
        payload=bool(raw.get('payload', False)),
    )


def parse_skill_table(data: Dict[str, Any]) -> SkillTable:
    """Build a skill table from the parsed JSON of a skill file."""
    table: SkillTable = {}
    for skill in data.get('skills', []) or []:
        skill_id = str(skill['skill_id'])
        inputs = tuple(str(i) for i in skill.get('inputs', []) or [])
        facts = skill.get('facts', {}) or {}
        table[skill_id] = SkillFacts(
            skill_id=skill_id,
            inputs=inputs,
            **{key: tuple(_parse_template(f, skill_id, inputs) for f in facts.get(key, []) or [])
               for key in ('requires', 'adds', 'removes')},
        )
    return table


@functools.lru_cache(maxsize=8)
def _load_cached(path: str) -> SkillTable:
    with open(path, 'r', encoding='utf-8') as f:
        return parse_skill_table(json.load(f))


def load_skill_table(path: str = '') -> SkillTable:
    """Load the skill table (cached per path)."""
    resolved = resolve_skills_path(path)
    if resolved is None:
        raise SkillFactsError('master_skills.json not found (needed for skill facts).')
    return _load_cached(resolved)


def _instantiate(t: FactTemplate, args: Dict[str, Any]) -> Fact:
    values = tuple(WILDCARD if a == WILDCARD else str(args.get(a, WILDCARD)) for a in t.args)
    return Fact(t.name, values, t.scope, t.default, t.payload)


def step_facts(subtask: Dict[str, Any], table: SkillTable) -> StepFacts:
    """Instantiate the facts of a subtask. Unknown skills have no facts."""
    skills = subtask.get('required_skills', []) or []
    skill = table.get(skills[0]) if skills else None
    if skill is None:
        return StepFacts()
    args = subtask.get('args', {}) or {}
    return StepFacts(
        requires=tuple(_instantiate(t, args) for t in skill.requires),
        adds=tuple(_instantiate(t, args) for t in skill.adds),
        removes=tuple(_instantiate(t, args) for t in skill.removes),
    )


def payload_changes(facts: StepFacts) -> Tuple[List[str], List[str]]:
    """Objects that a step starts / stops carrying (from ``payload`` facts)."""
    picked = [f.args[0] for f in facts.adds if f.payload and f.args]
    dropped = [f.args[0] for f in facts.removes if f.payload and f.args]
    return picked, dropped
