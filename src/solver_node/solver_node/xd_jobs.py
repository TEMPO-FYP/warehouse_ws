"""
Split a Stage 1 subtask DAG into allocatable *jobs* for XD[ST-SR-IA].

A *job* is a set of subtasks that must run on one robot. The DAG's arrows only
say "before"; they do not say "same robot". We find the jobs from the skill
facts in ``master_skills.json`` (see :mod:`solver_node.skill_facts`):

* When step B **requires** a binding robot fact (e.g. ``at(shelf)``,
  ``holding(box)``), it relies on state that only the robot of the step that
  **added** it has, so both steps join one job. The producer is the nearest
  ancestor that adds the fact and is not cut off by a step that **removes** it.
* ``in_reach(X)`` is satisfied by ``at(L)`` when L is where X currently is
  (the location of the latest ``place(X, L)`` before the step, else the
  object's position in the world model).
* World facts (``object_at``) never bind: after ``place(block, belt)`` any
  robot that can reach the belt may continue - a handoff splits naturally
  (``in_reach`` is never satisfied by a step from before that ``place``).
* A step left alone that requires no binding fact (e.g. a trailing "return
  home" navigate) joins its successors' job if they all agree, else its single
  predecessor's job, else it is its own job (a pure navigation task).

Every DAG arrow between two different jobs is a *cross edge* (precedence).
Each job's steps follow one global topological order, so in-job order and cross
edges always point forward and the solver's timing rows cannot form a cycle.
"""

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
from solver_node.skill_facts import (
    Fact,
    load_skill_table,
    payload_changes,
    SkillTable,
    step_facts,
    StepFacts,
)
from solver_node.world_model import WorldModel

Edge = Tuple[str, str]
DEFAULT_REACH_MATCH_M = 2.0


class JobSplitError(ValueError):
    """The DAG cannot be split into jobs (e.g. an object is placed but never picked)."""


@dataclass
class Job:
    """One allocatable unit: an ordered list of subtasks run by a single robot."""

    index: int
    subtasks: List[Dict[str, Any]]
    objects: List[str] = field(default_factory=list)

    @property
    def subtask_ids(self) -> List[str]:
        return [st['id'] for st in self.subtasks]

    @property
    def label(self) -> str:
        return f'job_{self.index}' + (f"({','.join(self.objects)})" if self.objects else '')


@dataclass
class JobSplit:
    """Result of :func:`split_jobs`."""

    jobs: List[Job]
    cross_edges: List[Edge]
    order: List[str]                 # global topological order of all subtask ids
    job_of: Dict[str, int]           # subtask id -> job index
    object_locations: Dict[str, Dict[str, str]] = field(default_factory=dict)
    # subtask id -> {object: location} for objects moved by an earlier place


class _UnionFind:
    def __init__(self, items: List[str]) -> None:
        self.parent = {i: i for i in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        self.parent[self.find(b)] = self.find(a)


def split_jobs(
    subtasks: List[Dict[str, Any]],
    skills: Optional[SkillTable] = None,
    world: Optional[WorldModel] = None,
    reach_match_m: float = DEFAULT_REACH_MATCH_M,
) -> JobSplit:
    """Group subtasks into jobs from skill facts and collect the cross-job edges."""
    skills = skills if skills is not None else load_skill_table()
    world = world or WorldModel()

    index = {st['id']: i for i, st in enumerate(subtasks)}
    by_id = {st['id']: st for st in subtasks}
    if len(by_id) != len(subtasks):
        raise JobSplitError('Subtask ids are not unique.')

    dag = nx.DiGraph()
    dag.add_nodes_from(index)
    for st in subtasks:
        for dep in st.get('dependencies', []) or []:
            if dep in by_id:
                dag.add_edge(dep, st['id'])
    if not nx.is_directed_acyclic_graph(dag):
        raise JobSplitError('Subtask dependencies contain a cycle.')
    order = list(nx.lexicographical_topological_sort(dag, key=lambda t: index[t]))
    rank = {t: k for k, t in enumerate(order)}
    for st in subtasks:
        skill = (st.get('required_skills') or [''])[0]
        sf = skills.get(skill)
        if sf is None or not (sf.requires or sf.adds or sf.removes):
            raise JobSplitError(
                f"Skill '{skill}' (subtask {st['id']}) has no facts in master_skills.json; "
                f'jobs cannot be formed.'
            )
    facts: Dict[str, StepFacts] = {t: step_facts(by_id[t], skills) for t in order}
    current_location, moved_by = _object_locations(dag, order, rank, facts)
    ancestors = {t: nx.ancestors(dag, t) for t in order}

    def satisfies(produced: Fact, required: Fact, step: str) -> bool:
        if required.binding and required.matches(produced):
            return True
        if required.name == 'at' and produced.name == 'at' and required.args and produced.args:
            a, b = world.position_of(required.args[0]), world.position_of(produced.args[0])
            return (a is not None and b is not None
                    and math.hypot(a[0] - b[0], a[1] - b[1]) <= reach_match_m)
        if required.name == 'in_reach' and produced.name == 'at' and required.args:
            return _location_holds(produced.args[0], required.args[0],
                                   current_location[step], world, reach_match_m)
        return False

    uf = _UnionFind(order)
    linked = set()
    for b in order:
        for req in facts[b].requires:
            if not (req.binding or req.name == 'in_reach'):
                continue
            producer = _nearest_producer(b, req, dag, ancestors, facts, satisfies,
                                         moved_by.get(b, {}), rank)
            if producer is not None:
                uf.union(producer, b)
                linked.update((producer, b))

    _check_payload_requirements(order, dag, facts, uf)
    group = _attach_free_steps(order, dag, facts, uf, linked)

    # Number jobs by their first step in the input order.
    first_seen: Dict[str, int] = {}
    for st in subtasks:
        first_seen.setdefault(group[st['id']], len(first_seen))
    job_index = {g: i for i, g in enumerate(sorted(first_seen, key=first_seen.get))}

    jobs = [Job(index=i, subtasks=[]) for i in range(len(job_index))]
    job_of: Dict[str, int] = {}
    for t in order:
        j = job_index[group[t]]
        jobs[j].subtasks.append(by_id[t])
        job_of[t] = j
        for obj in payload_changes(facts[t])[0]:
            if obj not in jobs[j].objects:
                jobs[j].objects.append(obj)

    cross = [(u, v) for u, v in dag.edges if job_of[u] != job_of[v]]
    cross.sort(key=lambda e: (index[e[1]], index[e[0]]))
    return JobSplit(jobs=jobs, cross_edges=cross, order=order, job_of=job_of,
                    object_locations={t: loc for t, loc in current_location.items() if loc})


def _nearest_producer(
    step: str,
    req: Fact,
    dag: nx.DiGraph,
    ancestors: Dict[str, set],
    facts: Dict[str, StepFacts],
    satisfies,
    moved_by: Dict[str, str],
    rank: Dict[str, int],
) -> Optional[str]:
    """
    Return the ancestor step whose robot fact ``step`` relies on for ``req``, if any.

    Candidates add a fact that satisfies ``req`` and are not cut off by a step
    that removes the fact on the way. For ``in_reach(X)`` a candidate must not
    come before the ``place`` that moved X to where it is now (a handoff: the
    next robot picks the object up). Among the remaining candidates the
    nearest one wins (fewest arrows; ties go to the later step).
    """
    cands: Dict[str, Fact] = {}
    for a in ancestors[step]:
        for fact in facts[a].adds:
            if fact.binding and satisfies(fact, req, step):
                cands[a] = fact
                break
    if req.name == 'in_reach' and req.args and req.args[0] in moved_by:
        mover = moved_by[req.args[0]]
        cands = {a: f for a, f in cands.items() if a != mover and a not in ancestors[mover]}
    between = {a: ancestors[step] & nx.descendants(dag, a) for a in cands}
    cands = {a: f for a, f in cands.items()
             if not any(rm.matches(f) for r in between[a] for rm in facts[r].removes)}
    cands = {a: f for a, f in cands.items() if not (between[a] & set(cands))}
    if not cands:
        return None
    rev = dag.reverse(copy=False)
    dist = nx.single_source_shortest_path_length(rev, step)
    return min(cands, key=lambda a: (dist.get(a, math.inf), -rank[a]))


def _attach_free_steps(
    order: List[str],
    dag: nx.DiGraph,
    facts: Dict[str, StepFacts],
    uf: _UnionFind,
    linked: set,
) -> Dict[str, str]:
    """Return the group of every step; lone steps with no binding needs join a neighbour."""
    group: Dict[str, str] = {t: uf.find(t) for t in order}
    free = {t for t in order if t not in linked
            and not any(r.binding for r in facts[t].requires)}
    resolved = set()
    for t in reversed(order):                     # successors first
        if t not in free:
            continue
        succ = list(dag.successors(t))
        if succ and all(s not in free or s in resolved for s in succ):
            groups = {group[s] for s in succ}
            if len(groups) == 1:
                group[t] = groups.pop()
                resolved.add(t)
    pos = {t: i for i, t in enumerate(order)}
    for t in order:                               # predecessors first
        if t in free and t not in resolved:
            preds = list(dag.predecessors(t))
            if preds:
                # Several predecessors (e.g. "return to the dock after both
                # placements"): ride with the latest one rather than taking
                # a robot of its own; the others get a cross edge to it.
                group[t] = group[max(preds, key=pos.get)]
                resolved.add(t)
    for t in reversed(order):                     # successors in several groups
        if t in free and t not in resolved:
            succ = list(dag.successors(t))
            if succ:
                group[t] = group[min(succ, key=pos.get)]
                resolved.add(t)
    return group


def _object_locations(
    dag: nx.DiGraph,
    order: List[str],
    rank: Dict[str, int],
    facts: Dict[str, StepFacts],
) -> Tuple[Dict[str, Dict[str, str]], Dict[str, Dict[str, str]]]:
    """
    Where each object is just before each step, from ancestor ``object_at`` facts.

    :return: ``(location, moved_by)``: step -> {object: location name} and
        step -> {object: id of the step that put it there}.
    """
    placed: Dict[str, List[Tuple[str, str]]] = {}
    for t in order:
        for f in facts[t].adds:
            if f.scope == 'world' and f.name == 'object_at' and len(f.args) == 2:
                placed.setdefault(t, []).append((f.args[0], f.args[1]))
    location: Dict[str, Dict[str, str]] = {}
    moved_by: Dict[str, Dict[str, str]] = {}
    for t in order:
        best: Dict[str, Tuple[int, str, str]] = {}
        for anc in nx.ancestors(dag, t):
            for obj, loc in placed.get(anc, []):
                if obj not in best or rank[anc] > best[obj][0]:
                    best[obj] = (rank[anc], loc, anc)
        location[t] = {obj: loc for obj, (_, loc, _) in best.items()}
        moved_by[t] = {obj: src for obj, (_, _, src) in best.items()}
    return location, moved_by


def _location_holds(
    location: str,
    obj: str,
    known: Dict[str, str],
    world: WorldModel,
    reach_match_m: float,
) -> bool:
    """Check that a robot ``at(location)`` can reach ``obj`` (unknown positions pass)."""
    if obj in known:
        if known[obj] == location:
            return True
        obj_xy = world.position_of(known[obj])
    else:
        obj_xy = world.position_of(obj)
    loc_xy = world.position_of(location)
    if obj_xy is None or loc_xy is None:
        return True
    return math.hypot(obj_xy[0] - loc_xy[0], obj_xy[1] - loc_xy[1]) <= reach_match_m


def _check_payload_requirements(
    order: List[str],
    dag: nx.DiGraph,
    facts: Dict[str, StepFacts],
    uf: _UnionFind,
) -> None:
    """Make sure a step that carries an object shares a job with the step that picked it."""
    for t in order:
        for req in facts[t].requires:
            if not req.payload:
                continue
            producers = [a for a in nx.ancestors(dag, t)
                         if uf.find(a) == uf.find(t)
                         and any(f.matches(req) for f in facts[a].adds)]
            if not producers:
                obj = req.args[0] if req.args else '?'
                raise JobSplitError(
                    f"{t} needs the robot to be carrying '{obj}', but no earlier step "
                    f"that it depends on picks '{obj}' up."
                )
