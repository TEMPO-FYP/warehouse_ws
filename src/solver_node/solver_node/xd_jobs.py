"""
Split a Stage 1 subtask DAG into allocatable *jobs* for XD[ST-SR-IA].

A *job* is the run of subtasks one robot must execute itself because it is
carrying an object through them: ``navigate_to -> pick(X) -> navigate_to ->
place(X)``. Under ND, every connected chain is one job (see
``lsap_solver.extract_task_chains``). Under XD, an arrow may instead link two
different robots' jobs ("place blue only after red is placed"); such arrows are
kept as *cross edges* and become precedence constraints in the solver.

Job-forming rule:

1. ``pick(X)`` and ``place(X)`` belong to object X's job.
2. A ``navigate_to`` (or any step without an object) joins the job of its
   successors when they all belong to the same job (resolved backwards along
   the DAG). Failing that, it joins the job of its single predecessor (e.g. a
   trailing "return home"). Failing that, it forms its own single-step job
   (a pure navigation task).
3. Every DAG edge whose endpoints lie in different jobs is a cross edge.

Each job's steps are ordered by one global topological order of the whole DAG,
so in-job order and cross edges always point "forward" and can never form a
cycle in the solver's timing constraints.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

Edge = Tuple[str, str]


class JobSplitError(ValueError):
    """The DAG cannot be split into carry jobs (e.g. an object is picked twice)."""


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


def _skill(subtask: Dict[str, Any]) -> str:
    skills = subtask.get('required_skills', []) or []
    return skills[0] if skills else ''


def _object(subtask: Dict[str, Any]) -> Optional[str]:
    if _skill(subtask) not in ('pick', 'place'):
        return None
    obj = (subtask.get('args', {}) or {}).get('object')
    return str(obj) if obj else None


def split_jobs(subtasks: List[Dict[str, Any]]) -> JobSplit:
    """Group subtasks into carry jobs and collect the cross-job dependency edges."""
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

    # Rule 1: picks and places, keyed by object.
    key_of: Dict[str, str] = {}
    pick_of: Dict[str, str] = {}
    place_of: Dict[str, str] = {}
    for tid in order:
        obj = _object(by_id[tid])
        if obj is None:
            continue
        table = pick_of if _skill(by_id[tid]) == 'pick' else place_of
        if obj in table:
            verb = 'picked' if table is pick_of else 'placed'
            raise JobSplitError(
                f"Object '{obj}' is {verb} more than once ({table[obj]}, {tid}); "
                f'a re-handled object cannot be one XD[ST-SR-IA] job.'
            )
        table[obj] = tid
        key_of[tid] = f'obj:{obj}'
    for obj, place_id in place_of.items():
        pick_id = pick_of.get(obj)
        if pick_id is None:
            raise JobSplitError(f"Object '{obj}' is placed ({place_id}) but never picked.")
        if not nx.has_path(dag, pick_id, place_id):
            raise JobSplitError(
                f"place of '{obj}' ({place_id}) does not depend on its pick ({pick_id})."
            )

    # Rule 2a: an object-less step joins its successors' job when they all agree
    # (reverse topological order, so successors are resolved first).
    for tid in reversed(order):
        if tid in key_of:
            continue
        succ_keys = {key_of.get(s) for s in dag.successors(tid)}
        if len(succ_keys) == 1 and None not in succ_keys:
            key_of[tid] = succ_keys.pop()

    # Rule 2b/2c: otherwise attach to a single predecessor, or stand alone.
    for tid in order:
        if tid in key_of:
            continue
        preds = list(dag.predecessors(tid))
        if len(preds) == 1 and preds[0] in key_of:
            key_of[tid] = key_of[preds[0]]
        else:
            key_of[tid] = f'step:{tid}'

    # Number jobs by their first step in the input order (stable, human-readable).
    first_seen: Dict[str, int] = {}
    for tid in subtasks:
        first_seen.setdefault(key_of[tid['id']], len(first_seen))
    keys_sorted = sorted(first_seen, key=first_seen.get)
    job_index = {key: i for i, key in enumerate(keys_sorted)}

    jobs = [Job(index=i, subtasks=[]) for i in range(len(keys_sorted))]
    for key, i in job_index.items():
        if key.startswith('obj:'):
            jobs[i].objects.append(key[len('obj:'):])
    job_of: Dict[str, int] = {}
    for tid in order:
        i = job_index[key_of[tid]]
        jobs[i].subtasks.append(by_id[tid])
        job_of[tid] = i

    cross = [(u, v) for u, v in dag.edges if job_of[u] != job_of[v]]
    cross.sort(key=lambda e: (index[e[1]], index[e[0]]))
    return JobSplit(jobs=jobs, cross_edges=cross, order=order, job_of=job_of)
