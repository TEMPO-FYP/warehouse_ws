"""
Event-driven release rule for the TEMPO dispatcher (pure, ROS-free).

A subtask is released as soon as

1. every subtask in its ``dependencies`` has reported complete, and
2. its robot has no other released subtask still running (one robot does
   one subtask at a time; controllers queue anything extra, so this keeps
   "released" equal to "started"), and
3. if it is in a ``same_time`` group, every member of the group meets 1 and 2
   (the group is released in one step, on distinct robots).

Rule 1 alone guarantees that no dependency is ever broken: a subtask can
only leave the dispatcher after all its predecessors are complete. Rules 2
and 3 only delay releases, so they cannot break a dependency either.

``within`` constraints are monitored, not enforced: :func:`late_within`
reports a subtask released later than ``max_gap_s`` after its anchor
finished.
"""

from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

import networkx as nx


def build_dag(subtasks: List[Dict[str, Any]]) -> nx.DiGraph:
    """Rebuild the dependency DAG (edge A -> B: A completes before B starts)."""
    graph = nx.DiGraph()
    for task in subtasks:
        graph.add_node(task['id'], **task)
    for task in subtasks:
        for dep_id in task.get('dependencies', []) or []:
            graph.add_edge(dep_id, task['id'])
    return graph


def same_time_groups(subtasks: List[Dict[str, Any]]) -> Dict[str, frozenset]:
    """Map every subtask in a ``same_time`` link to its whole group."""
    parent: Dict[str, str] = {}

    def find(a: str) -> str:
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    ids = {t['id'] for t in subtasks}
    for task in subtasks:
        for tc in task.get('temporal_constraints', []) or []:
            other = tc.get('with')
            if tc.get('type') == 'same_time' and other in ids:
                parent[find(task['id'])] = find(other)
    groups: Dict[str, Set[str]] = {}
    for tid in list(parent):
        groups.setdefault(find(tid), set()).add(tid)
    return {tid: frozenset(members) for members in groups.values() for tid in members
            if len(members) > 1}


def ready_subtasks(
    dag: nx.DiGraph,
    completed: Set[str],
    released: Set[str],
    busy_robots: Set[str],
    groups: Optional[Dict[str, frozenset]] = None,
) -> List[str]:
    """
    Return the subtasks to release now, in a deterministic topological order.

    :param completed: Subtasks that reported complete.
    :param released: Subtasks already released (running or complete).
    :param busy_robots: Robots with a released subtask that is not complete.
    :param groups: Output of :func:`same_time_groups`.
    """
    groups = groups or {}
    robot_of = {n: str(dag.nodes[n].get('robot', '') or '') for n in dag.nodes}
    candidates = [
        n for n in nx.lexicographical_topological_sort(dag)
        if n not in released and all(p in completed for p in dag.predecessors(n))
    ]
    candidate_set = set(candidates)
    taken = set(busy_robots)
    out: List[str] = []
    done_groups: Set[frozenset] = set()
    for n in candidates:
        if n in out:
            continue
        members = groups.get(n)
        if members:
            if members in done_groups:
                continue
            done_groups.add(members)
            ordered = sorted(members)
            robots = [robot_of[m] for m in ordered if robot_of[m]]
            if (all(m in candidate_set for m in ordered)
                    and len(set(robots)) == len(robots)
                    and not set(robots) & taken):
                out.extend(ordered)
                taken.update(robots)
            continue
        robot = robot_of[n]
        if robot and robot in taken:
            continue
        out.append(n)
        if robot:
            taken.add(robot)
    return out


def late_within(
    task: Dict[str, Any],
    finish_time: Dict[str, float],
    now: float,
) -> List[str]:
    """Return a message for every ``within`` constraint that ``task`` misses at ``now``."""
    msgs = []
    for tc in task.get('temporal_constraints', []) or []:
        if tc.get('type') != 'within':
            continue
        anchor = tc.get('after')
        if anchor not in finish_time:
            continue
        gap = now - finish_time[anchor]
        limit = float(tc.get('max_gap_s', 0.0) or 0.0)
        if gap > limit:
            msgs.append(
                f"{task['id']} started {gap:.1f} s after {anchor} finished "
                f'(limit {limit:.1f} s)'
            )
    return msgs


def stalled(
    dag: nx.DiGraph,
    completed: Set[str],
    released: Set[str],
    busy_robots: Iterable[str],
    ready: Sequence[str],
) -> bool:
    """Return True if work remains but nothing runs and nothing can be released."""
    return (len(completed) < dag.number_of_nodes()
            and len(released) == len(completed)
            and not list(busy_robots)
            and not ready)
