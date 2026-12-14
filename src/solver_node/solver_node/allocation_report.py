"""
Log text that explains an allocation: robot capabilities and forbidden pairs.

The solvers keep the reason of each forbidden (job, robot) pair only to
explain an infeasible plan. This module computes the reasons again for the
log of a plan that is OK, with the same row construction as each solver
(``split_jobs`` for the XD solvers, ``extract_task_chains`` for the
Hungarian solver). It does not change the solver files or the allocation.
"""

from typing import Any, Dict, List, Optional

from solver_node.capabilities import rules_of
from solver_node.lsap_solver import (
    chain_cost,
    CostModelConfig,
    extract_task_chains,
    normalize_fleet,
    SolverOutcome,
    subtask_durations,
)
from solver_node.world_model import WorldModel
from solver_node.xd_jobs import split_jobs

_XD_METHODS = ('milp_highs_makespan', 'auction_mplus')
_CHAIN_METHODS = ('hungarian_lsap',)


def fleet_capability_lines(fleet: Any, environment_requirements: Optional[Dict[str, Any]]
                           ) -> List[str]:
    """Return one line per robot: ID, type, capabilities, and rule capabilities it lacks."""
    rule_caps = sorted({str(r['capability']) for r in rules_of(environment_requirements)})
    lines = []
    for robot in normalize_fleet(fleet):
        if robot.capabilities is None:
            lines.append(f'{robot.robot_id}: capabilities not given (no check)')
            continue
        lacks = [c for c in rule_caps if c not in robot.capabilities]
        kind = f' ({robot.robot_type})' if robot.robot_type else ''
        caps = ', '.join(robot.capabilities) or '-'
        lines.append(f'{robot.robot_id}{kind}: {caps}'
                     + (f" (no {', '.join(lacks)})" if lacks else ''))
    return lines


def forbidden_pair_lines(outcome: SolverOutcome, subtasks: List[Dict[str, Any]], fleet: Any,
                         world: WorldModel, cfg: CostModelConfig) -> List[str]:
    """Return ``'<row> x <robot>: <reason>'`` for each forbidden cell of the cost matrix."""
    if not outcome.cost_matrix or not any(v is None for row in outcome.cost_matrix
                                          for v in row):
        return []
    robots = {r.robot_id: r for r in normalize_fleet(fleet)}
    if outcome.solver_method in _XD_METHODS:
        split = split_jobs(subtasks, world=world)
        rows = [(job.label, lambda r, j=job: subtask_durations(
            j.subtasks, r, world, cfg, object_locations=split.object_locations).reason)
            for job in split.jobs]
    elif outcome.solver_method in _CHAIN_METHODS:
        rows = [(f'chain_{c.index}', lambda r, c=c: chain_cost(c, r, world, cfg)[1])
                for c in extract_task_chains(subtasks)]
    else:
        return []
    if len(rows) != len(outcome.cost_matrix):
        return []                     # rows do not match the solver's: say nothing wrong
    labels = outcome.cost_matrix_rows or [label for label, _ in rows]
    lines = []
    for (_, why_of), label, cells in zip(rows, labels, outcome.cost_matrix):
        for robot_id, value in zip(outcome.robots, cells):
            if value is None and robot_id in robots:
                lines.append(f'{label} x {robot_id}: {why_of(robots[robot_id]) or "forbidden"}')
    return lines
