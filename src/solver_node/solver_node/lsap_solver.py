"""
ND[ST-SR-IA] solver: Linear Sum Assignment via the Hungarian algorithm.

iTax semantics (Korsah et al., 2013; Gerkey & Mataric, 2004):

* ``ND``  - a robot's cost for a task does not depend on any other task/robot.
* ``ST``  - each robot executes one task at a time.
* ``SR``  - each task needs exactly one robot.
* ``IA``  - instantaneous assignment: each robot receives at most one task.

In TEMPO, Stage 1 emits a DAG of atomic subtasks (``navigate_to``, ``pick``,
``place``). The unit of allocation ("task" in the LSAP sense) is a connected
dependency chain (weakly connected component), e.g.
``navigate_to(shelf) -> pick(box) -> navigate_to(station) -> place(box)``.
All subtasks of a chain must run on the same robot (it carries the object).

The cost ``C[i][j]`` is the estimated completion time (seconds) for robot ``j``
to execute chain ``i`` from its current position:

    C[i][j] = sum(travel legs) / speed_j + sum(manipulation action durations)

A travel leg is the straight-line distance, or, between floors (ground and
mezzanine), the distance via the ramp (``WorldModel.travel_distance``).

A pair is forbidden (``inf``) if robot ``j`` lacks a required skill, the
object exceeds its payload, it is not active, or (for a stationary arm) a
pick/place target is outside its reach. The Hungarian algorithm then finds the
assignment of chains to distinct robots with minimum total cost.
"""

import copy
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
from solver_node.capabilities import (
    load_environment_requirements,
    missing_capabilities,
    rules_of,
    skill_capabilities,
)
from solver_node.hungarian import solve_assignment
from solver_node.skill_facts import (
    load_skill_table,
    payload_changes,
    SkillFactsError,
    SkillTable,
    step_facts,
    StepFacts,
)
from solver_node.world_model import WorldModel

SOLVER_METHOD = 'hungarian_lsap'
INF = math.inf


@dataclass
class CostModelConfig:
    """Tunable parameters of the completion-time cost model."""

    pick_time_s: float = 30.0
    place_time_s: float = 25.0
    navigate_overhead_s: float = 5.0
    stationary_reach_m: float = 1.07   # bcr_arm max_reach_m (0.92) + controller tolerance
    default_speed_m_s: float = 1.0     # used when a robot spec has no speed
    milp_time_limit_s: float = 10.0    # per MILP solve (XD solvers)
    # XD environment coupling (resources / conflicts / interference zones), as in
    # llm_planner/knowledge_base/shared_resources.json. None = load that file.
    shared_resources: Optional[Dict[str, Any]] = None
    # Capability rules of the environment, as in
    # llm_planner/knowledge_base/environment_requirements.json. None = load that file.
    environment_requirements: Optional[Dict[str, Any]] = None

    def action_time(self, skill: str) -> float:
        """Return the fixed execution time of one atomic skill, excluding travel."""
        if skill == 'pick':
            return self.pick_time_s
        if skill == 'place':
            return self.place_time_s
        if skill == 'navigate_to':
            return self.navigate_overhead_s
        return 0.0


@dataclass
class RobotSpec:
    """Normalized view of one robot instance from the plan's ``fleet`` block."""

    robot_id: str
    skills: Optional[List[str]] = None  # None = unknown (allow everything)
    payload_kg: Optional[float] = None  # None = unknown (no payload check)
    speed_m_s: Optional[float] = None
    active: bool = True
    robot_type: str = ''
    capabilities: Optional[List[str]] = None  # None = unknown (no capability check)

    def has_skill(self, skill: str) -> bool:
        return self.skills is None or skill in self.skills

    @property
    def is_mobile(self) -> bool:
        if self.skills is not None and 'navigate_to' not in self.skills:
            return False
        return self.speed_m_s is None or self.speed_m_s > 0.0


@dataclass
class TaskChain:
    """One allocatable task: a dependency chain of atomic subtasks."""

    index: int
    subtasks: List[Dict[str, Any]]

    @property
    def subtask_ids(self) -> List[str]:
        return [st['id'] for st in self.subtasks]

    @property
    def required_skills(self) -> List[str]:
        seen: List[str] = []
        for st in self.subtasks:
            for skill in st.get('required_skills', []) or []:
                if skill not in seen:
                    seen.append(skill)
        return seen


@dataclass
class SolverOutcome:
    """Result returned to solver_node."""

    status: str                      # "ok" | "infeasible"
    solver_method: str
    subtasks: List[Dict[str, Any]] = field(default_factory=list)
    assignment: List[Dict[str, Any]] = field(default_factory=list)
    total_cost: float = 0.0
    reason: str = ''
    robots: List[str] = field(default_factory=list)
    cost_matrix: List[List[Optional[float]]] = field(default_factory=list)
    cost_matrix_rows: List[str] = field(default_factory=list)  # default: chain_<i>
    extras: Dict[str, Any] = field(default_factory=dict)       # solver-specific output


# --------------------------------------------------------------------------- fleet
def normalize_fleet(fleet: Any) -> List[RobotSpec]:
    """Convert the ``fleet`` envelope (dict of instances or list of IDs) to RobotSpecs."""
    specs: List[RobotSpec] = []
    if isinstance(fleet, dict):
        for robot_id, info in fleet.items():
            info = info if isinstance(info, dict) else {}
            raw_specs = info.get('specs', {}) or {}
            skills = info.get('skills', info.get('skill_ids'))
            payload = raw_specs.get('payload_capacity_kg', info.get('payload_capacity_kg'))
            speed = raw_specs.get('speed_m_s', info.get('speed_m_s'))
            status = str(info.get('status', 'active')).lower()
            caps = info.get('capabilities')
            specs.append(RobotSpec(
                robot_id=str(robot_id),
                skills=list(skills) if isinstance(skills, (list, tuple)) else None,
                payload_kg=float(payload) if payload is not None else None,
                speed_m_s=float(speed) if speed is not None else None,
                active=status in ('active', 'ok', 'available', 'idle'),
                robot_type=str(info.get('robot_type', '') or ''),
                capabilities=list(caps) if isinstance(caps, (list, tuple)) else None,
            ))
    elif isinstance(fleet, (list, tuple)):
        specs = [RobotSpec(robot_id=str(r)) for r in fleet]
    return specs


# --------------------------------------------------------------------------- tasks
def extract_task_chains(subtasks: List[Dict[str, Any]]) -> List[TaskChain]:
    """Group subtasks into weakly connected dependency chains (topologically ordered)."""
    order = {st['id']: i for i, st in enumerate(subtasks)}
    by_id = {st['id']: st for st in subtasks}

    dag = nx.DiGraph()
    dag.add_nodes_from(order)
    for st in subtasks:
        for dep in st.get('dependencies', []) or []:
            if dep in by_id:
                dag.add_edge(dep, st['id'])

    components = sorted(
        nx.weakly_connected_components(dag),
        key=lambda comp: min(order[t] for t in comp),
    )
    chains: List[TaskChain] = []
    for idx, comp in enumerate(components):
        sub = dag.subgraph(comp)
        ordered = list(nx.lexicographical_topological_sort(sub, key=lambda t: order[t]))
        chains.append(TaskChain(index=idx, subtasks=[by_id[t] for t in ordered]))
    return chains


def _target_entity(subtask: Dict[str, Any]) -> Tuple[str, Optional[str]]:
    skills = subtask.get('required_skills', []) or []
    skill = skills[0] if skills else ''
    args = subtask.get('args', {}) or {}
    if skill == 'pick':
        return skill, args.get('object')
    if skill == 'place':
        return skill, args.get('location') or args.get('object')
    return skill, args.get('location') or args.get('object')


def _dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


# --------------------------------------------------------------------------- cost
@dataclass
class StepDurations:
    """Per-subtask execution times of one subtask sequence on one robot."""

    durations: Optional[List[float]]  # None = robot cannot execute the sequence
    reason: str = ''
    changes_level: bool = False       # route crosses floors (uses the ramp)

    @property
    def feasible(self) -> bool:
        return self.durations is not None

    @property
    def total(self) -> float:
        return sum(self.durations) if self.durations is not None else INF


def _effects_already_true(
    facts: StepFacts,
    robot: RobotSpec,
    pos: Optional[Tuple[float, float]],
    world: WorldModel,
    cfg: CostModelConfig,
) -> bool:
    """
    Check whether ``robot`` already has every binding effect of a step.

    Only ``at(L)`` can be checked: a stationary robot is "at" L when L is within
    its reach; a mobile robot when it is already standing at L. Both positions
    must be known: an unverifiable effect never lets a robot skip a skill.
    """
    adds = [f for f in facts.adds if f.binding]
    if not adds:
        return False
    tolerance = cfg.stationary_reach_m if not robot.is_mobile else 0.05
    for fact in adds:
        if fact.name != 'at' or not fact.args:
            return False
        target_xy = world.position_of(fact.args[0])
        if pos is None or target_xy is None or _dist(pos, target_xy) > tolerance:
            return False
    return True


def _skill_table() -> SkillTable:
    try:
        return load_skill_table()
    except SkillFactsError:
        return {}


def subtask_durations(
    subtasks: List[Dict[str, Any]],
    robot: RobotSpec,
    world: WorldModel,
    cfg: CostModelConfig,
    skills: Optional[SkillTable] = None,
    object_locations: Optional[Dict[str, Dict[str, str]]] = None,
) -> StepDurations:
    """
    Estimated duration (seconds) of each subtask when ``robot`` runs them in order.

    The robot starts from its current pose; a subtask's duration is the travel to
    its target (if the robot is mobile) plus the skill's fixed action time.

    * A step whose skill the robot lacks is still allowed (0 s) if the robot
      already has the step's effect - e.g. a stationary arm and
      ``navigate_to(belt)`` when the belt is within its reach.
    * Payload: the summed weight of all objects carried at the same time
      (``payload`` skill facts) must not exceed the robot's payload capacity.
    * ``object_locations`` (subtask id -> {object: location}) overrides where
      an object is picked up when an earlier step moved it (a handoff).
    * Capabilities: the robot must have the ``required_capabilities`` of every
      skill it performs and every capability that an environment rule asks for
      this route (:mod:`solver_node.capabilities`), e.g. ``ramp_traversal``
      when the route goes between floors.
    """
    def forbidden(why: str) -> StepDurations:
        return StepDurations(durations=None, reason=why)

    if not robot.active:
        return forbidden(f'{robot.robot_id} is not active')

    skills = skills if skills is not None else _skill_table()
    facts = [step_facts(st, skills) for st in subtasks]
    pos = world.position_of(robot.robot_id)

    missing: List[str] = []
    already_true = set()
    for k, st in enumerate(subtasks):
        for skill in st.get('required_skills', []) or []:
            if robot.has_skill(skill):
                continue
            if not robot.is_mobile and _effects_already_true(facts[k], robot, pos, world, cfg):
                already_true.add(k)
            elif skill not in missing:
                missing.append(skill)
    if missing:
        return forbidden(f'{robot.robot_id} lacks skill(s) {missing}')

    speed = robot.speed_m_s if robot.speed_m_s is not None else cfg.default_speed_m_s
    mobile = robot.is_mobile
    level = world.level_of(robot.robot_id)
    durations: List[float] = []
    changes_level = False
    held: Dict[str, float] = {}
    route_levels = {level} if pos is not None else set()
    route_zones = set()
    performed: List[str] = []

    for k, subtask in enumerate(subtasks):
        if k in already_true:
            durations.append(0.0)
            continue
        skill, target = _target_entity(subtask)
        performed.extend(subtask.get('required_skills', []) or [])
        step = 0.0

        picked, dropped = payload_changes(facts[k])
        if not picked and not facts[k].adds and skill == 'pick' and target:
            picked = [target]                       # no skill facts available
        placed_obj = (subtask.get('args', {}) or {}).get('object')
        if not dropped and not facts[k].adds and skill == 'place' and placed_obj:
            dropped = [placed_obj]                  # no skill facts: set it down
        for obj in picked:
            held[obj] = world.weight_of(obj) or 0.0
        if picked and robot.payload_kg is not None:
            total = sum(held.values())
            if total > robot.payload_kg:
                if len(held) == 1:
                    return forbidden(
                        f"'{picked[0]}' ({total:.1f} kg) exceeds {robot.robot_id} payload "
                        f'({robot.payload_kg:.1f} kg)'
                    )
                return forbidden(
                    f'objects {sorted(held)} carried together ({total:.1f} kg) exceed '
                    f'{robot.robot_id} payload ({robot.payload_kg:.1f} kg)'
                )

        moved = (object_locations or {}).get(subtask.get('id'), {})
        target_xy = world.position_of(moved.get(target, target) if skill == 'pick' else target)
        zone = world.zone_of(moved.get(target, target) if skill == 'pick' else target)
        if zone:
            route_zones.add(zone)
        if mobile:
            if target_xy is not None:
                target_level = world.level_of(
                    moved.get(target, target) if skill == 'pick' else target)
                route_levels.add(target_level)
                if pos is not None and speed > 0.0:
                    step += world.travel_distance(pos, level, target_xy, target_level) / speed
                if pos is not None and target_level != level:
                    changes_level = True
                pos, level = target_xy, target_level
        elif skill in ('pick', 'place') and target_xy is not None and pos is not None:
            reach = _dist(pos, target_xy)
            if reach > cfg.stationary_reach_m:
                return forbidden(
                    f"'{target}' is {reach:.2f} m from stationary {robot.robot_id} "
                    f'(reach {cfg.stationary_reach_m:.2f} m)'
                )

        step += cfg.action_time(skill)
        durations.append(step)
        for obj in dropped:
            held.pop(obj, None)

    if robot.capabilities is not None:
        spec = (cfg.environment_requirements if cfg.environment_requirements is not None
                else load_environment_requirements())
        missing, why = missing_capabilities(robot.capabilities, performed, route_levels,
                                            route_zones, rules_of(spec), skill_capabilities())
        if missing:
            return forbidden(f'{robot.robot_id} lacks capability {missing} ({why})')

    return StepDurations(durations=durations, changes_level=changes_level)


def chain_cost(
    chain: TaskChain,
    robot: RobotSpec,
    world: WorldModel,
    cfg: CostModelConfig,
) -> Tuple[float, str]:
    """
    Estimated completion time of ``chain`` on ``robot`` (seconds), or ``inf``.

    :return: ``(cost, reason)`` where ``reason`` explains a forbidden pair.
    """
    steps = subtask_durations(chain.subtasks, robot, world, cfg)
    return steps.total, steps.reason


def build_cost_matrix(
    chains: List[TaskChain],
    robots: List[RobotSpec],
    world: WorldModel,
    cfg: CostModelConfig,
) -> Tuple[List[List[float]], List[List[str]]]:
    """Return the ``len(chains) x len(robots)`` cost matrix and per-entry reasons."""
    costs: List[List[float]] = []
    reasons: List[List[str]] = []
    for chain in chains:
        row_c: List[float] = []
        row_r: List[str] = []
        for robot in robots:
            c, why = chain_cost(chain, robot, world, cfg)
            row_c.append(c)
            row_r.append(why)
        costs.append(row_c)
        reasons.append(row_r)
    return costs, reasons


# --------------------------------------------------------------------------- solve
def solve_nd_st_sr_ia(
    subtasks: List[Dict[str, Any]],
    fleet: Any,
    world: Optional[WorldModel] = None,
    cfg: Optional[CostModelConfig] = None,
) -> SolverOutcome:
    """
    Allocate an ND[ST-SR-IA] mission with the Hungarian algorithm.

    :param subtasks: Validated Stage 1 subtask list (robot-agnostic).
    :param fleet: ``fleet`` block of the ``/mission/plan`` envelope.
    :param world: Positions/weights; an empty model disables travel/payload terms.
    :param cfg: Cost model parameters.
    """
    world = world or WorldModel()
    cfg = cfg or CostModelConfig()
    robots = normalize_fleet(fleet)
    chains = extract_task_chains(subtasks)
    robot_ids = [r.robot_id for r in robots]

    outcome = SolverOutcome(status='infeasible', solver_method=SOLVER_METHOD, robots=robot_ids)
    if not chains:
        outcome.status = 'ok'
        return outcome
    if not robots:
        outcome.reason = 'No robots available in the fleet.'
        return outcome
    if len(chains) > len(robots):
        outcome.reason = (
            f'ND[ST-SR-IA] requires at most one task per robot, but the plan has '
            f'{len(chains)} independent task chains and only {len(robots)} robots. '
            f'The mission is time-extended (TA) and must be reclassified.'
        )
        return outcome

    costs, reasons = build_cost_matrix(chains, robots, world, cfg)
    outcome.cost_matrix = [[None if math.isinf(c) else round(c, 3) for c in row] for row in costs]

    result = solve_assignment(costs)
    if not result.feasible:
        problems = []
        for r, _ in result.forbidden_pairs:
            chain = chains[r]
            why = '; '.join(sorted({x for x in reasons[r] if x})) or 'no eligible robot'
            problems.append(f'chain {chain.subtask_ids}: {why}')
        outcome.reason = (
            'No feasible one-to-one assignment of task chains to robots exists. '
            + ' | '.join(problems)
        )
        return outcome

    robot_for_subtask: Dict[str, str] = {}
    for r, c in result.pairs:
        chain = chains[r]
        robot_id = robots[c].robot_id
        for tid in chain.subtask_ids:
            robot_for_subtask[tid] = robot_id
        outcome.assignment.append({
            'task_index': chain.index,
            'subtask_ids': chain.subtask_ids,
            'robot': robot_id,
            'estimated_cost_s': round(costs[r][c], 3),
        })

    assigned: List[Dict[str, Any]] = []
    for st in subtasks:
        st_copy = copy.deepcopy(st)
        st_copy['robot'] = robot_for_subtask[st['id']]
        assigned.append(st_copy)

    outcome.status = 'ok'
    outcome.subtasks = assigned
    outcome.total_cost = round(result.total_cost, 3)
    return outcome


def format_cost_matrix(outcome: SolverOutcome, chains_labels: Optional[List[str]] = None) -> str:
    """Render the cost matrix as a fixed-width table for logging."""
    if not outcome.cost_matrix:
        return '(empty cost matrix)'
    labels = chains_labels or [f'chain{i}' for i in range(len(outcome.cost_matrix))]
    width = max([10] + [len(r) + 1 for r in outcome.robots])
    header = ' ' * 12 + ''.join(r.rjust(width) for r in outcome.robots)
    lines = [header]
    for label, row in zip(labels, outcome.cost_matrix):
        cells = ''.join(('inf' if v is None else f'{v:.1f}').rjust(width) for v in row)
        lines.append(label[:12].ljust(12) + cells)
    return '\n'.join(lines)
