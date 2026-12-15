"""
Mission sets for the allocation comparison.

Two tracks, both IA missions (jobs <= robots) because TEMPO has real solvers only for
ND[ST-SR-IA] and XD[ST-SR-IA] so far:

* ``warehouse``  the real scene graph, real robot types and the real rules
                 (ramp capability, ramp capacity 1, conveyor interference).
* ``synthetic``  a flat world with many robots and jobs, to measure scaling. Robots
                 differ in speed, payload and skills; some are inactive; objects
                 differ in weight; some objects are handed off through a hub zone.

Every instance carries a gold iTax label (ND or XD) known by construction.
All randomness comes from one seed per instance, so the set is reproducible.
"""

import os
import random
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'solver_node'))

from solver_node.lsap_solver import CostModelConfig  # noqa: E402
from solver_node.world_model import (  # noqa: E402
    DEFAULT_ROBOT_START_POSES,
    load_nav_layers,
    resolve_scene_graph_path,
    WorldModel,
)

MANIP = ['navigate_to', 'pick', 'place']

# robot type -> registry facts (llm_planner/knowledge_base/robot_registry.json)
REGISTRY: Dict[str, Dict[str, Any]] = {
    'husky_ur5e': dict(skills=MANIP, caps=['navigation', 'manipulation', 'ramp_traversal'],
                       payload=5.0, speed=1.0),
    'husky_ur5e_flat': dict(skills=MANIP, caps=['navigation', 'manipulation'],
                            payload=5.0, speed=1.0),
    'b1z1': dict(skills=MANIP, caps=['navigation', 'manipulation', 'ramp_traversal'],
                 payload=10.0, speed=1.0),
    'bcr_arm': dict(skills=['pick', 'place'], caps=['manipulation'], payload=15.0, speed=0.0),
    'husky_a200': dict(skills=['navigate_to'], caps=['navigation', 'ramp_traversal'],
                       payload=20.0, speed=1.0),
    'b2_cargo': dict(skills=['navigate_to'], caps=['navigation', 'ramp_traversal'],
                     payload=15.0, speed=0.35),
}


@dataclass
class Instance:
    """One mission: everything every method may see."""

    id: str
    track: str                       # warehouse | synthetic
    family: str
    subtasks: List[Dict[str, Any]]
    fleet: Dict[str, Any]
    world: WorldModel
    cfg: CostModelConfig
    gold_subclass: str               # ND[ST-SR-IA] | XD[ST-SR-IA]
    seed: int = 0
    notes: str = ''
    meta: Dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- helpers
def _st(tid: str, skill: str, deps=(), **args) -> Dict[str, Any]:
    return {'id': tid, 'required_skills': [skill], 'args': args, 'dependencies': list(deps)}


def _delivery(prefix: str, src: str, obj: str, dst: str, first_dep: Optional[str] = None,
              ) -> List[Dict[str, Any]]:
    """navigate_to(src) -> pick(obj) -> navigate_to(dst) -> place(obj, dst)."""
    deps = [first_dep] if first_dep else []
    return [
        _st(f'{prefix}1', 'navigate_to', [], location=src),
        _st(f'{prefix}2', 'pick', [f'{prefix}1'] + deps, object=obj),
        _st(f'{prefix}3', 'navigate_to', [f'{prefix}2'], location=dst),
        _st(f'{prefix}4', 'place', [f'{prefix}3'], object=obj, location=dst),
    ]


def robot_entry(rtype: str, status: str = 'active') -> Dict[str, Any]:
    r = REGISTRY[rtype]
    return {'robot_type': rtype, 'capabilities': list(r['caps']), 'skills': list(r['skills']),
            'specs': {'payload_capacity_kg': r['payload'], 'speed_m_s': r['speed']},
            'status': status}


_SCENE_CACHE: Dict[str, WorldModel] = {}


def warehouse_world() -> WorldModel:
    """The real scene graph (with nav layers when available), copied per instance."""
    path = resolve_scene_graph_path('')
    if path not in _SCENE_CACHE:
        _SCENE_CACHE[path] = WorldModel.from_scene_graph_file(path, load_nav_layers())
    return _SCENE_CACHE[path].copy()


# --------------------------------------------------------------------------- warehouse
# Pedestals by floor. Each carries one block (test_block_<n>) in the real world.
GROUND_PEDESTALS = [1, 3, 4, 5, 6, 2, 7, 8]
MEZZANINE_PEDESTALS = [9, 10]
BELT = 'conveyor_belt'
MANIP_TYPES = ['husky_ur5e', 'husky_ur5e_flat', 'b1z1']   # mobile manipulators
RAMP_TYPES = ['husky_ur5e', 'b1z1']                      # have ramp_traversal


def _ped(n: int) -> str:
    return f'test_pedestal_{n}'


def _blk(n: int) -> str:
    return f'test_block_{n}'


def _warehouse_fleet(rng: random.Random, n_robots: int, must_have: List[str],
                     ) -> Tuple[Dict[str, Any], WorldModel]:
    """A mixed fleet: the robots a mission needs plus nav-only or stationary distractors."""
    world = warehouse_world()
    pool = ['husky_ur5e', 'husky_ur5e_flat', 'b1z1', 'bcr_arm', 'husky_a200', 'b2_cargo']
    types = list(must_have)
    while len(types) < n_robots:
        types.append(rng.choice(pool))
    rng.shuffle(types)
    fleet: Dict[str, Any] = {}
    counts: Dict[str, int] = {}
    for t in types:
        counts[t] = counts.get(t, 0) + 1
        rid = f'{t}_{counts[t]}'
        fleet[rid] = robot_entry(t)
        base = DEFAULT_ROBOT_START_POSES.get(f'{t}_1', (0.0, 0.0))
        jitter = (0.0, 0.0) if counts[t] == 1 and t == 'bcr_arm' else (
            rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0))
        world.set_robot_position(rid, (base[0] + jitter[0], base[1] + jitter[1]))
    return fleet, world


def make_warehouse(family: str, k: int, seed: int) -> Instance:
    """
    ``family``:
      nd_deliveries    k independent pedestal-to-pedestal deliveries (ND)
      xd_handoff       k/2 objects, each moved to the belt by one robot and from the belt
                       to a pedestal by another (cross edges, belt interference) (XD)
      xd_ramp          k deliveries, exactly one touches the mezzanine: the ramp has
                       capacity 1 and a flat Husky cannot use it (XD)
      xd_congestion    k deliveries that all end on the belt (interference delay) (XD)
    """
    rng = random.Random(seed * 104729 + k * 31 + sum(map(ord, family)))
    srcs = rng.sample(GROUND_PEDESTALS, len(GROUND_PEDESTALS))
    subtasks: List[Dict[str, Any]] = []
    must: List[str] = []
    gold = 'ND[ST-SR-IA]'
    n_jobs = k

    if family == 'nd_deliveries':
        for j in range(k):
            s = srcs[j % len(srcs)]
            d = rng.choice([p for p in GROUND_PEDESTALS if p != s])
            subtasks += _delivery(f'D{j}', _ped(s), _blk(s), _ped(d))
        must = [rng.choice(MANIP_TYPES) for _ in range(k)]
    elif family == 'xd_handoff':
        n_obj = max(1, k // 2)
        n_jobs = 2 * n_obj
        for j in range(n_obj):
            s = srcs[j % len(srcs)]
            d = rng.choice([p for p in GROUND_PEDESTALS if p != s])
            a, b = f'A{j}', f'B{j}'
            subtasks += _delivery(a, _ped(s), _blk(s), BELT)
            # second leg: approach has no deps, only the pick waits for the first place
            subtasks += _delivery(b, BELT, _blk(s), _ped(d), first_dep=f'{a}4')
        must = [rng.choice(MANIP_TYPES) for _ in range(n_jobs)]
        gold = 'XD[ST-SR-IA]'
    elif family == 'xd_ramp':
        m = rng.choice(MEZZANINE_PEDESTALS)
        subtasks += _delivery('R0', _ped(m), _blk(m), BELT)
        for j in range(1, k):
            s = srcs[j % len(srcs)]
            d = rng.choice([p for p in GROUND_PEDESTALS if p != s])
            subtasks += _delivery(f'R{j}', _ped(s), _blk(s), _ped(d))
        must = [rng.choice(RAMP_TYPES)] + [rng.choice(MANIP_TYPES) for _ in range(k - 1)]
        if k >= 2 and 'husky_ur5e_flat' not in must:
            must[-1] = 'husky_ur5e_flat'          # a flat Husky is in the fleet: the capability matters
        gold = 'XD[ST-SR-IA]'
    elif family == 'xd_congestion':
        for j in range(k):
            s = srcs[j % len(srcs)]
            subtasks += _delivery(f'C{j}', _ped(s), _blk(s), BELT)
        must = [rng.choice(MANIP_TYPES) for _ in range(k)]
        gold = 'XD[ST-SR-IA]'
    else:
        raise ValueError(family)

    n_robots = n_jobs + rng.choice([0, 1, 2])
    fleet, world = _warehouse_fleet(rng, max(n_robots, len(must)), must)
    return Instance(
        id=f'wh_{family}_k{k}_s{seed}', track='warehouse', family=family,
        subtasks=subtasks, fleet=fleet, world=world, cfg=CostModelConfig(),
        gold_subclass=gold, seed=seed, meta={'k': k, 'n_robots': len(fleet), 'n_jobs': n_jobs})


# --------------------------------------------------------------------------- synthetic
def make_synthetic(n_jobs: int, seed: int, handoff: float = 0.3, extra_robots: int = 2,
                   with_gate: bool = True) -> Instance:
    """Flat world; heterogeneous robots; weights that sometimes exceed a payload."""
    rng = random.Random(seed * 7919 + n_jobs)
    world = WorldModel()
    world.positions['hub'] = (20.0, 20.0)
    world.zone_members['hub'] = 'hub_zone'
    world.positions['gate'] = (35.0, 5.0)
    world.zone_members['gate'] = 'gate_zone'

    n_robots = n_jobs + extra_robots
    fleet: Dict[str, Any] = {}
    for i in range(n_robots):
        if i < n_jobs:                       # enough mobile manipulators by construction
            rtype = rng.choice(['husky_ur5e', 'husky_ur5e', 'b1z1'])
        else:                                # the extras are distractors
            rtype = rng.choice(['husky_a200', 'b2_cargo', 'b1z1', 'husky_ur5e'])
        rid = f'{rtype}_{i}'
        entry = robot_entry(rtype)
        entry['specs'] = dict(entry['specs'])
        entry['specs']['speed_m_s'] = round(rng.uniform(0.5, 1.5), 2)
        entry['specs']['payload_capacity_kg'] = rng.choice([5.0, 10.0, 15.0, 15.0])
        if i >= n_jobs and rng.random() < 0.3:
            entry['status'] = 'inactive'
        fleet[rid] = entry
        world.set_robot_position(rid, (rng.uniform(0, 40), rng.uniform(0, 40)))

    subtasks: List[Dict[str, Any]] = []
    jobs, k = 0, 0
    while jobs < n_jobs:
        obj, src, dst = f'obj_{k}', f'src_{k}', f'dst_{k}'
        world.positions[src] = world.positions[obj] = (rng.uniform(0, 40), rng.uniform(0, 40))
        world.positions[dst] = (rng.uniform(0, 40), rng.uniform(0, 40))
        world.weights[obj] = round(rng.choice([0.5, 1.0, 2.0, 4.0, 8.0, 12.0]), 1)
        if with_gate and rng.random() < 0.25:
            world.positions[dst] = (35.0 + rng.uniform(-2, 2), 5.0 + rng.uniform(-2, 2))
            world.zone_members[dst] = 'gate_zone'
        hand = jobs + 2 <= n_jobs and rng.random() < handoff
        first_dst = 'hub' if hand else dst
        a = f'M{k}A'
        subtasks += _delivery(a, src, obj, first_dst)
        jobs += 1
        if hand:
            b = f'M{k}B'
            subtasks += _delivery(b, 'hub', obj, dst, first_dep=f'{a}4')
            jobs += 1
        k += 1

    spec: Dict[str, Any] = {
        'resources': [], 'conflicts': [],
        'interference_zones': [{'name': 'hub', 'visits_zone': 'hub_zone',
                                'delay_s': [0, 15, 40]}],
    }
    if with_gate:
        cap = max(1, n_jobs // 4)
        spec['resources'] = [{'name': 'gate', 'capacity': cap,
                              'used_when': {'visits_zone': 'gate_zone'}}]
    gold = 'XD[ST-SR-IA]' if any(
        any(d not in [f'{st["id"][:-1]}{i}' for i in range(1, 5)] for d in st['dependencies'])
        for st in subtasks) or with_gate else 'ND[ST-SR-IA]'
    return Instance(
        id=f'syn_n{n_jobs}_s{seed}', track='synthetic', family='synthetic',
        subtasks=subtasks, fleet=fleet, world=world,
        cfg=CostModelConfig(shared_resources=spec),
        gold_subclass=gold, seed=seed,
        meta={'k': n_jobs, 'n_robots': n_robots, 'n_jobs': n_jobs})


# --------------------------------------------------------------------------- sets
def has_feasible_plan(inst: Instance) -> bool:
    """True if the exact solver finds a plan (every mission in the set must have one)."""
    from solver_node.lsap_solver import solve_nd_st_sr_ia
    from solver_node.xd_st_sr_ia import solve_xd_st_sr_ia
    fn = solve_nd_st_sr_ia if inst.gold_subclass.startswith('ND') else solve_xd_st_sr_ia
    cfg = CostModelConfig(shared_resources=inst.cfg.shared_resources, milp_time_limit_s=60.0)
    return fn(list(inst.subtasks), inst.fleet, inst.world.copy(), cfg).status == 'ok'


def _feasible(make, *args, seed: int, **kw) -> Instance:
    """Build the instance; if it has no plan, move to the next seed (recorded in meta)."""
    for attempt in range(40):
        inst = make(*args, seed=seed + 1000 * attempt, **kw)
        if has_feasible_plan(inst):
            inst.seed = seed
            inst.meta['resampled'] = attempt
            inst.id = inst.id.rsplit('_s', 1)[0] + f'_s{seed}'
            return inst
    raise RuntimeError(f'no feasible instance found for {args} seed {seed}')


def default_set(quick: bool = False) -> List[Instance]:
    """The full evaluation set (``quick`` = a small smoke set)."""
    out: List[Instance] = []
    wh_sizes = {'nd_deliveries': [2, 3, 4], 'xd_handoff': [2, 4], 'xd_ramp': [2, 3],
                'xd_congestion': [2, 3, 4]}
    seeds = [0] if quick else [0, 1, 2, 3, 4]
    for fam, ks in wh_sizes.items():
        for k in ks:
            for s in seeds:
                out.append(_feasible(make_warehouse, fam, k, seed=s))
    for n in ([4, 8] if quick else [4, 8, 12, 16, 24, 32]):
        for s in seeds:
            out.append(_feasible(make_synthetic, n, seed=s))
    return out
