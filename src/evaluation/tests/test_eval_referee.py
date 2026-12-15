"""Tests of the allocation-comparison referee, the baselines and the LLM answer parser."""

import os
import sys

import pytest

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'solver_node'))

from llm_methods import parse_plan  # noqa: E402
import methods as M  # noqa: E402
import missions as MS  # noqa: E402
from scoring import Referee  # noqa: E402
from solver_node.lsap_solver import CostModelConfig  # noqa: E402
from solver_node.world_model import WorldModel  # noqa: E402

CFG = CostModelConfig(shared_resources={'resources': [], 'conflicts': [],
                                        'interference_zones': []},
                      environment_requirements={'capability_requirements': []})


def _world():
    w = WorldModel()
    w.positions.update({'src': (10.0, 0.0), 'dst': (10.0, 10.0), 'obj': (10.0, 0.0),
                        'src2': (-10.0, 0.0), 'dst2': (-10.0, 10.0), 'obj2': (-10.0, 0.0)})
    w.weights.update({'obj': 1.0, 'obj2': 8.0})
    w.set_robot_position('fast', (0.0, 0.0))
    w.set_robot_position('slow', (0.0, 0.0))
    w.set_robot_position('nav', (0.0, 0.0))
    return w


def _fleet():
    return {
        'fast': MS.robot_entry('b1z1'),                     # 10 kg, 1.0 m/s
        'slow': dict(MS.robot_entry('husky_ur5e'),          # 5 kg
                     specs={'payload_capacity_kg': 5.0, 'speed_m_s': 0.5}),
        'nav': MS.robot_entry('husky_a200'),                # cannot pick
    }


def _two_jobs():
    return (MS._delivery('A', 'src', 'obj', 'dst') + MS._delivery('B', 'src2', 'obj2', 'dst2'))


@pytest.fixture
def referee():
    return Referee(_two_jobs(), _fleet(), _world(), CFG)


def _plan(a, b):
    return {**{f'A{i}': a for i in range(1, 5)}, **{f'B{i}': b for i in range(1, 5)}}


def test_valid_plan_makespan_is_hand_computed(referee):
    # Job A on 'fast' (1 m/s): nav 10+5, pick 30, nav 10+5, place 25 = 85 s.
    # Job B on 'slow' (0.5 m/s): nav 20+5? distance 10 -> 10/0.5=20 +5, pick 30,
    # nav 10/0.5=20 +5, place 25 = 105 s. Makespan = max = 105.
    # (obj2 weighs 8 kg: it exceeds the 5 kg payload of 'slow', so swap them.)
    s = referee.score(_plan('slow', 'fast'))
    assert s.feasible, s.violations
    # A on slow: 25 + 30 + 25 + 25 = 105 ; B on fast: 15 + 30 + 15 + 25 = 85
    assert s.makespan == pytest.approx(105.0, abs=1e-3)
    assert s.robots_used == 2


def test_payload_violation(referee):
    s = referee.score(_plan('fast', 'slow'))        # 8 kg object on a 5 kg robot
    assert not s.feasible
    assert 'PAYLOAD' in s.codes


def test_skill_violation(referee):
    s = referee.score(_plan('nav', 'fast'))
    assert 'SKILL' in s.codes


def test_robot_reused_is_a_violation(referee):
    s = referee.score(_plan('fast', 'fast'))
    assert 'ROBOT_REUSED' in s.codes


def test_job_split_is_a_violation(referee):
    plan = _plan('fast', 'slow')
    plan['A4'] = 'slow'
    assert 'JOB_SPLIT' in referee.score(plan).codes


def test_hallucinations_are_counted_not_repaired(referee):
    plan = _plan('fast', 'ghost_robot')
    plan['Z9'] = 'fast'
    del plan['A1']
    codes = referee.score(plan).codes
    assert {'UNKNOWN_ROBOT', 'UNKNOWN_SUBTASK', 'MISSING_ASSIGNMENT'} <= set(codes)


def test_referee_matches_the_solver_on_handoff_missions():
    """The solver's own makespan and the referee's must agree (common physics)."""
    for seed in range(3):
        inst = MS.make_warehouse('xd_handoff', 4, seed)
        ref = Referee(inst.subtasks, inst.fleet, inst.world, inst.cfg)
        res = M.reference(inst, ref)
        assert res.plan is not None
        score = ref.score(res.plan)
        assert score.feasible, score.violations
        assert score.makespan == pytest.approx(res.extras['claimed_makespan'], abs=0.01)


def test_exact_solver_is_never_worse_than_a_baseline():
    for fam, k in (('nd_deliveries', 3), ('xd_handoff', 4), ('xd_congestion', 3)):
        inst = MS.make_warehouse(fam, k, 1)
        ref = Referee(inst.subtasks, inst.fleet, inst.world, inst.cfg)
        best = ref.score(M.reference(inst, ref).plan).makespan
        for fn in (M.greedy_pair, M.greedy_seq):
            res = fn(inst, ref)
            if res.plan is not None:
                s = ref.score(res.plan)
                if s.feasible:
                    assert s.makespan >= best - 1e-6


def test_greedy_dead_ends_where_the_exact_solver_finds_a_plan(referee):
    """
    Job A (1 kg) is cheapest on 'fast', but job B (8 kg) can only use 'fast'.

    Both greedy rules give 'fast' to A first and then have no robot for B. This is the
    known weakness of greedy matching, and the exact solver avoids it (A -> 'slow').
    """
    inst = MS.Instance('t', 'synthetic', 't', _two_jobs(), _fleet(), _world(), CFG,
                       'ND[ST-SR-IA]')
    for fn in (M.greedy_pair, M.greedy_seq):
        res = fn(inst, referee)
        assert res.plan is None and 'dead end' in res.note
    best = M.reference(inst, referee)
    assert best.plan is not None and referee.score(best.plan).feasible


def test_greedy_plans_are_feasible_when_the_cheapest_choice_is_safe():
    world = _world()
    world.weights['obj2'] = 1.0                 # B is light now: no dead end
    inst = MS.Instance('t', 'synthetic', 't', _two_jobs(), _fleet(), world, CFG,
                       'ND[ST-SR-IA]')
    ref = Referee(inst.subtasks, inst.fleet, inst.world, inst.cfg)
    for fn in (M.greedy_pair, M.greedy_seq):
        res = fn(inst, ref)
        assert res.plan is not None and ref.score(res.plan).feasible


def test_mission_set_is_reproducible_and_feasible():
    a = MS.make_synthetic(8, 3)
    b = MS.make_synthetic(8, 3)
    assert a.subtasks == b.subtasks and a.fleet == b.fleet
    assert MS.has_feasible_plan(MS._feasible(MS.make_synthetic, 8, seed=2))


# ---- LLM answer parser
def test_parse_plan_accepts_dict_list_and_fences():
    plan, inf, _, ms = parse_plan('{"assignment": {"T1": "r1"}, "estimated_makespan_s": 5}')
    assert plan == {'T1': 'r1'} and not inf and ms == 5
    plan, _, _, _ = parse_plan('```json\n{"assignment": [{"subtask": "T1", "robot": "r2"}]}\n```')
    assert plan == {'T1': 'r2'}


def test_parse_plan_reports_infeasible_and_garbage():
    plan, inf, note, _ = parse_plan('{"feasible": false, "reason": "no ramp robot"}')
    assert plan is None and inf and 'ramp' in note
    plan, inf, note, _ = parse_plan('I think robot A should go.')
    assert plan is None and not inf and note
