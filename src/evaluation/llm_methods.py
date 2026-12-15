"""
Direct-LLM allocation baselines.

The LLM gets the SAME validated task graph, fleet and world facts as every other
method, plus the rules in plain words, and must say which robot does each subtask.
It never sees the referee's code or the gold answer.

llm_oneshot    one call, answer is the plan.
llm_selfcheck  a second call asks the model to review its own answer against the rules
               (no outside feedback). This is "isolated self-correction"
               (Bertalanic and Fortuna, 2026) and matches the proposal's claim that the
               model fails "even when given the chance to review its own output".
llm_feedback   up to N more calls; after each answer the referee's violation messages
               are fed back. An oracle upper bound for the LLM approach: a real
               LLM-only system has no referee.

Token counts come from the provider's usage metadata (prompt, answer and thinking).
Every call is written to ``llm_trace.jsonl`` so a reader can audit any result.
"""

import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'llm_planner'))
sys.path.insert(0, os.path.join(HERE, '..', 'solver_node'))

from methods import MethodResult  # noqa: E402
from missions import Instance  # noqa: E402
from scoring import Referee  # noqa: E402
from solver_node.xd_builders import load_shared_resources  # noqa: E402

SYSTEM_PROMPT = (
    'You are the task allocator of a warehouse robot team. You receive a list of robot '
    'subtasks (already decomposed and ordered by dependencies) and a fleet of robots. '
    'Decide which robot performs each subtask so that the whole mission finishes as '
    'early as possible, and every rule below holds. Answer with one JSON object only.'
)

OUTPUT_FORMAT = (
    'Answer with ONE JSON object of this shape and nothing else:\n'
    '{"assignment": {"<subtask id>": "<robot id>", ...},\n'
    ' "estimated_makespan_s": <number>,\n'
    ' "feasible": true}\n'
    'List EVERY subtask id exactly once. Use only robot ids from the fleet table. '
    'If no assignment can satisfy all rules, answer {"feasible": false, "reason": "..."}.'
)


# --------------------------------------------------------------------------- prompt
def _matcher_words(when: Dict[str, Any]) -> str:
    """Plain-language form of a rule matcher from the knowledge base."""
    if 'route_between_levels' in (when or {}):
        a, b = when['route_between_levels']
        return f"the robot's route visits both the {a} floor and the {b} floor"
    if 'visits_zone' in (when or {}):
        return f"a step of the job has its target in zone '{when['visits_zone']}'"
    return json.dumps(when)


def _fmt_xy(xy) -> str:
    return 'unknown' if xy is None else f'({xy[0]:.1f}, {xy[1]:.1f})'


def _entities(inst: Instance) -> List[str]:
    names: List[str] = []
    for st in inst.subtasks:
        for v in (st.get('args') or {}).values():
            if v not in names:
                names.append(v)
    return names


def render_prompt(inst: Instance, ref: Referee) -> str:
    """The user prompt: facts, rules, subtasks, answer format."""
    world, cfg = inst.world, inst.cfg
    out: List[str] = []

    out.append('## Fleet')
    out.append('id | type | status | skills | capabilities | payload kg | speed m/s | start (x, y) | floor')
    for r in ref.robots:
        pos = world.position_of(r.robot_id)
        out.append(' | '.join([
            r.robot_id, r.robot_type, 'active' if r.active else 'inactive',
            ','.join(r.skills or []), ','.join(r.capabilities or []),
            f'{r.payload_kg}', f'{r.speed_m_s}', _fmt_xy(pos), world.level_of(r.robot_id)]))

    out.append('\n## Places and objects used by the subtasks')
    out.append('name | position (x, y) | zone | floor | weight kg')
    for name in _entities(inst):
        w = world.weights.get(name)
        out.append(' | '.join([name, _fmt_xy(world.position_of(name)),
                               str(world.zone_of(name) or '-'), world.level_of(name),
                               '-' if w is None else f'{w}']))

    out.append('\n## Subtasks (robot-agnostic; a subtask starts only after all its dependencies are done)')
    for st in inst.subtasks:
        args = ', '.join(f'{k}={v}' for k, v in (st.get('args') or {}).items())
        deps = ', '.join(st.get('dependencies') or []) or '-'
        out.append(f"{st['id']}: {st['required_skills'][0]}({args})  depends on: {deps}")

    out.append('\n## Rules')
    out.append(
        f'1. Time model: a navigate_to step takes distance / speed + {cfg.navigate_overhead_s:g} s '
        f'(straight line from the robot position, or from the previous target if it already moved); '
        f'a pick takes {cfg.pick_time_s:g} s and a place takes {cfg.place_time_s:g} s. '
        f'A robot with speed 0 cannot move: it can only pick or place within '
        f'{cfg.stationary_reach_m:g} m of where it stands.')
    out.append(
        '2. A subtask needs a robot that has its skill (navigate_to, pick, place) and is active.')
    out.append(
        '3. A robot can carry only objects whose total weight is at most its payload.')
    out.append(
        '4. A job is one pick-and-place leg: navigate to the object, pick it, navigate to the '
        'target, place it. All steps of one job must go to the SAME robot. If an object is '
        'placed somewhere and picked up again later, that second leg is a separate job.')
    out.append(
        '5. Instantaneous assignment: every robot gets AT MOST ONE job. '
        'A robot may get no job.')
    spec = (cfg.shared_resources if cfg.shared_resources is not None
            else load_shared_resources())
    from solver_node.capabilities import load_environment_requirements
    env = (cfg.environment_requirements if cfg.environment_requirements is not None
           else load_environment_requirements())
    n = 6
    for rule in (env.get('capability_requirements') or []):
        out.append(f"{n}. Environment rule '{rule.get('name')}': {rule.get('description', '')} "
                   f"A job needs a robot with the capability '{rule.get('capability')}' "
                   f"when {_matcher_words(rule.get('when'))}.")
        n += 1
    for res in (spec.get('resources') or []):
        out.append(f"{n}. Shared resource '{res.get('name')}' (capacity {res.get('capacity')}): "
                   f"{res.get('description', '')} At most {res.get('capacity')} job(s) in the "
                   f"whole mission may use it. A job uses it when "
                   f"{_matcher_words(res.get('used_when'))}.")
        n += 1
    for z in (spec.get('interference_zones') or []):
        out.append(f"{n}. Interference zone '{z.get('name')}': {z.get('description', '')} "
                   f"When k jobs have a step in zone '{z.get('visits_zone')}', each of them "
                   f"is delayed by delay_s[k-1] seconds, with delay_s = {z.get('delay_s')} "
                   f"(extended with the last slope).")
        n += 1
    for c in (spec.get('conflicts') or []):
        out.append(f"{n}. Conflict '{c.get('name')}': robots of types {c.get('robot_types')} "
                   f"must not both work in zone '{c.get('visits_zone')}'.")
        n += 1
    out.append(f'{n}. Objective: minimise the makespan, the time when the last subtask ends. '
               f'Robots work in parallel; a subtask waits for its dependencies.')

    out.append('\n## Answer format\n' + OUTPUT_FORMAT)
    return '\n'.join(out)


# --------------------------------------------------------------------------- parsing
def _json_object(text: str) -> Optional[Dict[str, Any]]:
    text = (text or '').strip()
    m = re.search(r'^```(?:json)?\s*\n(.*?)\n```$', text, re.DOTALL)
    if m:
        text = m.group(1).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        a, b = text.find('{'), text.rfind('}')
        if a >= 0 and b > a:
            try:
                obj = json.loads(text[a:b + 1])
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                return None
    return None


def parse_plan(text: str) -> Tuple[Optional[Dict[str, str]], bool, str, Any]:
    """
    Return ``(plan, claimed_infeasible, note, claimed_makespan)``.

    ``plan`` is ``None`` when the answer has no usable assignment. The parser does not
    repair anything: a wrong robot id stays wrong so the referee can count it.
    """
    obj = _json_object(text)
    if obj is None:
        return None, False, 'unparseable answer', ''
    if obj.get('feasible') is False:
        return None, True, str(obj.get('reason', ''))[:300], ''
    raw = obj.get('assignment')
    plan: Dict[str, str] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            plan[str(k)] = v if isinstance(v, str) else str(v)
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                tid = item.get('subtask') or item.get('subtask_id') or item.get('id')
                rid = item.get('robot') or item.get('robot_id')
                if tid is not None and rid is not None:
                    plan[str(tid)] = str(rid)
    if not plan:
        return None, False, 'no assignment in answer', ''
    return plan, False, '', obj.get('estimated_makespan_s', '')


# --------------------------------------------------------------------------- runner
class LlmRunner:
    """Calls the model, counts tokens, and runs the three variants."""

    def __init__(self, provider: Optional[str] = None, model: Optional[str] = None,
                 temperature: float = 0.0, max_retries: int = 3) -> None:
        from google.genai import types
        from llm_planner import config as cfg
        from llm_planner.llm_client import get_client
        self._types = types
        self.provider = (provider or cfg.LLM_PROVIDER).lower()
        self.client = get_client(self.provider)
        default = cfg.VERTEX_MODEL if self.provider == 'vertex' else cfg.GEMINI_MODEL
        self.model = model or default
        self.temperature = temperature
        self.max_retries = max_retries
        self.pause_s = 0.0

    def describe(self) -> Dict[str, Any]:
        return {'provider': self.provider, 'model': self.model,
                'temperature': self.temperature, 'max_feedback_retries': self.max_retries}

    # ---- one call ------------------------------------------------------
    def _call(self, messages: List[Dict[str, str]], seed: int) -> Tuple[str, Dict[str, int]]:
        t = self._types
        contents = [t.Content(role=('model' if m['role'] == 'assistant' else 'user'),
                              parts=[t.Part.from_text(text=m['content'])])
                    for m in messages if m['role'] != 'system']
        system = next((m['content'] for m in messages if m['role'] == 'system'), None)
        config = t.GenerateContentConfig(system_instruction=system,
                                         response_mime_type='application/json',
                                         temperature=self.temperature, seed=seed)
        last: Optional[Exception] = None
        for attempt in range(4):
            try:
                resp = self.client.models.generate_content(
                    model=self.model, contents=contents, config=config)
                um = resp.usage_metadata
                usage = {
                    'tokens_in': int(getattr(um, 'prompt_token_count', 0) or 0),
                    'tokens_out': int((getattr(um, 'candidates_token_count', 0) or 0)
                                      + (getattr(um, 'thoughts_token_count', 0) or 0)),
                }
                return resp.text or '', usage
            except Exception as exc:                       # rate limit, network, ...
                last = exc
                time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f'api_error: {type(last).__name__}: {str(last)[:200]}')

    # ---- variants ------------------------------------------------------
    def run(self, name: str, inst: Instance, ref: Referee, rep: int, trace) -> MethodResult:
        prompt = render_prompt(inst, ref)
        messages = [{'role': 'system', 'content': SYSTEM_PROMPT},
                    {'role': 'user', 'content': prompt}]
        seed = 1000 * rep + 17
        totals = {'llm_calls': 0, 'tokens_in': 0, 'tokens_out': 0}
        t0 = time.perf_counter()

        def ask(label: str) -> str:
            text, usage = self._call(messages, seed + totals['llm_calls'])
            totals['llm_calls'] += 1
            totals['tokens_in'] += usage['tokens_in']
            totals['tokens_out'] += usage['tokens_out']
            trace.write(json.dumps({
                'instance': inst.id, 'method': name, 'rep': rep, 'call': label,
                'messages': messages if totals['llm_calls'] == 1 else messages[-2:],
                'response': text, 'usage': usage}) + '\n')
            trace.flush()
            messages.append({'role': 'assistant', 'content': text})
            return text

        def done(plan, note, claimed_inf, claimed_ms, retries=0) -> MethodResult:
            return MethodResult(name, plan, time.perf_counter() - t0, note=note,
                                claimed_infeasible=claimed_inf,
                                extras=dict(totals, retries=retries, claimed_makespan=claimed_ms))

        try:
            text = ask('answer')
            plan, claimed_inf, note, claimed_ms = parse_plan(text)

            if name == 'llm_selfcheck':
                messages.append({'role': 'user', 'content': (
                    'Review your answer. Check it against EVERY rule, one by one: robot ids, '
                    'skills, payload, ramp capability, shared resource limits, one job per '
                    'robot, all steps of a job on one robot. If you find a mistake, fix it. '
                    'Answer again with the complete JSON object in the same format.')})
                text = ask('selfcheck')
                plan, claimed_inf, note, claimed_ms = parse_plan(text)
                return done(plan, note, claimed_inf, claimed_ms, retries=1)

            if name == 'llm_feedback':
                retries = 0
                while retries < self.max_retries:
                    if plan is None:
                        problem = note or 'the answer was not a valid assignment'
                        feedback = f'Your answer was rejected: {problem}.'
                    else:
                        score = ref.score(plan)
                        if score.feasible:
                            break
                        feedback = 'Your plan breaks these rules:\n' + '\n'.join(
                            f'- {c}: {d}' for c, d in score.violations[:12])
                    messages.append({'role': 'user', 'content': (
                        feedback + '\nFix every problem and answer again with the complete '
                        'JSON object in the same format.')})
                    retries += 1
                    text = ask(f'feedback{retries}')
                    plan, claimed_inf, note, claimed_ms = parse_plan(text)
                return done(plan, note, claimed_inf, claimed_ms, retries=retries)

            return done(plan, note, claimed_inf, claimed_ms)
        except RuntimeError as exc:
            return MethodResult(name, None, time.perf_counter() - t0, note=str(exc),
                                extras=dict(totals, retries=0))
