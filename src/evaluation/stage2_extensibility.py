"""
Run the Stage 2 extensibility cases through four classifiers and report.

Systems
  rules_asbuilt   rule_classifier.classify, refuses unknown skills / constraint types only
  rules_strict    the same, but refuses any field it does not recognise (best case for rules)
  llm_full        the real Stage 2: LLM + validator + up to 3 retries
  llm_prompt      the same prompt, one call, schema check only (no plan validator, no retries)

A system that gives no answer (refuses, or the LLM fails validation 3 times) counts as
"no answer". For a case whose correct result is REFUSE, no answer is correct.

    python3 stage2_extensibility.py --out DIR --systems rules_asbuilt rules_strict
    python3 stage2_extensibility.py --out DIR --systems llm_full llm_prompt --reps 2 \
        --provider vertex          (needs credentials)
    python3 stage2_extensibility.py --out DIR --report
"""

import argparse
import csv
import json
import os
import statistics
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'llm_planner'))

import rule_classifier as RC  # noqa: E402
from stage2_cases import build  # noqa: E402
from stage2_cases_v2 import build_v2  # noqa: E402
import stage2_decisions  # noqa: E402

SUBTASK_KEYS = {'id', 'description', 'required_skills', 'args', 'dependencies',
                'temporal_constraints'}
ARG_KEYS = {'location', 'object'}
FLEET_KEYS = {'count', 'payload_capacity_kg', 'speed_m_s', 'capabilities', 'specs'}
RESOURCE_KEYS = {'name', 'capacity', 'jobs_needing_it', 'exceeds_capacity', 'description'}
ZONE_KEYS = {'name', 'zone', 'jobs_in_zone', 'congested', 'description'}
TOP_KEYS = {'resources', 'interference_zones', 'conflicts'}
TC_KEYS = {'same_time': {'type', 'with'}, 'within': {'type', 'after', 'max_gap_s'}}


def unknown_fields(inp):
    """Names of fields the rule classifier has no rule for (used by the strict mode)."""
    bad = []
    for t in inp['subtasks']:
        bad += [f'subtask.{k}' for k in t if k not in SUBTASK_KEYS]
        bad += [f'args.{k}' for k in (t.get('args') or {}) if k not in ARG_KEYS]
        for tc in t.get('temporal_constraints') or []:
            bad += [f'{tc.get("type")}.{k}' for k in tc if k not in TC_KEYS.get(tc.get('type'), set())]
    for name, spec in inp['fleet'].items():
        bad += [f'fleet.{k}' for k in spec if k not in FLEET_KEYS]
    shared = inp.get('shared_resources') or {}
    bad += [f'shared.{k}' for k in shared if k not in TOP_KEYS]
    bad += [f'resource.{k}' for r in shared.get('resources', []) for k in r if k not in RESOURCE_KEYS]
    bad += [f'zone.{k}' for z in shared.get('interference_zones', []) for k in z
            if k not in ZONE_KEYS]
    if shared.get('conflicts'):
        bad.append('conflicts (non-empty)')
    return sorted(set(bad))


def generic_input(inp):
    """Rewrite every temporal constraint by what it refers to, not by its name.

    A constraint that names another subtask id (in any field, also in a list) becomes a
    same_time link to that subtask; one that names no subtask is dropped. The rule
    classifier then decides coupling from whether the two subtasks are in different jobs.
    """
    ids = {t['id'] for t in inp['subtasks']}
    subtasks = []
    for t in inp['subtasks']:
        t = dict(t)
        refs = []
        for tc in t.pop('temporal_constraints', None) or []:
            for k, v in tc.items():
                vals = v if isinstance(v, list) else [v]
                refs += [x for x in vals if k != 'type' and isinstance(x, str) and x in ids]
        if refs:
            t['temporal_constraints'] = [{'type': 'same_time', 'with': r} for r in refs]
        subtasks.append(t)
    return dict(inp, subtasks=subtasks)


def run_rules(case, strict):
    inp = case['input']
    if strict == 'generic':
        g = generic_input(inp)
        r = RC.classify(g['subtasks'], g['fleet'], g['objects'], g.get('shared_resources'))
        return r.subclass, ('' if r.subclass else 'refused: ' + (r.abstain or '')), 0
    if strict:
        bad = unknown_fields(inp)
        if bad:
            return None, 'refused: unknown field(s) ' + ', '.join(bad), 0
    r = RC.classify(inp['subtasks'], inp['fleet'], inp['objects'], inp.get('shared_resources'))
    return r.subclass, ('' if r.subclass else 'refused: ' + (r.abstain or '')), 0


_llm = {}


def llm_setup(provider):
    os.environ['LLM_PROVIDER'] = provider
    from llm_planner.llm_client import get_client
    _llm['client'] = get_client()
    from llm_planner import taxonomy_classifier as TC
    _llm['TC'] = TC
    counter = {'n': 0, 'lock': threading.Lock(), 'cap': 0}
    real = TC.call_llm_chat

    def counted(client, messages, model=None):
        with counter['lock']:
            if counter['n'] >= counter['cap']:
                raise RuntimeError('call cap reached')
            counter['n'] += 1
        return real(client, messages, model=model)
    TC.call_llm_chat = counted
    _llm['counter'] = counter


def run_llm_full(case):
    inp = case['input']
    try:
        res = _llm['TC'].classify_taxonomy(
            inp['subtasks'], objects=inp['objects'], fleet=inp['fleet'], client=_llm['client'],
            max_retries=3, shared_resources=inp.get('shared_resources'))
    except Exception as exc:                              # crash is a result, not a skip
        return None, f'crash: {type(exc).__name__}: {exc}'[:200], 0
    if res.is_success:
        return res.subclass, '', res.attempts
    return None, 'no answer after retries: ' + '; '.join(res.errors)[:200], res.attempts


def run_llm_prompt(case):
    from llm_planner import taxonomy_classifier as TC
    from llm_planner.orchestrator import sanitize_json_response
    from llm_planner.taxonomy_prompt_builder import TAXONOMY_SYSTEM_PROMPT, build_taxonomy_prompt
    from llm_planner.taxonomy_validator import validate_taxonomy_classification
    inp = case['input']
    prompt = build_taxonomy_prompt(inp['subtasks'], inp['fleet'], inp['objects'],
                                   shared_resources=inp.get('shared_resources'))
    try:
        raw = TC.call_llm_chat(_llm['client'], [{'role': 'system', 'content': TAXONOMY_SYSTEM_PROMPT},
                                                {'role': 'user', 'content': prompt}])
        parsed = json.loads(sanitize_json_response(raw))
    except Exception as exc:
        return None, f'no answer: {type(exc).__name__}: {exc}'[:200], 1
    errors = validate_taxonomy_classification(parsed)
    if errors:
        return None, 'no answer (schema): ' + '; '.join(errors)[:200], 1
    return parsed['output_classification']['subclass'], '', 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--systems', nargs='*', default=[])
    ap.add_argument('--reps', type=int, default=1)
    ap.add_argument('--provider', default='vertex')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--max-calls', type=int, default=500)
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--cases', choices=['v1', 'v2', 'all'], default='v1')
    ap.add_argument('--only', nargs='*', default=[], help='case ids or families to run')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, 'stage2_results.csv')
    if args.report:
        return report(path, args.out)

    cases = {'v1': build, 'v2': build_v2, 'all': lambda: build() + build_v2()}[args.cases]()
    if args.only:
        cases = [c for c in cases if c['id'] in args.only or c['family'] in args.only]
    llm_systems = [s for s in args.systems if s.startswith('llm_')]
    if llm_systems:
        llm_setup(args.provider)
        _llm['counter']['cap'] = args.max_calls
    new = not os.path.exists(path)
    f = open(path, 'a', newline='', encoding='utf-8')
    w = csv.DictWriter(f, fieldnames=['case', 'family', 'boundary', 'system', 'rep', 'gold',
                                      'answer', 'note', 'calls'])
    if new:
        w.writeheader()
    lock = threading.Lock()

    def job(c, system, rep):
        if system == 'rules_asbuilt':
            ans, note, calls = run_rules(c, False)
        elif system == 'rules_generic':
            ans, note, calls = run_rules(c, 'generic')
        elif system == 'rules_strict':
            ans, note, calls = run_rules(c, True)
        elif system == 'llm_full':
            ans, note, calls = run_llm_full(c)
        else:
            ans, note, calls = run_llm_prompt(c)
        with lock:
            w.writerow({'case': c['id'], 'family': c['family'], 'boundary': c['boundary'],
                        'system': system, 'rep': rep, 'gold': c['gold'],
                        'answer': ans or 'NO_ANSWER', 'note': note, 'calls': calls})
            f.flush()

    with ThreadPoolExecutor(max_workers=args.workers if llm_systems else 1) as pool:
        futures = [pool.submit(job, c, s, r) for s in args.systems for c in cases
                   for r in range(args.reps if s.startswith('llm_') else 1)]
        for k, fut in enumerate(futures, 1):
            fut.result()
            if k % 20 == 0 or k == len(futures):
                print(f'{k}/{len(futures)} done', flush=True)
    f.close()


def score(row):
    ans, gold = row['answer'], row['gold']
    if gold == 'REFUSE':
        return 'right' if ans == 'NO_ANSWER' else 'wrong_answer'
    if ans == 'NO_ANSWER':
        return 'no_answer'
    return 'right' if ans in gold.split('|') else 'wrong_answer'   # 'A|B' = either is right


def table(rows, title, systems):
    out = [f'### {title}', '', '| System | Cases | Answers given | Correct overall | '
           'Correct when answered | Wrong answers (silent) | No answer |', '|---|---|---|---|---|---|---|']
    for s in systems:
        rs = [r for r in rows if r['system'] == s]
        if not rs:
            continue
        sc = [score(r) for r in rs]
        n = len(rs)
        right, wrong, none = sc.count('right'), sc.count('wrong_answer'), sc.count('no_answer')
        refused_ok = sum(1 for r in rs if r['gold'] == 'REFUSE' and score(r) == 'right')
        given = sum(1 for r in rs if r['answer'] != 'NO_ANSWER')
        right_given = right - refused_ok          # correct answers (not correct refusals)
        out.append(f'| {s} | {n} | {given} ({100 * given / n:.0f}%) | {right} ({100 * right / n:.0f}%) | '
                   f'{right_given}/{given} ({100 * right_given / given:.0f}%) | {wrong} ({100 * wrong / n:.0f}%) | '
                   f'{none} ({100 * none / n:.0f}%) |' if given else
                   f'| {s} | {n} | 0 | {right} | - | {wrong} | {none} |')
    return out + ['']


def report(path, out_dir):
    rows = list(csv.DictReader(open(path, encoding='utf-8')))
    rows = stage2_decisions.apply(rows)            # team label decisions (see that file)
    systems = [s for s in ('rules_asbuilt', 'rules_strict', 'rules_generic', 'llm_full', 'llm_prompt')
               if any(r['system'] == s for r in rows)]
    main_rows = [r for r in rows if r['boundary'] != 'True']
    md = ['# Stage 2 extensibility test', '',
          f'{len({r["case"] for r in rows})} cases ({len({r["case"] for r in rows if r["boundary"] == "True"})} '
          'boundary cases excluded from the main tables), correct classes written before any run.', '',
          '"Wrong answers (silent)" = the system gave a class and it was wrong. "No answer" = the system '
          'refused, or the LLM failed validation after 3 tries.', '']
    md += table(main_rows, 'All cases (without boundary cases)', systems)
    for fam in ('control', 'robot', 'skill', 'constraint', 'resource', 'constraint2'):
        md += table([r for r in main_rows if r['family'] == fam], f'Family: {fam}', systems)
    md += table([r for r in rows if r['boundary'] == 'True'], 'Boundary cases only', systems)
    md += ['### Case by case', '', '| case | family | correct class | ' + ' | '.join(systems) + ' |',
           '|---|---|---|' + '---|' * len(systems)]
    for cid in sorted({r['case'] for r in rows}):
        cr = [r for r in rows if r['case'] == cid]
        cells = []
        for s in systems:
            sr = [r for r in cr if r['system'] == s]
            if not sr:
                cells.append('-')
                continue
            marks = [('OK' if score(r) == 'right' else r['answer'].replace('NO_ANSWER', 'no answer'))
                     for r in sr]
            cells.append(marks[0] if len(set(marks)) == 1 else ' / '.join(marks))
        md.append(f'| {cid}{"*" if cr[0]["boundary"] == "True" else ""} | {cr[0]["family"]} | '
                  f'{cr[0]["gold"]} | ' + ' | '.join(cells) + ' |')
    md.append('')
    md.append('`*` = boundary case.')
    with open(os.path.join(out_dir, 'stage2_report.md'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(md))
    print('\n'.join(md))


if __name__ == '__main__':
    main()
