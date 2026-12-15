#!/usr/bin/env python3
"""
Run the allocation comparison: every method on every mission, scored by one referee.

Usage (run in the container; scipy, networkx and the solver_node package are needed):
    cd /root/warehouse_ws/src/solver_node/scripts/eval
    python3 run_eval.py --quick --methods ours greedy_pair greedy_seq roundrobin
    python3 run_eval.py --out /root/eval_out --methods all --reps 3 --llm-provider gemini

Outputs in ``--out``:
    results.csv       one row per (instance, method, repetition)
    llm_trace.jsonl   every LLM prompt, answer and referee verdict (LLM methods)
    settings.json     everything needed to repeat the run

The run can be stopped and started again with ``--resume``: finished
(instance, method, repetition) triples are skipped.
"""

import argparse
import csv
import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import methods as M  # noqa: E402
import missions as MS  # noqa: E402
from scoring import Referee  # noqa: E402

COLUMNS = [
    'instance', 'track', 'family', 'k', 'n_jobs', 'n_robots', 'gold_subclass', 'method', 'rep',
    'plan_produced', 'claimed_infeasible', 'feasible', 'violation_codes', 'n_violations',
    'makespan', 'sum_finish', 'ref_ok', 'ref_makespan', 'ref_sum', 'ref_optimal', 'gap_pct',
    'sum_gap_pct',
    'total_busy_s', 'load_balance', 'utilization', 'robots_used', 'time_s',
    'llm_calls', 'tokens_in', 'tokens_out', 'retries', 'claimed_makespan', 'note',
]
LLM_METHOD_NAMES = ('llm_oneshot', 'llm_selfcheck', 'llm_feedback')


def _row(inst, ref, ref_info, res: M.MethodResult, rep: int) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        'instance': inst.id, 'track': inst.track, 'family': inst.family,
        'k': inst.meta.get('k'), 'n_jobs': len(ref.jobs), 'n_robots': len(ref.robots),
        'gold_subclass': inst.gold_subclass, 'method': res.method, 'rep': rep,
        'plan_produced': res.plan is not None, 'claimed_infeasible': res.claimed_infeasible,
        'time_s': round(res.time_s, 4), 'note': res.note,
        'ref_ok': ref_info['ok'], 'ref_makespan': ref_info['makespan'],
        'ref_sum': ref_info['sum'],
        'ref_optimal': ref_info['optimal'],
        'llm_calls': res.extras.get('llm_calls', ''), 'tokens_in': res.extras.get('tokens_in', ''),
        'tokens_out': res.extras.get('tokens_out', ''), 'retries': res.extras.get('retries', ''),
        'claimed_makespan': res.extras.get('claimed_makespan', ''),
    }
    if res.plan is None:
        row.update(feasible=False, violation_codes='NO_PLAN', n_violations=1)
        return row
    score = ref.score(res.plan)
    row.update(feasible=score.feasible, violation_codes='|'.join(score.codes),
               n_violations=len(score.violations))
    if score.feasible:
        row.update(makespan=round(score.makespan, 3), sum_finish=round(score.sum_finish, 3),
                   total_busy_s=round(score.total_busy_s, 3),
                   load_balance=round(score.load_balance or 0.0, 4),
                   utilization=round(score.utilization or 0.0, 4),
                   robots_used=score.robots_used)
        if ref_info['ok'] and ref_info['makespan']:
            row['gap_pct'] = round(100.0 * (score.makespan / ref_info['makespan'] - 1.0), 3)
        if ref_info['ok'] and ref_info['sum']:
            row['sum_gap_pct'] = round(100.0 * (score.sum_finish / ref_info['sum'] - 1.0), 3)
    return row


def _reference(inst, ref) -> Dict[str, Any]:
    """Best-known makespan (exact MILP) and best-known sum of finish times."""
    res = M.reference(inst, ref)
    info = {'ok': False, 'makespan': '', 'sum': '', 'optimal': ''}
    if res.plan is not None:
        score = ref.score(res.plan)
        if score.feasible:
            best_sum = score.sum_finish
            if inst.gold_subclass.startswith('ND'):      # LSAP minimises the sum exactly
                hung = M.ours(inst, ref)
                if hung.plan is not None:
                    hs = ref.score(hung.plan)
                    if hs.feasible:
                        best_sum = min(best_sum, hs.sum_finish)
            info = {'ok': True, 'makespan': round(score.makespan, 3),
                    'sum': round(best_sum, 3), 'optimal': res.extras.get('optimal')}
    return info


def _load_done(path: str) -> set:
    done = set()
    if os.path.exists(path):
        with open(path, newline='', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                done.add((r['instance'], r['method'], int(r['rep'])))
    return done


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--out', default='eval_out')
    ap.add_argument('--quick', action='store_true', help='small smoke set')
    ap.add_argument('--methods', nargs='+', default=['ours', 'greedy_pair', 'greedy_seq'],
                    help="names, or 'all' (ours, both greedy rules and the three LLM variants). "
                         'Optional extras: roundrobin (floor), ours_auction (a different XD '
                         'solver inside TEMPO, not a competitor)')
    ap.add_argument('--reps', type=int, default=3, help='repetitions of each LLM method')
    ap.add_argument('--only', nargs='*', default=None, help='keep instance ids containing these')
    ap.add_argument('--llm-provider', default=None, help='gemini | vertex | groq | openrouter')
    ap.add_argument('--llm-model', default=None)
    ap.add_argument('--llm-temperature', type=float, default=0.0)
    ap.add_argument('--llm-max-retries', type=int, default=3)
    ap.add_argument('--workers', type=int, default=6, help='parallel LLM requests')
    ap.add_argument('--max-calls', type=int, default=4000,
                    help='stop sending LLM requests after this many (cost guard)')
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args(argv)

    wanted = (['ours', 'greedy_pair', 'greedy_seq'] + list(LLM_METHOD_NAMES)
              if args.methods == ['all'] else args.methods)
    llm_wanted = [m for m in wanted if m in LLM_METHOD_NAMES]
    methods: Dict[str, Any] = {m: M.NON_LLM_METHODS[m] for m in wanted if m in M.NON_LLM_METHODS}
    llm = None
    if llm_wanted:
        import llm_methods as LM   # imported late: needs the LLM client and credentials
        llm = LM.LlmRunner(provider=args.llm_provider, model=args.llm_model,
                           temperature=args.llm_temperature, max_retries=args.llm_max_retries)

    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, 'results.csv')
    done = _load_done(csv_path) if args.resume else set()
    new_file = not (args.resume and os.path.exists(csv_path))
    with open(os.path.join(args.out, 'settings.json'), 'w', encoding='utf-8') as f:
        json.dump({'argv': vars(args), 'methods': wanted,
                   'deployment_milp_limit_s': M.DEPLOYMENT_MILP_LIMIT_S,
                   'reference_milp_limit_s': M.REFERENCE_MILP_LIMIT_S,
                   'llm': llm.describe() if llm else None}, f, indent=1)

    instances = MS.default_set(quick=args.quick)
    if args.only:
        instances = [i for i in instances if any(o in i.id for o in args.only)]
    print(f'{len(instances)} missions, methods: {wanted}')

    out_f = open(csv_path, 'a' if not new_file else 'w', newline='', encoding='utf-8')
    writer = csv.DictWriter(out_f, fieldnames=COLUMNS)
    if new_file:
        writer.writeheader()
    trace = open(os.path.join(args.out, 'llm_trace.jsonl'), 'a', encoding='utf-8')

    lock = threading.Lock()

    class LockedTrace:
        """File wrapper so that parallel LLM calls do not interleave their lines."""

        def write(self, text):
            with lock:
                trace.write(text)

        def flush(self):
            with lock:
                trace.flush()

    locked_trace = LockedTrace()
    calls_used = [0]

    def run_llm(name, inst, ref, ref_info, rep):
        if calls_used[0] >= args.max_calls:
            return
        res = llm.run(name, inst, ref, rep, locked_trace)
        with lock:
            calls_used[0] += res.extras.get('llm_calls', 0) or 0
            writer.writerow(_row(inst, ref, ref_info, res, rep))
            out_f.flush()

    t_start = time.time()
    pool = ThreadPoolExecutor(max_workers=max(1, args.workers))
    futures = []
    for n, inst in enumerate(instances, 1):
        ref = Referee(inst.subtasks, inst.fleet, inst.world, inst.cfg)
        ref_info = _reference(inst, ref)
        for name in methods:
            if (inst.id, name, 0) not in done:
                with lock:
                    writer.writerow(_row(inst, ref, ref_info, methods[name](inst, ref), 0))
                    out_f.flush()
        for name in llm_wanted:
            for rep in range(args.reps):
                if (inst.id, name, rep) not in done:
                    futures.append(pool.submit(run_llm, name, inst, ref, ref_info, rep))
        print(f'[{n}/{len(instances)}] {inst.id}  jobs={len(ref.jobs)} robots={len(ref.robots)} '
              f'ref={ref_info["makespan"] or "none"}  queued LLM runs: {len(futures)}  '
              f'({time.time() - t_start:.0f}s)', flush=True)
    for i, fut in enumerate(futures, 1):
        fut.result()
        if i % 20 == 0 or i == len(futures):
            print(f'  LLM runs finished: {i}/{len(futures)}  API calls: {calls_used[0]}  '
                  f'({time.time() - t_start:.0f}s)', flush=True)
    pool.shutdown()
    if calls_used[0] >= args.max_calls:
        print(f'STOPPED: reached the cap of {args.max_calls} API calls')
    out_f.close()
    trace.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
