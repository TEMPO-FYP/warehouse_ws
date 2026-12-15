#!/usr/bin/env python3
"""
Turn ``results.csv`` into tables (report.md) and figures (PNG).

Usage:
    python3 report.py --in eval_out --out eval_out/report

Statistics
----------
* One trial = one (mission, repetition). Confidence intervals come from a CLUSTER
  bootstrap: whole missions are resampled (2000 times), so repetitions of one mission
  are not counted as independent evidence.
* Paired tests compare two methods on the same missions: McNemar (exact binomial) for
  success, Wilcoxon signed-rank for the makespan ratio where both plans are feasible.
* API failures (note starts with ``api_error``) are dropped, not counted as LLM failures.

Metric definitions
------------------
success         plan satisfies every rule (referee)
no plan         the method returned nothing (dead end, unparseable answer, or it said
                "infeasible" although a plan exists)
hallucination   plan names a robot or subtask that does not exist, or leaves one out
gap %           100 * (makespan / best-known makespan - 1), feasible plans only
SWE             success-weighted makespan efficiency: mean of
                success * best_known / max(makespan, best_known); 1 is perfect and a
                failed plan scores 0. (After LiP-LLM's SPL, with makespan for path length.)
"""

import argparse
import csv
import math
import os
import random
import statistics
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

METHOD_ORDER = ['ours', 'ours_auction', 'greedy_pair', 'greedy_seq', 'roundrobin',
                'llm_oneshot', 'llm_selfcheck', 'llm_feedback']
LABEL = {'ours': 'TEMPO (ours)', 'ours_auction': 'M+ auction (alternative XD solver)', 'greedy_pair': 'Greedy (pair)',
         'greedy_seq': 'Greedy (sequential)', 'roundrobin': 'Round-robin',
         'llm_oneshot': 'Direct LLM', 'llm_selfcheck': 'LLM + self-check',
         'llm_feedback': 'LLM + referee feedback (oracle)'}
COLOR = {'ours': '#1f6fd0', 'ours_auction': '#6aa9ee', 'greedy_pair': '#e6821e',
         'greedy_seq': '#f2b36b', 'roundrobin': '#8c8c8c', 'llm_oneshot': '#c0392b',
         'llm_selfcheck': '#e57373', 'llm_feedback': '#8e44ad'}
PLOTTED = ('ours', 'greedy_seq', 'llm_oneshot')   # the three methods shown in every figure
PLOT_NAME = {'ours': 'TEMPO (ours)', 'greedy_seq': 'Greedy', 'llm_oneshot': 'Direct LLM'}
COMPARED = ['ours', 'greedy_pair', 'greedy_seq', 'llm_oneshot', 'llm_selfcheck', 'llm_feedback']
HALL = ('UNKNOWN_SUBTASK', 'UNKNOWN_ROBOT', 'MISSING_ASSIGNMENT')


# --------------------------------------------------------------------------- loading
def load(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['note'].startswith('api_error'):
                continue
            for k in ('rep', 'n_jobs', 'n_robots', 'k'):
                r[k] = int(float(r[k])) if r[k] != '' else None
            for k in ('makespan', 'ref_makespan', 'gap_pct', 'sum_gap_pct', 'time_s', 'load_balance',
                      'utilization', 'tokens_in', 'tokens_out', 'llm_calls', 'retries'):
                r[k] = float(r[k]) if r[k] != '' else None
            for k in ('feasible', 'plan_produced', 'claimed_infeasible', 'ref_ok'):
                r[k] = r[k] == 'True'
            rows.append(r)
    return [r for r in rows if r['ref_ok']]


# --------------------------------------------------------------------------- stats
def cluster_ci(rows: Sequence[Dict[str, Any]], fn, n_boot: int = 2000, seed: int = 0):
    """Mean of fn(row) with a 95% cluster-bootstrap interval over missions."""
    by_inst: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        v = fn(r)
        if v is not None:
            by_inst[r['instance']].append(v)
    if not by_inst:
        return None, None, None
    means = [statistics.mean(v) for v in by_inst.values()]
    point = statistics.mean(means)
    if len(means) < 2:
        return point, point, point
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        sample = [means[rng.randrange(len(means))] for _ in means]
        boots.append(statistics.mean(sample))
    boots.sort()
    return point, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


def swe(r: Dict[str, Any]) -> float:
    if not r['feasible'] or not r['makespan']:
        return 0.0
    return r['ref_makespan'] / max(r['makespan'], r['ref_makespan'])


def fmt(x: Optional[float], digits: int = 2, pct: bool = False) -> str:
    if x is None:
        return '-'
    return f'{100 * x:.0f}%' if pct else f'{x:.{digits}f}'


def ci_str(t, digits: int = 2, pct: bool = False) -> str:
    p, lo, hi = t
    if p is None:
        return '-'
    return f'{fmt(p, digits, pct)} [{fmt(lo, digits, pct)}, {fmt(hi, digits, pct)}]'


# --------------------------------------------------------------------------- tables
def by_method(rows):
    out = defaultdict(list)
    for r in rows:
        out[r['method']].append(r)
    return {m: out[m] for m in METHOD_ORDER if m in out}


def summary_table(rows: List[Dict[str, Any]], title: str) -> List[str]:
    lines = [f'### {title}', '',
             '| Method | Trials | Success | No plan | Hallucination | Gap % (feasible) | SWE | '
             'Plan time (s) | LLM calls | Tokens in+out |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for m, rs in by_method(rows).items():
        succ = cluster_ci(rs, lambda r: float(r['feasible']))
        noplan = cluster_ci(rs, lambda r: float(not r['plan_produced']))
        hall = cluster_ci(rs, lambda r: float(any(c in r['violation_codes'] for c in HALL)))
        gap = cluster_ci(rs, lambda r: r['gap_pct'] if r['feasible'] else None)
        sw = cluster_ci(rs, swe)
        tsec = statistics.median([r['time_s'] for r in rs if r['time_s'] is not None] or [0])
        calls = [r['llm_calls'] for r in rs if r['llm_calls'] is not None]
        toks = [(r['tokens_in'] or 0) + (r['tokens_out'] or 0) for r in rs
                if r['tokens_in'] is not None]
        lines.append(' | '.join([
            f'| {LABEL.get(m, m)}', str(len(rs)), ci_str(succ, pct=True), ci_str(noplan, pct=True),
            ci_str(hall, pct=True), ci_str(gap, 1), ci_str(sw, 2), f'{tsec:.3g}',
            f'{statistics.mean(calls):.1f}' if calls else '-',
            f'{statistics.mean(toks):,.0f}' if toks else '-']) + ' |')
    return lines + ['']


def violation_table(rows) -> List[str]:
    codes = ['NO_PLAN', 'UNKNOWN_ROBOT', 'UNKNOWN_SUBTASK', 'MISSING_ASSIGNMENT', 'JOB_SPLIT',
             'ROBOT_REUSED', 'SKILL', 'PAYLOAD', 'CAPABILITY', 'REACH', 'INACTIVE',
             'RESOURCE_LIMIT', 'CONFLICT', 'TIMING', 'OTHER']
    present = [c for c in codes if any(c in r['violation_codes'] for r in rows)]
    lines = ['### Why plans fail (share of trials that contain each violation)', '',
             '| Method | ' + ' | '.join(present) + ' |', '|---|' + '---|' * len(present)]
    for m, rs in by_method(rows).items():
        cells = []
        for c in present:
            n = sum(1 for r in rs if c in r['violation_codes'].split('|'))
            cells.append(f'{100 * n / len(rs):.0f}%' if n else '.')
        lines.append(f'| {LABEL.get(m, m)} | ' + ' | '.join(cells) + ' |')
    return lines + ['']


def group_table(rows, key: str, title: str, methods: Sequence[str]) -> List[str]:
    keys = sorted({r[key] for r in rows}, key=lambda v: (str(type(v)), v))
    lines = [f'### {title}', '', '| ' + key + ' | ' + ' | '.join(LABEL[m] for m in methods) + ' |',
             '|---|' + '---|' * len(methods)]
    for kv in keys:
        cells = []
        for m in methods:
            rs = [r for r in rows if r[key] == kv and r['method'] == m]
            if not rs:
                cells.append('-')
                continue
            s = statistics.mean(float(r['feasible']) for r in rs)
            g = [r['gap_pct'] for r in rs if r['feasible'] and r['gap_pct'] is not None]
            cells.append(f'{100 * s:.0f}% ok' + (f', gap {statistics.mean(g):.1f}%' if g else ''))
        lines.append(f'| {kv} | ' + ' | '.join(cells) + ' |')
    return lines + ['']


def paired(rows, a: str, b: str) -> Optional[str]:
    """Paired comparison of method a against method b on the missions both ran."""
    def per_instance(m):
        d = defaultdict(list)
        for r in rows:
            if r['method'] == m:
                d[r['instance']].append(r)
        return d
    A, B = per_instance(a), per_instance(b)
    common = sorted(set(A) & set(B))
    if len(common) < 5:
        return None
    sa = [statistics.mean(float(r['feasible']) for r in A[i]) for i in common]
    sb = [statistics.mean(float(r['feasible']) for r in B[i]) for i in common]
    a_only = sum(1 for x, y in zip(sa, sb) if x > y)
    b_only = sum(1 for x, y in zip(sa, sb) if y > x)
    p_mc = (stats.binomtest(a_only, a_only + b_only, 0.5).pvalue
            if a_only + b_only else 1.0)
    ratios = []
    for i in common:
        ma = [r['makespan'] for r in A[i] if r['feasible']]
        mb = [r['makespan'] for r in B[i] if r['feasible']]
        if ma and mb:
            ratios.append(statistics.mean(mb) / statistics.mean(ma))
    txt = (f'| {LABEL[a]} vs {LABEL[b]} | {len(common)} | {a_only} / {b_only} | {p_mc:.3g} | ')
    if len(ratios) >= 6 and any(abs(x - 1) > 1e-9 for x in ratios):
        w = stats.wilcoxon([x - 1.0 for x in ratios])
        txt += f'{len(ratios)} | {statistics.median(ratios):.3f} | {w.pvalue:.3g} |'
    else:
        txt += f'{len(ratios)} | {statistics.median(ratios):.3f} | n/a |' if ratios else '0 | - | n/a |'
    return txt


def paired_table(rows) -> List[str]:
    present = list(by_method(rows))
    lines = ['### Paired comparisons on the same missions', '',
             '"Only a / only b" = missions where only one method succeeds (McNemar exact test). '
             'Ratio = makespan of b divided by makespan of a, median over missions where both '
             'succeed (>1 means a is faster); Wilcoxon signed-rank test.', '',
             '| a vs b | Missions | Only a / only b | p (success) | Both ok | Median ratio | p (makespan) |',
             '|---|---|---|---|---|---|---|']
    for b in present:
        if b != 'ours' and 'ours' in present:
            row = paired(rows, 'ours', b)
            if row:
                lines.append(row)
    return lines + ['']


def consistency_table(rows) -> List[str]:
    lines = ['### Run-to-run consistency (LLM methods, repeated runs)', '',
             '| Method | Missions with >1 run | Same outcome in every run | Makespan CV across runs |',
             '|---|---|---|---|']
    for m, rs in by_method(rows).items():
        if not m.startswith('llm_'):
            continue
        d = defaultdict(list)
        for r in rs:
            d[r['instance']].append(r)
        multi = {i: v for i, v in d.items() if len(v) > 1}
        if not multi:
            continue
        same = sum(1 for v in multi.values() if len({x['feasible'] for x in v}) == 1)
        cvs = []
        for v in multi.values():
            ms = [x['makespan'] for x in v if x['feasible']]
            if len(ms) > 1 and statistics.mean(ms) > 0:
                cvs.append(statistics.pstdev(ms) / statistics.mean(ms))
        lines.append(f'| {LABEL[m]} | {len(multi)} | {same} ({100 * same / len(multi):.0f}%) | '
                     f'{statistics.mean(cvs):.3f} |' if cvs else
                     f'| {LABEL[m]} | {len(multi)} | {same} ({100 * same / len(multi):.0f}%) | - |')
    return lines + ['']


# --------------------------------------------------------------------------- figures
def line_plot(rows, ykey, ylabel, path, title, log=False, pct=False):
    sizes = sorted({r['n_jobs'] for r in rows})
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for m, rs in by_method(rows).items():
        xs, ys, lo, hi = [], [], [], []
        for n in sizes:
            sub = [r for r in rs if r['n_jobs'] == n]
            if not sub:
                continue
            fn = ykey if callable(ykey) else (lambda r, k=ykey: r[k])
            p, a, b = cluster_ci(sub, fn, n_boot=500)
            if p is None:
                continue
            xs.append(n)
            ys.append(100 * p if pct else p)
            lo.append(100 * a if pct else a)
            hi.append(100 * b if pct else b)
        if xs:
            ax.plot(xs, ys, marker='o', label=PLOT_NAME.get(m, LABEL[m]), color=COLOR[m], lw=1.8)
            ax.fill_between(xs, lo, hi, color=COLOR[m], alpha=0.12)
    ax.set_xlabel('Number of jobs in the mission')
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    if log:
        ax.set_yscale('log')
    ax.set_xscale('log', base=2)
    ax.set_xticks(sizes)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def gap_plot(rows, path, keep=('ours', 'greedy_seq', 'llm_oneshot')):
    """Simple gap-against-size figure for slides: three methods, no bands.

    A line has a hole where the method has no feasible plan (the gap is then undefined);
    a cross at the top marks that size. A hollow marker has fewer than 5 plans behind it.
    """
    min_plans = 5
    rows = [r for r in rows if r['method'] in keep]
    sizes = sorted({r['n_jobs'] for r in rows})
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    top = 17
    for m in [k for k in keep if k in {r['method'] for r in rows}]:
        rs = [r for r in rows if r['method'] == m]
        xs, ys, solid = [], [], []
        ys_line = []
        for n in sizes:
            sub = [r for r in rs if r['n_jobs'] == n]
            ok = [r['gap_pct'] for r in sub if r['feasible'] and r['gap_pct'] is not None]
            if not ok:
                ax.plot(n, top * 0.97, marker='x', color=COLOR[m], ms=9, mew=2.4, ls='none')
                ys_line.append(float('nan'))      # break the line at a hole
                continue
            xs.append(n)
            ys.append(statistics.mean(ok))
            ys_line.append(ys[-1])
            solid.append(len(ok) >= min_plans)
        ax.plot(sizes, ys_line, color=COLOR[m], lw=2, label=PLOT_NAME[m])
        for x, y, full in zip(xs, ys, solid):
            ax.plot(x, y, marker='o', ms=8, color=COLOR[m], mfc=COLOR[m] if full else 'white',
                    mew=2, ls='none')
    ax.plot([], [], marker='x', color='0.3', ls='none', ms=8, mew=2, label='no feasible plan')
    ax.plot([], [], marker='o', mfc='white', color='0.3', ls='none', ms=8, mew=2,
            label='fewer than 5 plans')
    ax.set_ylim(-0.8, top)
    ax.set_xlabel('Number of jobs in the mission')
    ax.set_ylabel('Gap to best makespan (%)\nfeasible plans only')
    ax.set_xscale('log', base=2)
    ax.set_xticks(sizes)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc='upper left', bbox_to_anchor=(0.0, 0.93))
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def violation_bars(rows, path):
    groups = {'Hallucination': HALL, 'Wrong robot for the job': ('SKILL', 'PAYLOAD', 'CAPABILITY', 'REACH', 'INACTIVE'),
              'Job split / reused robot': ('JOB_SPLIT', 'ROBOT_REUSED'),
              'Shared-resource / conflict': ('RESOURCE_LIMIT', 'CONFLICT'),
              'No plan': ('NO_PLAN',)}
    ms = list(by_method(rows))
    fig, ax = plt.subplots(figsize=(8, 4.4))
    bottom = np.zeros(len(ms))
    palette = ['#c0392b', '#e6821e', '#f1c40f', '#27ae60', '#7f8c8d']
    for (name, codes), col in zip(groups.items(), palette):
        vals = []
        for m in ms:
            rs = [r for r in rows if r['method'] == m]
            vals.append(100 * sum(1 for r in rs if any(c in r['violation_codes'].split('|')
                                                        for c in codes)) / len(rs))
        ax.bar([PLOT_NAME.get(m, LABEL[m]) for m in ms], vals, bottom=bottom, label=name, color=col)
        bottom += np.array(vals)
    ax.set_ylabel('Trials with this kind of failure (%)')
    ax.set_title('How plans fail (a plan can show several kinds)', fontsize=11)
    ax.tick_params(axis='x', rotation=28, labelsize=8)
    for lab in ax.get_xticklabels():
        lab.set_ha('right')
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='inp', default='eval_out')
    ap.add_argument('--out', default=None)
    ap.add_argument('--methods', nargs='+', default=COMPARED,
                    help='methods to show (the auction and round-robin are left out by default)')
    args = ap.parse_args()
    out = args.out or os.path.join(args.inp, 'report')
    os.makedirs(out, exist_ok=True)
    rows = [r for r in load(os.path.join(args.inp, 'results.csv'))
            if r['method'] in args.methods]
    if not rows:
        raise SystemExit('no rows')

    present = list(by_method(rows))
    md = ['# TEMPO allocation comparison: results', '',
          f'{len({r["instance"] for r in rows})} missions, {len(rows)} trials, '
          f'methods: {", ".join(LABEL[m] for m in present)}.', '',
          'All methods get the same validated task graph. A single referee scores every plan. '
          'Gap and SWE use the best-known makespan (exact MILP, 120 s limit).', '']
    md += summary_table(rows, 'All missions')
    for track in sorted({r['track'] for r in rows}):
        md += summary_table([r for r in rows if r['track'] == track], f'Track: {track}')
    wh = [r for r in rows if r['track'] == 'warehouse']
    if wh:
        md += group_table(wh, 'family', 'Warehouse track by mission family',
                          [m for m in present if m in ('ours', 'greedy_pair', 'roundrobin',
                                                       'llm_oneshot', 'llm_feedback')])
    md += group_table(rows, 'n_jobs', 'By mission size (jobs)',
                      [m for m in present if m in ('ours', 'greedy_pair', 'llm_oneshot',
                                                   'llm_selfcheck', 'llm_feedback')])
    md += violation_table(rows)
    md += paired_table(rows)
    md += consistency_table(rows)
    with open(os.path.join(out, 'report.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md))

    rows = [r for r in rows if r['method'] in PLOTTED]      # figures show three methods only
    line_plot(rows, lambda r: float(r['feasible']), 'Success rate (%)',
              os.path.join(out, 'success_vs_size.png'), 'Success rate against mission size', pct=True)
    gap_plot(rows, os.path.join(out, 'gap_vs_size.png'))
    line_plot(rows, swe, 'Success-weighted makespan efficiency',
              os.path.join(out, 'swe_vs_size.png'), 'SWE against mission size (1 = best)')
    line_plot(rows, lambda r: max(r['time_s'], 1e-5), 'Planning time (s), floor 10 µs',
              os.path.join(out, 'time_vs_size.png'), 'Planning time against mission size', log=True)
    violation_bars(rows, os.path.join(out, 'violations.png'))
    print(f'wrote {out}/report.md and figures')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
