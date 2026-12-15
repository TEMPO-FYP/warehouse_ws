"""
Measure the LLM cost of TEMPO's own stages (grounding, decomposition, classification).

The planner does not record token use, so this script wraps it from the outside and
changes none of its code:

* the module-level ``call_llm_chat`` of the three stage modules is wrapped to tag each
  call with its stage, and
* ``client.models.generate_content`` is wrapped to read ``usage_metadata`` of each reply.

Missions are new sentences for the real warehouse scene. None is a copy of a few-shot
example, so the retriever cannot return the answer. Predicted classes are recorded, but
no gold label is claimed.

Run (in the container, with Vertex credentials available)::

    python3 token_cost.py --out /root/shared/ros2/tempo_eval/tempo_tokens --provider vertex
"""

import argparse
import csv
import io
import json
import os
import sys
import threading
import time
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'llm_planner'))

MISSIONS = [
    # one delivery
    ('s1', 1, 'Bring the box from pedestal 6 to the conveyor belt.'),
    ('s2', 1, 'Move the box from pedestal 7 to the conveyor belt.'),
    ('s3', 1, 'Take the box on pedestal 9 on the mezzanine to the conveyor belt.'),
    ('s4', 1, 'Pick the box from pedestal 3 and put it on pedestal 7.'),
    # two deliveries
    ('d1', 2, 'Bring the boxes from pedestals 6 and 7 to the conveyor belt.'),
    ('d2', 2, 'Deliver the box from pedestal 5 and the box from pedestal 2 to the conveyor belt.'),
    ('d3', 2, 'Move the box from pedestal 1 to the conveyor belt and the box from pedestal 10 '
              'to the conveyor belt.'),
    ('d4', 2, 'Take the box from pedestal 3 to pedestal 8, and the box from pedestal 6 '
              'to pedestal 2.'),
    # three and four deliveries
    ('m1', 3, 'Bring the boxes from pedestals 3, 5 and 6 to the conveyor belt.'),
    ('m2', 3, 'Deliver the boxes from pedestals 1, 2 and 7 to the conveyor belt.'),
    ('m3', 4, 'Bring the boxes from pedestals 4, 6, 8 and 9 to the conveyor belt.'),
    ('m4', 4, 'Move the boxes from pedestals 1, 3, 5 and 7 to the conveyor belt.'),
    # order between legs, handoffs, clearing a spot
    ('h1', 2, 'Put the box from pedestal 6 on the conveyor belt, then have the robot arm '
              'pick it up and place it on pedestal 3.'),
    ('h2', 2, 'Place the box from pedestal 7 on the conveyor belt, and then move it from '
              'the belt to pedestal 2.'),
    ('h3', 2, 'Clear pedestal 6 by moving its box to the conveyor belt, then bring the box '
              'from pedestal 7 onto pedestal 6.'),
    ('h4', 2, 'Bring the box from pedestal 9 on the mezzanine and the box from pedestal 3 '
              'to the conveyor belt at the same time.'),
    # larger or looser wording
    ('l1', 5, 'Deliver the boxes from pedestals 1, 3, 4, 5 and 6 to the conveyor belt.'),
    ('l2', 3, 'Bring all boxes from the north floor pedestals to the conveyor belt.'),
    ('l3', 5, 'Bring all boxes from the south floor pedestals to the conveyor belt.'),
    ('l4', 2, 'Move the box from pedestal 10 to the conveyor belt and the box from '
              'pedestal 4 to pedestal 8.'),
]


class Meter:
    """Thread-safe counter of calls and tokens, split by stage."""

    def __init__(self, max_calls):
        self.max_calls = max_calls
        self.lock = threading.Lock()
        self.local = threading.local()
        self.calls = []

    def set_stage(self, stage):
        self.local.stage = stage

    def record(self, usage, seconds):
        with self.lock:
            if len(self.calls) >= self.max_calls:
                raise RuntimeError(f'call cap of {self.max_calls} reached')
            self.calls.append({
                'stage': getattr(self.local, 'stage', 'unknown'),
                'tokens_in': getattr(usage, 'prompt_token_count', 0) or 0,
                'tokens_out': getattr(usage, 'candidates_token_count', 0) or 0,
                'tokens_think': getattr(usage, 'thoughts_token_count', 0) or 0,
                'seconds': seconds,
            })


def install(planner, meter):
    """Wrap the stage entry points and the client of one planner. Planner code is untouched."""
    from llm_planner import orchestrator, scene_graph_grounder, taxonomy_classifier

    for module, stage in ((scene_graph_grounder, 'stage0_grounding'),
                          (orchestrator, 'stage1_decomposition'),
                          (taxonomy_classifier, 'stage2_classification')):
        original = module.call_llm_chat

        def wrapped(client, messages, model=None, _orig=original, _stage=stage):
            meter.set_stage(_stage)
            return _orig(client, messages, model=model)
        module.call_llm_chat = wrapped

    models = planner.client.models
    real = models.generate_content

    def counted(*args, **kwargs):
        t0 = time.perf_counter()
        response = real(*args, **kwargs)
        meter.record(response.usage_metadata, time.perf_counter() - t0)
        return response
    models.generate_content = counted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--provider', default='vertex')
    ap.add_argument('--only', nargs='*', default=None, help='mission ids')
    ap.add_argument('--max-calls', type=int, default=600, help='cost guard')
    args = ap.parse_args()
    os.environ['LLM_PROVIDER'] = args.provider
    os.makedirs(args.out, exist_ok=True)

    from llm_planner.orchestrator import MissionPlanner
    meter = Meter(args.max_calls)
    planner = MissionPlanner()
    install(planner, meter)

    missions = [m for m in MISSIONS if not args.only or m[0] in args.only]
    stages = ['stage0_grounding', 'stage1_decomposition', 'stage2_classification']
    fields = (['mission', 'n_boxes', 'text', 'status', 'subclass', 'time_s', 'total_calls',
               'total_in', 'total_out', 'errors']
              + [f'{s}_{k}' for s in stages for k in ('calls', 'in', 'out')])
    with open(os.path.join(args.out, 'tempo_tokens.csv'), 'w', newline='',
              encoding='utf-8') as f, open(os.path.join(args.out, 'planner_stdout.log'), 'w',
                                           encoding='utf-8') as log:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for n, (mid, boxes, text) in enumerate(missions, 1):
            start = len(meter.calls)
            t0 = time.perf_counter()
            buf = io.StringIO()
            status, subclass, errors = 'exception', '', ''
            try:
                with redirect_stdout(buf):
                    res = planner.plan_and_classify(text)
                status, subclass = res.status, res.itax_subclass or ''
                errors = '; '.join(map(str, res.errors))[:300]
            except Exception as exc:                      # keep going; cost still counts
                errors = f'{type(exc).__name__}: {exc}'[:300]
            log.write(f'==== {mid}: {text}\n{buf.getvalue()}\n')
            mine = meter.calls[start:]
            row = {'mission': mid, 'n_boxes': boxes, 'text': text, 'status': status,
                   'subclass': subclass, 'time_s': round(time.perf_counter() - t0, 2),
                   'total_calls': len(mine), 'total_in': sum(c['tokens_in'] for c in mine),
                   'total_out': sum(c['tokens_out'] + c['tokens_think'] for c in mine),
                   'errors': errors}
            for s in stages:
                sc = [c for c in mine if c['stage'] == s]
                row[f'{s}_calls'] = len(sc)
                row[f'{s}_in'] = sum(c['tokens_in'] for c in sc)
                row[f'{s}_out'] = sum(c['tokens_out'] + c['tokens_think'] for c in sc)
            w.writerow(row)
            f.flush()
            print(f'[{n}/{len(missions)}] {mid} {status:12} {subclass:16} calls={len(mine)} '
                  f'tok={row["total_in"]}+{row["total_out"]} ({row["time_s"]}s)', flush=True)
    with open(os.path.join(args.out, 'calls.json'), 'w', encoding='utf-8') as f:
        json.dump(meter.calls, f)


if __name__ == '__main__':
    main()
