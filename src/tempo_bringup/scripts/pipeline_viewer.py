#!/usr/bin/env python3
"""
TEMPO pipeline viewer: one window that shows how the pipeline handles a mission.

It only listens. Left to right it shows:

1. Decomposition  (/mission/plan): the Stage 1 subtask DAG.
2. Classification (/mission/plan): the iTax axes, subclass and reasoning.
3. Allocation     (/mission/assigned_plan): the solver output (ND: cost matrix with
   the chosen cells; XD: Gantt chart of the schedule).

While the robots run, /mission/subtask and /mission/feedback color the DAG nodes:
grey = pending, blue = running, green = done, red = failed.

Usage (in the container, workspace sourced)::

    python3 src/tempo_bringup/scripts/pipeline_viewer.py
    python3 src/tempo_bringup/scripts/pipeline_viewer.py \
        --replay PLAN.json ASSIGNED.json [--speed 20]          # no ROS
    python3 src/tempo_bringup/scripts/pipeline_viewer.py \
        --replay PLAN.json ASSIGNED.json --screenshot out.png [--upto plan|assigned|exec]
        [--at SECONDS]                                         # write a PNG, no window
"""

import argparse
import json
import queue
import textwrap
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import networkx as nx

PLAN_TOPIC = '/mission/plan'
ASSIGNED_TOPIC = '/mission/assigned_plan'
SUBTASK_TOPIC = '/mission/subtask'
FEEDBACK_TOPIC = '/mission/feedback'

# Same status words as dispatcher_node._handle_feedback.
FAIL_STATUSES = {'failed', 'failure', 'error', 'rejected'}

PENDING, RUNNING, DONE, FAILED = 'pending', 'running', 'done', 'failed'
STATUS_FILL = {PENDING: '#e9e9e9', RUNNING: '#8ecae6', DONE: '#95d5a0', FAILED: '#f4a3a3'}
ROBOT_PALETTE = ['#e07a10', '#7b4fb5', '#138a8f', '#8c564b', '#c2408f', '#5a6f1f']
CROSS_EDGE_COLOR = '#d62728'
GREY = '#777777'


# ----------------------------------------------------------------------------- state
class PipelineState:
    """Everything the window shows for the current plan (no ROS, no drawing)."""

    def __init__(self) -> None:
        """Start with no plan."""
        self.reset(None)

    def reset(self, plan_id: Optional[str]) -> None:
        """Forget the current plan and start on ``plan_id``."""
        self.plan_id = plan_id
        self.plan: Optional[Dict[str, Any]] = None
        self.assigned: Optional[Dict[str, Any]] = None
        self.status: Dict[str, str] = {}
        self.failed_task: Optional[str] = None
        self.exec_started: Optional[float] = None
        self.exec_finished: Optional[float] = None

    # -- payload accessors
    @property
    def subtasks(self) -> List[Dict[str, Any]]:
        """Return the Stage 1 subtasks: from the plan, else from the solver output."""
        if self.plan:
            return list((self.plan.get('plan') or {}).get('subtasks') or [])
        return list(self.output.get('subtasks') or [])

    @property
    def output(self) -> Dict[str, Any]:
        """Return the solver's ``output`` block, or ``{}``."""
        return (self.assigned or {}).get('output') or {}

    @property
    def robot_of(self) -> Dict[str, str]:
        """Subtask id -> robot, once allocated."""
        return {t['id']: t.get('robot', '') for t in self.output.get('subtasks') or []
                if isinstance(t, dict) and 'id' in t}

    # -- messages
    def on_plan(self, payload: Dict[str, Any]) -> bool:
        """Handle /mission/plan. A new plan id resets the state."""
        if payload.get('status') != 'ok':
            return False
        plan = payload.get('plan') or {}
        pid = plan.get('plan_id') or payload.get('plan_id') or 'unknown_plan'
        self.reset(pid)
        self.plan = payload
        self.status = {t['id']: PENDING for t in self.subtasks if 'id' in t}
        return True

    def on_assigned(self, payload: Dict[str, Any]) -> bool:
        """Handle /mission/assigned_plan for the current plan (or any, if none yet)."""
        pid = payload.get('plan_id') or payload.get('id')
        if self.plan_id is not None and pid != self.plan_id:
            return False
        if self.plan_id is None:
            self.reset(pid)
        self.assigned = payload
        for t in self.subtasks:
            self.status.setdefault(t['id'], PENDING)
        return True

    def _matches(self, payload: Dict[str, Any]) -> bool:
        pid = payload.get('plan_id')
        return self.plan_id is not None and (pid is None or str(pid) == self.plan_id)

    def on_subtask(self, payload: Dict[str, Any], now: Optional[float] = None) -> bool:
        """Handle /mission/subtask: the dispatcher released a subtask."""
        tid = payload.get('task_id')
        if not self._matches(payload) or tid not in self.status:
            return False
        if self.status[tid] == PENDING:
            self.status[tid] = RUNNING
        if self.exec_started is None:
            self.exec_started = time.monotonic() if now is None else now
        return True

    def on_feedback(self, payload: Dict[str, Any], now: Optional[float] = None) -> bool:
        """Handle /mission/feedback with the dispatcher's rules."""
        tid = payload.get('task_id') or payload.get('subtask_id') or payload.get('id')
        if not self._matches(payload) or tid not in self.status:
            return False
        status = str(payload.get('status', '')).strip().lower()
        stage = str(payload.get('stage', 'complete')).strip().lower()
        if status in FAIL_STATUSES or stage == 'failed':
            self.status[tid] = FAILED
            self.failed_task = tid
        elif stage == 'complete':
            self.status[tid] = DONE
        elif self.status[tid] == PENDING:
            self.status[tid] = RUNNING
        if self.exec_started is None:
            self.exec_started = time.monotonic() if now is None else now
        if self.all_done and self.exec_finished is None:
            self.exec_finished = time.monotonic() if now is None else now
        return True

    # -- summary
    @property
    def all_done(self) -> bool:
        """Return True when every subtask is done."""
        return bool(self.status) and all(s == DONE for s in self.status.values())

    def phase(self, now: Optional[float] = None) -> Tuple[str, str]:
        """Return (text, color) for the header's state label."""
        if self.plan is None and self.assigned is None:
            return 'Waiting for a mission ...', GREY
        if self.assigned is None:
            return 'Plan classified - waiting for the solver ...', '#1f6fb2'
        if self.output.get('status') != 'ok':
            return f"Allocation {self.output.get('status', '?')}", CROSS_EDGE_COLOR
        if self.failed_task:
            return f'FAILED at {self.failed_task}', CROSS_EDGE_COLOR
        done = sum(1 for s in self.status.values() if s == DONE)
        if self.all_done:
            return f'Mission complete{self._elapsed(now)}', '#2e7d32'
        if self.exec_started is None:
            return 'Allocated - waiting for dispatch ...', '#1f6fb2'
        return f'Executing: {done}/{len(self.status)} done{self._elapsed(now)}', '#1f6fb2'

    def _elapsed(self, now: Optional[float]) -> str:
        if self.exec_started is None or now is None:
            return ''
        end = self.exec_finished if self.exec_finished is not None else now
        return f'  ({end - self.exec_started:.0f} s)'


# ----------------------------------------------------------------------------- helpers
def short_name(name: str) -> str:
    """Shorten scene-graph ids for node labels (test_pedestal_9 -> pedestal 9)."""
    name = str(name)
    for prefix, short in (('test_pedestal_', 'pedestal '), ('test_block_', 'block ')):
        if name.startswith(prefix):
            return short + name[len(prefix):]
    return {'conveyor_belt': 'belt'}.get(name, name.replace('_', ' '))


def node_label(subtask: Dict[str, Any]) -> str:
    """Three-line node label: id, skill, argument."""
    skill = (subtask.get('required_skills') or ['?'])[0]
    args = subtask.get('args') or {}
    if skill == 'place':
        arg = f"{short_name(args.get('object', '?'))} > {short_name(args.get('location', '?'))}"
    elif skill == 'pick':
        arg = short_name(args.get('object', '?'))
    else:
        arg = short_name(args.get('location', '?'))
    return f"{subtask.get('id', '?')}\n{skill}\n{arg}"


def build_dag(subtasks: List[Dict[str, Any]]) -> nx.DiGraph:
    """Edges dep -> task, as in llm_planner.dag_builder."""
    g = nx.DiGraph()
    ids = [t['id'] for t in subtasks if isinstance(t, dict) and 'id' in t]
    g.add_nodes_from(ids)
    for t in subtasks:
        for d in t.get('dependencies') or []:
            if d in g:
                g.add_edge(d, t['id'])
    return g


def dag_layers(g: nx.DiGraph) -> Dict[str, int]:
    """
    Return the layer (row) of each node: 0 is the top.

    A node goes one layer below its lowest predecessor. A node with no
    predecessors goes one layer above its first successor (not at the top), so
    a late "navigate to the belt" sits beside the step it waits for and its
    arrow stays short.
    """
    layer: Dict[str, int] = {}
    for tid in nx.topological_sort(g):
        layer[tid] = max((layer[p] + 1 for p in g.predecessors(tid)), default=0)
    for tid in g.nodes:
        succ = list(g.successors(tid))
        if g.in_degree(tid) == 0 and succ:
            layer[tid] = max(0, min(layer[s] for s in succ) - 1)
    return layer


def dag_layout(subtasks: List[Dict[str, Any]]) -> Dict[str, Tuple[float, float]]:
    """
    Top-to-bottom layout: y = -layer (``dag_layers``), x = order inside the layer.

    Inside a layer, nodes with predecessors are sorted by the mean column of
    their predecessors, so a chain stays in one column; nodes without
    predecessors come after them, in input order.
    """
    g = build_dag(subtasks)
    if not nx.is_directed_acyclic_graph(g):
        return {tid: (0.0, -float(i)) for i, tid in enumerate(g.nodes)}
    order = {tid: i for i, tid in enumerate(g.nodes)}
    layer = dag_layers(g)
    pos: Dict[str, Tuple[float, float]] = {}
    for row in range(max(layer.values(), default=-1) + 1):
        def key(tid: str) -> Tuple[int, float, int]:
            preds = [pos[p][0] for p in g.predecessors(tid) if p in pos]
            if preds:
                return (0, sum(preds) / len(preds), order[tid])
            return (1, float(order[tid]), order[tid])
        ranked = sorted((t for t in g.nodes if layer[t] == row), key=key)
        for k, tid in enumerate(ranked):
            pos[tid] = (k - (len(ranked) - 1) / 2.0, -float(row))
    return pos


# Half size of a node box in layout units (1 = column / row spacing); a little
# larger than the drawn box, so an edge that only grazes a box also counts.
BOX_HALF_W, BOX_HALF_H = 0.42, 0.32


def edge_hits_box(pos: Dict[str, Tuple[float, float]], u: str, v: str) -> bool:
    """Return True if the straight edge u -> v passes through a third node's box."""
    (x1, y1), (x2, y2) = pos[u], pos[v]
    for tid, (x, y) in pos.items():
        if tid in (u, v):
            continue
        for k in range(1, 50):
            t = k / 50.0
            px, py = x1 + t * (x2 - x1), y1 + t * (y2 - y1)
            if abs(px - x) <= BOX_HALF_W and abs(py - y) <= BOX_HALF_H:
                return True
    return False


def robot_colors(robots) -> Dict[str, str]:
    """Return a fixed color per robot id (sorted, so it is the same in every panel)."""
    return {r: ROBOT_PALETTE[i % len(ROBOT_PALETTE)]
            for i, r in enumerate(sorted({r for r in robots if r}))}


def all_robots(state: PipelineState) -> List[str]:
    """Robots of the fleet and of the allocation."""
    robots = set((state.plan or {}).get('fleet') or {})
    robots |= set(state.output.get('cost_matrix', {}).get('cols') or [])
    robots |= set(state.robot_of.values())
    return sorted(r for r in robots if r)


Event = Tuple[float, str, Dict[str, Any]]


def synthetic_events(assigned: Dict[str, Any], step_s: float = 10.0) -> List[Event]:
    """
    Return execution events for a replay: (mission time s, topic, payload).

    Durations come from the XD schedule if present, else ``step_s`` per subtask.
    A subtask starts when its dependencies are done and its robot is free (the
    dispatcher's rule).
    """
    out = assigned.get('output') or {}
    pid = assigned.get('plan_id') or assigned.get('id')
    subtasks = [t for t in out.get('subtasks') or [] if isinstance(t, dict) and 'id' in t]
    sched = {s['id']: s for s in out.get('schedule') or []}
    dur = {t['id']: (sched[t['id']]['planned_finish_s'] - sched[t['id']]['planned_start_s'])
           if t['id'] in sched else step_s for t in subtasks}
    planned = {tid: s['planned_start_s'] for tid, s in sched.items()}
    g = build_dag(subtasks)
    finish: Dict[str, float] = {}
    robot_free: Dict[str, float] = {}
    events = []
    for tid in nx.lexicographical_topological_sort(g):
        robot = next(t.get('robot', '') for t in subtasks if t['id'] == tid)
        waits = [finish[d] for d in g.predecessors(tid)]
        start = max(waits + [robot_free.get(robot, 0.0), planned.get(tid, 0.0)])
        finish[tid] = start + max(dur[tid], 0.1)
        robot_free[robot] = finish[tid]
        events.append((start, SUBTASK_TOPIC, {'plan_id': pid, 'task_id': tid, 'robot': robot}))
        events.append((finish[tid], FEEDBACK_TOPIC, {'plan_id': pid, 'task_id': tid,
                                                     'robot': robot, 'status': 'success',
                                                     'stage': 'complete'}))
    events.sort(key=lambda e: (e[0], e[1] == SUBTASK_TOPIC))
    return events


def apply(state: PipelineState, topic: str, payload: Dict[str, Any],
          now: Optional[float] = None) -> bool:
    """Route one message to the state; return True if the view changed."""
    if not isinstance(payload, dict):
        return False
    if topic == PLAN_TOPIC:
        return state.on_plan(payload)
    if topic == ASSIGNED_TOPIC:
        return state.on_assigned(payload)
    if topic == SUBTASK_TOPIC:
        return state.on_subtask(payload, now)
    if topic == FEEDBACK_TOPIC:
        return state.on_feedback(payload, now)
    return False


# ----------------------------------------------------------------------------- drawing
def _wrap(text: str, width: int) -> str:
    return '\n'.join(textwrap.wrap(str(text), width)) if text else ''


def _waiting(ax, text: str, fs: float) -> None:
    ax.text(0.5, 0.5, text, ha='center', va='center', fontsize=fs, color='#aaaaaa',
            style='italic', transform=ax.transAxes)


def _panel_title(ax, number: int, title: str, fs: float) -> None:
    ax.set_title(f'{number}  {title}', loc='left', fontsize=fs * 1.35, fontweight='bold',
                 color='#222222', pad=8)


def _blank(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


def draw_header(ax, state: PipelineState, fs: float, now: Optional[float]) -> None:
    """Title, the mission sentence and the live state."""
    _blank(ax)
    ax.text(0.0, 0.78, 'TEMPO pipeline', fontsize=fs * 1.9, fontweight='bold',
            transform=ax.transAxes, va='center')
    reasoning = ((state.plan or {}).get('plan') or {}).get('reasoning') or []
    mission = reasoning[0] if reasoning else ''
    if mission:
        ax.text(0.0, 0.25, _wrap(mission, 140), fontsize=fs * 1.1, transform=ax.transAxes,
                va='center', color='#333333')
    text, color = state.phase(now)
    ax.text(1.0, 0.78, text, fontsize=fs * 1.5, fontweight='bold', color=color,
            ha='right', va='center', transform=ax.transAxes)
    if state.plan_id:
        ax.text(1.0, 0.25, f'plan {state.plan_id}', fontsize=fs * 0.85, color=GREY,
                ha='right', va='center', transform=ax.transAxes)


def draw_decomposition(ax, state: PipelineState, fs: float) -> None:
    """Panel 1: the subtask DAG, colored by execution state and robot."""
    _blank(ax)
    _panel_title(ax, 1, 'Decomposition (Stage 1 DAG)', fs)
    subtasks = state.subtasks
    if not subtasks:
        _waiting(ax, 'waiting for /mission/plan', fs)
        return
    pos = dag_layout(subtasks)
    g = build_dag(subtasks)
    cross = {tuple(e) for e in state.output.get('cross_edges') or []}
    robot_of = state.robot_of
    colors = robot_colors(all_robots(state))
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    n_rows = int(round(max(ys) - min(ys))) + 1
    ax.set_xlim(min(xs) - 0.9, max(xs) + 0.9)
    ax.set_ylim(min(ys) - 0.9, max(ys) + 0.6)
    node_fs = fs * (0.95 if n_rows <= 8 else 0.8)
    by_id = {t['id']: t for t in subtasks}
    boxes = {}
    for tid, (x, y) in pos.items():
        robot = robot_of.get(tid, '')
        boxes[tid] = ax.text(
            x, y, node_label(by_id[tid]), ha='center', va='center', fontsize=node_fs,
            zorder=3, linespacing=1.15,
            bbox={'boxstyle': 'round,pad=0.45',
                  'fc': STATUS_FILL[state.status.get(tid, PENDING)],
                  'ec': colors.get(robot, '#999999'), 'lw': 3.0 if robot else 1.2})
    mid_x = (min(xs) + max(xs)) / 2.0
    for u, v in g.edges:
        is_cross = (u, v) in cross
        # An edge that would pass through another box bends outwards around it.
        rad = 0.0
        if edge_hits_box(pos, u, v):
            outward = 1.0 if (pos[u][0] + pos[v][0]) / 2.0 >= mid_x else -1.0
            # arc3: control point = midpoint + rad * (dy, -dx), so a downward
            # edge (dy < 0) bends towards +x when rad < 0.
            rad = -0.45 * outward * (1.0 if pos[v][1] < pos[u][1] else -1.0)
        # patchA/patchB clip the arrow at the two boxes' edges.
        ax.annotate('', xy=pos[v], xytext=pos[u], zorder=4,  # after the boxes: clip
                    arrowprops={'arrowstyle': '-|>', 'lw': 3.0 if is_cross else 1.4,
                                'ls': '--' if is_cross else '-', 'mutation_scale': 16,
                                'color': CROSS_EDGE_COLOR if is_cross else '#555555',
                                'patchA': boxes[u].get_bbox_patch(),
                                'patchB': boxes[v].get_bbox_patch(),
                                'shrinkA': 2, 'shrinkB': 2,
                                'connectionstyle': f'arc3,rad={rad}'})
    legend = [('pending', STATUS_FILL[PENDING]), ('running', STATUS_FILL[RUNNING]),
              ('done', STATUS_FILL[DONE]), ('failed', STATUS_FILL[FAILED])]
    for k, (name, fc) in enumerate(legend):
        ax.text(0.02 + 0.13 * k, 0.01, name, transform=ax.transAxes, fontsize=fs * 0.75,
                va='bottom', bbox={'boxstyle': 'round,pad=0.25', 'fc': fc, 'ec': '#999999'})
    used = sorted({r for r in robot_of.values() if r})
    for k, robot in enumerate(used):
        ax.text(0.98, 0.01 + 0.035 * k, f'{robot}  ', transform=ax.transAxes, ha='right',
                va='bottom', fontsize=fs * 0.8, fontweight='bold', color=colors[robot])
    if cross:
        ax.text(0.98, 0.01 + 0.035 * len(used), '- - >  cross-robot edge  ',
                transform=ax.transAxes, ha='right', va='bottom', fontsize=fs * 0.8,
                color=CROSS_EDGE_COLOR, fontweight='bold')


def _resource_lines(shared: Dict[str, Any]) -> List[str]:
    lines = []
    for r in shared.get('resources') or []:
        if r.get('jobs_needing_it'):
            over = ' - OVER CAPACITY' if r.get('exceeds_capacity') else ''
            lines.append(f"{r.get('name')}: {r.get('jobs_needing_it')} job(s), "
                         f"capacity {r.get('capacity')}{over}")
    for z in shared.get('interference_zones') or []:
        if z.get('jobs_in_zone'):
            busy = ' - CONGESTED' if z.get('congested') else ''
            lines.append(f"{z.get('name')}: {z.get('jobs_in_zone')} job(s) in zone{busy}")
    return lines


def draw_classification(ax, state: PipelineState, fs: float) -> None:
    """Panel 2: the four iTax axes, the subclass and the reasoning."""
    _blank(ax)
    _panel_title(ax, 2, 'Classification (Stage 2, iTax)', fs)
    if not state.plan:
        _waiting(ax, 'waiting for /mission/plan', fs)
        return
    axes = state.plan.get('axes') or {}
    boxes = [('robot', 'robot_model'), ('task', 'task_model'), ('horizon', 'time_horizon'),
             ('dependency', 'dependency')]
    for k, (name, key) in enumerate(boxes):
        x = 0.125 + 0.25 * k
        ax.text(x, 0.93, name, ha='center', va='center', fontsize=fs * 0.8, color=GREY,
                transform=ax.transAxes)
        ax.text(x, 0.85, axes.get(key, '?'), ha='center', va='center', fontsize=fs * 1.5,
                fontweight='bold', transform=ax.transAxes,
                bbox={'boxstyle': 'round,pad=0.35',
                      'fc': '#fff4d6' if key == 'dependency' else '#f2f2f2',
                      'ec': '#bbbbbb'})
    ax.text(0.5, 0.72, state.plan.get('itax_subclass', '?'), ha='center', va='center',
            fontsize=fs * 2.4, fontweight='bold', color='#1f4e8c', transform=ax.transAxes)
    cot = state.plan.get('taxonomy_cot') or {}
    y = 0.62
    width = 52
    for k, step in enumerate(['step_1_robot_model', 'step_2_task_model',
                              'step_3_time_horizon', 'step_4_dependency'], start=1):
        text = str(cot.get(step, '')).strip()
        if len(text) > 230:
            text = text[:227] + '...'
        wrapped = _wrap(text, width)
        ax.text(0.0, y, f'{k}.', fontsize=fs * 0.85, fontweight='bold', va='top',
                transform=ax.transAxes)
        ax.text(0.05, y, wrapped, fontsize=fs * 0.85, va='top', transform=ax.transAxes,
                color='#333333')
        y -= 0.045 * (wrapped.count('\n') + 1) + 0.025
    lines = _resource_lines(state.plan.get('shared_resources') or {})
    attempts = (state.plan.get('attempts') or {}).get('taxonomy')
    footer = (['Environment facts:'] + [f'  {ln}' for ln in lines]) if lines else []
    if attempts:
        footer.append(f'Classifier attempts: {attempts}')
    if footer:
        ax.text(0.0, 0.01, '\n'.join(footer), fontsize=fs * 0.8, va='bottom', color='#444444',
                transform=ax.transAxes)


def _draw_cost_matrix(ax, out: Dict[str, Any], colors: Dict[str, str], fs: float) -> None:
    cm = out.get('cost_matrix') or {}
    rows, cols, vals = cm.get('rows') or [], cm.get('cols') or [], cm.get('values') or []
    chosen = {(a.get('task_index'), a.get('robot')) for a in out.get('assignment') or []}
    ids_of = {a.get('task_index'): a.get('subtask_ids') or [] for a in out.get('assignment')
              or []}
    import matplotlib.patches as mpatches
    n_r, n_c = len(rows), len(cols)
    ax.set_xlim(-1.6, n_c)
    ax.set_ylim(n_r + 0.1, -0.9)
    for c, robot in enumerate(cols):
        ax.text(c + 0.5, -0.35, robot, ha='center', va='center', fontsize=fs * 0.85,
                fontweight='bold', color=colors.get(robot, '#333333'))
    for r, row in enumerate(rows):
        ids = ids_of.get(r) or []
        span = f'{ids[0]}-{ids[-1]}' if len(ids) > 1 else ''.join(ids)
        ax.text(-0.1, r + 0.5, f'{row}\n{span}', ha='right', va='center', fontsize=fs * 0.8)
        for c, robot in enumerate(cols):
            v = vals[r][c] if r < len(vals) and c < len(vals[r]) else None
            pick = (r, robot) in chosen
            if v is None:
                ax.add_patch(mpatches.Rectangle((c, r), 1, 1, fc='#dddddd', ec='white', lw=2,
                                                hatch='///'))
                ax.text(c + 0.5, r + 0.5, 'forbidden', ha='center', va='center',
                        fontsize=fs * 0.85, color='#9a1c1c', fontweight='bold')
                continue
            ax.add_patch(mpatches.Rectangle((c, r), 1, 1, fc='#d8f0dc' if pick else '#f6f6f6',
                                            ec='white', lw=2))
            ax.text(c + 0.5, r + 0.5, f'{v:.1f} s', ha='center', va='center',
                    fontsize=fs * 1.05, fontweight='bold' if pick else 'normal')
            if pick:
                ax.add_patch(mpatches.Rectangle((c + 0.04, r + 0.04), 0.92, 0.92, fc='none',
                                                ec='#2e7d32', lw=3.5))


def _draw_gantt(ax, out: Dict[str, Any], state: PipelineState, colors: Dict[str, str],
                fs: float) -> None:
    sched = out.get('schedule') or []
    robots = sorted({s['robot'] for s in sched})
    row = {r: k for k, r in enumerate(robots)}
    makespan = float(out.get('makespan_s') or max((s['planned_finish_s'] for s in sched),
                                                  default=1.0))
    for s in sched:
        y = row[s['robot']]
        st = state.status.get(s['id'], PENDING)
        x0, w = s['planned_start_s'], s['planned_finish_s'] - s['planned_start_s']
        ax.barh(y, w, left=x0, height=0.55, color=colors.get(s['robot'], '#999999'),
                alpha=1.0 if st == DONE else 0.55,
                edgecolor='black' if st == RUNNING else ('#c62828' if st == FAILED
                                                         else 'white'),
                linewidth=3 if st in (RUNNING, FAILED) else 1)
        ax.text(x0 + w / 2, y, s['id'], ha='center', va='center', fontsize=fs * 0.8,
                color='white', fontweight='bold')
    by_id = {s['id']: s for s in sched}
    for p, q in out.get('cross_edges') or []:
        if p in by_id and q in by_id:
            ax.annotate('', xy=(by_id[q]['planned_start_s'], row[by_id[q]['robot']]),
                        xytext=(by_id[p]['planned_finish_s'], row[by_id[p]['robot']]),
                        arrowprops={'arrowstyle': '-|>', 'color': CROSS_EDGE_COLOR,
                                    'lw': 2.5, 'ls': '--'})
    ax.axvline(makespan, color='#333333', ls=':', lw=1.5)
    ax.text(makespan, len(robots) - 0.45, f' makespan {makespan:.0f} s', fontsize=fs * 0.8,
            va='bottom', ha='right')
    ax.set_yticks(range(len(robots)))
    ax.set_yticklabels(robots, fontsize=fs * 0.85)
    for lbl in ax.get_yticklabels():
        lbl.set_color(colors.get(lbl.get_text(), '#333333'))
        lbl.set_fontweight('bold')
    ax.set_ylim(len(robots) - 0.4, -0.6)
    ax.set_xlim(0, makespan * 1.04)
    ax.set_xlabel('planned time (s)', fontsize=fs * 0.8)
    ax.tick_params(axis='x', labelsize=fs * 0.75)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def draw_allocation(ax_top, ax_bot, state: PipelineState, fs: float) -> None:
    """Panel 3: the solver result (ND cost matrix, XD Gantt chart, else a list)."""
    _blank(ax_top)
    _blank(ax_bot)
    _panel_title(ax_top, 3, 'Allocation (taxonomy-routed solver)', fs)
    if state.assigned is None:
        _waiting(ax_top, 'waiting for /mission/assigned_plan', fs)
        return
    out = state.output
    method = out.get('solver_method', '?')
    colors = robot_colors(all_robots(state))
    ax_top.text(0.0, 0.97, f"{state.assigned.get('itax_subclass', '')}  ->  solver: {method}",
                transform=ax_top.transAxes, fontsize=fs * 1.05, va='top', color='#1f4e8c',
                fontweight='bold')
    lines: List[str] = []
    if out.get('status') != 'ok':
        ax_bot.text(0.0, 0.95, _wrap(f"{out.get('status', '?').upper()}: "
                                     f"{out.get('reason', '')}", 60),
                    transform=ax_bot.transAxes, fontsize=fs, va='top', color=CROSS_EDGE_COLOR)
        return
    if out.get('schedule'):
        sub = ax_top.inset_axes([0.0, 0.05, 1.0, 0.85])
        _draw_gantt(sub, out, state, colors, fs)
        opt = 'proved optimal' if out.get('optimal') else 'not proved optimal'
        lines.append(f"Makespan {float(out.get('makespan_s', 0)):.0f} s ({opt})")
        for z in out.get('interference') or []:
            if z.get('jobs_in_zone'):
                lines.append(f"Congestion {z['name']}: {z['jobs_in_zone']} jobs, "
                             f"+{z.get('delay_per_job_s', 0):.0f} s each")
        cm = out.get('cost_matrix') or {}
        for r, row in enumerate(cm.get('rows') or []):
            cells = [f"{c}: {'forbidden' if v is None else f'{v:.0f} s'}"
                     for c, v in zip(cm.get('cols') or [], (cm.get('values') or [])[r])]
            lines.append(f'{row}:  ' + ',  '.join(cells))
    elif out.get('cost_matrix'):
        sub = ax_top.inset_axes([0.12, 0.05, 0.86, 0.85])
        _blank(sub)
        _draw_cost_matrix(sub, out, colors, fs)
        lines.append('Hungarian algorithm: minimum-cost one-to-one matching')
        lines.append(f"Total estimated cost {float(out.get('total_cost', 0)):.1f} s")
    else:
        lines.append('No dedicated solver for this subclass (naive round-robin).')
    per_robot: Dict[str, List[str]] = {}
    for tid, r in state.robot_of.items():
        per_robot.setdefault(r, []).append(tid)
    for r in sorted(per_robot):
        lines.append(f"{r}  <-  {', '.join(per_robot[r])}")
    ax_bot.text(0.0, 0.98, '\n'.join(lines), transform=ax_bot.transAxes, fontsize=fs * 0.85,
                va='top', color='#333333', linespacing=1.5)


def draw(fig, state: PipelineState, font_scale: float = 1.0,
         now: Optional[float] = None) -> None:
    """Redraw the whole window into ``fig``."""
    fs = 11.0 * font_scale
    fig.clear()
    fig.patch.set_facecolor('white')
    grid = fig.add_gridspec(3, 3, height_ratios=[0.13, 0.62, 0.25],
                            width_ratios=[1.35, 1.0, 1.15], hspace=0.18, wspace=0.12,
                            left=0.02, right=0.98, top=0.97, bottom=0.04)
    draw_header(fig.add_subplot(grid[0, :]), state, fs, now)
    draw_decomposition(fig.add_subplot(grid[1:, 0]), state, fs)
    draw_classification(fig.add_subplot(grid[1:, 1]), state, fs)
    draw_allocation(fig.add_subplot(grid[1, 2]), fig.add_subplot(grid[2, 2]), state, fs)


# ----------------------------------------------------------------------------- sources
def load_json(path: str) -> Dict[str, Any]:
    """Read one JSON file."""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def replay_events(plan: Dict[str, Any], assigned: Dict[str, Any], assigned_delay_s: float = 3.0,
                  exec_delay_s: float = 3.0) -> List[Tuple[float, str, Dict[str, Any]]]:
    """Return the full replay: plan, then allocation, then synthetic execution."""
    events = [(0.0, PLAN_TOPIC, plan), (assigned_delay_s, ASSIGNED_TOPIC, assigned)]
    t0 = assigned_delay_s + exec_delay_s
    events += [(t0 + t, topic, p) for t, topic, p in synthetic_events(assigned)]
    return events


def state_at(events, upto: str = 'exec', at: Optional[float] = None) -> PipelineState:
    """Return the state after the replay events up to a stage or mission time."""
    state = PipelineState()
    exec_t0 = next((t for t, topic, _ in events if topic == SUBTASK_TOPIC), 0.0)
    for t, topic, payload in events:
        if upto == 'plan' and topic != PLAN_TOPIC:
            break
        if upto == 'assigned' and topic not in (PLAN_TOPIC, ASSIGNED_TOPIC):
            break
        if at is not None and topic in (SUBTASK_TOPIC, FEEDBACK_TOPIC) and t - exec_t0 > at:
            break
        apply(state, topic, payload, now=t)
    return state


def start_ros_listener(inbox: 'queue.Queue') -> Any:
    """Subscribe to the four pipeline topics in a background thread."""
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String

    rclpy.init()
    node = Node('pipeline_viewer')
    for topic in (PLAN_TOPIC, ASSIGNED_TOPIC, SUBTASK_TOPIC, FEEDBACK_TOPIC):
        def callback(msg, topic=topic):
            try:
                inbox.put((topic, json.loads(msg.data)))
            except (json.JSONDecodeError, TypeError):
                pass
        node.create_subscription(String, topic, callback, 10)

    def spin():
        from rclpy.executors import ExternalShutdownException
        try:
            rclpy.spin(node)
        except ExternalShutdownException:
            pass                      # Ctrl+C / SIGTERM: the window closes itself
    thread = threading.Thread(target=spin, daemon=True)
    thread.start()
    node.get_logger().info('pipeline_viewer listening on /mission/{plan,assigned_plan,'
                           'subtask,feedback}')
    return node


def start_replay(inbox: 'queue.Queue', events, speed: float) -> None:
    """Feed replay events into the inbox at ``speed`` times real time."""
    def run():
        start = time.monotonic()
        for t, topic, payload in events:
            delay = start + t / speed - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            inbox.put((topic, payload))
    threading.Thread(target=run, daemon=True).start()


def run_window(inbox: 'queue.Queue', geometry: str, font_scale: float,
               keep_running: Optional[Callable[[], bool]] = None) -> None:
    """
    Tk main loop: read the inbox every 100 ms and redraw on change.

    ``keep_running`` (e.g. ``rclpy.ok``) closes the window when it turns false:
    rclpy's own SIGINT/SIGTERM handler stops ROS but not the Tk loop.
    """
    import tkinter as tk

    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    root = tk.Tk()
    root.title('TEMPO pipeline viewer')
    root.geometry(geometry)
    w, h = (int(v) for v in geometry.split('x'))
    fig = Figure(figsize=(w / 100.0, h / 100.0), dpi=100)
    canvas = FigureCanvasTkAgg(fig, master=root)
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    state = PipelineState()
    last_clock = [0.0]

    def tick():
        if keep_running is not None and not keep_running():
            root.destroy()
            return
        changed = False
        while True:
            try:
                topic, payload = inbox.get_nowait()
            except queue.Empty:
                break
            changed |= apply(state, topic, payload)
        now = time.monotonic()
        running = state.exec_started is not None and state.exec_finished is None \
            and not state.failed_task
        if changed or (running and now - last_clock[0] >= 1.0):
            last_clock[0] = now
            draw(fig, state, font_scale, now)
            canvas.draw_idle()
        root.after(100, tick)

    draw(fig, state, font_scale)
    canvas.draw_idle()
    root.after(100, tick)
    root.mainloop()


def main(argv=None) -> None:
    """Parse the command line and run live, replay or screenshot mode."""
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--replay', nargs=2, metavar=('PLAN_JSON', 'ASSIGNED_JSON'),
                    help='play saved payloads without ROS')
    ap.add_argument('--speed', type=float, default=20.0, help='replay speed (x real time)')
    ap.add_argument('--screenshot', metavar='PNG', help='write one PNG and exit (replay only)')
    ap.add_argument('--upto', choices=['plan', 'assigned', 'exec'], default='exec',
                    help='screenshot: last stage to apply')
    ap.add_argument('--at', type=float, default=None,
                    help='screenshot: mission time (s after the first release)')
    ap.add_argument('--geometry', default='1920x1080')
    ap.add_argument('--font-scale', type=float, default=1.0)
    args = ap.parse_args(argv)

    if args.screenshot:
        if not args.replay:
            ap.error('--screenshot needs --replay')
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib.figure import Figure
        events = replay_events(load_json(args.replay[0]), load_json(args.replay[1]))
        state = state_at(events, args.upto, args.at)
        w, h = (int(v) for v in args.geometry.split('x'))
        fig = Figure(figsize=(w / 100.0, h / 100.0), dpi=100)
        draw(fig, state, args.font_scale)
        fig.savefig(args.screenshot, dpi=100)
        print(f'wrote {args.screenshot}')
        return

    inbox: 'queue.Queue' = queue.Queue()
    node = None
    keep_running = None
    if args.replay:
        start_replay(inbox, replay_events(load_json(args.replay[0]),
                                          load_json(args.replay[1])), args.speed)
    else:
        import rclpy
        node = start_ros_listener(inbox)
        keep_running = rclpy.ok
    try:
        run_window(inbox, args.geometry, args.font_scale, keep_running)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            import rclpy
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


if __name__ == '__main__':
    main()
