# Copyright 2026 TEMPO Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Checks that the committed 2D map keeps the floors apart and each floor connected."""

import heapq
import math
import os
import sys
from typing import List, Optional, Tuple

import numpy as np
import pytest
import yaml  # type: ignore[import-untyped]

PKG = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(PKG, 'tools'))

from generate_ramp import ramp_boxes, ramp_y_foot, ramp_y_top  # noqa: E402, I100
from generate_warehouse_map import _perimeter_mask, DRIVABLE_PREFIX  # noqa: E402, I100

MAP_YAML = os.path.join(PKG, 'maps', 'warehouse_map.yaml')
LAYERS_YAML = os.path.join(PKG, 'maps', 'warehouse_map_layers.yaml')

HUSKY_SPAWN = (0.0, -3.0)
PEDESTAL_9_STANDOFF = (-17.2, 16.0)     # west of test_pedestal_9 (-16.5, 16.0)
PEDESTAL_10_STANDOFF = (-24.75, 20.0)   # west of test_pedestal_10 (-24.0, 20.0)
# Slightly above the A200's inscribed radius (footprint 1.1 x 0.9 m): cells closer than
# this to an obstacle are unusable for the robot centre, as in Nav2's inflated costmap.
ROBOT_RADIUS = 0.5
COARSE = 2  # plan on 0.10 m cells to keep the test fast


def _load_map() -> Tuple[np.ndarray, float, float, float]:
    with open(MAP_YAML, encoding='utf-8') as f:
        meta = yaml.safe_load(f)
    with open(os.path.join(os.path.dirname(MAP_YAML), meta['image']), 'rb') as f:
        raw = f.read()
    _, dims, _, data = raw.split(b'\n', 3)
    width, height = map(int, dims.split())
    img = np.frombuffer(data, np.uint8).reshape(height, width)
    occ = np.flipud(img < 100)  # row 0 = y_min
    return occ, float(meta['resolution']), float(meta['origin'][0]), float(meta['origin'][1])


def _coarsen(occ: np.ndarray, k: int) -> np.ndarray:
    h, w = (occ.shape[0] // k) * k, (occ.shape[1] // k) * k
    return occ[:h, :w].reshape(h // k, k, w // k, k).any(axis=(1, 3))


def _dilate(occ: np.ndarray, radius_cells: float) -> np.ndarray:
    n = int(math.ceil(radius_cells))
    out = occ.copy()
    h, w = occ.shape
    for dr in range(-n, n + 1):
        for dc in range(-n, n + 1):
            if (dr or dc) and dr * dr + dc * dc <= radius_cells * radius_cells:
                shifted = np.zeros_like(occ)
                shifted[max(dr, 0):h + min(dr, 0), max(dc, 0):w + min(dc, 0)] = \
                    occ[max(-dr, 0):h + min(-dr, 0), max(-dc, 0):w + min(-dc, 0)]
                out |= shifted
    return out


class Planner:
    """Grid A* over an inflated occupancy grid (stand-in for Nav2's NavFn)."""

    def __init__(self, occ: np.ndarray, res: float, ox: float, oy: float):
        self.res, self.ox, self.oy = res * COARSE, ox, oy
        self.free = ~_dilate(_coarsen(occ, COARSE), ROBOT_RADIUS / self.res)

    def cell(self, x: float, y: float) -> Tuple[int, int]:
        return int((y - self.oy) / self.res), int((x - self.ox) / self.res)

    def plan(self, start, goal) -> Optional[List[Tuple[float, float]]]:
        s, t = self.cell(*start), self.cell(*goal)
        assert self.free[s], f'start {start} is not free'
        assert self.free[t], f'goal {goal} is not free'
        best = {s: 0.0}
        parent = {}
        heap = [(0.0, s)]
        moves = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
        h, w = self.free.shape
        while heap:
            _, u = heapq.heappop(heap)
            if u == t:
                break
            for dr, dc in moves:
                v = (u[0] + dr, u[1] + dc)
                if not (0 <= v[0] < h and 0 <= v[1] < w) or not self.free[v]:
                    continue
                cost = best[u] + math.hypot(dr, dc)
                if cost < best.get(v, math.inf):
                    best[v] = cost
                    parent[v] = u
                    heapq.heappush(heap, (cost + math.hypot(v[0] - t[0], v[1] - t[1]), v))
        if t not in parent:
            return None
        path = [t]
        while path[-1] != s:
            path.append(parent[path[-1]])
        return [(self.ox + (c + 0.5) * self.res, self.oy + (r + 0.5) * self.res)
                for r, c in reversed(path)]


@pytest.fixture(scope='module')
def layers():
    with open(LAYERS_YAML, encoding='utf-8') as f:
        return yaml.safe_load(f)


@pytest.fixture(scope='module')
def planner():
    return Planner(*_load_map())


def test_layers_file_matches_ramp_generator(layers) -> None:
    """The committed layers file and ramp model come from the same parameters."""
    ramp = layers['ramps']['mezzanine_ramp']
    assert ramp['y_foot'] == pytest.approx(ramp_y_foot(), abs=1e-3)
    assert ramp['y_top'] == pytest.approx(ramp_y_top(), abs=1e-3)
    names = [name for name, _, _ in ramp_boxes()]
    assert {'drivable_incline', 'drivable_landing'} <= set(names)
    assert all(n.startswith(DRIVABLE_PREFIX) or 'wall' in n for n in names)


def test_nav2_cannot_plan_between_levels(planner) -> None:
    """The ramp and the railing gap are lethal: Nav2 never plans onto the ramp."""
    for goal in (PEDESTAL_9_STANDOFF, PEDESTAL_10_STANDOFF):
        assert planner.plan(HUSKY_SPAWN, goal) is None, f'ground floor reaches {goal}'


def test_each_level_reaches_its_ramp_end(planner, layers) -> None:
    """Ground floor to the ramp foot, and mezzanine pedestals to the ramp top, stay open."""
    ramp = layers['ramps']['mezzanine_ramp']
    assert planner.plan(HUSKY_SPAWN, tuple(ramp['foot_point'])) is not None
    for start in (PEDESTAL_9_STANDOFF, PEDESTAL_10_STANDOFF):
        assert planner.plan(start, tuple(ramp['top_point'])) is not None
    assert planner.plan(PEDESTAL_9_STANDOFF, PEDESTAL_10_STANDOFF) is not None


def test_perimeter_mask_leaves_portal_open() -> None:
    """The lethal fence follows the footprint boundary except along portal segments."""
    res, ox, oy = 0.1, 0.0, 0.0
    band = _perimeter_mask((100, 100), [1.0, 9.0, 1.0, 9.0], [[9.0, 4.0, 9.0, 6.0]],
                           ox, oy, res, thickness=0.2)

    def at(x, y):
        return bool(band[int((y - oy) / res), int((x - ox) / res)])

    assert at(8.95, 2.0) and at(8.95, 8.0)      # east edge outside the portal
    assert not at(8.95, 5.0)                     # portal
    assert at(1.05, 5.0) and at(5.0, 1.05)       # west and south edges
    assert not at(5.0, 5.0)                      # interior
