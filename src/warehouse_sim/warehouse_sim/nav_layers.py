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

"""
Drivable-surface model of the warehouse (levels, footprints, ramps).

Loads ``maps/warehouse_map_layers.yaml`` (written by ``tools/generate_ramp.py``)
and answers "how high is the floor a robot would stand on at (x, y)?". Every
(x, y) belongs to at most one drivable surface, which is what allows a single
2D occupancy map to cover the ground floor, the ramp and the mezzanine.
"""

from dataclasses import dataclass
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import yaml  # type: ignore[import-untyped]

ArrayLike = Union[float, np.ndarray]
Rect = Tuple[float, float, float, float]  # x_min, x_max, y_min, y_max

LAYERS_FILENAME = 'warehouse_map_layers.yaml'


@dataclass
class Level:
    """A horizontal drivable floor."""

    name: str
    z: float
    footprint: List[Rect]
    portals: List[Tuple[float, float, float, float]]


@dataclass
class Ramp:
    """An incline z = (y - y_foot) * tan(angle) over an x-strip, plus a flat landing."""

    name: str
    lower: str
    upper: str
    angle_rad: float
    x_min: float
    x_max: float
    y_foot: float
    y_top: float
    landing: Rect
    foot_point: Tuple[float, float]
    top_point: Tuple[float, float]
    length_m: float


def _rect(vals: Sequence[Any]) -> Rect:
    return (float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3]))


def _point(vals: Sequence[Any]) -> Tuple[float, float]:
    return (float(vals[0]), float(vals[1]))


def _in_rect(x: ArrayLike, y: ArrayLike, rect: Sequence[float]) -> Any:
    return (x >= rect[0]) & (x <= rect[1]) & (y >= rect[2]) & (y <= rect[3])


class NavLayers:
    """Query drivable-surface heights and levels at world (map-frame) coordinates."""

    def __init__(self, levels: List[Level], ramps: List[Ramp], ground: str = 'ground'):
        """Store levels (the ground level has no footprint) and ramps."""
        self.levels = {lvl.name: lvl for lvl in levels}
        self.ramps = ramps
        self.ground = ground

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'NavLayers':
        """Build from the parsed layers YAML."""
        levels = []
        for name, raw in (data.get('levels') or {}).items():
            levels.append(Level(
                name=str(name),
                z=float(raw.get('z', 0.0)),
                footprint=[_rect(r) for r in raw.get('footprint') or []],
                portals=[_rect(p) for p in raw.get('portals') or []],
            ))
        ramps = []
        for name, raw in (data.get('ramps') or {}).items():
            lower, upper = (raw.get('connects') or ['ground', 'ground'])[:2]
            ramps.append(Ramp(
                name=str(name), lower=str(lower), upper=str(upper),
                angle_rad=math.radians(float(raw['angle_deg'])),
                x_min=float(raw['x_min']), x_max=float(raw['x_max']),
                y_foot=float(raw['y_foot']), y_top=float(raw['y_top']),
                landing=_rect(raw['landing']),
                foot_point=_point(raw['foot_point']),
                top_point=_point(raw['top_point']),
                length_m=float(raw['length_m']),
            ))
        return cls(levels, ramps)

    @classmethod
    def from_file(cls, path: str) -> 'NavLayers':
        """Load a layers YAML file."""
        with open(path, 'r', encoding='utf-8') as f:
            return cls.from_dict(yaml.safe_load(f) or {})

    @classmethod
    def load_default(cls) -> Optional['NavLayers']:
        """Load the installed (or source-tree) layers file; None if it cannot be found."""
        path = default_layers_path()
        return cls.from_file(path) if path else None

    # ------------------------------------------------------------------ queries
    def level_z(self, name: str) -> float:
        """Floor height of a named level (0.0 if unknown)."""
        lvl = self.levels.get(name)
        return lvl.z if lvl is not None else 0.0

    def level_at(self, x: float, y: float) -> str:
        """
        Name of the drivable surface at (x, y).

        Ramps report their upper level on the landing and their own name on the incline.
        """
        for ramp in self.ramps:
            if _in_rect(x, y, ramp.landing):
                return ramp.upper
            if _in_rect(x, y, (ramp.x_min, ramp.x_max, ramp.y_foot, ramp.y_top)):
                return ramp.name
        for lvl in self.levels.values():
            if any(_in_rect(x, y, r) for r in lvl.footprint):
                return lvl.name
        return self.ground

    def surface_z(self, x: ArrayLike, y: ArrayLike) -> ArrayLike:
        """Height of the drivable surface under (x, y); vectorised over numpy arrays."""
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        z = np.full(np.broadcast(x_arr, y_arr).shape, self.level_z(self.ground))
        for lvl in self.levels.values():
            for rect in lvl.footprint:
                z = np.where(_in_rect(x_arr, y_arr, rect), lvl.z, z)
        for ramp in self.ramps:
            on_incline = _in_rect(x_arr, y_arr, (ramp.x_min, ramp.x_max, ramp.y_foot, ramp.y_top))
            z = np.where(on_incline, (y_arr - ramp.y_foot) * math.tan(ramp.angle_rad), z)
            z = np.where(_in_rect(x_arr, y_arr, ramp.landing), self.level_z(ramp.upper), z)
        return float(z) if z.ndim == 0 else z

    def level_for_point(self, x: float, y: float, z: float) -> str:
        """Name of the level an entity at (x, y, z) stands on (see ``floor_z_for_point``)."""
        best, best_z = self.ground, self.level_z(self.ground)
        for lvl in self.levels.values():
            if best_z < lvl.z <= z + 1e-6 and any(_in_rect(x, y, r) for r in lvl.footprint):
                best, best_z = lvl.name, lvl.z
        return best

    def travel_distance(
        self, a: Tuple[float, float], a_level: str, b: Tuple[float, float], b_level: str,
    ) -> float:
        """
        Driving distance estimate between two points that may be on different levels.

        Same level: straight line. Different levels: via the shortest connecting ramp,
        ``|a -> foot| + ramp length + |top -> b|`` (or the reverse when going down).
        Falls back to the straight line if no ramp connects the two levels.
        """
        straight = math.hypot(a[0] - b[0], a[1] - b[1])
        if a_level == b_level:
            return straight
        best = math.inf
        for ramp in self.ramps:
            if (a_level, b_level) == (ramp.lower, ramp.upper):
                start, end = ramp.foot_point, ramp.top_point
            elif (a_level, b_level) == (ramp.upper, ramp.lower):
                start, end = ramp.top_point, ramp.foot_point
            else:
                continue
            best = min(best, math.hypot(a[0] - start[0], a[1] - start[1]) + ramp.length_m
                       + math.hypot(end[0] - b[0], end[1] - b[1]))
        return best if math.isfinite(best) else straight

    def floor_z_for_point(self, x: float, y: float, z: float) -> float:
        """
        Floor height of a level-supported entity at (x, y, z): the highest floor at or below z.

        Used for fixtures, whose own pose z tells which level they stand on even where a
        lower floor (e.g. the ground under the mezzanine edge) shares the same (x, y).
        """
        return self.level_z(self.level_for_point(x, y, z))


def ground_hit_mask(
    points_xyz: np.ndarray,
    layers: NavLayers,
    tolerance: float = 0.15,
) -> np.ndarray:
    """
    Return True for points lying on a drivable surface (floor, ramp or mezzanine).

    A planar lidar on a robot that is pitched (climbing the ramp) or that faces an
    incline hits the drivable surface itself; those returns are not obstacles.

    :param points_xyz: ``(N, 3)`` points in the map frame.
    """
    pts = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
    surface = np.asarray(layers.surface_z(pts[:, 0], pts[:, 1]))
    return np.abs(pts[:, 2] - surface) < tolerance


def quat_to_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    """Return the 3x3 rotation matrix of a unit quaternion."""
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def filter_ranges(
    ranges: np.ndarray,
    angle_min: float,
    angle_increment: float,
    rotation: np.ndarray,
    translation: np.ndarray,
    layers: NavLayers,
    tolerance: float,
) -> np.ndarray:
    """
    Return a copy of ``ranges`` with drivable-surface hits set to ``+inf``.

    :param rotation: 3x3 rotation, laser frame -> map frame.
    :param translation: laser origin in the map frame.
    """
    out = np.array(ranges, dtype=np.float32, copy=True)
    valid = np.isfinite(out)
    if not np.any(valid):
        return out
    angles = angle_min + angle_increment * np.arange(out.size)
    r = out[valid].astype(np.float64)
    local = np.stack([r * np.cos(angles[valid]), r * np.sin(angles[valid]), np.zeros_like(r)])
    world = (rotation @ local).T + translation
    hits = ground_hit_mask(world, layers, tolerance)
    idx = np.flatnonzero(valid)[hits]
    out[idx] = math.inf
    return out


def default_layers_path() -> Optional[str]:
    """Locate ``warehouse_map_layers.yaml`` in the installed share dir, then the source tree."""
    candidates = []
    try:
        from ament_index_python.packages import get_package_share_directory
        candidates.append(os.path.join(
            get_package_share_directory('warehouse_sim'), 'maps', LAYERS_FILENAME))
    except Exception:
        pass
    candidates.append(os.path.normpath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', 'maps', LAYERS_FILENAME)))
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None
