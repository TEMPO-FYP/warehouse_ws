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

"""Unit tests for the drivable-surface model and the lidar ground-hit filter."""

import math
import os

import numpy as np
import pytest
from warehouse_sim.nav_layers import (
    filter_ranges, ground_hit_mask, NavLayers, quat_to_matrix,
)

LAYERS = os.path.join(os.path.dirname(__file__), '..', 'maps', 'warehouse_map_layers.yaml')
MEZZ_Z = 5.0762
TAN12 = math.tan(math.radians(12.0))


@pytest.fixture(scope='module')
def layers() -> NavLayers:
    return NavLayers.from_file(LAYERS)


def _rot(yaw: float = 0.0, pitch: float = 0.0) -> np.ndarray:
    """Rz(yaw) @ Ry(pitch); positive pitch tilts the +x axis downwards (REP-103)."""
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    return rz @ ry


def test_surface_heights(layers) -> None:
    ramp = layers.ramps[0]
    assert layers.surface_z(0.0, 0.0) == pytest.approx(0.0)
    assert layers.surface_z(-24.0, 20.0) == pytest.approx(MEZZ_Z)
    assert layers.surface_z(-14.2, 14.0) == pytest.approx((14.0 - ramp.y_foot) * TAN12)
    assert layers.surface_z(-14.2, 27.7) == pytest.approx(MEZZ_Z)        # landing
    assert layers.surface_z(-14.2, ramp.y_foot - 0.5) == pytest.approx(0.0)
    z = layers.surface_z(np.array([0.0, -24.0]), np.array([0.0, 20.0]))
    assert z == pytest.approx([0.0, MEZZ_Z])


def test_level_at(layers) -> None:
    assert layers.level_at(0.0, 0.0) == 'ground'
    assert layers.level_at(-24.0, 20.0) == 'mezzanine'
    assert layers.level_at(-14.2, 14.0) == 'mezzanine_ramp'
    assert layers.level_at(-14.2, 27.7) == 'mezzanine'


def test_floor_z_for_fixtures(layers) -> None:
    assert layers.floor_z_for_point(-16.5, 16.0, 5.43) == pytest.approx(MEZZ_Z)  # pedestal 9
    assert layers.floor_z_for_point(-24.0, 20.0, 5.43) == pytest.approx(MEZZ_Z)  # pedestal 10
    assert layers.floor_z_for_point(-15.3, 0.87, 0.35) == pytest.approx(0.0)     # pedestal 1
    # Something on the ground under the mezzanine footprint stays on the ground floor.
    assert layers.floor_z_for_point(-24.0, 20.0, 0.35) == pytest.approx(0.0)


def test_travel_distance_goes_via_the_ramp(layers) -> None:
    ramp = layers.ramps[0]
    spawn, pedestal = (0.0, -3.0), (-24.0, 20.0)
    assert layers.level_for_point(*pedestal, 5.43) == 'mezzanine'
    assert layers.level_for_point(*spawn, 0.13) == 'ground'
    up = layers.travel_distance(spawn, 'ground', pedestal, 'mezzanine')
    expected = (math.dist(spawn, ramp.foot_point) + ramp.length_m
                + math.dist(ramp.top_point, pedestal))
    assert up == pytest.approx(expected)
    assert up > math.dist(spawn, pedestal) + 10.0
    assert layers.travel_distance(pedestal, 'mezzanine', spawn, 'ground') == pytest.approx(up)
    assert layers.travel_distance(spawn, 'ground', (3.0, 1.0), 'ground') == pytest.approx(5.0)
    assert layers.travel_distance(spawn, 'ground', pedestal, 'attic') == \
        pytest.approx(math.dist(spawn, pedestal))


def test_ground_hit_mask_keeps_walls(layers) -> None:
    pts = np.array([
        [-14.2, 14.0, (14.0 - layers.ramps[0].y_foot) * TAN12],   # on the incline
        [-14.2, 14.0, (14.0 - layers.ramps[0].y_foot) * TAN12 + 0.5],  # above it (wall/obstacle)
        [-24.0, 20.0, MEZZ_Z + 0.02],                             # mezzanine floor
        [-24.0, 20.0, MEZZ_Z + 0.4],                              # pedestal on the mezzanine
        [2.0, 2.0, 0.0],                                          # ground floor
    ])
    assert ground_hit_mask(pts, layers).tolist() == [True, False, True, False, True]


def test_quat_to_matrix_yaw() -> None:
    s = math.sqrt(0.5)
    assert quat_to_matrix(0.0, 0.0, s, s) @ np.array([1.0, 0.0, 0.0]) == \
        pytest.approx([0.0, 1.0, 0.0])


def test_lidar_facing_ramp_drops_slope_but_keeps_side_wall(layers) -> None:
    """A flat robot facing the ramp foot sees the slope as a 'wall'; the filter removes it."""
    ramp = layers.ramps[0]
    h = 0.45
    laser = np.array([-14.24, ramp.y_foot - 1.0, h])
    slope_range = (ramp.y_foot + h / TAN12) - laser[1]       # straight ahead hits the incline
    east_wall_range = (ramp.x_max - laser[0]) / math.cos(math.radians(-30))
    # Two rays: 0 deg (along +y after yaw 90) and -30 deg (towards the east wall, beyond it)
    angle_min, inc = -math.radians(30), math.radians(30)
    ranges = np.array([east_wall_range, slope_range, math.inf])
    out = filter_ranges(ranges, angle_min, inc, _rot(yaw=math.pi / 2), laser, layers, 0.15)
    assert math.isinf(out[1]), 'ramp surface hit should be dropped'
    assert out[0] == pytest.approx(east_wall_range), 'wall hit should be kept'
    assert math.isinf(out[2])


def test_lidar_descending_drops_floor_ahead(layers) -> None:
    """Pitched down on the incline, the scan plane meets the ground floor ahead of the foot."""
    ramp = layers.ramps[0]
    y = ramp.y_foot + 3.0
    h = 0.45
    laser = np.array([-14.24, y, (y - ramp.y_foot) * TAN12 + h])
    pitch = math.radians(12.0)  # facing -y (yaw -90 deg) and pointing downhill
    rot = _rot(yaw=-math.pi / 2, pitch=pitch)
    # Distance along the ray to z = 0: laser_z / sin(pitch)
    r = laser[2] / math.sin(pitch)
    hit = laser + rot @ np.array([r, 0.0, 0.0])
    assert hit[1] < ramp.y_foot and hit[2] == pytest.approx(0.0, abs=1e-9)
    out = filter_ranges(np.array([r]), 0.0, 0.0, rot, laser, layers, 0.15)
    assert math.isinf(out[0])
