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

"""Unit tests for SDF occupancy standoff resolution, line-of-sight, and geometry utilities."""

import math
import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
import numpy as np
import pytest
from robot_controllers.geometry_utils import (
    transform_base_to_world,
    transform_world_to_base,
)
from robot_controllers.map_standoff import OccupancyMap


def _get_warehouse_map() -> OccupancyMap:
    pkg_dir = get_package_share_directory('warehouse_sim')
    return OccupancyMap(os.path.join(pkg_dir, 'maps', 'warehouse_map.yaml'))


def _make_synthetic_map(tmp_path: Path, occ_mask: np.ndarray, res: float = 0.1) -> OccupancyMap:
    h, w = occ_mask.shape
    pgm_path = tmp_path / 'synthetic.pgm'
    yaml_path = tmp_path / 'synthetic.yaml'
    img = np.where(np.flipud(occ_mask), 0, 254).astype(np.uint8)
    with open(pgm_path, 'wb') as f:
        f.write(f'P5\n{w} {h}\n255\n'.encode('ascii'))
        f.write(img.tobytes())
    yaml_path.write_text(
        f'image: {pgm_path.name}\nmode: trinary\nresolution: {res}\norigin: [0.0, 0.0, 0.0]\n'
        'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n',
        encoding='utf-8',
    )
    return OccupancyMap(str(yaml_path))


def test_staging_and_aisle_free():
    occ = _get_warehouse_map()
    assert occ.is_world_free(0.0, 16.0, clearance_radius=0.38)
    assert occ.is_world_free(-5.76, 1.95, clearance_radius=0.38)
    assert not occ.is_world_free(-7.2612, 1.9492, clearance_radius=0.36)


def test_standoff_for_picking_shelf_enters_aisle():
    occ = _get_warehouse_map()
    gx, gy, yaw = occ.find_standoff_pose(
        tx=-7.2612,
        ty=1.9492,
        target_yaw=1.5708,
        robot_x=0.0,
        robot_y=16.0,
        preferred_dist=0.90,
        clearance_radius=0.36,
    )
    assert occ.is_world_free(gx, gy, clearance_radius=0.36)
    # Must approach from aisle_1 (x > -7.26) and face west toward the shelf.
    assert gx > -7.0
    expected_yaw = math.atan2(1.9492 - gy, -7.2612 - gx)
    assert abs(yaw - expected_yaw) < 1e-6


def test_standoff_for_packing_station():
    occ = _get_warehouse_map()
    gx, gy, yaw = occ.find_standoff_pose(
        tx=0.9342,
        ty=13.0841,
        target_yaw=0.0,
        robot_x=0.0,
        robot_y=16.0,
        preferred_dist=0.90,
        clearance_radius=0.36,
    )
    assert occ.is_world_free(gx, gy, clearance_radius=0.36)
    expected_yaw = math.atan2(13.0841 - gy, 0.9342 - gx)
    assert abs(yaw - expected_yaw) < 1e-6


def test_line_of_sight_rejects_wall_between_standoff_and_target(tmp_path: Path):
    """Standoffs must not be chosen on the opposite side of an intervening wall."""
    occ_mask = np.zeros((60, 60), dtype=bool)
    # Place a thin horizontal wall at y in [2.6, 2.8] (rows 26..27) blocking approach from y < 2.6.
    occ_mask[26:28, 10:50] = True
    occ = _make_synthetic_map(tmp_path, occ_mask, res=0.1)

    assert not occ.has_line_of_sight(3.0, 2.0, 3.0, 3.0)
    assert occ.has_line_of_sight(3.0, 3.9, 3.0, 3.0)

    gx, gy, _ = occ.find_standoff_pose(
        tx=3.0,
        ty=3.0,
        target_yaw=0.0,
        robot_x=3.0,
        robot_y=1.0,
        preferred_dist=0.90,
        clearance_radius=0.30,
        max_standoff_dist=0.95,
    )
    assert gy > 2.8
    assert math.hypot(gx - 3.0, gy - 3.0) <= 0.95 + 1e-6


def test_world_to_base_and_round_trip():
    bx, by, bz = transform_world_to_base(
        wx=0.0,
        wy=16.73,
        wz=0.73,
        base_pos=(0.0, 16.0, 0.56),
        base_quat=(0.0, 0.0, math.sin(math.pi / 4.0), math.cos(math.pi / 4.0)),
    )
    assert math.isclose(bx, 0.73, abs_tol=1e-4)
    assert math.isclose(by, 0.0, abs_tol=1e-4)
    assert math.isclose(bz, 0.17, abs_tol=1e-4)

    base_pos = (1.25, -3.40, 0.56)
    base_quat = (0.05, -0.03, math.sin(0.65), math.cos(0.65))
    norm = math.sqrt(sum(c * c for c in base_quat))
    base_quat = tuple(c / norm for c in base_quat)

    world_pt = (2.10, -2.75, 0.82)
    bx2, by2, bz2 = transform_world_to_base(*world_pt, base_pos=base_pos, base_quat=base_quat)
    rx, ry, rz = transform_base_to_world(bx2, by2, bz2, base_pos=base_pos, base_quat=base_quat)

    assert math.isclose(rx, world_pt[0], abs_tol=1e-6)
    assert math.isclose(ry, world_pt[1], abs_tol=1e-6)
    assert math.isclose(rz, world_pt[2], abs_tol=1e-6)


def test_preferred_approach_angles_selects_broadside_over_bumper(tmp_path: Path):
    """Verify preferred broadside angles override straight-line bumper approach."""
    occ_mask = np.zeros((80, 80), dtype=bool)
    occ = _make_synthetic_map(tmp_path, occ_mask, res=0.1)

    # Robot starts straight behind target (angle pi); prefer broadsides ±pi/2.
    gx, gy, yaw = occ.find_standoff_pose(
        tx=4.0,
        ty=4.0,
        target_yaw=0.0,
        robot_x=2.0,
        robot_y=4.0,
        preferred_dist=0.80,
        clearance_radius=0.35,
        preferred_approach_angles=[math.pi / 2.0, -math.pi / 2.0],
    )
    assert math.isclose(gx, 4.0, abs_tol=1e-6)
    assert math.isclose(gy, 4.80, abs_tol=1e-6)
    assert math.isclose(yaw, -math.pi / 2.0, abs_tol=1e-6)

    # Block the +pi/2 broadside with a wall at y in [4.5, 5.5] -> falls back to -pi/2.
    occ_mask[45:56, 30:50] = True
    occ_blocked = _make_synthetic_map(tmp_path, occ_mask, res=0.1)
    gx2, gy2, yaw2 = occ_blocked.find_standoff_pose(
        tx=4.0,
        ty=4.0,
        target_yaw=0.0,
        robot_x=2.0,
        robot_y=4.0,
        preferred_dist=0.80,
        clearance_radius=0.35,
        preferred_approach_angles=[math.pi / 2.0, -math.pi / 2.0],
    )
    assert math.isclose(gx2, 4.0, abs_tol=1e-6)
    assert math.isclose(gy2, 3.20, abs_tol=1e-6)
    assert math.isclose(yaw2, math.pi / 2.0, abs_tol=1e-6)


def test_forbidden_zones_avoids_occupied_side_of_target(tmp_path: Path):
    """Verify forbidden_zones skips occupied side and picks clear side of target."""
    occ_mask = np.zeros((80, 80), dtype=bool)
    occ = _make_synthetic_map(tmp_path, occ_mask, res=0.1)

    # Robot starts west at (2.0, 4.0), which normally picks (3.20, 4.0).
    # Put an active exclusion zone over that west spot.
    forbidden = [(3.20, 4.0, 1.13)]
    res = occ.find_standoff_pose_checked(
        tx=4.0,
        ty=4.0,
        target_yaw=0.0,
        robot_x=2.0,
        robot_y=4.0,
        preferred_dist=0.80,
        clearance_radius=0.35,
        forbidden_zones=forbidden,
    )
    assert res is not None
    gx, gy, _ = res
    assert math.hypot(gx - 3.20, gy - 4.0) >= 1.13 - 1e-6

    # When the entire search annulus is inside a forbidden zone, checked variant returns None.
    blocked_all = occ.find_standoff_pose_checked(
        tx=4.0,
        ty=4.0,
        target_yaw=0.0,
        robot_x=2.0,
        robot_y=4.0,
        preferred_dist=0.80,
        clearance_radius=0.35,
        forbidden_zones=[(4.0, 4.0, 3.0)],
    )
    assert blocked_all is None


def test_conveyor_belt_wide_anchors_avoid_robot_base_and_other_robot():
    """Verify wide belt anchor finds free spot clear of Husky and robot_base."""
    occ = _get_warehouse_map()
    # Husky already claimed (-4.29, 10.13) on the belt center.
    forbidden = [(-4.29, 10.13, 1.13)]
    res = occ.find_standoff_pose_checked(
        tx=-2.90,
        ty=11.00,
        target_yaw=0.0,
        robot_x=0.37,
        robot_y=19.22,
        preferred_dist=0.82,
        clearance_radius=0.36,
        max_standoff_dist=1.02,
        forbidden_zones=forbidden,
    )
    assert res is not None
    gx, gy, _ = res
    assert occ.is_world_free(gx, gy, 0.36)
    assert math.hypot(gx - (-4.29), gy - 10.13) >= 1.13 - 1e-6
    # Ensure spot is not colliding with stationary robot_base around (-4.5, 11.75).
    assert gx > -4.0 or gy < 11.0


# Husky UR5e profile values (config/robot_profiles.yaml): a 1.1 x 0.9 m footprint.
HUSKY_STANDOFF = 0.70
HUSKY_CLEARANCE = 0.72
HUSKY_MAX_REACH = 0.93
HUSKY_STARTS = [(0.0, -3.0), (0.0, 16.0)]   # a200_0000, a200_0002 bringup poses


def _footprint_hits_obstacle(occ, x, y, yaw, ignore, half_l=0.55, half_w=0.45):
    """Return True if the rotated Husky rectangle covers an occupied cell not in `ignore`."""
    c, s = math.cos(yaw), math.sin(yaw)
    for a in np.arange(-half_l, half_l + 1e-9, 0.05):
        for b in np.arange(-half_w, half_w + 1e-9, 0.05):
            wx, wy = x + a * c - b * s, y + a * s + b * c
            col = int(math.floor((wx - occ.origin_x) / occ.resolution))
            row = int(math.floor((wy - occ.origin_y) / occ.resolution))
            if occ._occupied[row, col] and (row, col) not in ignore:
                return True
    return False


def test_target_cells_small_object_only(tmp_path: Path):
    """A lone pedestal is the target's own blob; a blob joined to a wall is not."""
    mask = np.zeros((60, 60), dtype=bool)
    mask[29:32, 29:32] = True          # 0.3 m pedestal at (3.0, 3.0)
    mask[:, 50] = True                 # wall at x = 5.0
    mask[10:13, 47:50] = True          # object at (4.85, 1.15) touching the wall
    occ = _make_synthetic_map(tmp_path, mask)
    assert len(occ.target_cells(3.05, 3.05)) == 9
    assert occ.target_cells(4.85, 1.15) == frozenset()     # joined to the wall
    assert occ.target_cells(1.0, 1.0) == frozenset()       # free space
    assert not occ.is_world_free(3.05, 3.75, 0.72)
    assert occ.is_world_free(3.05, 3.75, 0.72, ignore_cells=occ.target_cells(3.05, 3.05))


def test_husky_pedestal_9_standoff_clear_of_mezzanine_edge():
    """
    Pedestal 9 is 0.9 m from the mezzanine edge (x = -15.6).

    The old search never passed (the 0.72 m circle always touched the pedestal),
    so the controller used the unchecked fallback toward the robot: south-east of
    the pedestal, with the footprint through the edge wall. Nav2 could not reach it.
    """
    occ = _get_warehouse_map()
    tx, ty = -16.5, 16.0
    own = occ.target_cells(tx, ty)
    assert own, 'pedestal 9 should be a small blob in the map'
    for rx, ry in HUSKY_STARTS:
        res = occ.find_standoff_pose_checked(
            tx, ty, 0.0, rx, ry, HUSKY_STANDOFF, HUSKY_CLEARANCE,
            max_standoff_dist=HUSKY_MAX_REACH,
        )
        assert res is not None
        gx, gy, gyaw = res
        assert not _footprint_hits_obstacle(occ, gx, gy, gyaw, own)
        assert gx < -16.3          # not on the edge side


def test_husky_open_pedestals_keep_the_direct_approach():
    """In open space the goal is unchanged: 0.70 m from the pedestal, toward the robot."""
    occ = _get_warehouse_map()
    pedestals = {'P1': (-15.3, 0.87), 'P3': (-27.23, 0.06), 'P4': (-2.34, 0.77),
                 'P5': (-12.0, -3.0), 'P10': (-24.0, 20.0)}
    for tx, ty in pedestals.values():
        for rx, ry in HUSKY_STARTS:
            res = occ.find_standoff_pose_checked(
                tx, ty, 0.0, rx, ry, HUSKY_STANDOFF, HUSKY_CLEARANCE,
                max_standoff_dist=HUSKY_MAX_REACH,
            )
            assert res is not None
            gx, gy, _ = res
            ang = math.atan2(ry - ty, rx - tx)
            assert math.hypot(gx - (tx + HUSKY_STANDOFF * math.cos(ang)),
                              gy - (ty + HUSKY_STANDOFF * math.sin(ang))) < 1e-6


HUSKY_TURN_MARGIN = 0.35   # MobileRobotController._TURN_SAFE_MARGIN_M
NAV2_XY_GOAL_TOLERANCE = 0.25


def test_husky_pedestal_9_goal_leaves_room_to_turn():
    """
    Pedestal 9: the robot must be able to turn in place wherever Nav2 stops.

    Run of 2026-12-17: the goal cleared the mezzanine edge by 0.13 m, Nav2 stopped
    0.17 m closer to the edge, and the first turn of the next navigate_to put a
    footprint corner in a lethal wall cell (MPPI, spin and backup all failed).
    """
    occ = _get_warehouse_map()
    tx, ty = -16.5, 16.0
    own = occ.target_cells(tx, ty)
    for rx, ry in HUSKY_STARTS + [(-14.2, 2.5)]:
        res = occ.find_standoff_pose_checked(
            tx, ty, 0.0, rx, ry, HUSKY_STANDOFF, HUSKY_CLEARANCE,
            max_standoff_dist=HUSKY_MAX_REACH, turn_margin=HUSKY_TURN_MARGIN,
        )
        assert res is not None
        gx, gy, gyaw = res
        assert math.hypot(gx - tx, gy - ty) == pytest.approx(HUSKY_STANDOFF)
        assert not _footprint_hits_obstacle(occ, gx, gy, gyaw, own)
        # Every corner of the turning footprint, anywhere in the goal tolerance, is free.
        assert occ.is_world_free(
            gx, gy, HUSKY_CLEARANCE + NAV2_XY_GOAL_TOLERANCE, ignore_cells=own)


def test_turn_margin_keeps_open_pedestal_goals():
    """Pedestals away from walls get the same goal with and without the margin."""
    occ = _get_warehouse_map()
    pedestals = [(-15.3, 0.87), (-27.23, 0.06), (-2.34, 0.77), (-12.0, -3.0),
                 (5.01, 4.73), (3.98, 22.94), (-11.0, 22.0), (0.48, 20.14), (-24.0, 20.0)]
    for tx, ty in pedestals:
        for rx, ry in HUSKY_STARTS + [(-14.2, 2.5)]:
            args = (tx, ty, 0.0, rx, ry, HUSKY_STANDOFF, HUSKY_CLEARANCE)
            plain = occ.find_standoff_pose_checked(*args, max_standoff_dist=HUSKY_MAX_REACH)
            safe = occ.find_standoff_pose_checked(
                *args, max_standoff_dist=HUSKY_MAX_REACH, turn_margin=HUSKY_TURN_MARGIN)
            assert safe == plain


def test_turn_margin_ignored_for_large_fixtures():
    """The conveyor belt has no own cells, so its goals do not change."""
    occ = _get_warehouse_map()
    assert occ.target_cells(-4.5, 11.0) == frozenset()
    kwargs = {'tx': -2.90, 'ty': 11.00, 'target_yaw': 0.0, 'robot_x': 0.37,
              'robot_y': 19.22, 'preferred_dist': 0.82, 'clearance_radius': 0.36,
              'max_standoff_dist': 1.02, 'forbidden_zones': [(-4.29, 10.13, 1.13)]}
    assert (occ.find_standoff_pose_checked(**kwargs, turn_margin=HUSKY_TURN_MARGIN)
            == occ.find_standoff_pose_checked(**kwargs))
    for side in (-math.pi / 2, math.pi / 2):
        kw = {'tx': -4.5, 'ty': 11.0, 'target_yaw': 0.0, 'robot_x': -4.5,
              'robot_y': 11.0 + 3.0 * math.sin(side), 'preferred_dist': 1.20,
              'clearance_radius': HUSKY_CLEARANCE, 'max_standoff_dist': 1.50,
              'preferred_approach_angles': [side]}
        assert (occ.find_standoff_pose_checked(**kw, turn_margin=HUSKY_TURN_MARGIN)
                == occ.find_standoff_pose_checked(**kw))


def test_turn_margin_moves_goal_away_from_a_wall(tmp_path: Path):
    """Synthetic: the direct goal is 0.95 m from a wall; the margin picks another side."""
    mask = np.zeros((80, 80), dtype=bool)
    mask[39:42, 39:42] = True          # 0.3 m pedestal at (4.05, 4.05)
    mask[:, 50] = True                 # wall at x = 5.0
    occ = _make_synthetic_map(tmp_path, mask)
    tx, ty = 4.05, 4.05
    own = occ.target_cells(tx, ty)
    # Robot to the south: the direct goal (4.05, 3.35) clears 0.72 m but not 1.07 m.
    args = (tx, ty, 0.0, 4.05, 0.5, 0.70, 0.72)
    plain = occ.find_standoff_pose_checked(*args, max_standoff_dist=0.93)
    safe = occ.find_standoff_pose_checked(*args, max_standoff_dist=0.93, turn_margin=0.35)
    assert plain is not None and safe is not None
    assert not occ.is_world_free(plain[0], plain[1], 1.07, ignore_cells=own)
    assert occ.is_world_free(safe[0], safe[1], 1.07, ignore_cells=own)
    assert safe[0] < plain[0]          # moved away from the wall


def test_turn_margin_falls_back_when_no_turn_safe_goal(tmp_path: Path):
    """In a narrow corridor no goal has the margin: the plain search result is kept."""
    mask = np.zeros((80, 80), dtype=bool)
    mask[39:42, 39:42] = True          # pedestal at (4.05, 4.05)
    mask[:, 29] = True                 # walls at x = 2.9 and x = 5.2
    mask[:, 52] = True
    occ = _make_synthetic_map(tmp_path, mask)
    args = (4.05, 4.05, 0.0, 4.05, 0.5, 0.70, 0.36)
    plain = occ.find_standoff_pose_checked(*args, max_standoff_dist=0.93)
    assert plain is not None
    assert occ.find_standoff_pose_checked(
        *args, max_standoff_dist=0.93, turn_margin=0.35) == plain
