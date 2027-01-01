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

"""Unit tests for the fixed ramp motion (path, follower, lock) on the real warehouse data."""

import math
import os
import threading
import time

from ament_index_python.packages import get_package_share_directory
import numpy as np
import pytest
from robot_controllers.map_standoff import OccupancyMap
from robot_controllers.ramp_transit import (
    EXIT_CLEAR_M,
    merge_collinear,
    needs_turn,
    plan_transit,
    ramp_path,
    RampGate,
    robot_in_way,
    segment_command,
    turn_command,
    wrap_angle,
)
from warehouse_sim.nav_layers import NavLayers

SHARE = get_package_share_directory('warehouse_sim')
SPAWN = (0.0, -3.0)                   # a200_0000 bringup pose (ground floor)
P9_STANDOFF = (-16.55, 15.30)         # controller goal for test_pedestal_9 (mezzanine)
P10_STANDOFF = (-24.75, 20.0)         # west of test_pedestal_10 (mezzanine)


@pytest.fixture(scope='module')
def layers() -> NavLayers:
    """Load the committed layers file."""
    return NavLayers.from_file(os.path.join(SHARE, 'maps', 'warehouse_map_layers.yaml'))


@pytest.fixture(scope='module')
def ramp(layers):
    """Return the mezzanine ramp."""
    return layers.ramps[0]


def test_ramp_path_up_and_down(ramp) -> None:
    """Up: foot -> landing centre -> top -> exit-clear; down is the reverse."""
    cx = 0.5 * (ramp.x_min + ramp.x_max)
    ly = 0.5 * (ramp.landing[2] + ramp.landing[3])
    up = ramp_path(ramp, going_up=True)
    assert up[0] == pytest.approx(ramp.foot_point)
    assert up[1] == pytest.approx((cx, ly))
    assert up[2] == pytest.approx(ramp.top_point)
    # Exit-clear: EXIT_CLEAR_M further west (the landing -> top segment points west).
    assert up[3] == pytest.approx((ramp.top_point[0] - EXIT_CLEAR_M, ramp.top_point[1]))
    down = ramp_path(ramp, going_up=False)
    assert down[:3] == pytest.approx([ramp.top_point, (cx, ly), ramp.foot_point])
    assert down[3] == pytest.approx((ramp.foot_point[0], ramp.foot_point[1] - EXIT_CLEAR_M))
    # The incline segment runs along the ramp centre line.
    assert up[0][0] == pytest.approx(cx, abs=1e-3)


def test_plan_transit_same_level_is_none(layers) -> None:
    """Trips on one level need no ramp."""
    assert plan_transit(layers, SPAWN, (5.0, 10.0)) is None
    assert plan_transit(layers, P9_STANDOFF, P10_STANDOFF) is None


def test_plan_transit_up_and_down(layers, ramp) -> None:
    """Ground -> mezzanine goes up from the foot; the reverse goes down from the top."""
    up = plan_transit(layers, SPAWN, P9_STANDOFF)
    assert up is not None and up.going_up and up.ramp_name == ramp.name
    assert up.entry_pose[:2] == pytest.approx(ramp.foot_point)
    assert up.entry_pose[2] == pytest.approx(math.pi / 2, abs=1e-3)   # facing north
    down = plan_transit(layers, P10_STANDOFF, SPAWN)
    assert down is not None and not down.going_up
    assert down.entry_pose[:2] == pytest.approx(ramp.top_point)
    assert down.entry_pose[2] == pytest.approx(0.0, abs=1e-3)         # facing east


def test_plan_transit_errors(layers, ramp) -> None:
    """A start or goal on the incline, or levels with no ramp between them, raise."""
    on_incline = (0.5 * (ramp.x_min + ramp.x_max), 14.0)
    with pytest.raises(ValueError, match='is on ramp'):
        plan_transit(layers, on_incline, SPAWN)
    with pytest.raises(ValueError, match='only the ramp motion'):
        plan_transit(layers, SPAWN, on_incline)
    attic = NavLayers.from_dict({'levels': {
        'ground': {'z': 0.0},
        'attic': {'z': 9.0, 'footprint': [[20.0, 25.0, 20.0, 25.0]]},
    }})
    with pytest.raises(ValueError, match='no ramp connects'):
        plan_transit(attic, SPAWN, (22.0, 22.0))


def _simulate_segment(start_pose, a, b, dt=0.05, steps=4000):
    """Integrate a unicycle under segment_command; return the poses and whether it finished."""
    x, y, yaw = start_pose
    crosses = []
    for _ in range(steps):
        vx, wz, _, cross, done = segment_command((x, y), yaw, a, b)
        crosses.append(cross)
        if done:
            return (x, y, yaw), crosses, True
        yaw = wrap_angle(yaw + wz * dt)
        x += vx * math.cos(yaw) * dt
        y += vx * math.sin(yaw) * dt
    return (x, y, yaw), crosses, False


def test_segment_follower_converges_onto_the_line(ramp) -> None:
    """From 0.3 m off the line and 0.2 rad off heading, the robot settles on the line."""
    a, b = ramp_path(ramp, going_up=True)[:2]
    start = (a[0] + 0.3, a[1], math.pi / 2 - 0.2)
    end, crosses, done = _simulate_segment(start, a, b)
    assert done
    assert end[1] == pytest.approx(b[1], abs=0.05)
    assert max(abs(c) for c in crosses) < 0.5
    assert abs(crosses[-1]) < 0.02
    assert abs(wrap_angle(end[2] - math.pi / 2)) < 0.05


def _simulate_lagged(start_pose, a, b, delay_s=0.5, tau_s=0.35, dt=0.05, steps=6000):
    """
    Follow a segment with a delayed pose and a lagging base (like a loaded Gazebo Husky).

    Returns the wz commands and cross-track errors, and whether the segment finished.
    """
    delay = int(round(delay_s / dt))
    x, y, yaw = start_pose
    v = w = 0.0
    hist = [(x, y, yaw)] * (delay + 1)
    wz_cmds, crosses = [], []
    for _ in range(steps):
        px, py, pyaw = hist[-1 - delay]
        vx, wz, _, cross, done = segment_command((px, py), pyaw, a, b)
        if done:
            return wz_cmds, crosses, True
        wz_cmds.append(wz)
        crosses.append(cross)
        v += (vx - v) * dt / 0.3
        w += (wz - w) * dt / tau_s
        yaw = wrap_angle(yaw + w * dt)
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        hist.append((x, y, yaw))
    return wz_cmds, crosses, False


def test_segment_follower_does_not_swing_with_delay(ramp) -> None:
    """With 0.5 s of pose and actuation delay the follower settles without swinging."""
    a, b = ramp_path(ramp, going_up=True)[:2]
    wz_cmds, crosses, done = _simulate_lagged((a[0] + 0.3, a[1], math.pi / 2 - 0.15), a, b)
    assert done
    settled = wz_cmds[len(wz_cmds) // 4:]
    # A reversal is a real turn command (> 0.02 rad/s) followed by one the other way.
    turns = [w for w in settled if abs(w) > 0.02]
    reversals = sum(1 for p, q in zip(turns, turns[1:]) if p * q < 0)
    assert reversals == 0, f'{reversals} left/right reversals'
    assert max(abs(c) for c in crosses[len(crosses) // 4:]) < 0.1


def test_turn_command() -> None:
    """Turns the short way and stops inside the tolerance without hunting."""
    wz, done = turn_command(0.0, math.pi / 2)
    assert wz == pytest.approx(0.4) and not done          # capped at TURN_SPEED_RADPS
    wz, done = turn_command(0.0, -3.0)                    # -3 rad: turn right, not 3.28 rad left
    assert wz < 0.0
    wz, done = turn_command(0.0, 0.2)
    assert wz == pytest.approx(0.2) and not done
    assert turn_command(1.0, 1.1) == (0.0, True)          # inside HEADING_TOL_RAD
    yaw, signs = 0.0, set()
    for _ in range(400):
        wz, done = turn_command(yaw, math.pi)
        if done:
            break
        signs.add(wz > 0)
        yaw = wrap_angle(yaw + wz * 0.05)
    assert done and abs(wrap_angle(yaw - math.pi)) < 0.12 and len(signs) == 1


def test_needs_turn_and_merge_collinear(ramp) -> None:
    """Small heading errors need no turn in place; straight-on points are dropped."""
    assert not needs_turn(0.0, 0.25)      # what Nav2 may leave at the entry point
    assert needs_turn(0.0, math.pi / 2)   # the landing turn
    up = ramp_path(ramp, going_up=True)
    merged = merge_collinear(up)
    assert merged == [up[0], up[1], up[3]]   # top_point lies on the way to exit-clear


def test_robot_in_way() -> None:
    """Only robots ahead and on the same level block driving; any near robot blocks a turn."""
    me = (0.0, 0.0, 0.0)
    assert robot_in_way(me, 0.0, [(1.2, 0.3, 0.0)], turning=False)      # ahead
    assert not robot_in_way(me, 0.0, [(-1.2, 0.0, 0.0)], turning=False)  # behind
    assert not robot_in_way(me, 0.0, [(1.0, 1.5, 0.0)], turning=False)   # to the side
    assert not robot_in_way(me, 0.0, [(1.0, 0.0, 5.08)], turning=False)  # other level
    assert robot_in_way(me, math.pi / 2, [(0.0, 1.0, 0.0)], turning=False)
    assert robot_in_way(me, 0.0, [(-1.0, 0.5, 0.0)], turning=True)
    assert not robot_in_way(me, 0.0, [(-2.0, 0.0, 0.0)], turning=True)


def test_ramp_gate_one_robot_at_a_time() -> None:
    """A second robot waits until the first releases; a re-acquire by the holder succeeds."""
    gate = RampGate()
    assert gate.acquire('r1', 'ramp', 1.0) == (True, '')
    assert gate.acquire('r1', 'ramp', 1.0) == (True, '')
    ok, reason = gate.acquire('r2', 'ramp', 0.1)
    assert not ok and 'r1' in reason
    assert gate.acquire('r2', 'other_ramp', 0.1)[0]

    got = {}

    def wait_for_ramp():
        got['r2'] = gate.acquire('r2', 'ramp', 5.0)

    t = threading.Thread(target=wait_for_ramp)
    t.start()
    time.sleep(0.2)
    assert 'r2' not in got
    gate.release('r2', 'ramp')          # not the holder: no effect
    time.sleep(0.1)
    assert 'r2' not in got
    gate.release('r1', 'ramp')
    t.join(2.0)
    assert got['r2'] == (True, '')
    assert gate.holder('ramp') == 'r2'


def test_ramp_gate_blocked_after_failure() -> None:
    """A failure on the ramp closes it, also for a robot already waiting."""
    gate = RampGate()
    gate.acquire('r1', 'ramp', 1.0)
    got = {}
    t = threading.Thread(target=lambda: got.update(r2=gate.acquire('r2', 'ramp', 5.0)))
    t.start()
    time.sleep(0.2)
    gate.mark_blocked('r1', 'ramp', 'stuck')
    t.join(2.0)
    assert not got['r2'][0] and 'stuck' in got['r2'][1]
    ok, reason = gate.acquire('r3', 'ramp', 0.1)
    assert not ok and 'blocked' in reason
    gate.release('r1', 'ramp')          # after a block, release changes nothing
    assert not gate.acquire('r1', 'ramp', 0.1)[0]


def _husky_footprint_free(occ, x, y, yaw, half_l=0.55, half_w=0.45):
    """Return True if a Husky UR5e rectangle (1.1 x 0.9 m) covers no occupied map cell."""
    c, s = math.cos(yaw), math.sin(yaw)
    for a in np.arange(-half_l, half_l + 1e-9, 0.05):
        for b in np.arange(-half_w, half_w + 1e-9, 0.05):
            wx, wy = x + a * c - b * s, y + a * s + b * c
            col = int(math.floor((wx - occ.origin_x) / occ.resolution))
            row = int(math.floor((wy - occ.origin_y) / occ.resolution))
            if occ._occupied[row, col]:
                return False
    return True


def test_ramp_ends_are_free_on_the_nav2_map(ramp) -> None:
    """Nav2 must reach each entry pose, and each exit-clear pose must be free space."""
    occ = OccupancyMap(os.path.join(SHARE, 'maps', 'warehouse_map.yaml'))
    for going_up in (True, False):
        path = ramp_path(ramp, going_up)
        entry_yaw = math.atan2(path[1][1] - path[0][1], path[1][0] - path[0][0])
        exit_yaw = math.atan2(path[-1][1] - path[-2][1], path[-1][0] - path[-2][0])
        assert _husky_footprint_free(occ, *path[0], entry_yaw), f'entry {path[0]} blocked'
        assert _husky_footprint_free(occ, *path[-1], exit_yaw), f'exit {path[-1]} blocked'


def test_ramp_is_lethal_on_the_nav2_map(ramp) -> None:
    """The incline and the landing are occupied, so Nav2 never plans onto the ramp."""
    occ = OccupancyMap(os.path.join(SHARE, 'maps', 'warehouse_map.yaml'))
    cx = 0.5 * (ramp.x_min + ramp.x_max)
    ly = 0.5 * (ramp.landing[2] + ramp.landing[3])
    for x, y in [(cx, ramp.y_foot + 0.2), (cx, 14.0), (cx, ly), (ramp.landing[0] + 0.1, ly)]:
        assert not occ.is_world_free(x, y, clearance_radius=0.06), f'({x}, {y}) is free'
