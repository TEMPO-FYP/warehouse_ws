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
Fixed motion across a ramp between two levels, and a one-robot-at-a-time ramp lock.

Nav2 only plans on one level: the 2D map marks every ramp as lethal. A trip to a
different level is split into three steps (see ``MobileRobotController._navigate``):

1. Nav2 drives to the ramp's entry point (``foot_point`` going up, ``top_point`` going
   down), facing along the first segment of the ramp path.
2. The controller follows the ramp path with ``cmd_vel``, using the ground-truth pose:
   up the incline centre line to the middle of the landing, turn, then through the
   railing gap to the exit point and ``EXIT_CLEAR_M`` beyond it.
3. Nav2 drives from there to the goal.

Everything here is pure Python (no ROS), so it can be unit tested.
"""

from dataclasses import dataclass
import math
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

Point = Tuple[float, float]

RAMP_SPEED_MPS = 0.4          # forward speed on the ramp path
ACCEL_MPS2 = 0.4              # forward speed rises at most this fast (smooth start)
EXIT_CLEAR_M = 1.5            # drive this far past the exit point before releasing the ramp
MAX_CROSS_TRACK_M = 0.5       # abort if the robot is this far off the ramp path
RAMP_WAIT_TIMEOUT_S = 600.0   # longest wait for another robot to leave the ramp
BLOCKED_WAIT_S = 180.0        # longest pause for a robot standing in the ramp path

# Driving a segment: pure pursuit of a point LOOKAHEAD_M ahead on the line. The turn rate
# scales with the speed (wz = vx * 2 sin(alpha) / LOOKAHEAD_M), which stays smooth with
# the ~0.5 s of pose and actuation delay of a loaded simulation; a stiff heading P-gain
# made the Husky swing left and right.
LOOKAHEAD_M = 1.5
MAX_WZ = 0.3                  # largest turn rate while driving
MIN_WZ = 0.1                  # smallest turn rate sent for a clear heading error (wheel stiction)
ALIGN_MIN_RAD = 0.06          # heading errors below this get no minimum turn rate
ROTATE_FIRST_RAD = 0.6        # larger errors: stop and turn in place

# Turning in place (only when the heading error exceeds SKIP_TURN_RAD; smaller errors are
# corrected while driving, e.g. the up-to-0.25 rad left by Nav2 at the entry point).
SKIP_TURN_RAD = 0.35
K_TURN = 1.0                  # rad/s per rad of heading error
TURN_SPEED_RADPS = 0.4        # largest turn-in-place rate
MIN_TURN_RADPS = 0.1          # smallest turn-in-place rate (overcomes wheel friction)
HEADING_TOL_RAD = 0.12        # stop turning inside this (the robot coasts a little further)
IN_WAY_AHEAD_M = 1.8          # another robot this far ahead (or closer) is in the way
IN_WAY_HALF_WIDTH_M = 1.0     # ... and at most this far to either side of the heading
IN_WAY_TURN_RADIUS_M = 1.5    # another robot this close is in the way of a turn in place
SAME_LEVEL_DZ_M = 1.5         # robots further apart in height are on different levels


def wrap_angle(a: float) -> float:
    """Wrap an angle to [-pi, pi)."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def heading(a: Point, b: Point) -> float:
    """Heading (yaw) of the segment a -> b."""
    return math.atan2(b[1] - a[1], b[0] - a[0])


@dataclass
class Transit:
    """How to cross from one level to another over one ramp."""

    ramp_name: str
    going_up: bool
    path: List[Point]                      # entry point first, exit-clear point last
    entry_pose: Tuple[float, float, float]  # (x, y, yaw) for the Nav2 leg to the ramp

    @property
    def direction(self) -> str:
        """'up' or 'down' (for logs)."""
        return 'up' if self.going_up else 'down'


def ramp_path(ramp, going_up: bool, exit_clear_m: float = EXIT_CLEAR_M) -> List[Point]:
    """
    Polyline over a ``warehouse_sim.nav_layers.Ramp``.

    Up: foot_point -> (incline centre x, landing centre y) -> top_point, then
    ``exit_clear_m`` further along the last segment. Down is the reverse, again
    extended past the last point (the foot point).
    """
    cx = 0.5 * (ramp.x_min + ramp.x_max)
    ly = 0.5 * (ramp.landing[2] + ramp.landing[3])
    pts: List[Point] = [tuple(ramp.foot_point), (cx, ly), tuple(ramp.top_point)]
    if not going_up:
        pts.reverse()
    (ax, ay), (bx, by) = pts[-2], pts[-1]
    length = math.hypot(bx - ax, by - ay)
    if exit_clear_m > 0.0 and length > 1e-9:
        pts.append((bx + (bx - ax) / length * exit_clear_m,
                    by + (by - ay) / length * exit_clear_m))
    return pts


def merge_collinear(path: Sequence[Point], tol_rad: float = 1e-3) -> List[Point]:
    """Drop interior points where the path goes straight on (no stop, no turn there)."""
    out: List[Point] = [tuple(path[0])]
    for i in range(1, len(path) - 1):
        turn = wrap_angle(heading(path[i], path[i + 1]) - heading(out[-1], path[i]))
        if abs(turn) > tol_rad:
            out.append(tuple(path[i]))
    out.append(tuple(path[-1]))
    return out


def plan_transit(layers, start_xy: Point, goal_xy: Point) -> Optional[Transit]:
    """
    Return the ramp transit needed to go from ``start_xy`` to ``goal_xy``.

    Returns None when both are on the same level (Nav2 alone can drive there).

    :param layers: ``warehouse_sim.nav_layers.NavLayers``.
    :raises ValueError: if the start or the goal is on a ramp incline, or if no ramp
        connects the two levels.
    """
    ramp_names = {r.name for r in layers.ramps}
    start_level = layers.level_at(*start_xy)
    goal_level = layers.level_at(*goal_xy)
    if start_level in ramp_names:
        raise ValueError(f'robot is on ramp {start_level!r} at ({start_xy[0]:.2f}, '
                         f'{start_xy[1]:.2f}); it cannot start a trip from there')
    if goal_level in ramp_names:
        raise ValueError(f'goal ({goal_xy[0]:.2f}, {goal_xy[1]:.2f}) is on ramp '
                         f'{goal_level!r}; only the ramp motion drives there')
    if start_level == goal_level:
        return None
    for ramp in layers.ramps:
        if (start_level, goal_level) == (ramp.lower, ramp.upper):
            going_up = True
        elif (start_level, goal_level) == (ramp.upper, ramp.lower):
            going_up = False
        else:
            continue
        path = ramp_path(ramp, going_up)
        entry_yaw = heading(path[0], path[1])
        return Transit(ramp.name, going_up, path, (path[0][0], path[0][1], entry_yaw))
    raise ValueError(f'no ramp connects level {start_level!r} to level {goal_level!r}')


def segment_timeout_s(a: Point, b: Point, speed: float = RAMP_SPEED_MPS) -> float:
    """Longest time allowed to drive one segment."""
    return math.hypot(b[0] - a[0], b[1] - a[1]) / speed * 3.0 + 10.0


def segment_command(
    pose_xy: Point, yaw: float, seg_start: Point, seg_end: Point,
    speed: float = RAMP_SPEED_MPS,
) -> Tuple[float, float, float, float, bool]:
    """
    One control step of following the segment ``seg_start -> seg_end`` (pure pursuit).

    Steers toward the point ``LOOKAHEAD_M`` ahead of the robot's projection on the line
    (the line continues past ``seg_end``, so the look-ahead never shrinks), slows down
    over the last 0.5 m, and turns in place if the heading is more than
    ``ROTATE_FIRST_RAD`` off.

    :returns: ``(vx, wz, along, cross, done)``. ``along`` is the distance travelled
        along the segment, ``cross`` the signed distance from the line (positive to the
        left of the direction of travel). ``done`` is True once ``along`` reaches the
        segment length; ``vx`` and ``wz`` are then zero.
    """
    dx, dy = seg_end[0] - seg_start[0], seg_end[1] - seg_start[1]
    length = math.hypot(dx, dy)
    ux, uy = dx / length, dy / length
    rx, ry = pose_xy[0] - seg_start[0], pose_xy[1] - seg_start[1]
    along = rx * ux + ry * uy
    cross = ux * ry - uy * rx
    remaining = length - along
    if remaining <= 0.02:
        return 0.0, 0.0, along, cross, True
    tx = seg_start[0] + ux * (along + LOOKAHEAD_M)
    ty = seg_start[1] + uy * (along + LOOKAHEAD_M)
    alpha = wrap_angle(math.atan2(ty - pose_xy[1], tx - pose_xy[0]) - yaw)
    if abs(alpha) > ROTATE_FIRST_RAD:
        return 0.0, math.copysign(TURN_SPEED_RADPS, alpha), along, cross, False
    vx = min(speed, 0.1 + remaining) * math.cos(alpha)
    wz = max(-MAX_WZ, min(MAX_WZ, vx * 2.0 * math.sin(alpha) / LOOKAHEAD_M))
    if abs(alpha) > ALIGN_MIN_RAD and abs(wz) < MIN_WZ:
        wz = math.copysign(MIN_WZ, alpha)
    return vx, wz, along, cross, False


def needs_turn(yaw: float, target_yaw: float) -> bool:
    """Whether to turn in place before a segment (small errors are fixed while driving)."""
    return abs(wrap_angle(target_yaw - yaw)) > SKIP_TURN_RAD


def turn_command(yaw: float, target_yaw: float) -> Tuple[float, bool]:
    """One control step of turning in place to ``target_yaw``: ``(wz, done)``."""
    err = wrap_angle(target_yaw - yaw)
    if abs(err) < HEADING_TOL_RAD:
        return 0.0, True
    wz = max(-TURN_SPEED_RADPS, min(TURN_SPEED_RADPS, K_TURN * err))
    if abs(wz) < MIN_TURN_RADPS:
        wz = math.copysign(MIN_TURN_RADPS, err)
    return wz, False


def robot_in_way(
    pose_xyz: Tuple[float, float, float], yaw: float,
    others_xyz: Sequence[Tuple[float, float, float]], turning: bool,
) -> bool:
    """
    Whether another robot is in the way of the ramp motion.

    Driving: another robot on the same level within ``IN_WAY_AHEAD_M`` ahead and
    ``IN_WAY_HALF_WIDTH_M`` to either side. Turning in place: another robot within
    ``IN_WAY_TURN_RADIUS_M``. Robots more than ``SAME_LEVEL_DZ_M`` higher or lower
    (e.g. on the ground floor while this one is on the landing) are ignored.
    """
    c, s = math.cos(yaw), math.sin(yaw)
    for ox, oy, oz in others_xyz:
        if abs(oz - pose_xyz[2]) > SAME_LEVEL_DZ_M:
            continue
        rx, ry = ox - pose_xyz[0], oy - pose_xyz[1]
        if turning:
            if math.hypot(rx, ry) <= IN_WAY_TURN_RADIUS_M:
                return True
            continue
        fwd = rx * c + ry * s
        lat = -rx * s + ry * c
        if 0.0 < fwd <= IN_WAY_AHEAD_M and abs(lat) <= IN_WAY_HALF_WIDTH_M:
            return True
    return False


class RampGate:
    """
    One robot at a time on each ramp.

    A robot takes the ramp before it drives to the entry point and releases it once it
    is ``EXIT_CLEAR_M`` past the exit point, so two robots never meet on the ramp or at
    its ends. If the motion fails on the ramp, the ramp is marked blocked for the rest
    of the run: the stuck robot may still be on it, so no other robot is sent up.
    """

    def __init__(self) -> None:
        """Start with every ramp free."""
        self._cond = threading.Condition()
        self._owner: Dict[str, str] = {}
        self._blocked: Dict[str, str] = {}

    def acquire(self, robot: str, ramp: str, timeout_s: float) -> Tuple[bool, str]:
        """Wait until ``ramp`` is free, then take it: ``(ok, reason_if_not)``."""
        deadline = time.monotonic() + timeout_s
        with self._cond:
            while True:
                if ramp in self._blocked:
                    return False, f'ramp {ramp!r} is blocked ({self._blocked[ramp]})'
                owner = self._owner.get(ramp)
                if owner is None or owner == robot:
                    self._owner[ramp] = robot
                    return True, ''
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False, (f'timed out after {timeout_s:.0f}s waiting for {owner} '
                                   f'to leave ramp {ramp!r}')
                self._cond.wait(remaining)

    def holder(self, ramp: str) -> Optional[str]:
        """Return the robot that holds ``ramp`` now, if any."""
        with self._cond:
            return self._owner.get(ramp)

    def release(self, robot: str, ramp: str) -> None:
        """Free ``ramp`` if ``robot`` holds it."""
        with self._cond:
            if self._owner.get(ramp) == robot:
                del self._owner[ramp]
                self._cond.notify_all()

    def mark_blocked(self, robot: str, ramp: str, reason: str) -> None:
        """Close ``ramp`` for the rest of the run (``robot`` failed on it)."""
        with self._cond:
            self._blocked[ramp] = f'{robot} failed on it: {reason}'
            self._owner.pop(ramp, None)
            self._cond.notify_all()
