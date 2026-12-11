#!/usr/bin/env python3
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
Generate the mezzanine ramp model and the shared navigation-layers file.

Single source of truth for the ramp that replaces the mezzanine staircase.

Top view (world frame, metres)::

    y=30.48 +-----------------+
            |   mezzanine     |  +------+  landing (flat platform), z = MEZZ_Z
            |   z = 5.076    GAP  <--   |  robots turn west through the railing gap
            |                 |  | ^^^^ |
            |                 |  | ^^^^ |  incline, rising north at RAMP_ANGLE_DEG
    y=4.68  +-----------------+  | ^^^^ |
         x=-30.48      x=-15.60  | ^^^^ |  foot at y = ramp_y_foot(), z = 0
                                 +------+
                             x=-15.54 .. -12.94 (walls included)

Every drivable (x, y) belongs to exactly one surface (ground, ramp or
mezzanine), so a single 2D occupancy map can describe all of them.

Outputs:
  * models/mezzanine_ramp/{model.config, model.sdf}
  * maps/warehouse_map_layers.yaml  (read by generate_warehouse_map.py,
    scan_ground_filter, robot_controllers and solver_node)

Usage:
  python3 tools/generate_ramp.py
"""

import argparse
import math
import os
from typing import List, Tuple

# --------------------------------------------------------------------------- mezzanine
# Top of the mezzanine floor slabs (floor002_collider_box.001/.002 in
# Distribution_Warehouse/model.sdf: centre z + half thickness).
MEZZ_Z = 5.0762
# Drivable mezzanine footprint after remove_stairs.py fills the old stair void.
# x: building west wall .. slab east edge; y: south rail .. building north wall.
MEZZ_X_MIN, MEZZ_X_MAX = -30.48, -15.60
MEZZ_Y_MIN, MEZZ_Y_MAX = 4.68, 30.48

# East railing (stairsmetal002_collider_box.001) runs along the slab edge.
RAIL_X_MIN, RAIL_X_MAX = -15.60, -15.54
RAIL_Z_CENTER, RAIL_HEIGHT = 5.375848, 1.243688

# Gap cut into the east railing, next to the landing.
GAP_Y_MIN, GAP_Y_MAX = 26.6, 28.8

# --------------------------------------------------------------------------- ramp
RAMP_ANGLE_DEG = 12.0
RAMP_WIDTH = 2.4            # clear driving width between the side walls
WALL_THICKNESS = 0.10
WALL_TOP_Z = 6.1            # ~1 m above the landing
DECK_THICKNESS = 0.30
FOOT_BURY = 0.5             # incline continues this far (horizontally) below the floor
LANDING_Y_MIN, LANDING_Y_MAX = 26.4, 29.0
LANDING_OVERLAP_X = 0.02    # landing tucks under the slab edge so there is no crack

WEST_WALL_X_MIN = RAIL_X_MAX                       # -15.54, flush with the railing
DECK_X_MIN = WEST_WALL_X_MIN + WALL_THICKNESS      # -15.44
DECK_X_MAX = DECK_X_MIN + RAMP_WIDTH               # -13.04
EAST_WALL_X_MAX = DECK_X_MAX + WALL_THICKNESS      # -12.94


def ramp_y_top() -> float:
    """Y where the incline meets the landing."""
    return LANDING_Y_MIN


def ramp_y_foot() -> float:
    """Y where the incline surface meets the ground floor (z = 0)."""
    return ramp_y_top() - MEZZ_Z / math.tan(math.radians(RAMP_ANGLE_DEG))


Box = Tuple[str, Tuple[float, float, float, float, float, float], Tuple[float, float, float]]


def _aabb_box(name: str, x0: float, x1: float, y0: float, y1: float,
              z0: float, z1: float) -> Box:
    return (name,
            ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2, 0.0, 0.0, 0.0),
            (x1 - x0, y1 - y0, z1 - z0))


def ramp_boxes() -> List[Box]:
    """Return (name, pose[x y z r p y], size) for every box of the ramp model (world frame)."""
    theta = math.radians(RAMP_ANGLE_DEG)
    y_foot, y_top = ramp_y_foot(), ramp_y_top()

    # Incline: a slab whose top face is the plane z = (y - y_foot) * tan(theta),
    # running from FOOT_BURY below the floor up to the landing edge.
    y_lo = y_foot - FOOT_BURY
    span_y = y_top - y_lo
    length = span_y / math.cos(theta)
    y_mid = (y_lo + y_top) / 2
    z_mid = (y_mid - y_foot) * math.tan(theta)
    # Shift from the top-face centre to the box centre along the face normal (0, -sin, cos).
    cy = y_mid + 0.5 * DECK_THICKNESS * math.sin(theta)
    cz = z_mid - 0.5 * DECK_THICKNESS * math.cos(theta)
    incline: Box = ('drivable_incline',
                    ((DECK_X_MIN + DECK_X_MAX) / 2, cy, cz, theta, 0.0, 0.0),
                    (RAMP_WIDTH, length, DECK_THICKNESS))

    landing = _aabb_box('drivable_landing',
                        RAIL_X_MIN - LANDING_OVERLAP_X, DECK_X_MAX,
                        LANDING_Y_MIN, LANDING_Y_MAX, 0.0, MEZZ_Z)
    west_wall = _aabb_box('west_wall', WEST_WALL_X_MIN, DECK_X_MIN,
                          y_foot, y_top, 0.0, WALL_TOP_Z)
    east_wall = _aabb_box('east_wall', DECK_X_MAX, EAST_WALL_X_MAX,
                          y_foot, LANDING_Y_MAX + WALL_THICKNESS, 0.0, WALL_TOP_Z)
    north_wall = _aabb_box('north_wall', RAIL_X_MIN - LANDING_OVERLAP_X, DECK_X_MAX,
                           LANDING_Y_MAX, LANDING_Y_MAX + WALL_THICKNESS, 0.0, WALL_TOP_Z)
    return [incline, landing, west_wall, east_wall, north_wall]


# --------------------------------------------------------------------------- writers
_MATERIALS = {
    'drivable': ('0.35 0.35 0.37 1', '0.45 0.45 0.47 1'),
    'wall': ('0.55 0.5 0.2 1', '0.8 0.72 0.25 1'),
}

_FRICTION = """          <surface>
            <friction>
              <ode>
                <mu>1.0</mu>
                <mu2>1.0</mu2>
              </ode>
            </friction>
          </surface>
"""


def _fmt(vals) -> str:
    return ' '.join(f'{v:.6f}' for v in vals)


def model_sdf() -> str:
    """Return the SDF text of the static mezzanine_ramp model (poses in world frame)."""
    parts = []
    for name, pose, size in ramp_boxes():
        drivable = name.startswith('drivable_')
        ambient, diffuse = _MATERIALS['drivable' if drivable else 'wall']
        parts.append(
            f"""      <collision name="{name}">
        <pose>{_fmt(pose)}</pose>
        <geometry>
          <box>
            <size>{_fmt(size)}</size>
          </box>
        </geometry>
{_FRICTION if drivable else ''}      </collision>
      <visual name="{name}_visual">
        <pose>{_fmt(pose)}</pose>
        <geometry>
          <box>
            <size>{_fmt(size)}</size>
          </box>
        </geometry>
        <material>
          <ambient>{ambient}</ambient>
          <diffuse>{diffuse}</diffuse>
        </material>
      </visual>
""")
    return f"""<?xml version="1.0"?>
<!-- Generated by warehouse_sim/tools/generate_ramp.py; edit that script, not this file. -->
<sdf version="1.8">
  <model name="mezzanine_ramp">
    <static>true</static>
    <link name="link">
{''.join(parts)}    </link>
  </model>
</sdf>
"""


MODEL_CONFIG = """<?xml version="1.0"?>
<model>
  <name>mezzanine_ramp</name>
  <version>1.0</version>
  <sdf version="1.8">model.sdf</sdf>
  <description>
    Static drivable ramp from the ground floor to the mezzanine (replaces the staircase).
    Generated by warehouse_sim/tools/generate_ramp.py. Include it at the world origin.
  </description>
</model>
"""


def layers_yaml() -> str:
    """Return the navigation-layers description shared by map, perception and planning code."""
    theta = math.radians(RAMP_ANGLE_DEG)
    y_foot, y_top = ramp_y_foot(), ramp_y_top()
    cx = (DECK_X_MIN + DECK_X_MAX) / 2
    gap_mid = (GAP_Y_MIN + GAP_Y_MAX) / 2
    incline_len = (y_top - y_foot) / math.cos(theta)
    header = ('# Generated by warehouse_sim/tools/generate_ramp.py; '
              'edit that script, not this file.')
    landing = [RAIL_X_MIN - LANDING_OVERLAP_X, DECK_X_MAX, LANDING_Y_MIN, LANDING_Y_MAX]
    return f"""{header}
#
# Drivable surfaces of the warehouse. Every (x, y) belongs to at most one surface,
# which is what lets a single 2D occupancy map describe both floors.
# Rectangles are [x_min, x_max, y_min, y_max] in the map/world frame (metres).
levels:
  ground:
    z: 0.0
  mezzanine:
    z: {MEZZ_Z}
    footprint:
      - [{MEZZ_X_MIN}, {MEZZ_X_MAX}, {MEZZ_Y_MIN}, {MEZZ_Y_MAX}]
    # Openings in the footprint boundary: [x0, y0, x1, y1] segments.
    portals:
      - [{MEZZ_X_MAX}, {GAP_Y_MIN}, {MEZZ_X_MAX}, {GAP_Y_MAX}]
ramps:
  mezzanine_ramp:
    model: mezzanine_ramp
    connects: [ground, mezzanine]
    angle_deg: {RAMP_ANGLE_DEG}
    # Incline: z = (y - y_foot) * tan(angle) for x in [x_min, x_max], y in [y_foot, y_top].
    x_min: {DECK_X_MIN:.4f}
    x_max: {DECK_X_MAX:.4f}
    y_foot: {y_foot:.4f}
    y_top: {y_top:.4f}
    landing: [{', '.join(f'{v:.4f}' for v in landing)}]
    # Travel-cost waypoints: just outside the foot, and on the mezzanine past the gap.
    foot_point: [{cx:.4f}, {y_foot - 1.0:.4f}]
    top_point: [{MEZZ_X_MAX - 1.0:.4f}, {gap_mid:.4f}]
    # Path length between foot_point and top_point along the ramp (incline + landing turn).
    length_m: {1.0 + incline_len + (gap_mid - y_top) + (cx - (MEZZ_X_MAX - 1.0)):.3f}
"""


def main() -> int:
    """Write the ramp model and layers file into the warehouse_sim package."""
    pkg = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models-dir', default=os.path.join(pkg, 'models'))
    ap.add_argument('--layers-file',
                    default=os.path.join(pkg, 'maps', 'warehouse_map_layers.yaml'))
    args = ap.parse_args()

    model_dir = os.path.join(args.models_dir, 'mezzanine_ramp')
    os.makedirs(model_dir, exist_ok=True)
    with open(os.path.join(model_dir, 'model.sdf'), 'w', encoding='utf-8') as f:
        f.write(model_sdf())
    with open(os.path.join(model_dir, 'model.config'), 'w', encoding='utf-8') as f:
        f.write(MODEL_CONFIG)
    with open(args.layers_file, 'w', encoding='utf-8') as f:
        f.write(layers_yaml())
    print(f'ramp: {RAMP_ANGLE_DEG} deg, foot y={ramp_y_foot():.3f}, top y={ramp_y_top():.3f}, '
          f'width {RAMP_WIDTH} m -> {model_dir}, {args.layers_file}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
