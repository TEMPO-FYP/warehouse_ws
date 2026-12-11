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
Remove the mezzanine staircase from the Distribution_Warehouse model.

Run AFTER tools/shrink_warehouse.py and tools/simplify_warehouse.py (idempotent):

  python3 tools/remove_stairs.py models/Distribution_Warehouse

What it does:
  * base_visual.glb: drops the merged "StairsMetal" mesh (stairs + every mezzanine railing).
  * model.sdf:
      - removes the staircase colliders (solid block, tilted stringers, stubs) and the
        railing that guarded the stair opening;
      - fills the old stair opening (x -17.45..-15.60, y 4.68..13.50) with a solid block
        whose top is flush with the mezzanine floor, so the mezzanine is one rectangle;
      - extends the south railing to the slab's east edge;
      - extends the east railing south over the filled opening and cuts the gap next to
        the ramp landing (see tools/generate_ramp.py);
      - adds box <visual>s for every railing it keeps (their visuals lived in StairsMetal).
"""

import argparse
import os
import re
import sys
from typing import Optional, Tuple
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_ramp import (  # noqa: E402
    GAP_Y_MAX, GAP_Y_MIN, MEZZ_Y_MIN, MEZZ_Z, RAIL_HEIGHT, RAIL_X_MAX, RAIL_X_MIN,
    RAIL_Z_CENTER,
)
from shrink_warehouse import read_glb, write_glb  # noqa: E402

STAIRS_MESH_NODE = 'merged_StairsMetal.001'
MARKER = 'stair_void_fill'

REMOVE_COLLIDERS = {
    'stairsmetal003_collider_box',          # solid block under the steps
    'stairsmetal002_collider_box',          # railing along the stair opening (x = -17.42)
    'stairsmetal002_collider_box.002',      # tilted stringer (east)
    'stairsmetal002_collider_box.003',      # stub (east)
    'stairsmetal002_collider_box.004',      # tilted stringer (west)
    'stairsmetal002_collider_box.005',      # stub (west)
}
SOUTH_RAIL = 'stairsmetal (1)004_collider_box'
EAST_RAIL = 'stairsmetal002_collider_box.001'

VOID_X_MIN, VOID_X_MAX = -17.45, RAIL_X_MIN
VOID_Y_MAX = 13.50
EAST_RAIL_Y_MIN, EAST_RAIL_Y_MAX = 4.58, 31.74   # matches the south rail / original north end

COLLISION_RE = re.compile(r'[ \t]*<collision name="([^"]*)">.*?</collision>[ \t]*\r?\n', re.S)


# --------------------------------------------------------------------------- GLB
def drop_stairs_mesh(glb_path: str) -> bool:
    """Remove the StairsMetal node and its mesh from the GLB. Return True if changed."""
    js, binbuf = read_glb(glb_path)
    idx = next((i for i, n in enumerate(js['nodes']) if n.get('name') == STAIRS_MESH_NODE), None)
    if idx is None:
        return False
    mesh_idx = js['nodes'][idx].get('mesh')
    del js['nodes'][idx]
    for scene in js['scenes']:
        scene['nodes'] = [n - (n > idx) for n in scene['nodes'] if n != idx]
    for node in js['nodes']:
        if 'children' in node:
            node['children'] = [c - (c > idx) for c in node['children'] if c != idx]
    if mesh_idx is not None and not any(n.get('mesh') == mesh_idx for n in js['nodes']):
        del js['meshes'][mesh_idx]
        for node in js['nodes']:
            if node.get('mesh') is not None and node['mesh'] > mesh_idx:
                node['mesh'] -= 1
    write_glb(glb_path, js, binbuf)   # orphaned accessors are harmless
    return True


# --------------------------------------------------------------------------- SDF
def _box_xml(name: str, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float,
             visual: bool) -> str:
    pose = f'{(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {(z0 + z1) / 2:.6f} 0.0 0.0 0.0'
    size = f'{x1 - x0:.6f} {y1 - y0:.6f} {z1 - z0:.6f}'
    if not visual:
        return (f'      <collision name="{name}">\n'
                f'        <pose>{pose}</pose>\n'
                f'        <geometry>\n          <box>\n            <size>{size}</size>\n'
                f'          </box>\n        </geometry>\n      </collision>\n')
    return (f'      <visual name="{name}_visual">\n'
            f'        <pose>{pose}</pose>\n'
            f'        <geometry>\n          <box>\n            <size>{size}</size>\n'
            f'          </box>\n        </geometry>\n'
            f'        <material>\n          <ambient>0.35 0.37 0.4 1</ambient>\n'
            f'          <diffuse>0.5 0.52 0.55 1</diffuse>\n        </material>\n'
            f'      </visual>\n')


def _box_extent(block: str):
    col = ET.fromstring(block.strip())
    p = [float(v) for v in (col.findtext('pose') or '').split()]
    s = [float(v) for v in (col.findtext('geometry/box/size') or '').split()]
    return [(p[i] - s[i] / 2, p[i] + s[i] / 2) for i in range(3)]


def edit_sdf(sdf_path: str) -> bool:
    """Apply the staircase removal to model.sdf. Return True if changed."""
    text = open(sdf_path, encoding='utf-8', newline='').read()
    if MARKER in text:
        return False

    south_rail: Optional[Tuple[float, float, float, float, float, float]] = None
    rail_z = (RAIL_Z_CENTER - RAIL_HEIGHT / 2, RAIL_Z_CENTER + RAIL_HEIGHT / 2)
    seen = set()

    def fix(m: 're.Match[str]') -> str:
        nonlocal south_rail
        name, block = m.group(1), m.group(0)
        seen.add(name)
        if name in REMOVE_COLLIDERS:
            return ''
        if name == SOUTH_RAIL:
            (x0, _), (y0, y1), (z0, z1) = _box_extent(block)
            south_rail = (x0, RAIL_X_MAX, y0, y1, z0, z1)
            return _box_xml(name, *south_rail, visual=False)
        if name == EAST_RAIL:
            return (_box_xml('east_rail_south', RAIL_X_MIN, RAIL_X_MAX,
                             EAST_RAIL_Y_MIN, GAP_Y_MIN, *rail_z, visual=False)
                    + _box_xml('east_rail_north', RAIL_X_MIN, RAIL_X_MAX,
                               GAP_Y_MAX, EAST_RAIL_Y_MAX, *rail_z, visual=False))
        return block

    text = COLLISION_RE.sub(fix, text)
    missing = (REMOVE_COLLIDERS | {SOUTH_RAIL, EAST_RAIL}) - seen
    if missing or south_rail is None:
        raise RuntimeError(f'expected colliders not found in {sdf_path}: {sorted(missing)}')

    comment = '<!-- Added by tools/remove_stairs.py: stair opening fill + railing visuals -->'
    added = [f'      {comment}\n',
             _box_xml(MARKER, VOID_X_MIN, VOID_X_MAX, MEZZ_Y_MIN, VOID_Y_MAX, 0.0, MEZZ_Z,
                      visual=False),
             _box_xml(MARKER, VOID_X_MIN, VOID_X_MAX, MEZZ_Y_MIN, VOID_Y_MAX, 0.0, MEZZ_Z,
                      visual=True),
             _box_xml('south_rail', *south_rail, visual=True),
             _box_xml('east_rail_south', RAIL_X_MIN, RAIL_X_MAX, EAST_RAIL_Y_MIN, GAP_Y_MIN,
                      *rail_z, visual=True),
             _box_xml('east_rail_north', RAIL_X_MIN, RAIL_X_MAX, GAP_Y_MAX, EAST_RAIL_Y_MAX,
                      *rail_z, visual=True)]
    idx = text.rindex('    </link>')
    text = text[:idx] + ''.join(added) + text[idx:]
    with open(sdf_path, 'w', encoding='utf-8', newline='') as f:
        f.write(text)
    return True


def main() -> int:
    """Edit the given Distribution_Warehouse model directory in place."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('model_dir')
    args = ap.parse_args()
    glb = drop_stairs_mesh(os.path.join(args.model_dir, 'base_visual.glb'))
    sdf = edit_sdf(os.path.join(args.model_dir, 'model.sdf'))
    print(f'glb: {"dropped " + STAIRS_MESH_NODE if glb else "already clean"}; '
          f'sdf: {"stairs removed" if sdf else "already clean"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
