#!/usr/bin/env python3
"""Generate a ROS 2 2D occupancy grid map from Gazebo SDF <collision> geometry."""

import argparse
import logging
import math
import os
from typing import Any, Dict, List, Optional, Set, Tuple
import xml.etree.ElementTree as ET

import numpy as np


DEFAULT_EXCLUDED_MODELS = {
    'small_box',
    'cordless_drill_default_inertia',
    'cordless_drill_auto_inertia',
    'graspable_box',
    'tall_box',
    'tray',
}

# Collision footprints for Gazebo Fuel models, used when the model is not in the
# local Fuel cache (e.g. inside a fresh Docker container). Values copied from
# the model.sdf of each Fuel model: (link-local pose, 'box', (sx, sy, sz)).
FUEL_FALLBACK_PRIMITIVES = {
    # https://fuel.gazebosim.org/1.0/Open-RMF/models/conveyor_block (version 4)
    'conveyor_block': [
        ((0.0, 0.0, 0.251262, 0.0, 0.0, 0.0), 'box', (0.501994, 0.505, 0.504526)),
    ],
}

Primitive = Tuple[np.ndarray, str, Tuple[Any, ...]]

# <collision> elements whose name starts with this are drivable surfaces (see
# tools/generate_ramp.py) and are never rasterized as obstacles.
DRIVABLE_PREFIX = 'drivable_'

# Obstacles are taken from this height band above each level's floor.
BAND_LOW_ABOVE_FLOOR = 0.10
BAND_HIGH_ABOVE_FLOOR = 1.00
FLOOR_CUTOFF_ABOVE_FLOOR = 0.095
PERIMETER_THICKNESS = 0.10


def parse_pose(text: Optional[str]) -> Tuple[float, float, float, float, float, float]:
    """Parse an SDF '<pose>x y z r p y</pose>' string into 6 floats."""
    if not text:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    vals = [float(v) for v in text.strip().split()]
    while len(vals) < 6:
        vals.append(0.0)
    return (vals[0], vals[1], vals[2], vals[3], vals[4], vals[5])


def pose_to_matrix(pose: Tuple[float, float, float, float, float, float]) -> np.ndarray:
    """Convert (x, y, z, roll, pitch, yaw) into a 4x4 homogeneous transform."""
    x, y, z, roll, pitch, yaw = pose
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    rot_x = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    rot_y = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rot_z = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)

    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot_z @ rot_y @ rot_x
    mat[:3, 3] = [x, y, z]
    return mat


def _link_primitives(link: ET.Element, t_model: np.ndarray, model_name: str) -> List[Primitive]:
    """Return <collision> primitives of one <link>, expressed in the parent frame of t_model."""
    primitives: List[Primitive] = []
    t_link = t_model @ pose_to_matrix(parse_pose(link.findtext('pose')))
    for col in link.findall('collision'):
        if (col.get('name') or '').startswith(DRIVABLE_PREFIX):
            continue  # surfaces robots drive on (ramps, landings) are not obstacles
        t_local = t_link @ pose_to_matrix(parse_pose(col.findtext('pose')))
        geom = col.find('geometry')
        if geom is None:
            continue
        box = geom.find('box')
        if box is not None:
            sz = tuple(float(v) for v in (box.findtext('size') or '').split()[:3])
            if len(sz) == 3:
                primitives.append((t_local, 'box', sz))
            continue
        cyl = geom.find('cylinder')
        if cyl is not None:
            radius = float(cyl.findtext('radius') or '0.0')
            length = float(cyl.findtext('length') or '0.0')
            primitives.append((t_local, 'cylinder', (radius, length)))
            continue
        sphere = geom.find('sphere')
        if sphere is not None:
            radius = float(sphere.findtext('radius') or '0.0')
            primitives.append((t_local, 'sphere', (radius,)))
            continue
        if geom.find('mesh') is not None:
            primitives.append((t_local, 'mesh', (model_name,)))
    return primitives


class ModelResolver:
    """Resolve <include><uri> to model.sdf files (local models dir or Gazebo Fuel cache)."""

    def __init__(self, models_dir: str, fuel_cache_dirs: Optional[List[str]] = None):
        """Configure local model and Fuel cache search paths."""
        self.models_dir = models_dir
        if fuel_cache_dirs is None:
            fuel_cache_dirs = [
                os.environ.get('GZ_FUEL_CACHE_PATH', ''),
                os.path.expanduser('~/.gz/fuel'),
                os.path.expanduser('~/.ignition/fuel'),
            ]
        self.fuel_cache_dirs = [d for d in fuel_cache_dirs if d and os.path.isdir(d)]
        self._cache: Dict[str, Optional[ET.Element]] = {}

    @staticmethod
    def model_key(uri: str) -> str:
        """Return the bare model name of a model:// or Fuel URI."""
        return uri.strip().rstrip('/').split('/')[-1]

    def _fuel_sdf_path(self, uri: str) -> Optional[str]:
        # https://fuel.gazebosim.org/1.0/<owner>/models/<name>[/<version>]
        parts = uri.strip().rstrip('/').split('/')
        if 'models' not in parts:
            return None
        idx = parts.index('models')
        if idx < 1 or idx + 1 >= len(parts):
            return None
        host = parts[2] if len(parts) > 2 else ''
        owner = parts[idx - 1].lower()
        name = parts[idx + 1].lower()
        for cache in self.fuel_cache_dirs:
            model_dir = os.path.join(cache, host, owner, 'models', name)
            if not os.path.isdir(model_dir):
                continue
            versions = sorted(
                (v for v in os.listdir(model_dir) if v.isdigit()), key=int, reverse=True
            )
            for ver in versions:
                path = os.path.join(model_dir, ver, 'model.sdf')
                if os.path.isfile(path):
                    return path
        return None

    def resolve(self, uri: str) -> Optional[ET.Element]:
        """Return the top-level <model> element for a URI, or None."""
        uri = uri.strip()
        if uri in self._cache:
            return self._cache[uri]
        path: Optional[str] = None
        if uri.startswith('model://') or '://' not in uri:
            candidate = os.path.join(self.models_dir, self.model_key(uri), 'model.sdf')
            path = candidate if os.path.isfile(candidate) else None
        elif uri.startswith('http'):
            path = self._fuel_sdf_path(uri)
        model_el = None
        if path:
            root = ET.parse(path).getroot()
            model_el = root if root.tag == 'model' else root.find('model')
        self._cache[uri] = model_el
        return model_el


def collect_model_primitives(
    model_el: ET.Element,
    t_parent: np.ndarray,
    resolver: ModelResolver,
    excluded_models: Set[str],
    pose_override: Optional[np.ndarray] = None,
    depth: int = 0,
) -> List[Tuple[str, List[Primitive]]]:
    """
    Recursively collect world-frame collision primitives of a <model>.

    Follows SDF frame semantics: link poses are relative to their model, nested
    <model> and <include> poses are relative to the parent model. Returns a list
    of (model_name, primitives) groups, one per (sub)model.
    """
    name = (model_el.get('name') or '').strip()
    if depth > 8 or name in excluded_models:
        return []
    t_model = t_parent @ (
        pose_override
        if pose_override is not None
        else pose_to_matrix(parse_pose(model_el.findtext('pose')))
    )

    groups: List[Tuple[str, List[Primitive]]] = []
    own: List[Primitive] = []
    for link in model_el.findall('link'):
        own.extend(_link_primitives(link, t_model, name))
    if own:
        groups.append((name, own))

    for sub in model_el.findall('model'):
        groups.extend(
            collect_model_primitives(sub, t_model, resolver, excluded_models, depth=depth + 1)
        )
    for inc in model_el.findall('include'):
        groups.extend(_collect_include(inc, t_model, resolver, excluded_models, depth + 1))
    return groups


def _collect_include(
    inc: ET.Element,
    t_parent: np.ndarray,
    resolver: ModelResolver,
    excluded_models: Set[str],
    depth: int,
) -> List[Tuple[str, List[Primitive]]]:
    uri = (inc.findtext('uri') or '').strip()
    key = resolver.model_key(uri)
    inc_name = (inc.findtext('name') or key).strip()
    if not uri or key in excluded_models or inc_name in excluded_models:
        return []

    pose_el = inc.find('pose')
    if pose_el is not None and pose_el.get('relative_to') not in (None, '', '__model__'):
        logging.warning(
            'Include "%s" uses pose relative_to="%s"; frame not resolvable, skipped.',
            inc_name, pose_el.get('relative_to'),
        )
        return []
    t_inc = pose_to_matrix(parse_pose(pose_el.text if pose_el is not None else None))

    model_el = resolver.resolve(uri)
    if model_el is not None:
        return collect_model_primitives(
            model_el, t_parent, resolver, excluded_models,
            pose_override=t_inc, depth=depth,
        )

    fallback = FUEL_FALLBACK_PRIMITIVES.get(key.lower())
    if fallback:
        t_model = t_parent @ t_inc
        return [(inc_name, [
            (t_model @ pose_to_matrix(pose), gtype, params)
            for pose, gtype, params in fallback
        ])]

    logging.warning('Could not resolve model URI "%s" (include "%s"); skipped.', uri, inc_name)
    return []


def _rasterize_box(
    grid: np.ndarray,
    t_world: np.ndarray,
    sx: float,
    sy: float,
    sz: float,
    x_min: float,
    y_min: float,
    resolution: float,
    z_low: float,
    z_high: float,
    floor_cutoff: float,
) -> None:
    """Mark grid cells occupied by an oriented 3D box within the target Z slice."""
    hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
    corners_local = np.array(
        [
            [dx, dy, dz, 1.0]
            for dx in (-hx, hx)
            for dy in (-hy, hy)
            for dz in (-hz, hz)
        ],
        dtype=np.float64,
    ).T
    corners_world = (t_world @ corners_local)[:3, :]
    z_min_w = float(corners_world[2, :].min())
    z_max_w = float(corners_world[2, :].max())

    if z_max_w <= floor_cutoff:
        return
    if z_max_w < z_low or z_min_w > z_high:
        return

    height, width = grid.shape
    wx_lo = float(corners_world[0, :].min())
    wx_hi = float(corners_world[0, :].max())
    wy_lo = float(corners_world[1, :].min())
    wy_hi = float(corners_world[1, :].max())

    c0 = max(0, int(math.floor((wx_lo - x_min) / resolution)))
    c1 = min(width - 1, int(math.ceil((wx_hi - x_min) / resolution)))
    r0 = max(0, int(math.floor((wy_lo - y_min) / resolution)))
    r1 = min(height - 1, int(math.ceil((wy_hi - y_min) / resolution)))
    if c1 < c0 or r1 < r0:
        return

    t_inv = np.linalg.inv(t_world)
    xs = x_min + (np.arange(c0, c1 + 1, dtype=np.float64) + 0.5) * resolution
    ys = y_min + (np.arange(r0, r1 + 1, dtype=np.float64) + 0.5) * resolution
    gx, gy = np.meshgrid(xs, ys)

    z_band_lo = max(z_low, z_min_w)
    z_band_hi = min(z_high, z_max_w)
    # Sample vertically only when box has non-trivial tilt relative to Z.
    tilted = abs(float(t_world[2, 2])) < 0.995
    z_samples = (
        np.linspace(z_band_lo, z_band_hi, 5)
        if tilted and (z_band_hi - z_band_lo) > 1e-3
        else np.array([0.5 * (z_band_lo + z_band_hi)])
    )

    hit = np.zeros(gx.shape, dtype=bool)
    rot_inv = t_inv[:3, :3]
    tr_inv = t_inv[:3, 3]
    for zs in z_samples:
        lx = rot_inv[0, 0] * gx + rot_inv[0, 1] * gy + rot_inv[0, 2] * zs + tr_inv[0]
        ly = rot_inv[1, 0] * gx + rot_inv[1, 1] * gy + rot_inv[1, 2] * zs + tr_inv[1]
        if tilted:
            lz = rot_inv[2, 0] * gx + rot_inv[2, 1] * gy + rot_inv[2, 2] * zs + tr_inv[2]
            in_z = np.abs(lz) <= (hz + 1e-4)
        else:
            in_z = True
        hit |= (np.abs(lx) <= (hx + 1e-4)) & (np.abs(ly) <= (hy + 1e-4)) & in_z

    grid[r0:r1 + 1, c0:c1 + 1][hit] = True


def _rasterize_cylinder(
    grid: np.ndarray,
    t_world: np.ndarray,
    radius: float,
    length: float,
    x_min: float,
    y_min: float,
    resolution: float,
    z_low: float,
    z_high: float,
    floor_cutoff: float,
) -> None:
    """Mark grid cells occupied by a cylinder collider within the target Z slice."""
    hl = 0.5 * length
    axis_z = abs(float(t_world[2, 2]))
    radial_z = radius * math.sqrt(max(0.0, 1.0 - axis_z * axis_z))
    cz = float(t_world[2, 3])
    z_min_w = cz - hl * axis_z - radial_z
    z_max_w = cz + hl * axis_z + radial_z

    if z_max_w <= floor_cutoff or z_max_w < z_low or z_min_w > z_high:
        return

    # Horizontal cylinders (axis orthogonal to Z) fall back to tight bounding box.
    if axis_z < 0.85:
        _rasterize_box(
            grid,
            t_world,
            2.0 * radius,
            2.0 * radius,
            length,
            x_min,
            y_min,
            resolution,
            z_low,
            z_high,
            floor_cutoff,
        )
        return

    height, width = grid.shape
    cx, cy = float(t_world[0, 3]), float(t_world[1, 3])
    c0 = max(0, int(math.floor((cx - radius - x_min) / resolution)))
    c1 = min(width - 1, int(math.ceil((cx + radius - x_min) / resolution)))
    r0 = max(0, int(math.floor((cy - radius - y_min) / resolution)))
    r1 = min(height - 1, int(math.ceil((cy + radius - y_min) / resolution)))
    if c1 < c0 or r1 < r0:
        return

    xs = x_min + (np.arange(c0, c1 + 1, dtype=np.float64) + 0.5) * resolution
    ys = y_min + (np.arange(r0, r1 + 1, dtype=np.float64) + 0.5) * resolution
    gx, gy = np.meshgrid(xs, ys)
    hit = ((gx - cx) ** 2 + (gy - cy) ** 2) <= (radius * radius)
    grid[r0:r1 + 1, c0:c1 + 1][hit] = True


def _rasterize_primitives(
    grid: np.ndarray,
    primitives: List[Primitive],
    model_name: str,
    x_min: float,
    y_min: float,
    resolution: float,
    z_low: float,
    z_high: float,
    floor_cutoff: float,
) -> None:
    """Rasterize primitive collisions for a model instance and warn on mesh-only models."""
    mesh_only = True
    has_mesh = False
    for t_local, gtype, params in primitives:
        if gtype == 'mesh':
            has_mesh = True
            continue
        mesh_only = False
        t_world = t_local
        if gtype == 'box':
            _rasterize_box(
                grid, t_world, params[0], params[1], params[2],
                x_min, y_min, resolution, z_low, z_high, floor_cutoff,
            )
        elif gtype == 'cylinder':
            _rasterize_cylinder(
                grid, t_world, params[0], params[1],
                x_min, y_min, resolution, z_low, z_high, floor_cutoff,
            )
        elif gtype == 'sphere':
            r = params[0]
            _rasterize_box(
                grid, t_world, 2.0 * r, 2.0 * r, 2.0 * r,
                x_min, y_min, resolution, z_low, z_high, floor_cutoff,
            )
    if has_mesh and mesh_only:
        logging.warning(
            'Model "%s" only defines <mesh> collision geometry; skipped in 2D map rasterization.',
            model_name,
        )


def build_occupancy_grid(
    world_sdf: str,
    models_dir: str,
    x_min: float = -32.5,
    x_max: float = 32.5,
    y_min: float = -9.0,
    y_max: float = 44.0,
    resolution: float = 0.05,
    z_low: float = 0.10,
    z_high: float = 1.00,
    floor_cutoff: float = 0.095,
    excluded_models: Optional[Set[str]] = None,
) -> Tuple[np.ndarray, int]:
    """Rasterize world SDF <include> and inline <model> collisions into a boolean grid."""
    if excluded_models is None:
        excluded_models = set(DEFAULT_EXCLUDED_MODELS)

    resolver = ModelResolver(models_dir)
    root = ET.parse(world_sdf).getroot()
    world = root.find('world')
    if world is None:
        raise RuntimeError(f'No <world> element found in {world_sdf}')

    width = int(round((x_max - x_min) / resolution))
    height = int(round((y_max - y_min) / resolution))
    grid = np.zeros((height, width), dtype=bool)

    identity = np.eye(4, dtype=np.float64)
    groups: List[Tuple[str, List[Primitive]]] = []
    for inc in world.findall('include'):
        groups.extend(_collect_include(inc, identity, resolver, excluded_models, depth=0))
    for model_el in world.findall('model'):
        groups.extend(
            collect_model_primitives(model_el, identity, resolver, excluded_models)
        )

    processed_models = 0
    for model_name, primitives in groups:
        processed_models += 1
        _rasterize_primitives(
            grid, primitives, model_name,
            x_min, y_min, resolution, z_low, z_high, floor_cutoff,
        )

    return grid, processed_models


def load_layers(path: str) -> Dict[str, Any]:
    """Load the navigation-layers file written by tools/generate_ramp.py."""
    import yaml  # type: ignore[import-untyped]  # only needed for layered maps
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


def _rect_mask(
    shape: Tuple[int, int], rect: List[float], x_min: float, y_min: float, resolution: float,
) -> np.ndarray:
    """Boolean mask of grid cells whose centres lie inside [x0, x1, y0, y1]."""
    height, width = shape
    xs = x_min + (np.arange(width) + 0.5) * resolution
    ys = y_min + (np.arange(height) + 0.5) * resolution
    in_x = (xs >= rect[0]) & (xs <= rect[1])
    in_y = (ys >= rect[2]) & (ys <= rect[3])
    return np.outer(in_y, in_x)


def _perimeter_mask(
    shape: Tuple[int, int],
    rect: List[float],
    portals: List[List[float]],
    x_min: float,
    y_min: float,
    resolution: float,
    thickness: float = PERIMETER_THICKNESS,
) -> np.ndarray:
    """Band of `thickness` just inside `rect`'s boundary, minus the portal segments."""
    x0, x1, y0, y1 = rect
    inner = [x0 + thickness, x1 - thickness, y0 + thickness, y1 - thickness]
    band = (_rect_mask(shape, rect, x_min, y_min, resolution)
            & ~_rect_mask(shape, inner, x_min, y_min, resolution))
    for px0, py0, px1, py1 in portals:
        opening = [min(px0, px1) - thickness, max(px0, px1) + thickness,
                   min(py0, py1) - thickness, max(py0, py1) + thickness]
        if px0 != px1:  # horizontal segment: only widen across it, not along it
            opening[0], opening[1] = min(px0, px1), max(px0, px1)
        if py0 != py1:
            opening[2], opening[3] = min(py0, py1), max(py0, py1)
        band &= ~_rect_mask(shape, opening, x_min, y_min, resolution)
    return band


def build_layered_grid(
    world_sdf: str,
    models_dir: str,
    layers: Dict[str, Any],
    x_min: float = -32.5,
    x_max: float = 32.5,
    y_min: float = -9.0,
    y_max: float = 44.0,
    resolution: float = 0.05,
) -> Tuple[np.ndarray, int]:
    """
    Compose one 2D grid describing every drivable level, with the levels kept apart.

    Nav2 plans on a single top-view grid, so each (x, y) cell must describe the one
    surface a robot can be on there. Outside every raised level's footprint the
    ground-floor height band is used. Inside a footprint the band above *that*
    level's floor is used instead (so e.g. the offices under the mezzanine vanish),
    and the footprint is fenced with a closed lethal perimeter.

    Each ramp (incline strip and landing) is lethal too, so Nav2 never plans between
    levels or onto a ramp. robot_controllers crosses a ramp with a fixed motion from
    its ``foot_point`` to its ``top_point`` (robot_controllers/ramp_transit.py).
    """
    levels = layers.get('levels', {}) or {}
    ground_z = float((levels.get('ground') or {}).get('z', 0.0))

    def band_grid(floor_z: float) -> Tuple[np.ndarray, int]:
        return build_occupancy_grid(
            world_sdf=world_sdf, models_dir=models_dir,
            x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max, resolution=resolution,
            z_low=floor_z + BAND_LOW_ABOVE_FLOOR,
            z_high=floor_z + BAND_HIGH_ABOVE_FLOOR,
            floor_cutoff=floor_z + FLOOR_CUTOFF_ABOVE_FLOOR,
        )

    grid, count = band_grid(ground_z)
    for name, level in levels.items():
        if name == 'ground' or not level.get('footprint'):
            continue
        level_grid, _ = band_grid(float(level['z']))
        shape = (int(grid.shape[0]), int(grid.shape[1]))
        for rect in level['footprint']:
            inside = _rect_mask(shape, rect, x_min, y_min, resolution)
            grid = np.where(inside, level_grid, grid)
            grid |= _perimeter_mask(shape, rect, [], x_min, y_min, resolution)
    shape = (int(grid.shape[0]), int(grid.shape[1]))
    for ramp in (layers.get('ramps') or {}).values():
        incline = [ramp['x_min'], ramp['x_max'], ramp['y_foot'], ramp['y_top']]
        for rect in (incline, ramp['landing']):
            grid |= _rect_mask(shape, rect, x_min, y_min, resolution)
    return grid, count


def write_ros_map(
    grid: np.ndarray,
    output_dir: str,
    map_name: str,
    x_min: float,
    y_min: float,
    resolution: float,
) -> Tuple[str, str]:
    """Write ROS 2 map_server PGM (P5 binary) + YAML metadata files."""
    os.makedirs(output_dir, exist_ok=True)
    pgm_name = f'{map_name}.pgm'
    pgm_path = os.path.join(output_dir, pgm_name)
    yaml_path = os.path.join(output_dir, f'{map_name}.yaml')

    height, width = grid.shape
    # ROS 2 map_server flips Y when loading images: row 0 in PGM corresponds to y_max.
    img = np.where(np.flipud(grid), 0, 254).astype(np.uint8)
    header = f'P5\n{width} {height}\n255\n'.encode('ascii')
    with open(pgm_path, 'wb') as f:
        f.write(header)
        f.write(img.tobytes())

    yaml_content = (
        f'image: {pgm_name}\n'
        'mode: trinary\n'
        f'resolution: {resolution}\n'
        f'origin: [{x_min}, {y_min}, 0.0]\n'
        'negate: 0\n'
        'occupied_thresh: 0.65\n'
        'free_thresh: 0.25\n'
    )
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)

    return pgm_path, yaml_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description='Generate ROS 2 2D occupancy map from warehouse.sdf collisions.'
    )
    default_ws_src = os.path.abspath(
        os.path.join(os.path.dirname(__file__), '..', '..')
    )
    parser.add_argument(
        '--world-sdf',
        default=os.path.join(default_ws_src, 'warehouse_sim', 'worlds', 'warehouse.sdf'),
    )
    parser.add_argument(
        '--models-dir',
        default=os.path.join(default_ws_src, 'warehouse_sim', 'models'),
    )
    parser.add_argument(
        '--output-dir',
        default=os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'maps')),
    )
    parser.add_argument('--map-name', default='warehouse_map')
    parser.add_argument('--resolution', type=float, default=0.05)
    parser.add_argument('--x-min', type=float, default=-32.5)
    parser.add_argument('--x-max', type=float, default=32.5)
    parser.add_argument('--y-min', type=float, default=-9.0)
    parser.add_argument('--y-max', type=float, default=44.0)
    parser.add_argument(
        '--layers',
        default=os.path.join(default_ws_src, 'warehouse_sim', 'maps', 'warehouse_map_layers.yaml'),
        help='Navigation-layers file (tools/generate_ramp.py). Ignored if missing.',
    )
    parser.add_argument('--no-layers', action='store_true',
                        help='Single ground-floor height band only (legacy behaviour).')
    args = parser.parse_args()

    bounds = {'x_min': args.x_min, 'x_max': args.x_max, 'y_min': args.y_min,
              'y_max': args.y_max, 'resolution': args.resolution}
    if not args.no_layers and os.path.isfile(args.layers):
        print(f'Using navigation layers: {args.layers}')
        grid, count = build_layered_grid(
            args.world_sdf, args.models_dir, load_layers(args.layers), **bounds
        )
    else:
        grid, count = build_occupancy_grid(
            world_sdf=args.world_sdf, models_dir=args.models_dir, **bounds
        )
    pgm_path, yaml_path = write_ros_map(
        grid=grid,
        output_dir=args.output_dir,
        map_name=args.map_name,
        x_min=args.x_min,
        y_min=args.y_min,
        resolution=args.resolution,
    )
    occ_pct = 100.0 * float(grid.sum()) / float(grid.size)
    print(
        f'Generated {pgm_path} & {yaml_path} ({grid.shape[1]}x{grid.shape[0]} px, '
        f'{count} static models, {occ_pct:.2f}% occupied)'
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
