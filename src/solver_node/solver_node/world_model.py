"""
Geometric world model used by the TEMPO allocation solvers.

Provides 2D positions for every entity a subtask can reference (fixtures,
objects, zones, aisles, robots) and ground-truth object weights, sourced from:

1. The ``objects`` block of the ``/mission/plan`` envelope (Stage 0 metadata).
2. ``llm_planner/knowledge_base/warehouse_scene_graph.json``.
3. Live robot poses from ``/world/<world>/pose/info`` (set by ``solver_node``),
   falling back to the default spawn poses of the TEMPO bringup launch files.

Entity heights decide which floor (ground / mezzanine) each entity is on, using
``warehouse_sim``'s navigation layers; travel between floors is routed via the
ramp. Without them, travel is the straight-line distance.
"""

import json
import logging
import math
import os
from typing import Any, Dict, Iterable, Optional, Tuple

logger = logging.getLogger(__name__)

Point = Tuple[float, float]

# Default spawn poses from tempo_bringup/launch/warehouse_multi_robot_bringup.launch.py.
DEFAULT_ROBOT_START_POSES: Dict[str, Point] = {
    'b1z1_1': (0.0, 16.0),
    'b2_cargo_1': (2.0, 16.0),
    'bcr_arm_1': (1.75, 13.08),
    'husky_a200_1': (0.0, -5.0),
    'husky_ur5e_1': (0.0, -3.0),
    'husky_ur5e_flat_1': (0.0, 16.0),   # a200_0002 (spawn_husky_ur5e_2)
}

_SRC_FALLBACK_SCENE_GRAPH = os.path.normpath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        '..', '..', 'llm_planner', 'knowledge_base', 'warehouse_scene_graph.json',
    )
)
_SRC_FALLBACK_CONTROLLER_CONFIG = os.path.normpath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        '..', '..', 'robot_controllers', 'config', 'controller_config.yaml',
    )
)


def _share_path(package: str, *parts: str) -> Optional[str]:
    try:
        from ament_index_python.packages import get_package_share_directory
        return os.path.join(get_package_share_directory(package), *parts)
    except Exception:
        return None


def resolve_scene_graph_path(explicit: str = '') -> Optional[str]:
    """Locate warehouse_scene_graph.json (explicit path, ament share, then source tree)."""
    candidates = [
        explicit,
        _share_path('llm_planner', 'knowledge_base', 'warehouse_scene_graph.json'),
        _SRC_FALLBACK_SCENE_GRAPH,
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


def resolve_controller_config_path(explicit: str = '') -> Optional[str]:
    """Locate robot_controllers/config/controller_config.yaml."""
    candidates = [
        explicit,
        _share_path('robot_controllers', 'config', 'controller_config.yaml'),
        _SRC_FALLBACK_CONTROLLER_CONFIG,
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


def load_gazebo_model_names(config_path: Optional[str]) -> Dict[str, str]:
    """
    Map robot instance IDs (``b1z1_1``) to Gazebo model names (``b1z1``, ``a200_0000``).

    Reads ``robot_instances`` + ``robot_profiles[*].gazebo_model_name`` from the
    robot_controllers configuration. Returns an empty dict if it is unavailable.
    """
    if not config_path:
        return {}
    try:
        import yaml
        with open(config_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f) or {}
    except Exception as exc:
        logger.warning(f"Could not read controller config '{config_path}': {exc}")
        return {}

    profiles = cfg.get('robot_profiles', {}) or {}
    mapping: Dict[str, str] = {}
    for instance_id, profile_name in (cfg.get('robot_instances', {}) or {}).items():
        profile = profiles.get(profile_name, {}) or {}
        mapping[str(instance_id)] = str(profile.get('gazebo_model_name', instance_id))
    return mapping


def load_nav_layers() -> Optional[Any]:
    """Load warehouse_sim's drivable-level model, or None if it is unavailable."""
    try:
        from warehouse_sim.nav_layers import NavLayers
        return NavLayers.load_default()
    except Exception as exc:
        logger.warning(f'Navigation layers unavailable ({exc}); using straight-line travel.')
        return None


def _pose_z(pose: Any) -> Optional[float]:
    try:
        if isinstance(pose, dict) and 'z' in pose:
            return float(pose['z'])
        if isinstance(pose, (list, tuple)) and len(pose) >= 3:
            return float(pose[2])
    except (TypeError, ValueError):
        pass
    return None


def _pose_xy(pose: Any) -> Optional[Point]:
    if isinstance(pose, dict) and 'x' in pose and 'y' in pose:
        try:
            return float(pose['x']), float(pose['y'])
        except (TypeError, ValueError):
            return None
    if isinstance(pose, (list, tuple)) and len(pose) >= 2:
        try:
            return float(pose[0]), float(pose[1])
        except (TypeError, ValueError):
            return None
    return None


class WorldModel:
    """Entity positions, object weights, and robot start positions."""

    def __init__(self, layers: Optional[Any] = None):
        self.positions: Dict[str, Point] = {}
        self.heights: Dict[str, float] = {}
        self.weights: Dict[str, float] = {}
        self.robot_positions: Dict[str, Point] = {}
        self.zone_members: Dict[str, str] = {}            # entity id -> zone id
        self.zone_bounds: Dict[str, Dict[str, float]] = {}
        self.layers = layers  # warehouse_sim.nav_layers.NavLayers or None

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_scene_graph_file(
        cls, path: Optional[str], layers: Optional[Any] = None,
    ) -> 'WorldModel':
        """Build a world model from a scene graph JSON file (empty if path is None)."""
        model = cls(layers)
        if not path:
            logger.warning('Scene graph not found; solver costs will ignore travel distance.')
            return model
        try:
            with open(path, 'r', encoding='utf-8') as f:
                model.add_scene_graph(json.load(f))
        except Exception as exc:
            logger.error(f"Failed to load scene graph '{path}': {exc}")
        return model

    def add_scene_graph(self, scene_graph: Dict[str, Any]) -> None:
        """Index every zone, aisle, fixture, and object in a 4-layer scene graph."""
        warehouse = scene_graph.get('warehouse', scene_graph)
        for zone_id, zone in (warehouse.get('zones', {}) or {}).items():
            self._add_point(zone_id, zone.get('centroid'))
            if isinstance(zone.get('bounds'), dict):
                self.zone_bounds[zone_id] = dict(zone['bounds'])
            self.zone_members[zone_id] = zone_id
            for fixture in self._iter_fixtures(zone.get('fixtures')):
                self._add_entity(fixture, zone_id)
            for obj in zone.get('free_objects', []) or []:
                self._add_entity(obj, zone_id)
            for aisle_id, aisle in (zone.get('aisles', {}) or {}).items():
                self._add_point(aisle_id, aisle.get('centroid'))
                self.zone_members[aisle_id] = zone_id
                for fixture in self._iter_fixtures(aisle.get('fixtures')):
                    self._add_entity(fixture, zone_id)

    def add_objects_metadata(self, objects: Dict[str, Any]) -> None:
        """Overlay per-mission object metadata (``{id: {weight_kg, pose}}``)."""
        for oid, meta in (objects or {}).items():
            if not isinstance(meta, dict):
                continue
            if meta.get('weight_kg') is not None:
                try:
                    self.weights[oid] = float(meta['weight_kg'])
                except (TypeError, ValueError):
                    pass
            xy = _pose_xy(meta.get('pose'))
            if xy is not None:
                self.positions[oid] = xy
                z = _pose_z(meta.get('pose'))
                if z is not None:
                    self.heights[oid] = z

    def set_robot_position(self, robot_id: str, xy: Point, z: Optional[float] = None) -> None:
        """Set the current position of a robot instance (z, if given, selects its floor)."""
        self.robot_positions[robot_id] = (float(xy[0]), float(xy[1]))
        if z is not None:
            self.heights[robot_id] = float(z)

    def copy(self) -> 'WorldModel':
        """Shallow copy safe for per-mission overlays."""
        clone = WorldModel(self.layers)
        clone.positions = dict(self.positions)
        clone.heights = dict(self.heights)
        clone.weights = dict(self.weights)
        clone.robot_positions = dict(self.robot_positions)
        clone.zone_members = dict(self.zone_members)
        clone.zone_bounds = dict(self.zone_bounds)
        return clone

    # ------------------------------------------------------------------ queries
    def position_of(self, entity: Optional[str]) -> Optional[Point]:
        """Return the planar position of a fixture/object/zone/robot, if known."""
        if not entity:
            return None
        if entity in self.robot_positions:
            return self.robot_positions[entity]
        return self.positions.get(entity)

    def zone_of(self, entity: Optional[str]) -> Optional[str]:
        """Zone an entity belongs to (scene-graph membership, else zone bounds)."""
        if not entity:
            return None
        if entity in self.zone_members:
            return self.zone_members[entity]
        xy = self.position_of(entity)
        if xy is None:
            return None
        z = self.heights.get(entity, 0.0)
        for zone_id, b in self.zone_bounds.items():
            if not (b.get('x_min', -math.inf) <= xy[0] <= b.get('x_max', math.inf)
                    and b.get('y_min', -math.inf) <= xy[1] <= b.get('y_max', math.inf)):
                continue
            if 'z_min' in b and z < b['z_min']:
                continue
            return zone_id
        return None

    def level_of(self, entity: Optional[str]) -> str:
        """Name of the floor an entity is on ('ground' when unknown)."""
        xy = self.position_of(entity)
        if self.layers is None or xy is None or entity is None:
            return 'ground'
        return self.layers.level_for_point(xy[0], xy[1], self.heights.get(entity, 0.0))

    def travel_distance(self, a: Point, a_level: str, b: Point, b_level: str) -> float:
        """Driving distance between two points on (possibly different) floors."""
        if self.layers is None:
            return math.hypot(a[0] - b[0], a[1] - b[1])
        return float(self.layers.travel_distance(a, a_level, b, b_level))

    def weight_of(self, obj: Optional[str]) -> Optional[float]:
        """Return the ground-truth object weight in kg, if known."""
        if not obj:
            return None
        return self.weights.get(obj)

    # ---------------------------------------------------------------- internals
    @staticmethod
    def _iter_fixtures(fixtures: Any) -> Iterable[Dict[str, Any]]:
        if isinstance(fixtures, dict):
            return [f for f in fixtures.values() if isinstance(f, dict)]
        if isinstance(fixtures, list):
            return [f for f in fixtures if isinstance(f, dict)]
        return []

    def _add_point(self, entity_id: Optional[str], raw: Any) -> None:
        xy = _pose_xy(raw)
        if entity_id and xy is not None:
            self.positions.setdefault(entity_id, xy)
            z = _pose_z(raw)
            if z is not None:
                self.heights.setdefault(entity_id, z)

    def _add_entity(self, entity: Dict[str, Any], zone_id: Optional[str] = None) -> None:
        eid = entity.get('id')
        self._add_point(eid, entity.get('pose'))
        if eid and zone_id:
            self.zone_members.setdefault(eid, zone_id)
        if eid and entity.get('weight_kg') is not None:
            try:
                self.weights[eid] = float(entity['weight_kg'])
            except (TypeError, ValueError):
                pass
        for child in entity.get('children', []) or []:
            if isinstance(child, dict):
                self._add_entity(child, zone_id)
